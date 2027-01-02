#pragma once

// Multi-shard HuggingFace safetensors + config.json loader for native Qwen4 NVFP4 checkpoints
// (e.g. nvidia/Qwen4-35B-A3B-NVFP4). Translates HF metadata and tensor layouts into Tintero's
// internal qwen4exp TensorView / MetaValue model with zero-copy mmap for dense BF16 weights
// and contiguous F8_E4M3 PLE tables, plus lightweight per-expert NVFP4 source descriptors for
// streaming GPU upload and Strata VRAM/RAM/disk expert caching.

#include "arch.hpp"
#include "nvfp4.cuh"
#include "weights.hpp"
#include "../ik2/gguf_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4::st {

// ---- Cross-platform read-only mmap wrapper (matches strata::GgufFile).
class MmapFile {
public:
    MmapFile() = default;
    explicit MmapFile(const std::string& path) : path_(path) {
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        hfile_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hfile_ == INVALID_HANDLE_VALUE) throw std::runtime_error("safetensors: cannot open " + path);
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(hfile_, &sz) || sz.QuadPart <= 0) {
            CloseHandle(hfile_);
            hfile_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("safetensors: empty or unreadable " + path);
        }
        size_ = static_cast<size_t>(sz.QuadPart);
        hmap_ = CreateFileMappingW(hfile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap_) {
            CloseHandle(hfile_);
            hfile_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("safetensors: CreateFileMapping failed for " + path);
        }
        base_ = static_cast<const uint8_t*>(MapViewOfFile(hmap_, FILE_MAP_READ, 0, 0, 0));
        if (!base_) {
            CloseHandle(hmap_);
            CloseHandle(hfile_);
            hmap_ = nullptr;
            hfile_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("safetensors: MapViewOfFile failed for " + path);
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("safetensors: cannot open " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("safetensors: empty or unreadable " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("safetensors: mmap failed for " + path);
        }
        base_ = static_cast<const uint8_t*>(p);
#endif
    }
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    ~MmapFile() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (hmap_) CloseHandle(hmap_);
        if (hfile_ != INVALID_HANDLE_VALUE) CloseHandle(hfile_);
#else
        if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    const uint8_t* data() const { return base_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE hmap_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// ---- Lightweight self-contained JSON parser (handles config.json, index.json, safetensors headers).
struct JsonVal {
    enum Type { Null, Bool, Int, Float, String, Array, Object } type = Null;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    bool is_obj() const { return type == Object; }
    bool is_arr() const { return type == Array; }
    bool is_num() const { return type == Int || type == Float; }
    double as_double() const { return type == Int ? static_cast<double>(i) : f; }
    int64_t as_int() const { return type == Int ? i : static_cast<int64_t>(f); }
    const JsonVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const char* p, size_t n) : p_(p), end_(p + n) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        return v;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    char peek() const { return p_ < end_ ? *p_ : '\0'; }
    char next() { return p_ < end_ ? *p_++ : '\0'; }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = next();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("safetensors JSON: bad \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        if (next() != '"') throw std::runtime_error("safetensors JSON: expected '\"'");
        std::string out;
        while (p_ < end_) {
            char c = next();
            if (c == '"') return out;
            if (c == '\\') {
                char e = next();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("safetensors JSON: unterminated string");
    }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::String;
            v.s = parse_string();
            return v;
        }
        if (c == '{') {
            ++p_;
            JsonVal v;
            v.type = JsonVal::Object;
            skip_ws();
            if (peek() == '}') { ++p_; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (next() != ':') throw std::runtime_error("safetensors JSON: expected ':'");
                v.obj.emplace(std::move(k), parse_val());
                skip_ws();
                char sep = next();
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("safetensors JSON: expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JsonVal v;
            v.type = JsonVal::Array;
            skip_ws();
            if (peek() == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(parse_val());
                skip_ws();
                char sep = next();
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("safetensors JSON: expected ',' or ']'");
            }
            return v;
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            JsonVal v; v.type = JsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            JsonVal v; v.type = JsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{};
        }
        // Number
        const char* start = p_;
        bool is_float = false;
        if (peek() == '-') ++p_;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ == start) throw std::runtime_error("safetensors JSON: unexpected token");
        std::string num(start, static_cast<size_t>(p_ - start));
        JsonVal v;
        if (is_float) {
            v.type = JsonVal::Float;
            v.f = std::strtod(num.c_str(), nullptr);
        } else {
            v.type = JsonVal::Int;
            v.i = std::strtoll(num.c_str(), nullptr, 10);
            v.f = static_cast<double>(v.i);
        }
        return v;
    }
};

inline JsonVal parse_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("safetensors: cannot open JSON file " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    return JsonParser(text.data(), text.size()).parse();
}

// Fast specialized safetensors header entry (avoids building full JsonVal maps for 124K tensors).
struct RawStEntry {
    int file_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t file_offset = 0; // absolute byte offset in shard file
    uint64_t nbytes = 0;
    const uint8_t* ptr = nullptr;
};

inline void parse_safetensors_header(const MmapFile& shard, int file_idx,
                                     std::unordered_map<std::string, RawStEntry>& out) {
    if (shard.size() < 8) throw std::runtime_error("safetensors: truncated header in " + shard.path());
    uint64_t hlen = 0;
    std::memcpy(&hlen, shard.data(), 8);
    if (hlen == 0 || hlen > shard.size() - 8 || hlen > (256ull << 20)) {
        throw std::runtime_error("safetensors: invalid header length in " + shard.path());
    }
    const uint64_t data0 = 8 + hlen;
    const char* p = reinterpret_cast<const char*>(shard.data() + 8);
    const char* end = p + hlen;
    auto skip_ws = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (p >= end || *p != '"') throw std::runtime_error("safetensors: expected string in header");
        ++p;
        const char* s0 = p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else ++p;
        }
        std::string res(s0, static_cast<size_t>(p - s0));
        if (p < end) ++p;
        return res;
    };
    auto skip_val = [&](auto& self) -> void {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') { (void)read_str(); return; }
        if (*p == '{') {
            ++p; skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            while (p < end) {
                (void)read_str(); skip_ws();
                if (p < end && *p == ':') ++p;
                self(self); skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
            return;
        }
        if (*p == '[') {
            ++p; skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            while (p < end) {
                self(self); skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' && !std::isspace(static_cast<unsigned char>(*p))) ++p;
    };

    skip_ws();
    if (p >= end || *p != '{') throw std::runtime_error("safetensors: header must be JSON object");
    ++p;
    while (p < end) {
        skip_ws();
        if (p < end && *p == '}') break;
        std::string name = read_str();
        skip_ws();
        if (p >= end || *p != ':') throw std::runtime_error("safetensors: expected ':' after key");
        ++p;
        skip_ws();
        if (name == "__metadata__") {
            skip_val(skip_val);
        } else {
            if (p >= end || *p != '{') throw std::runtime_error("safetensors: expected tensor object for " + name);
            ++p;
            RawStEntry e;
            e.file_idx = file_idx;
            uint64_t off0 = 0, off1 = 0;
            bool has_off = false;
            while (p < end) {
                skip_ws();
                if (p < end && *p == '}') { ++p; break; }
                std::string fk = read_str();
                skip_ws();
                if (p >= end || *p != ':') throw std::runtime_error("safetensors: expected ':' in tensor entry");
                ++p;
                skip_ws();
                if (fk == "dtype") {
                    e.dtype = read_str();
                } else if (fk == "shape" || fk == "data_offsets") {
                    if (p >= end || *p != '[') throw std::runtime_error("safetensors: expected '[' for " + fk);
                    ++p;
                    std::vector<int64_t> nums;
                    while (p < end) {
                        skip_ws();
                        if (p < end && *p == ']') { ++p; break; }
                        char* ne = nullptr;
                        int64_t val = std::strtoll(p, &ne, 10);
                        if (ne == p) throw std::runtime_error("safetensors: invalid integer in " + name);
                        nums.push_back(val);
                        p = ne;
                        skip_ws();
                        if (p < end && *p == ',') ++p;
                    }
                    if (fk == "shape") {
                        e.shape = std::move(nums);
                    } else {
                        if (nums.size() != 2 || nums[0] < 0 || nums[1] < nums[0]) {
                            throw std::runtime_error("safetensors: invalid data_offsets for " + name);
                        }
                        off0 = static_cast<uint64_t>(nums[0]);
                        off1 = static_cast<uint64_t>(nums[1]);
                        has_off = true;
                    }
                } else {
                    skip_val(skip_val);
                }
                skip_ws();
                if (p < end && *p == ',') ++p;
            }
            if (!has_off || data0 + off1 > shard.size()) {
                throw std::runtime_error("safetensors: out-of-range offsets for " + name);
            }
            e.file_offset = data0 + off0;
            e.nbytes = off1 - off0;
            e.ptr = shard.data() + e.file_offset;
            out.emplace(std::move(name), std::move(e));
        }
        skip_ws();
        if (p < end && *p == ',') ++p;
    }
}

// Per-expert source pointers for zero-copy streaming upload or Strata cache packing.
struct Nvfp4ExpertSlice {
    const uint8_t* fp4 = nullptr;
    const uint8_t* sf = nullptr;
    float weight_scale_2 = 1.0f;
    float input_scale = 1.0f;
    int file_idx = -1;
    uint64_t fp4_file_offset = 0;
    uint64_t sf_file_offset = 0;
};

struct Nvfp4ExpertGroup {
    int rows = 0;
    int cols = 0;
    size_t expert_bytes = 0;
    std::vector<Nvfp4ExpertSlice> experts;

    void pack_expert(int e, uint8_t* dst) const {
        const auto& s = experts.at(static_cast<size_t>(e));
        nvfp4::pack_nvfp4_expert(s.fp4, s.sf, s.weight_scale_2, s.input_scale, rows, cols, dst);
    }
};

// Detect whether `path` refers to a HuggingFace safetensors model directory or file.
inline bool is_safetensors_model_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) {
        return fs::is_regular_file(p / "config.json", ec) &&
               (fs::is_regular_file(p / "model.safetensors.index.json", ec) ||
                fs::is_regular_file(p / "model.safetensors", ec));
    }
    const std::string fn = p.filename().string();
    return fn == "config.json" || fn == "model.safetensors.index.json" ||
           (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0);
}

inline std::filesystem::path resolve_model_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) return p;
    return p.parent_path();
}

inline float bf16_bytes_to_f32(const uint8_t* p) {
    uint32_t bits = (uint32_t(p[0]) | (uint32_t(p[1]) << 8)) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float f16_bytes_to_f32(const uint8_t* p) {
    const uint16_t h = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    const uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float v = static_cast<float>(m) * (1.0f / 16777216.0f); // 2^-24
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float read_scalar_f32(const RawStEntry& e) {
    if (e.dtype == "F32") {
        float v = 0.0f;
        std::memcpy(&v, e.ptr, 4);
        return v;
    }
    if (e.dtype == "BF16") return bf16_bytes_to_f32(e.ptr);
    if (e.dtype == "F16") return f16_bytes_to_f32(e.ptr);
    throw std::runtime_error("safetensors: unsupported scalar dtype " + e.dtype);
}

inline uint32_t dtype_to_quant(const std::string& dtype) {
    if (dtype == "F32") return QUANT_F32;
    if (dtype == "F16") return QUANT_F16;
    if (dtype == "BF16") return QUANT_BF16;
    if (dtype == "F8_E4M3") return QUANT_F8_E4M3;
    throw std::runtime_error("safetensors: unsupported tensor dtype " + dtype);
}

inline size_t dtype_elem_bytes(uint32_t q) {
    switch (q) {
        case QUANT_F32: return 4;
        case QUANT_F16:
        case QUANT_BF16: return 2;
        case QUANT_F8_E4M3: return 1;
        default: throw std::runtime_error("safetensors: unexpected element quant " + std::to_string(q));
    }
}

inline strata::MetaValue mv_str(std::string s) {
    strata::MetaValue m; m.type = strata::MetaType::STRING; m.s = std::move(s); return m;
}
inline strata::MetaValue mv_int(int64_t v) {
    strata::MetaValue m; m.type = strata::MetaType::I64; m.u = static_cast<uint64_t>(v); return m;
}
inline strata::MetaValue mv_u32(uint32_t v) {
    strata::MetaValue m; m.type = strata::MetaType::U32; m.u = v; return m;
}
inline strata::MetaValue mv_f32(float v) {
    strata::MetaValue m; m.type = strata::MetaType::F32; m.f = v; return m;
}
inline strata::MetaValue mv_i64_array(const std::vector<int64_t>& vals) {
    strata::MetaValue m;
    m.type = strata::MetaType::ARRAY;
    m.elem = strata::MetaType::I64;
    m.count = vals.size();
    m.items.reserve(vals.size());
    for (int64_t x : vals) m.items.push_back(mv_int(x));
    return m;
}
inline strata::MetaValue mv_bool_array(const std::vector<bool>& vals) {
    strata::MetaValue m;
    m.type = strata::MetaType::ARRAY;
    m.elem = strata::MetaType::BOOL;
    m.count = vals.size();
    m.items.reserve(vals.size());
    for (bool x : vals) {
        strata::MetaValue it;
        it.type = strata::MetaType::BOOL;
        it.u = x ? 1 : 0;
        m.items.push_back(it);
    }
    return m;
}

struct LoadedTensor {
    const strata::TensorInfo* info = nullptr;
    const uint8_t* data = nullptr;
    int width = 0;
    size_t rows = 0;
    size_t row_bytes = 0;
    int shape1 = 1;
    int shape2 = 1;
    size_t total_bytes = 0;
    int file_idx = -1;
    uint64_t file_offset = 0;
};

struct LoadedModel {
    Arch arch;
    std::vector<std::unique_ptr<MmapFile>> shards;
    std::vector<std::string> shard_paths;
    std::deque<strata::TensorInfo> infos;
    std::deque<std::vector<uint8_t>> synth_bufs; // transformed/merged host tensors (norms +1, -exp(A_log), permuted GDN, merged HC)
    std::unordered_map<std::string, size_t> synth_buf_idx;
    std::unordered_map<std::string, strata::MetaValue> meta;
    std::unordered_map<std::string, LoadedTensor> tensors;
    std::unordered_map<std::string, Nvfp4ExpertGroup> nvfp4_groups;
    std::filesystem::path model_dir;

    void release_synth_buf(const std::string& tname) {
        auto it = synth_buf_idx.find(tname);
        if (it == synth_buf_idx.end()) return;
        std::vector<uint8_t>().swap(synth_bufs[it->second]);
        auto tit = tensors.find(tname);
        if (tit != tensors.end()) tit->second.data = nullptr;
        synth_buf_idx.erase(it);
    }

    uint8_t* add_synth_raw(const std::string& tname, uint32_t quant, int width, int rows) {
        const size_t rb = static_cast<size_t>(width) * dtype_elem_bytes(quant);
        const size_t tb = static_cast<size_t>(rows) * rb;
        const size_t idx = synth_bufs.size();
        synth_bufs.emplace_back(tb);
        uint8_t* ptr = synth_bufs.back().data();
        std::vector<uint64_t> shape = (rows == 1)
            ? std::vector<uint64_t>{static_cast<uint64_t>(width)}
            : std::vector<uint64_t>{static_cast<uint64_t>(width), static_cast<uint64_t>(rows)};
        const auto* info = add_info(tname, quant, std::move(shape));
        LoadedTensor lt;
        lt.info = info;
        lt.data = ptr;
        lt.width = width;
        lt.rows = static_cast<size_t>(rows);
        lt.row_bytes = rb;
        lt.shape1 = rows;
        lt.shape2 = 1;
        lt.total_bytes = tb;
        lt.file_idx = -1;
        lt.file_offset = 0;
        tensors.emplace(tname, lt);
        synth_buf_idx.emplace(tname, idx);
        return ptr;
    }

    const strata::TensorInfo* add_info(const std::string& name, uint32_t type, std::vector<uint64_t> shape) {
        strata::TensorInfo ti;
        ti.name = name;
        ti.type = type;
        ti.shape = std::move(shape);
        ti.offset = 0;
        infos.push_back(std::move(ti));
        return &infos.back();
    }

    void add_direct(const std::string& tname, const RawStEntry& e,
                    int width, int rows, uint64_t byte_off = 0, size_t override_bytes = 0) {
        const uint32_t q = dtype_to_quant(e.dtype);
        const size_t eb = dtype_elem_bytes(q);
        const size_t rb = static_cast<size_t>(width) * eb;
        const size_t tb = override_bytes ? override_bytes : (static_cast<size_t>(rows) * rb);
        std::vector<uint64_t> shape;
        if (rows == 1 && e.shape.size() <= 1) shape = {static_cast<uint64_t>(width)};
        else shape = {static_cast<uint64_t>(width), static_cast<uint64_t>(rows)};
        const auto* info = add_info(tname, q, std::move(shape));
        LoadedTensor lt;
        lt.info = info;
        lt.data = e.ptr + byte_off;
        lt.width = width;
        lt.rows = static_cast<size_t>(rows);
        lt.row_bytes = rb;
        lt.shape1 = rows;
        lt.shape2 = 1;
        lt.total_bytes = tb;
        lt.file_idx = e.file_idx;
        lt.file_offset = e.file_offset + byte_off;
        tensors.emplace(tname, lt);
    }

    void add_synth_f32(const std::string& tname, std::vector<float> vals, int width, int rows = 1) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        const size_t idx = synth_bufs.size();
        synth_bufs.push_back(std::move(raw));
        const uint8_t* ptr = synth_bufs.back().data();
        std::vector<uint64_t> shape = (rows == 1)
            ? std::vector<uint64_t>{static_cast<uint64_t>(width)}
            : std::vector<uint64_t>{static_cast<uint64_t>(width), static_cast<uint64_t>(rows)};
        const auto* info = add_info(tname, QUANT_F32, std::move(shape));
        LoadedTensor lt;
        lt.info = info;
        lt.data = ptr;
        lt.width = width;
        lt.rows = static_cast<size_t>(rows);
        lt.row_bytes = static_cast<size_t>(width) * sizeof(float);
        lt.shape1 = rows;
        lt.shape2 = 1;
        lt.total_bytes = synth_bufs.back().size();
        lt.file_idx = -1;
        lt.file_offset = 0;
        tensors.emplace(tname, lt);
        synth_buf_idx.emplace(tname, idx);
    }

    static float read_elem_f32(const RawStEntry& e, size_t i) {
        if (e.dtype == "F32") {
            float v = 0.0f;
            std::memcpy(&v, e.ptr + i * 4, 4);
            return v;
        }
        if (e.dtype == "BF16") return bf16_bytes_to_f32(e.ptr + i * 2);
        if (e.dtype == "F16") return f16_bytes_to_f32(e.ptr + i * 2);
        throw std::runtime_error("safetensors: unsupported scalar element dtype " + e.dtype);
    }

    void add_shifted_norm(const std::string& tname, const RawStEntry& e, float shift) {
        const size_t n = e.shape.empty() ? 1 : static_cast<size_t>(e.shape[0]);
        std::vector<float> vals(n);
        for (size_t i = 0; i < n; ++i) vals[i] = read_elem_f32(e, i) + shift;
        add_synth_f32(tname, std::move(vals), static_cast<int>(n), 1);
    }

    // Permute 1D GatedDeltaNet value-head vector from HF (k_heads, v_per_k) to GGUF/Tintero (v_per_k, k_heads).
    void add_gdn_head_vec_f32(const std::string& tname, const RawStEntry& e,
                              int k_heads, int v_heads, bool neg_exp) {
        const int n = e.shape.empty() ? 1 : static_cast<int>(e.shape[0]);
        if (n != v_heads || k_heads <= 0 || (v_heads % k_heads) != 0) {
            throw std::runtime_error("safetensors: invalid GatedDeltaNet head count for " + tname);
        }
        const int v_per_k = v_heads / k_heads;
        std::vector<float> vals(static_cast<size_t>(v_heads));
        for (int dst_h = 0; dst_h < v_heads; ++dst_h) {
            const int g = dst_h / k_heads;
            const int k = dst_h % k_heads;
            const int src_h = k * v_per_k + g;
            const float v = read_elem_f32(e, static_cast<size_t>(src_h));
            vals[static_cast<size_t>(dst_h)] = neg_exp ? -std::exp(v) : v;
        }
        add_synth_f32(tname, std::move(vals), v_heads, 1);
    }
};

inline std::unique_ptr<LoadedModel> load_qwen4_safetensors(const std::string& path) {
    namespace fs = std::filesystem;
    const fs::path dir = resolve_model_dir(path);
    const fs::path cfg_path = dir / "config.json";
    if (!fs::is_regular_file(cfg_path)) {
        throw std::runtime_error("safetensors: missing config.json in " + dir.string());
    }
    const JsonVal cfg = parse_json_file(cfg_path.string());
    const JsonVal* tc = cfg.get("text_config");
    if (!tc || !tc->is_obj()) tc = &cfg;

    auto req_int = [&](const JsonVal& obj, const char* key) -> int64_t {
        const auto* v = obj.get(key);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("safetensors config.json: missing ") + key);
        return v->as_int();
    };
    auto opt_int = [&](const JsonVal& obj, const char* key, int64_t def) -> int64_t {
        const auto* v = obj.get(key);
        return (v && v->is_num()) ? v->as_int() : def;
    };
    auto opt_dbl = [&](const JsonVal& obj, const char* key, double def) -> double {
        const auto* v = obj.get(key);
        return (v && v->is_num()) ? v->as_double() : def;
    };

    auto model = std::make_unique<LoadedModel>();
    model->model_dir = dir;

    // 1. Discover and mmap shard files.
    std::vector<std::string> shard_names;
    const fs::path idx_path = dir / "model.safetensors.index.json";
    if (fs::is_regular_file(idx_path)) {
        const JsonVal idx = parse_json_file(idx_path.string());
        const JsonVal* wm = idx.get("weight_map");
        if (!wm || !wm->is_obj()) throw std::runtime_error("safetensors: invalid model.safetensors.index.json");
        for (const auto& [k, v] : wm->obj) {
            if (v.type == JsonVal::String) shard_names.push_back(v.s);
        }
        std::sort(shard_names.begin(), shard_names.end());
        shard_names.erase(std::unique(shard_names.begin(), shard_names.end()), shard_names.end());
    } else if (fs::is_regular_file(dir / "model.safetensors")) {
        shard_names.push_back("model.safetensors");
    } else {
        throw std::runtime_error("safetensors: no model.safetensors or index.json in " + dir.string());
    }

    std::unordered_map<std::string, RawStEntry> raw;
    raw.reserve(131072);
    for (size_t fi = 0; fi < shard_names.size(); ++fi) {
        const std::string sp = (dir / shard_names[fi]).string();
        model->shards.push_back(std::make_unique<MmapFile>(sp));
        model->shard_paths.push_back(sp);
        parse_safetensors_header(*model->shards.back(), static_cast<int>(fi), raw);
    }

    auto find_raw = [&](const std::string& k) -> const RawStEntry* {
        auto it = raw.find(k);
        return it == raw.end() ? nullptr : &it->second;
    };
    auto req_raw = [&](const std::string& k) -> const RawStEntry& {
        const auto* e = find_raw(k);
        if (!e) throw std::runtime_error("safetensors: missing required tensor " + k);
        return *e;
    };

    // Detect key prefix ("model.language_model." for VLM checkpoints vs "model." for text-only).
    const std::string lm_pfx = find_raw("model.language_model.embed_tokens.weight")
        ? "model.language_model." : "model.";

    // 2. Architecture & hyperparameters.
    const int n_layers = static_cast<int>(req_int(*tc, "num_hidden_layers"));
    const int hidden = static_cast<int>(req_int(*tc, "hidden_size"));
    const int n_heads = static_cast<int>(req_int(*tc, "num_attention_heads"));
    const int n_kv_heads = static_cast<int>(req_int(*tc, "num_key_value_heads"));
    const int head_dim = static_cast<int>(req_int(*tc, "head_dim"));
    const int max_ctx = static_cast<int>(opt_int(*tc, "max_position_embeddings", 262144));
    const float eps = static_cast<float>(opt_dbl(*tc, "rms_norm_eps", 1e-6));
    const int hc_count = static_cast<int>(opt_int(*tc, "hc_count", 4));
    const int hc_rank = static_cast<int>(opt_int(*tc, "hc_lowrank", 256));
    const int n_experts = static_cast<int>(req_int(*tc, "num_experts"));
    const int n_exp_used = static_cast<int>(req_int(*tc, "num_experts_per_tok"));
    const int moe_ff = static_cast<int>(req_int(*tc, "moe_intermediate_size"));
    const int sh_ff = static_cast<int>(opt_int(*tc, "shared_expert_intermediate_size", moe_ff));

    const int ssm_dim = static_cast<int>(opt_int(*tc, "linear_key_head_dim", 128));
    const int ssm_k_heads = static_cast<int>(opt_int(*tc, "linear_num_key_heads", 16));
    const int ssm_v_heads = static_cast<int>(opt_int(*tc, "linear_num_value_heads", 32));
    const int ssm_v_dim = static_cast<int>(opt_int(*tc, "linear_value_head_dim", ssm_dim));
    const int ssm_conv = static_cast<int>(opt_int(*tc, "linear_conv_kernel_dim", 4));

    const int idx_ratio = static_cast<int>(opt_int(*tc, "indexer_compress_ratio", 0));
    const int idx_budget = static_cast<int>(opt_int(*tc, "indexer_budget", 2048));
    const int idx_heads = static_cast<int>(opt_int(*tc, "indexer_n_heads", 4));
    const int idx_dim = static_cast<int>(opt_int(*tc, "indexer_head_dim", 128));

    const JsonVal* rp = tc->get("rope_parameters");
    const double partial_rotary = rp ? opt_dbl(*rp, "partial_rotary_factor", opt_dbl(*tc, "partial_rotary_factor", 0.25))
                                     : opt_dbl(*tc, "partial_rotary_factor", 0.25);
    const float rope_theta = static_cast<float>(rp ? opt_dbl(*rp, "rope_theta", opt_dbl(*tc, "rope_theta", 10000000.0))
                                                   : opt_dbl(*tc, "rope_theta", 10000000.0));
    const int rope_dim = static_cast<int>(std::llround(head_dim * partial_rotary));
    std::vector<int64_t> rope_sections;
    if (rp && rp->get("mrope_section") && rp->get("mrope_section")->is_arr()) {
        for (const auto& s : rp->get("mrope_section")->arr) rope_sections.push_back(s.as_int());
    }
    while (rope_sections.size() < 4) rope_sections.push_back(0);

    // Detect PLE layer index directly from safetensors keys (avoids 1-indexed config ambiguity).
    int ple_layer = -1;
    for (int l = 0; l < n_layers; ++l) {
        if (find_raw(lm_pfx + "layers." + std::to_string(l) + ".ple.key_proj.weight")) {
            ple_layer = l;
            break;
        }
    }

    // Layer types (linear_attention vs full_attention).
    std::vector<bool> recurrent_flags(n_layers, false);
    std::vector<int64_t> compress_ratios(n_layers, 0);
    if (const auto* lt = tc->get("layer_types"); lt && lt->is_arr() && static_cast<int>(lt->arr.size()) == n_layers) {
        for (int l = 0; l < n_layers; ++l) {
            const bool is_lin = (lt->arr[l].type == JsonVal::String && lt->arr[l].s == "linear_attention");
            recurrent_flags[l] = is_lin;
            if (!is_lin && idx_ratio > 0) compress_ratios[l] = idx_ratio;
        }
    } else {
        const int interval = static_cast<int>(opt_int(*tc, "full_attention_interval", 4));
        for (int l = 0; l < n_layers; ++l) {
            const bool is_full = ((l + 1) % interval == 0);
            recurrent_flags[l] = !is_full;
            if (is_full && idx_ratio > 0) compress_ratios[l] = idx_ratio;
        }
    }

    model->arch.name = "qwen4exp";
    model->arch.hyper_connections = (hc_count > 1);
    model->arch.moe = (n_experts > 0);
    model->arch.ple = (ple_layer >= 0);
    model->arch.qsa = (idx_ratio > 0);
    model->arch.silu_recurrent_gate = false;

    const std::string pfx = model->arch.name + ".";
    auto& M = model->meta;
    M["general.architecture"] = mv_str(model->arch.name);
    M[pfx + "block_count"] = mv_int(n_layers);
    M[pfx + "nextn_predict_layers"] = mv_int(0);
    M[pfx + "embedding_length"] = mv_int(hidden);
    M[pfx + "context_length"] = mv_int(max_ctx);
    M[pfx + "attention.head_count"] = mv_int(n_heads);
    M[pfx + "attention.head_count_kv"] = mv_int(n_kv_heads);
    M[pfx + "attention.key_length"] = mv_int(head_dim);
    M[pfx + "attention.value_length"] = mv_int(head_dim);
    M[pfx + "attention.layer_norm_rms_epsilon"] = mv_f32(eps);
    M[pfx + "attention.recurrent_layers"] = mv_bool_array(recurrent_flags);
    if (idx_ratio > 0) {
        M[pfx + "attention.compress_ratios"] = mv_i64_array(compress_ratios);
        M[pfx + "attention.indexer.top_k"] = mv_int(idx_budget);
        M[pfx + "attention.indexer.head_count"] = mv_int(idx_heads);
        M[pfx + "attention.indexer.key_length"] = mv_int(idx_dim);
    }
    M[pfx + "rope.dimension_count"] = mv_int(rope_dim);
    M[pfx + "rope.freq_base"] = mv_f32(rope_theta);
    M[pfx + "rope.dimension_sections"] = mv_i64_array(rope_sections);
    M[pfx + "ssm.state_size"] = mv_int(ssm_dim);
    M[pfx + "ssm.group_count"] = mv_int(ssm_k_heads);
    M[pfx + "ssm.time_step_rank"] = mv_int(ssm_v_heads);
    M[pfx + "ssm.inner_size"] = mv_int(ssm_v_heads * ssm_v_dim);
    M[pfx + "ssm.conv_kernel"] = mv_int(ssm_conv);
    M[pfx + "hyper_connection.count"] = mv_int(hc_count);
    M[pfx + "hyper_connection.low_rank"] = mv_int(hc_rank);
    M[pfx + "expert_count"] = mv_int(n_experts);
    M[pfx + "expert_used_count"] = mv_int(n_exp_used);
    M[pfx + "expert_feed_forward_length"] = mv_int(moe_ff);
    M[pfx + "expert_shared_feed_forward_length"] = mv_int(sh_ff);

    const int64_t eos_id = opt_int(*tc, "eos_token_id", opt_int(cfg, "eos_token_id", 248044));
    M["tokenizer.ggml.eos_token_id"] = mv_int(eos_id);
    if (const auto* img = cfg.get("image_token_id"); img && img->is_num()) {
        M[pfx + "ple.image_token_id"] = mv_int(img->as_int());
    }

    // 3. Top-level embeddings, LM head, and output HC mixer.
    {
        const auto& emb = req_raw(lm_pfx + "embed_tokens.weight");
        model->add_direct("token_embd.weight", emb, static_cast<int>(emb.shape.at(1)), static_cast<int>(emb.shape.at(0)));
        if (const auto* lmh = find_raw("lm_head.weight")) {
            model->add_direct("output.weight", *lmh, static_cast<int>(lmh->shape.at(1)), static_cast<int>(lmh->shape.at(0)));
        }
        const std::string ohc = lm_pfx + "hyper_connection_mixer.";
        model->add_shifted_norm("output_hc_norm.weight", req_raw(ohc + "hc_norm.weight"), 1.0f);
        const auto& odown = req_raw(ohc + "input_mix_weight_down.weight");
        const auto& oup = req_raw(ohc + "input_mix_weight_up.weight");
        model->add_direct("output_hc_down.weight", odown, static_cast<int>(odown.shape.at(1)), static_cast<int>(odown.shape.at(0)));
        model->add_direct("output_hc_up.weight", oup, static_cast<int>(oup.shape.at(1)), static_cast<int>(oup.shape.at(0)));
    }

    // 4. Per-layer weights (collect heavy row-merge / head-permutation memcpy jobs to run in parallel).
    std::vector<std::function<void()>> copy_jobs;
    auto map_2d = [&](const std::string& dst, const std::string& src) {
        const auto& e = req_raw(src);
        if (e.shape.size() != 2) throw std::runtime_error("safetensors: expected 2D tensor " + src);
        model->add_direct(dst, e, static_cast<int>(e.shape[1]), static_cast<int>(e.shape[0]));
    };

    for (int l = 0; l < n_layers; ++l) {
        const std::string hp = lm_pfx + "layers." + std::to_string(l) + ".";
        const std::string tp = "blk." + std::to_string(l) + ".";

        // Hyper-connection mixers (attn + ffn): merge [down, inject] into hc_*_down_inject.weight
        // to match GGUF's fused layout (eliminates 80 inject GEMVs + 80 scatter_act launches/step).
        for (const auto& [hsub, tsub] : {std::pair{"attn_hyper_connection.", "hc_attn"},
                                         std::pair{"mlp_hyper_connection.", "hc_ffn"}}) {
            model->add_shifted_norm(tp + tsub + "_norm.weight", req_raw(hp + hsub + "hc_norm.weight"), 1.0f);
            const auto& down = req_raw(hp + hsub + "input_mix_weight_down.weight");
            const auto& inj = req_raw(hp + hsub + "block_inject_weight.weight");
            if (down.shape.size() == 2 && inj.shape.size() == 2 &&
                down.dtype == inj.dtype && down.shape[1] == inj.shape[1]) {
                const uint32_t q = dtype_to_quant(down.dtype);
                const int w_cols = static_cast<int>(down.shape[1]);
                const int r_down = static_cast<int>(down.shape[0]);
                const int r_inj = static_cast<int>(inj.shape[0]);
                uint8_t* dst = model->add_synth_raw(tp + tsub + "_down_inject.weight", q, w_cols, r_down + r_inj);
                const uint8_t* src_d = down.ptr;
                const uint8_t* src_i = inj.ptr;
                const size_t bd = down.nbytes;
                const size_t bi = inj.nbytes;
                copy_jobs.emplace_back([dst, src_d, src_i, bd, bi]() {
                    std::memcpy(dst, src_d, bd);
                    std::memcpy(dst + bd, src_i, bi);
                });
            } else {
                map_2d(tp + tsub + "_down.weight", hp + hsub + "input_mix_weight_down.weight");
                map_2d(tp + tsub + "_inject.weight", hp + hsub + "block_inject_weight.weight");
            }
            map_2d(tp + tsub + "_up.weight", hp + hsub + "input_mix_weight_up.weight");
        }

        // PLE (only on ple_layer).
        if (l == ple_layer) {
            const std::string pp = hp + "ple.";
            map_2d(tp + "ple_key.weight", pp + "key_proj.weight");
            map_2d(tp + "ple_value.weight", pp + "value_proj.weight");
            model->add_shifted_norm(tp + "ple_norm_key.weight", req_raw(pp + "norm_key.weight"), 1.0f);
            model->add_shifted_norm(tp + "ple_norm_query.weight", req_raw(pp + "norm_query.weight"), 1.0f);
            model->add_shifted_norm(tp + "ple_norm_conv.weight", req_raw(pp + "norm_conv.weight"), 1.0f);
            const auto& pconv = req_raw(pp + "conv1d.weight");
            // HF shape [C, 1, K] -> Tintero width=K, rows=C (identical contiguous bytes).
            const int pc_rows = static_cast<int>(pconv.shape.at(0));
            const int pc_k = static_cast<int>(pconv.shape.back());
            model->add_direct(tp + "ple_conv1d.weight", pconv, pc_k, pc_rows);

            auto read_i64_vec = [&](const std::string& k) {
                const auto& e = req_raw(k);
                if (e.dtype != "I64") throw std::runtime_error("safetensors: expected I64 for " + k);
                const size_t n = e.nbytes / 8;
                std::vector<int64_t> v(n);
                std::memcpy(v.data(), e.ptr, n * 8);
                return v;
            };
            const std::string pep = pp + "ple_embedding.";
            M[pfx + "ple.layers"] = mv_i64_array({ple_layer});
            M[pfx + "ple.conv_kernel"] = mv_int(opt_int(*tc, "ple_conv_kernel_size", 4));
            M[pfx + "ple.heads_per_ngram"] = mv_int(opt_int(*tc, "heads_per_ngram", 8));
            M[pfx + "ple.ngram_size"] = mv_int(opt_int(*tc, "ngram_size", 3));
            M[pfx + "ple.eos_token_id"] = mv_int(eos_id);
            M[pfx + "ple.layer_multipliers"] = mv_i64_array(read_i64_vec(pep + "layer_multipliers"));
            M[pfx + "ple.head_offsets"] = mv_i64_array(read_i64_vec(pep + "ngram_heads_offsets"));
            M[pfx + "ple.head_vocab_sizes"] = mv_i64_array(read_i64_vec(pep + "ngram_heads_vocab_sizes"));

            // Gather contiguous PLE table shards (shard_0..S-1).
            const std::string ngp = pep + "ngram_embedding.";
            if (const auto* wsc = find_raw(ngp + "weight_scale")) {
                model->add_synth_f32("per_layer_token_embd.scale", {read_scalar_f32(*wsc)}, 1, 1);
            }
            const int n_parts = static_cast<int>(opt_int(*tc, "split_ngram_parts", 128));
            std::vector<const RawStEntry*> parts;
            for (int si = 0; si < n_parts; ++si) {
                const auto* se = find_raw(ngp + "shard_" + std::to_string(si) + ".weight");
                if (!se) break;
                parts.push_back(se);
            }
            if (parts.empty()) {
                const auto& single = req_raw(ngp + "weight");
                parts.push_back(&single);
            }
            const int head_dim_ple = static_cast<int>(parts[0]->shape.at(1));
            const int file_idx0 = parts[0]->file_idx;
            uint64_t expected_off = parts[0]->file_offset;
            size_t total_rows = 0;
            size_t total_bytes = 0;
            for (size_t si = 0; si < parts.size(); ++si) {
                if (parts[si]->file_idx != file_idx0 || parts[si]->file_offset != expected_off ||
                    parts[si]->dtype != parts[0]->dtype || parts[si]->shape.at(1) != head_dim_ple) {
                    throw std::runtime_error("safetensors: PLE ngram_embedding shards must be contiguous in one shard");
                }
                expected_off += parts[si]->nbytes;
                total_rows += static_cast<size_t>(parts[si]->shape.at(0));
                total_bytes += static_cast<size_t>(parts[si]->nbytes);
            }
            const uint32_t pq = dtype_to_quant(parts[0]->dtype);
            const size_t prb = static_cast<size_t>(head_dim_ple) * dtype_elem_bytes(pq);
            const auto* pinfo = model->add_info("per_layer_token_embd.weight", pq,
                                                {static_cast<uint64_t>(head_dim_ple), static_cast<uint64_t>(total_rows)});
            LoadedTensor plt;
            plt.info = pinfo;
            plt.data = parts[0]->ptr;
            plt.width = head_dim_ple;
            plt.rows = total_rows;
            plt.row_bytes = prb;
            plt.shape1 = static_cast<int>(total_rows);
            plt.shape2 = 1;
            plt.total_bytes = total_bytes;
            plt.file_idx = file_idx0;
            plt.file_offset = parts[0]->file_offset;
            model->tensors.emplace("per_layer_token_embd.weight", plt);
        }

        // Attention or Linear Attention (GatedDeltaNet).
        // HF orders GatedDeltaNet value heads grouped per key head: (ssm_k_heads, v_per_k).
        // GGUF / Tintero uses strided head % ssm_k_heads: (v_per_k, ssm_k_heads).
        // Permute all value-head tensors and merge [qkv, z] + [beta, alpha] to match GGUF fast paths.
        if (recurrent_flags[l]) {
            const std::string lp = hp + "linear_attn.";
            if (ssm_k_heads <= 0 || ssm_v_heads <= 0 || (ssm_v_heads % ssm_k_heads) != 0) {
                throw std::runtime_error("safetensors: invalid GatedDeltaNet head counts");
            }
            const int v_per_k = ssm_v_heads / ssm_k_heads;
            const int key_width = ssm_k_heads * ssm_dim;
            const int val_width = ssm_v_heads * ssm_v_dim;

            // Merged attn_qkv_gate.weight: [Q (key_width), K (key_width), V_perm (val_width), Z_perm (val_width)].
            {
                const auto& qkv = req_raw(lp + "in_proj_qkv.weight");
                const auto& z = req_raw(lp + "in_proj_z.weight");
                if (qkv.shape.size() != 2 || z.shape.size() != 2 ||
                    qkv.dtype != z.dtype || qkv.shape[1] != z.shape[1] ||
                    qkv.shape[0] != 2 * key_width + val_width || z.shape[0] != val_width) {
                    throw std::runtime_error("safetensors: unexpected linear_attn qkv/z shape at layer " + std::to_string(l));
                }
                const uint32_t q = dtype_to_quant(qkv.dtype);
                const int cols = static_cast<int>(qkv.shape[1]);
                const size_t rb = static_cast<size_t>(cols) * dtype_elem_bytes(q);
                uint8_t* dst = model->add_synth_raw(tp + "attn_qkv_gate.weight", q, cols, 2 * key_width + 2 * val_width);
                const uint8_t* src_qkv = qkv.ptr;
                const uint8_t* src_z = z.ptr;
                copy_jobs.emplace_back([dst, src_qkv, src_z, rb, key_width, val_width, ssm_k_heads, ssm_v_heads, v_per_k, ssm_v_dim]() {
                    const size_t qk_bytes = static_cast<size_t>(2 * key_width) * rb;
                    std::memcpy(dst, src_qkv, qk_bytes);
                    const size_t head_bytes = static_cast<size_t>(ssm_v_dim) * rb;
                    uint8_t* dst_v = dst + qk_bytes;
                    const uint8_t* src_v = src_qkv + qk_bytes;
                    uint8_t* dst_z = dst_v + static_cast<size_t>(val_width) * rb;
                    for (int dst_h = 0; dst_h < ssm_v_heads; ++dst_h) {
                        const int src_h = (dst_h % ssm_k_heads) * v_per_k + (dst_h / ssm_k_heads);
                        std::memcpy(dst_v + size_t(dst_h) * head_bytes, src_v + size_t(src_h) * head_bytes, head_bytes);
                        std::memcpy(dst_z + size_t(dst_h) * head_bytes, src_z + size_t(src_h) * head_bytes, head_bytes);
                    }
                });
            }

            // Merged ssm_beta_alpha.weight: [beta_perm (v_heads), alpha_perm (v_heads)].
            {
                const auto& b = req_raw(lp + "in_proj_b.weight");
                const auto& a = req_raw(lp + "in_proj_a.weight");
                if (b.shape.size() != 2 || a.shape.size() != 2 ||
                    b.dtype != a.dtype || b.shape[1] != a.shape[1] ||
                    b.shape[0] != ssm_v_heads || a.shape[0] != ssm_v_heads) {
                    throw std::runtime_error("safetensors: unexpected linear_attn b/a shape at layer " + std::to_string(l));
                }
                const uint32_t q = dtype_to_quant(b.dtype);
                const int cols = static_cast<int>(b.shape[1]);
                const size_t rb = static_cast<size_t>(cols) * dtype_elem_bytes(q);
                uint8_t* dst = model->add_synth_raw(tp + "ssm_beta_alpha.weight", q, cols, 2 * ssm_v_heads);
                const uint8_t* src_b = b.ptr;
                const uint8_t* src_a = a.ptr;
                copy_jobs.emplace_back([dst, src_b, src_a, rb, ssm_k_heads, ssm_v_heads, v_per_k]() {
                    uint8_t* dst_a = dst + size_t(ssm_v_heads) * rb;
                    for (int dst_h = 0; dst_h < ssm_v_heads; ++dst_h) {
                        const int src_h = (dst_h % ssm_k_heads) * v_per_k + (dst_h / ssm_k_heads);
                        std::memcpy(dst + size_t(dst_h) * rb, src_b + size_t(src_h) * rb, rb);
                        std::memcpy(dst_a + size_t(dst_h) * rb, src_a + size_t(src_h) * rb, rb);
                    }
                });
            }

            // Column-permuted ssm_out.weight: [hidden, value_width], columns permuted in blocks of ssm_v_dim.
            {
                const auto& outp = req_raw(lp + "out_proj.weight");
                if (outp.shape.size() != 2 || outp.shape[1] != val_width) {
                    throw std::runtime_error("safetensors: unexpected linear_attn out_proj shape at layer " + std::to_string(l));
                }
                if (v_per_k == 1) {
                    model->add_direct(tp + "ssm_out.weight", outp, val_width, static_cast<int>(outp.shape[0]));
                } else {
                    const uint32_t q = dtype_to_quant(outp.dtype);
                    const int rows = static_cast<int>(outp.shape[0]);
                    const size_t eb = dtype_elem_bytes(q);
                    const size_t rb = static_cast<size_t>(val_width) * eb;
                    const size_t hbytes = static_cast<size_t>(ssm_v_dim) * eb;
                    uint8_t* dst = model->add_synth_raw(tp + "ssm_out.weight", q, val_width, rows);
                    const uint8_t* src = outp.ptr;
                    copy_jobs.emplace_back([dst, src, rows, rb, hbytes, ssm_k_heads, ssm_v_heads, v_per_k]() {
                        std::vector<int> src_map(static_cast<size_t>(ssm_v_heads));
                        for (int dh = 0; dh < ssm_v_heads; ++dh) {
                            src_map[static_cast<size_t>(dh)] = (dh % ssm_k_heads) * v_per_k + (dh / ssm_k_heads);
                        }
                        for (int r = 0; r < rows; ++r) {
                            uint8_t* drow = dst + size_t(r) * rb;
                            const uint8_t* srow = src + size_t(r) * rb;
                            for (int dh = 0; dh < ssm_v_heads; ++dh) {
                                std::memcpy(drow + size_t(dh) * hbytes,
                                            srow + size_t(src_map[static_cast<size_t>(dh)]) * hbytes, hbytes);
                            }
                        }
                    });
                }
            }

            // ssm_conv1d.weight: [2*key_width + val_width, 1, ssm_conv], V channels permuted by value head.
            {
                const auto& conv = req_raw(lp + "conv1d.weight");
                const int c_rows = static_cast<int>(conv.shape.at(0));
                const int c_k = static_cast<int>(conv.shape.back());
                if (c_rows != 2 * key_width + val_width) {
                    throw std::runtime_error("safetensors: unexpected linear_attn conv1d shape at layer " + std::to_string(l));
                }
                if (v_per_k == 1) {
                    model->add_direct(tp + "ssm_conv1d.weight", conv, c_k, c_rows);
                } else {
                    const uint32_t q = dtype_to_quant(conv.dtype);
                    const size_t rb = static_cast<size_t>(c_k) * dtype_elem_bytes(q);
                    uint8_t* dst = model->add_synth_raw(tp + "ssm_conv1d.weight", q, c_k, c_rows);
                    const size_t qk_bytes = static_cast<size_t>(2 * key_width) * rb;
                    std::memcpy(dst, conv.ptr, qk_bytes);
                    const size_t head_bytes = static_cast<size_t>(ssm_v_dim) * rb;
                    uint8_t* dst_v = dst + qk_bytes;
                    const uint8_t* src_v = conv.ptr + qk_bytes;
                    for (int dh = 0; dh < ssm_v_heads; ++dh) {
                        const int sh = (dh % ssm_k_heads) * v_per_k + (dh / ssm_k_heads);
                        std::memcpy(dst_v + size_t(dh) * head_bytes, src_v + size_t(sh) * head_bytes, head_bytes);
                    }
                }
            }

            model->add_gdn_head_vec_f32(tp + "ssm_dt.bias", req_raw(lp + "dt_bias"), ssm_k_heads, ssm_v_heads, false);
            model->add_gdn_head_vec_f32(tp + "ssm_a", req_raw(lp + "A_log"), ssm_k_heads, ssm_v_heads, true);
            // linear_attn.norm.weight is ALREADY centered around 1.0 (not zero-centered!).
            const auto& sn = req_raw(lp + "norm.weight");
            model->add_direct(tp + "ssm_norm.weight", sn, static_cast<int>(sn.shape.at(0)), 1);
        } else {
            const std::string ap = hp + "self_attn.";
            map_2d(tp + "attn_q.weight", ap + "q_proj.weight");
            map_2d(tp + "attn_k.weight", ap + "k_proj.weight");
            map_2d(tp + "attn_v.weight", ap + "v_proj.weight");
            map_2d(tp + "attn_output.weight", ap + "o_proj.weight");
            model->add_shifted_norm(tp + "attn_q_norm.weight", req_raw(ap + "q_norm.weight"), 1.0f);
            model->add_shifted_norm(tp + "attn_k_norm.weight", req_raw(ap + "k_norm.weight"), 1.0f);
            if (idx_ratio > 0) {
                const auto& qk = req_raw(ap + "indexer.index_qk_proj.weight");
                const int n_q = idx_heads * idx_dim;
                const int cols = static_cast<int>(qk.shape.at(1));
                const int tot_rows = static_cast<int>(qk.shape.at(0));
                if (tot_rows != n_q + idx_dim) {
                    throw std::runtime_error("safetensors: unexpected indexer.index_qk_proj rows");
                }
                const size_t rb = static_cast<size_t>(cols) * dtype_elem_bytes(dtype_to_quant(qk.dtype));
                model->add_direct(tp + "indexer.q_proj.weight", qk, cols, n_q, 0, size_t(n_q) * rb);
                model->add_direct(tp + "indexer.k_proj.weight", qk, cols, idx_dim, uint64_t(n_q) * rb, size_t(idx_dim) * rb);
                model->add_shifted_norm(tp + "indexer.q_norm.weight", req_raw(ap + "indexer.q_layernorm.weight"), 1.0f);
                model->add_shifted_norm(tp + "indexer.k_norm.weight", req_raw(ap + "indexer.k_layernorm.weight"), 1.0f);
            }
        }

        // MoE router + shared expert + routed NVFP4 experts.
        const std::string mp = hp + "mlp.";
        map_2d(tp + "ffn_gate_inp.weight", mp + "gate.weight");
        map_2d(tp + "ffn_gate_shexp.weight", mp + "shared_expert.gate_proj.weight");
        map_2d(tp + "ffn_up_shexp.weight", mp + "shared_expert.up_proj.weight");
        map_2d(tp + "ffn_down_shexp.weight", mp + "shared_expert.down_proj.weight");
        map_2d(tp + "ffn_gate_inp_shexp.weight", mp + "shared_expert_gate.weight");

        const struct { const char* hname; const char* tname; int rows; int cols; } projs[3] = {
            {"gate_proj", "ffn_gate_exps.weight", moe_ff, hidden},
            {"up_proj",   "ffn_up_exps.weight",   moe_ff, hidden},
            {"down_proj", "ffn_down_exps.weight", hidden, moe_ff},
        };
        for (const auto& pr : projs) {
            Nvfp4ExpertGroup grp;
            grp.rows = pr.rows;
            grp.cols = pr.cols;
            grp.expert_bytes = nvfp4::expert_bytes(pr.rows, pr.cols);
            grp.experts.resize(static_cast<size_t>(n_experts));
            for (int e = 0; e < n_experts; ++e) {
                const std::string ep = mp + "experts." + std::to_string(e) + "." + pr.hname;
                const auto& w = req_raw(ep + ".weight");
                const auto& sf = req_raw(ep + ".weight_scale");
                if (w.dtype != "U8" || sf.dtype != "F8_E4M3") {
                    throw std::runtime_error("safetensors: expected U8/F8_E4M3 NVFP4 expert at " + ep);
                }
                if (w.shape.size() != 2 || w.shape[0] != pr.rows || w.shape[1] != pr.cols / 2 ||
                    sf.shape.size() != 2 || sf.shape[0] != pr.rows || sf.shape[1] != pr.cols / nvfp4::kBlockSize) {
                    throw std::runtime_error("safetensors: unexpected NVFP4 expert shape at " + ep);
                }
                Nvfp4ExpertSlice sl;
                sl.fp4 = w.ptr;
                sl.sf = sf.ptr;
                sl.weight_scale_2 = find_raw(ep + ".weight_scale_2") ? read_scalar_f32(req_raw(ep + ".weight_scale_2")) : 1.0f;
                sl.input_scale = find_raw(ep + ".input_scale") ? read_scalar_f32(req_raw(ep + ".input_scale")) : 1.0f;
                sl.file_idx = w.file_idx;
                sl.fp4_file_offset = w.file_offset;
                sl.sf_file_offset = sf.file_offset;
                grp.experts[static_cast<size_t>(e)] = sl;
            }
            const std::string full_name = tp + pr.tname;
            const auto* einfo = model->add_info(full_name, QUANT_NVFP4,
                {static_cast<uint64_t>(pr.cols), static_cast<uint64_t>(pr.rows), static_cast<uint64_t>(n_experts)});
            LoadedTensor elt;
            elt.info = einfo;
            elt.data = nullptr; // Packed on demand via nvfp4_groups[full_name]
            elt.width = pr.cols;
            elt.rows = static_cast<size_t>(pr.rows) * static_cast<size_t>(n_experts);
            elt.row_bytes = nvfp4::fp4_row_bytes(pr.cols);
            elt.shape1 = pr.rows;
            elt.shape2 = n_experts;
            elt.total_bytes = static_cast<size_t>(n_experts) * grp.expert_bytes;
            elt.file_idx = -1;
            elt.file_offset = 0;
            model->tensors.emplace(full_name, elt);
            model->nvfp4_groups.emplace(full_name, std::move(grp));
        }
    }

    // Execute merged/permuted 2D weight copies in parallel across CPU cores.
    if (!copy_jobs.empty()) {
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t workers = std::min<size_t>(copy_jobs.size(), std::clamp<unsigned>(hw, 1u, 8u));
        std::atomic<size_t> next_job{0};
        auto run_jobs = [&]() {
            while (true) {
                const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= copy_jobs.size()) break;
                copy_jobs[ji]();
            }
        };
        if (workers <= 1) {
            run_jobs();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(workers - 1);
            for (size_t wi = 1; wi < workers; ++wi) pool.emplace_back(run_jobs);
            run_jobs();
            for (auto& th : pool) th.join();
        }
    }

    return model;
}

} // namespace qwen4::st
