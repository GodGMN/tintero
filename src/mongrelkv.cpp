// src/mongrelkv.cpp - Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) adapter for Tintero.
// Consumes the canonical single-header `<mongrelkv.h>` directly (zero duplicated wire codec code).

#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>

#include "mongrelkv.hpp"
#include "glimmer/prefix.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <numeric>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tintero::mongrelkv {

namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kQwen4IdxRingLen = 64u;
constexpr uint32_t kQwen4IdxBlock = 4u;

struct MkBufGuard {
    uint8_t* ptr = nullptr;
    ~MkBufGuard() {
        if (ptr) mk_free(ptr);
    }
    MkBufGuard() = default;
    MkBufGuard(const MkBufGuard&) = delete;
    MkBufGuard& operator=(const MkBufGuard&) = delete;
};

struct MkkvGuard {
    mk_mkkv_page_t page{};
    bool active = false;
    ~MkkvGuard() {
        if (active) mk_mkkv_page_free(&page);
    }
    MkkvGuard() = default;
    MkkvGuard(const MkkvGuard&) = delete;
    MkkvGuard& operator=(const MkkvGuard&) = delete;
};

struct MhspGuard {
    mk_mhsp_page_t page{};
    bool active = false;
    ~MhspGuard() {
        if (active) mk_mhsp_page_free(&page);
    }
    MhspGuard() = default;
    MhspGuard(const MhspGuard&) = delete;
    MhspGuard& operator=(const MhspGuard&) = delete;
};

struct ChspGuard {
    mk_chsp_page_t page{};
    bool active = false;
    ~ChspGuard() {
        if (active) mk_chsp_page_free(&page);
    }
    ChspGuard() = default;
    ChspGuard(const ChspGuard&) = delete;
    ChspGuard& operator=(const ChspGuard&) = delete;
};

struct ManifestGuard {
    mk_manifest_t manifest{};
    bool active = false;
    ~ManifestGuard() {
        if (active) mk_manifest_free(&manifest);
    }
    ManifestGuard() = default;
    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;
};

struct BaseFpGuard {
    mk_base_fingerprint_t fp{};
    bool active = false;
    ~BaseFpGuard() {
        if (active) mk_base_fingerprint_free(&fp);
    }
    BaseFpGuard() = default;
    BaseFpGuard(const BaseFpGuard&) = delete;
    BaseFpGuard& operator=(const BaseFpGuard&) = delete;
};

Status map_mk_status(mk_status_t st) noexcept {
    switch (st) {
        case MK_OK:
            return Status::Ok;
        case MK_ERR_SECURITY:
        case MK_ERR_HMAC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
        case MK_ERR_CRC_MISMATCH:
            return Status::SecurityViolation;
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_ALLOC:
            return Status::CapacityExceeded;
        case MK_ERR_IO:
            return Status::IoError;
        case MK_ERR_UNSUPPORTED:
            return Status::UnsupportedArchitecture;
        default:
            return Status::InvalidRequest;
    }
}

bool is_safe_id(const std::string& s) noexcept {
    if (s.empty() || s.size() > 128u) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == ':')) return false;
    }
    return true;
}

bool check_hex64_str(const std::string& in, std::string& out_lower) {
    if (in.size() != 64u) return false;
    uint8_t tmp[32];
    if (mk_hex_decode_32(in.c_str(), tmp) != MK_OK) return false;
    out_lower.resize(64u);
    for (size_t i = 0; i < 64u; ++i) {
        out_lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(in[i])));
    }
    return true;
}

std::string trim_lower_ascii(const std::string& s) {
    size_t lo = 0;
    size_t hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    std::string out = s.substr(lo, hi - lo);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool has_embedded_nul(const std::string& s) noexcept {
    return s.find('\0') != std::string::npos;
}

std::string strip_ext(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return path;
    return path.substr(0, dot);
}

bool validate_relative_path(const std::string& p) noexcept {
    if (p.empty() || p[0] == '/' || p[0] == '~' || p.back() == '/') return false;
    for (char c : p) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20u || uc == 0x7Fu || std::isspace(uc) || c == '\\') return false;
    }
    size_t pos = 0;
    while (pos < p.size()) {
        const size_t next = p.find('/', pos);
        const size_t len = (next == std::string::npos) ? (p.size() - pos) : (next - pos);
        if (len == 0) return false;
        if ((len == 1 && p[pos] == '.') || (len == 2 && p[pos] == '.' && p[pos + 1] == '.')) return false;
        if (next == std::string::npos) break;
        pos = next + 1u;
    }
    return true;
}

// Delegate IEEE-754 FP16 <-> FP32 conversion directly to canonical `<mongrelkv.h>`.
uint16_t f32_to_f16_bits(float v) noexcept {
    uint16_t out = 0x7E00u;
    if (mk_f32_to_f16_finite(v, &out) != MK_OK) return 0x7C00u;
    return out;
}

float f16_bits_to_f32(uint16_t h) noexcept {
    float out = std::numeric_limits<float>::quiet_NaN();
    if (mk_f16_to_f32_finite(h, &out) != MK_OK) return std::numeric_limits<float>::quiet_NaN();
    return out;
}

Status verify_hybrid_envelope_fps(const mk_hybrid_envelope_t& env,
                                  const Policy& policy,
                                  std::string& err) {
    auto check_fp = [&](const std::string& want_hex, const uint8_t got[MK_SHA256_BYTES], const char* label) -> bool {
        if (want_hex.empty()) return true;
        uint8_t want[MK_SHA256_BYTES];
        if (want_hex.size() != 64u || mk_hex_decode_32(want_hex.c_str(), want) != MK_OK) {
            err = std::string("invalid policy ") + label;
            return false;
        }
        if (!mk_ct_eq(got, want, MK_SHA256_BYTES)) {
            err = std::string("hybrid envelope ") + label + " mismatch";
            return false;
        }
        return true;
    };
    if (!check_fp(policy.expected_model_fingerprint, env.model_fingerprint, "model_fingerprint") ||
        !check_fp(policy.expected_tokenizer_fingerprint, env.tokenizer_fingerprint, "tokenizer_fingerprint") ||
        !check_fp(policy.expected_adapter_fingerprint, env.adapter_fingerprint, "adapter_fingerprint")) {
        return Status::SecurityViolation;
    }
    return Status::Ok;
}

Format detect_format(const uint8_t* data, size_t len) noexcept {
    if (!data || len < 4u) return Format::Unknown;
    if (std::memcmp(data, "MKKV", 4) == 0) return Format::Mkkv;
    if (std::memcmp(data, "MHSP", 4) == 0) return Format::Mhsp;
    if (std::memcmp(data, "CHSP", 4) == 0) return Format::Chsp;
    return Format::Unknown;
}

mk_rope_style_t to_mk_rope_style(RopeStyle s) noexcept {
    switch (s) {
        case RopeStyle::None: return MK_ROPE_NONE;
        case RopeStyle::Norm: return MK_ROPE_NORM;
        case RopeStyle::Neox: return MK_ROPE_NEOX;
        case RopeStyle::Gemma4Proportional: return MK_ROPE_PROPORTIONAL;
    }
    return MK_ROPE_NONE;
}

}  // namespace

const char* status_name(Status st) noexcept {
    switch (st) {
        case Status::Ok: return "ok";
        case Status::Disabled: return "disabled";
        case Status::InvalidRequest: return "invalid_request";
        case Status::SecurityViolation: return "security_violation";
        case Status::UnsupportedArchitecture: return "unsupported_architecture";
        case Status::CapacityExceeded: return "capacity_exceeded";
        case Status::IoError: return "io_error";
    }
    return "unknown";
}

bool load_hmac_key_file(const std::string& path,
                        std::string& out_key,
                        std::string& err) {
    out_key.clear();
    err.clear();
    if (path.empty() || has_embedded_nul(path)) {
        err = "empty or invalid HMAC key file path";
        return false;
    }
#if defined(_WIN32)
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open HMAC key file";
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
#else
    int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err = std::string("cannot open HMAC key file: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = std::string("fstat failed on HMAC key file: ") + std::strerror(e);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "HMAC key path is not a regular file";
        return false;
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "HMAC key file must not be accessible to group or other (chmod 0600)";
        return false;
    }
    if (st.st_size <= 0 || st.st_size > 65536) {
        ::close(fd);
        err = "HMAC key file size must be in [1, 65536] bytes";
        return false;
    }
    std::string raw;
    raw.reserve(static_cast<size_t>(st.st_size));
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = std::string("read failed on HMAC key file: ") + std::strerror(e);
            return false;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > 65536u) {
            ::close(fd);
            err = "HMAC key file exceeds 64 KiB limit";
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
#endif
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
    if (raw.empty()) {
        err = "HMAC key file is empty";
        return false;
    }
    out_key = std::move(raw);
    return true;
}

bool base64_decode(const std::string& b64, size_t max_bytes,
                   std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (b64.empty() || (b64.size() % 4u) != 0u) {
        err = "invalid base64 length";
        return false;
    }
    const size_t est = (b64.size() / 4u) * 3u;
    if (est > max_bytes + 2u) {
        err = "base64 payload exceeds maximum inline byte limit";
        return false;
    }
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.reserve(est);
    for (size_t i = 0; i < b64.size(); i += 4u) {
        const unsigned char c0 = static_cast<unsigned char>(b64[i]);
        const unsigned char c1 = static_cast<unsigned char>(b64[i + 1u]);
        const unsigned char c2 = static_cast<unsigned char>(b64[i + 2u]);
        const unsigned char c3 = static_cast<unsigned char>(b64[i + 3u]);
        const int v0 = kDec[c0], v1 = kDec[c1];
        if (v0 < 0 || v1 < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        const bool pad2 = (c2 == '=');
        const bool pad3 = (c3 == '=');
        if ((pad2 || pad3) && (i + 4u != b64.size())) {
            out.clear();
            err = "unexpected base64 padding before end";
            return false;
        }
        if (pad2 && !pad3) {
            out.clear();
            err = "malformed base64 padding";
            return false;
        }
        const int v2 = pad2 ? 0 : kDec[c2];
        const int v3 = pad3 ? 0 : kDec[c3];
        if (v2 < 0 || v3 < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
        if (!pad2) out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
        if (!pad3) out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
        if (out.size() > max_bytes) {
            out.clear();
            err = "decoded base64 payload exceeds maximum inline byte limit";
            return false;
        }
    }
    return !out.empty();
}

std::string compute_cache_salt(const std::string& tenant_id,
                               int64_t pos_offset,
                               const std::string& system_prompt_sha256,
                               const std::string& vo_basis_sha256,
                               const std::vector<std::string>& page_sha256_list) {
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll) return {};
    if (has_embedded_nul(tenant_id) || has_embedded_nul(system_prompt_sha256) || has_embedded_nul(vo_basis_sha256)) {
        return {};
    }
    std::vector<const char*> ptrs;
    ptrs.reserve(page_sha256_list.size());
    for (const auto& s : page_sha256_list) {
        if (has_embedded_nul(s)) return {};
        ptrs.push_back(s.c_str());
    }
    char out_salt[MK_CACHE_SALT_BUF_LEN]{};
    const mk_status_t st = mk_derive_cache_salt(
        tenant_id.c_str(),
        static_cast<uint32_t>(pos_offset),
        system_prompt_sha256.empty() ? nullptr : system_prompt_sha256.c_str(),
        vo_basis_sha256.empty() ? nullptr : vo_basis_sha256.c_str(),
        ptrs.empty() ? nullptr : ptrs.data(),
        ptrs.size(),
        out_salt);
    if (st != MK_OK) return {};
    return std::string(out_salt);
}

Status apply_model_dir_base_fingerprint(const std::string& model_dir,
                                        Policy& policy,
                                        std::string& err) {
    err.clear();
    if (model_dir.empty()) return Status::Ok;
#if defined(__unix__) || defined(__APPLE__)
    const std::string full = model_dir + "/mindfall_base_fingerprint.json";
    struct stat st{};
    if (::lstat(full.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return Status::Ok;
        err = "cannot stat serving model mindfall_base_fingerprint.json";
        return Status::SecurityViolation;
    }
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        err = "serving model mindfall_base_fingerprint.json must be a regular non-symlink file";
        return Status::SecurityViolation;
    }
#endif
    MkBufGuard buf;
    size_t len = 0;
    const mk_status_t rst = mk_read_file_confined(
        model_dir.c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &buf.ptr, &len);
    if (rst == MK_ERR_IO) return Status::Ok;
    if (rst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json rejected: ") + mk_status_str(rst);
        return Status::SecurityViolation;
    }
    BaseFpGuard bfp;
    const mk_status_t pst = mk_base_fingerprint_parse(buf.ptr, len, /*require_schema=*/1, &bfp.fp);
    if (pst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json invalid: ") + mk_status_str(pst);
        return Status::SecurityViolation;
    }
    bfp.active = true;
    std::string vo_basis;
    if (!bfp.fp.has_vo_basis_sha256 || !bfp.fp.vo_basis_sha256.ptr ||
        !check_hex64_str(std::string(bfp.fp.vo_basis_sha256.ptr, bfp.fp.vo_basis_sha256.len), vo_basis)) {
        err = "serving model mindfall_base_fingerprint.json missing valid vo_basis_sha256";
        return Status::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want;
        if (!check_hex64_str(policy.expected_base_fingerprint, want) ||
            !mk_ct_eq(want.c_str(), vo_basis.c_str(), 64)) {
            err = "configured expected_base_fingerprint conflicts with serving model mindfall_base_fingerprint.json";
            return Status::SecurityViolation;
        }
    } else {
        policy.expected_base_fingerprint = vo_basis;
    }
    policy.require_base_fingerprint = true;
    if (bfp.fp.has_is_oscar_rv_folded) {
        const bool folded = bfp.fp.is_oscar_rv_folded != 0u;
        if (policy.check_is_oscar_rv_folded && policy.expected_is_oscar_rv_folded != folded) {
            err = "configured expected_is_oscar_rv_folded conflicts with serving model mindfall_base_fingerprint.json";
            return Status::SecurityViolation;
        }
        policy.check_is_oscar_rv_folded = true;
        policy.expected_is_oscar_rv_folded = folded;
    }
    return Status::Ok;
}

uint64_t isolation_tag(const std::string& isolation_salt) noexcept {
    if (isolation_salt.empty()) return 0;
    uint8_t d[MK_SHA256_BYTES];
    mk_sha256(reinterpret_cast<const uint8_t*>(isolation_salt.data()), isolation_salt.size(), d);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(d[i]) << (8 * i));
    return v == 0 ? 1ull : v;
}

std::string escape_standard_salt(const std::string& caller_salt) {
    if (caller_salt.empty() || has_embedded_nul(caller_salt)) return caller_salt;
    std::string out(caller_salt.size() + 32u, '\0');
    size_t out_len = 0;
    if (mk_escape_standard_cache_salt(caller_salt.c_str(), out.data(), out.size(), &out_len) == MK_OK) {
        out.resize(out_len);
        return out;
    }
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return "standard:" + caller_salt;
    }
    return caller_salt;
}

Status load_and_verify(const Policy& policy,
                       const LoadRequest& req,
                       LoadedPage& out,
                       std::string& err) {
    err.clear();
    if (!policy.enabled()) {
        err = "MongrelKV is disabled; enable via --enable-mongrel-kv-dir";
        return Status::Disabled;
    }
    if (req.pos_offset < 0 || req.pos_offset > 0xFFFFFFFFll) {
        err = "mongrel_kv_pos_offset must be a non-negative 32-bit integer";
        return Status::InvalidRequest;
    }
    if (!is_safe_id(req.tenant_id)) {
        err = "mongrel_kv_tenant must be 1..128 safe identifier characters";
        return Status::InvalidRequest;
    }

    const size_t max_page = std::min(policy.max_page_bytes, static_cast<size_t>(256u * 1024u * 1024u));
    std::vector<uint8_t> page_bytes;
    std::vector<uint8_t> manifest_bytes;
    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_manifest = false;
    std::string matched_dir;

    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled (--mongrel-kv-allow-inline required)";
            return Status::SecurityViolation;
        }
        if (policy.manifest_required()) {
            err = "inline payloads lack verified sidecar manifest provenance required by security policy";
            return Status::SecurityViolation;
        }
        const size_t cap = std::min(policy.max_inline_bytes, max_page);
        if (req.inline_bytes.empty() || req.inline_bytes.size() > cap) {
            err = "inline MongrelKV payload empty or exceeds max_inline_bytes";
            return Status::CapacityExceeded;
        }
        page_bytes = req.inline_bytes;
    } else {
        if (policy.allowed_dirs.empty()) {
            err = "MongrelKV disk loading is disabled (--enable-mongrel-kv-dir required)";
            return Status::SecurityViolation;
        }
        if (!validate_relative_path(req.page_path)) {
            err = "MongrelKV page path rejected (must be clean relative path without traversal or NUL)";
            return Status::SecurityViolation;
        }
        bool found = false;
        Status last_st = Status::InvalidRequest;
        std::string last_err;
        for (const auto& dir : policy.allowed_dirs) {
            MkBufGuard buf;
            size_t len = 0;
            const mk_status_t st = mk_read_file_confined(dir.c_str(), req.page_path.c_str(), max_page, &buf.ptr, &len);
            if (st == MK_OK) {
                page_bytes.assign(buf.ptr, buf.ptr + len);
                matched_dir = dir;
                found = true;
                break;
            }
            if (st == MK_ERR_SECURITY) {
                last_st = Status::SecurityViolation;
                last_err = "confined file open rejected (symlink/FIFO/non-regular/traversal)";
            } else if (st == MK_ERR_SIZE_LIMIT) {
                last_st = Status::CapacityExceeded;
                last_err = "MongrelKV page exceeds size limit";
            } else {
                last_st = Status::IoError;
                last_err = std::string("MongrelKV page read failed: ") + mk_status_str(st);
            }
        }
        if (!found) {
            err = last_err.empty() ? ("MongrelKV page not found: " + req.page_path) : last_err;
            return last_st;
        }

        const std::array<std::string, 2> mcands = {
            strip_ext(req.page_path) + ".manifest.json",
            req.page_path + ".manifest.json",
        };
        for (const auto& mp : mcands) {
            MkBufGuard mbuf;
            size_t mlen = 0;
            const mk_status_t mst = mk_read_file_confined(matched_dir.c_str(), mp.c_str(), kMaxManifestBytes, &mbuf.ptr, &mlen);
            if (mst == MK_OK) {
                manifest_bytes.assign(mbuf.ptr, mbuf.ptr + mlen);
                has_manifest = true;
                break;
            }
            if (mst == MK_ERR_SECURITY || mst == MK_ERR_SIZE_LIMIT) {
                err = "sidecar manifest rejected by confinement or size cap";
                return Status::SecurityViolation;
            }
        }
        if (policy.manifest_required() && !has_manifest) {
            err = "manifest provenance is required by security policy (manifest-less page rejected fail closed)";
            return Status::SecurityViolation;
        }
    }

    const Format fmt = detect_format(page_bytes.data(), page_bytes.size());
    if (fmt == Format::Unknown) {
        err = "unrecognized MongrelKV magic (expected MKKV, MHSP, or CHSP)";
        return Status::InvalidRequest;
    }

    const uint32_t actual_crc = mk_crc32(page_bytes.data(), page_bytes.size());
    uint8_t actual_sha[MK_SHA256_BYTES];
    mk_sha256(page_bytes.data(), page_bytes.size(), actual_sha);
    char actual_sha_hex[65];
    mk_hex_encode(actual_sha, MK_SHA256_BYTES, actual_sha_hex);

    if (req.check_crc32 && actual_crc != req.expected_crc32) {
        err = "MongrelKV CRC32 mismatch";
        return Status::SecurityViolation;
    }
    if (!req.expected_sha256.empty()) {
        std::string want_sha;
        if (!check_hex64_str(req.expected_sha256, want_sha)) {
            err = "invalid expected_sha256 format";
            return Status::InvalidRequest;
        }
        if (!mk_ct_eq(actual_sha_hex, want_sha.c_str(), 64)) {
            err = "MongrelKV SHA-256 mismatch";
            return Status::SecurityViolation;
        }
    }

    std::string observed_sp;
    std::string observed_vo;
    bool has_obs_folded = false;
    bool obs_folded = false;
    bool has_obs_origin = false;
    uint32_t obs_origin = 0;
    std::string manifest_model_fp;

    if (has_manifest) {
        const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();
        if (hmac_active && policy.hmac_key.empty()) {
            err = "empty HMAC key rejected fail closed";
            return Status::SecurityViolation;
        }
        std::string norm_sp, norm_vo;
        if (!policy.expected_system_prompt_sha256.empty() &&
            !check_hex64_str(policy.expected_system_prompt_sha256, norm_sp)) {
            err = "invalid policy expected_system_prompt_sha256";
            return Status::SecurityViolation;
        }
        if (!policy.expected_base_fingerprint.empty() &&
            !check_hex64_str(policy.expected_base_fingerprint, norm_vo)) {
            err = "invalid policy expected_base_fingerprint";
            return Status::SecurityViolation;
        }

        // Probe optional confined .raw sidecar before delegating complete bundle verification to canonical `<mongrelkv.h>`.
        int has_raw_sidecar = 0;
        if (!req.is_inline) {
            const std::string raw_path = strip_ext(req.page_path) + ".raw";
            MkBufGuard rbuf;
            size_t rlen = 0;
            const mk_status_t rst = mk_read_file_confined(matched_dir.c_str(), raw_path.c_str(), max_page, &rbuf.ptr, &rlen);
            if (rst == MK_OK) {
                raw_sidecar_bytes.assign(rbuf.ptr, rbuf.ptr + rlen);
                has_raw_sidecar = 1;
            } else if (rst == MK_ERR_SECURITY || rst == MK_ERR_SIZE_LIMIT) {
                err = std::string("confined .raw sidecar rejected: ") + mk_status_str(rst);
                return Status::SecurityViolation;
            }
        }

        mk_bundle_policy_t bpol{};
        bpol.check_crc32 = req.check_crc32 ? 1 : 0;
        bpol.expected_crc32 = req.expected_crc32;
        bpol.expected_page_sha256 = req.expected_sha256.empty() ? nullptr : req.expected_sha256.c_str();
        if (hmac_active) {
            bpol.hmac_key = reinterpret_cast<const uint8_t*>(policy.hmac_key.data());
            bpol.hmac_key_len = policy.hmac_key.size();
        }
        bpol.require_manifest = policy.manifest_required() ? 1 : 0;
        bpol.require_checksum = hmac_active ? 1 : 0;
        bpol.require_system_prompt_sha256 = policy.require_system_prompt_sha256 ? 1 : 0;
        bpol.expected_system_prompt_sha256 = norm_sp.empty() ? nullptr : norm_sp.c_str();
        bpol.require_base_fingerprint = policy.require_base_fingerprint ? 1 : 0;
        bpol.expected_vo_basis_sha256 = norm_vo.empty() ? nullptr : norm_vo.c_str();
        bpol.check_is_oscar_rv_folded = policy.check_is_oscar_rv_folded ? 1 : 0;
        bpol.expected_is_oscar_rv_folded = policy.expected_is_oscar_rv_folded ? 1 : 0;
        bpol.expected_model_fingerprint = (fmt == Format::Mkkv && !policy.expected_model_fingerprint.empty())
                                              ? policy.expected_model_fingerprint.c_str()
                                              : nullptr;
        bpol.is_hybrid_page = (fmt == Format::Mhsp || fmt == Format::Chsp) ? 1 : 0;
        bpol.check_valid_ts = 1;
        bpol.current_unix_ts = static_cast<int64_t>(std::time(nullptr));

        ManifestGuard mg;
        const mk_status_t bst = mk_verify_manifest_bundle(
            page_bytes.data(), page_bytes.size(),
            manifest_bytes.data(), manifest_bytes.size(),
            has_raw_sidecar ? raw_sidecar_bytes.data() : nullptr,
            has_raw_sidecar ? raw_sidecar_bytes.size() : 0u,
            has_raw_sidecar,
            &bpol,
            &mg.manifest);
        if (bst != MK_OK) {
            err = std::string("canonical manifest bundle verification failed: ") + mk_status_str(bst);
            return Status::SecurityViolation;
        }
        mg.active = true;

        if (mg.manifest.has_system_prompt_sha256 && mg.manifest.system_prompt_sha256.ptr) {
            observed_sp = trim_lower_ascii(std::string(mg.manifest.system_prompt_sha256.ptr, mg.manifest.system_prompt_sha256.len));
        }
        if (mg.manifest.has_base_fingerprint) {
            if (mg.manifest.base_fingerprint.has_vo_basis_sha256 && mg.manifest.base_fingerprint.vo_basis_sha256.ptr) {
                observed_vo = trim_lower_ascii(std::string(
                    mg.manifest.base_fingerprint.vo_basis_sha256.ptr,
                    mg.manifest.base_fingerprint.vo_basis_sha256.len));
            }
            if (mg.manifest.base_fingerprint.has_is_oscar_rv_folded) {
                has_obs_folded = true;
                obs_folded = mg.manifest.base_fingerprint.is_oscar_rv_folded != 0u;
            }
        }
        if (mg.manifest.has_captured_token_origin) {
            has_obs_origin = true;
            obs_origin = mg.manifest.captured_token_origin;
        }
        if (mg.manifest.model_fingerprint.ptr && mg.manifest.model_fingerprint.len > 0) {
            manifest_model_fp.assign(mg.manifest.model_fingerprint.ptr, mg.manifest.model_fingerprint.len);
        }
    }

    if (policy.require_system_prompt_sha256 && observed_sp.empty()) {
        err = "manifest missing required system_prompt_sha256";
        return Status::SecurityViolation;
    }
    if (!policy.expected_system_prompt_sha256.empty()) {
        std::string want_sp;
        if (!check_hex64_str(policy.expected_system_prompt_sha256, want_sp)) {
            err = "invalid policy expected_system_prompt_sha256";
            return Status::SecurityViolation;
        }
        if (observed_sp.empty() || !mk_ct_eq(observed_sp.c_str(), want_sp.c_str(), 64)) {
            err = "manifest system_prompt_sha256 mismatch";
            return Status::SecurityViolation;
        }
    }
    if (policy.require_base_fingerprint && observed_vo.empty()) {
        err = "manifest missing required base_fingerprint.vo_basis_sha256";
        return Status::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want_vo;
        if (!check_hex64_str(policy.expected_base_fingerprint, want_vo)) {
            err = "invalid policy expected_base_fingerprint";
            return Status::SecurityViolation;
        }
        if (observed_vo.empty() || !mk_ct_eq(observed_vo.c_str(), want_vo.c_str(), 64)) {
            err = "manifest base_fingerprint.vo_basis_sha256 mismatch";
            return Status::SecurityViolation;
        }
    }
    if (policy.check_is_oscar_rv_folded) {
        if (!has_obs_folded || obs_folded != policy.expected_is_oscar_rv_folded) {
            err = "manifest is_oscar_rv_folded does not match security policy";
            return Status::SecurityViolation;
        }
    }
    if (fmt == Format::Mhsp || fmt == Format::Chsp) {
        if (obs_origin != 0u) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return Status::SecurityViolation;
        }
        if (req.pos_offset != 0) {
            err = "hybrid pages require pos_offset == 0";
            return Status::InvalidRequest;
        }
    } else if (fmt == Format::Mkkv) {
        const int64_t delta_pos = req.pos_offset - static_cast<int64_t>(obs_origin);
        if (req.pos_offset > 0 || delta_pos != 0) {
            MkkvGuard mg;
            const mk_status_t pst = mk_mkkv_parse(page_bytes.data(), page_bytes.size(), 0, &mg.page);
            if (pst != MK_OK) {
                err = std::string("MKKV parse failed: ") + mk_status_str(pst);
                return map_mk_status(pst);
            }
            mg.active = true;
            for (size_t li = 0; li < mg.page.n_layers; ++li) {
                if (!mg.page.layers[li].is_global) {
                    err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
                    return Status::InvalidRequest;
                }
            }
        }
    }
    if (fmt == Format::Mkkv && !policy.expected_model_fingerprint.empty()) {
        if (manifest_model_fp.empty() || manifest_model_fp.size() != policy.expected_model_fingerprint.size() ||
            !mk_ct_eq(manifest_model_fp.data(), policy.expected_model_fingerprint.data(), manifest_model_fp.size())) {
            err = "MKKV manifest model_fingerprint missing or mismatch";
            return Status::SecurityViolation;
        }
    }

    const std::string iso_salt = compute_cache_salt(
        req.tenant_id, req.pos_offset, observed_sp, observed_vo, {actual_sha_hex});
    if (iso_salt.empty()) {
        err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
        return Status::SecurityViolation;
    }

    LoadedPage staged;
    staged.format = fmt;
    staged.wire_bytes = std::move(page_bytes);
    staged.sha256_hex = actual_sha_hex;
    staged.crc32 = actual_crc;
    staged.observed_system_prompt_sha256 = std::move(observed_sp);
    staged.observed_vo_basis_sha256 = std::move(observed_vo);
    staged.has_observed_oscar_rv_folded = has_obs_folded;
    staged.observed_oscar_rv_folded = obs_folded;
    staged.has_captured_token_origin = has_obs_origin;
    staged.captured_token_origin = obs_origin;
    staged.isolation_salt = iso_salt;
    staged.isolation_tag = isolation_tag(staged.isolation_salt);
    out = std::move(staged);
    return Status::Ok;
}

Status validate_chsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err) {
    err.clear();
    ChspGuard cg;
    const mk_status_t st = mk_chsp_decode(wire, wire_len, &cg.page);
    if (st != MK_OK) {
        err = std::string("invalid CHSP page: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    cg.active = true;
    const Status fp_st = verify_hybrid_envelope_fps(cg.page.envelope, policy, err);
    if (fp_st != Status::Ok) return fp_st;
    err = "UnsupportedArchitecture: Tintero does not implement Cascade 3 / Mamba-2 (CHSP) models";
    return Status::UnsupportedArchitecture;
}

Status validate_mkkv_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 std::string& err) {
    err.clear();
    MkkvGuard mg;
    const mk_status_t st = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (st != MK_OK) {
        err = std::string("invalid MKKV page: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    mg.active = true;
    err = "UnsupportedArchitecture: MKKV sparse global-only KV requires an SWA+Global or attention-only engine (use MHSP v1/v2 for Qwen4)";
    return Status::UnsupportedArchitecture;
}

Status validate_mhsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err) {
    err.clear();
    MhspGuard mg;
    const mk_status_t st = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (st != MK_OK) {
        err = std::string("invalid MHSP page: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    mg.active = true;
    const Status fp_st = verify_hybrid_envelope_fps(mg.page.envelope, policy, err);
    if (fp_st != Status::Ok) return fp_st;
    err = "UnsupportedArchitecture: MHSP requires a Tintero Qwen4 hybrid GDN/QSA/PLE model";
    return Status::UnsupportedArchitecture;
}

// ---- SparseGlobalKvCache (MKKV v1/v2 sparse global-only KV + FP64 RoPE + empty-SWA) ----

SparseGlobalKvCache::SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens)
    : max_tokens_(max_tokens) {
    layers_.reserve(layers.size());
    for (const auto& lc : layers) {
        SparseKvLayerBuffer buf;
        buf.cfg = lc;
        const size_t per_tok = static_cast<size_t>(lc.n_kv_heads) * lc.head_dim;
        buf.k.assign(static_cast<size_t>(max_tokens) * per_tok, 0.0f);
        buf.v.assign(static_cast<size_t>(max_tokens) * per_tok, 0.0f);
        buf.populated.assign(max_tokens, 0u);
        layers_.push_back(std::move(buf));
    }
}

void SparseGlobalKvCache::clear() {
    for (auto& l : layers_) {
        std::fill(l.k.begin(), l.k.end(), 0.0f);
        std::fill(l.v.begin(), l.v.end(), 0.0f);
        std::fill(l.populated.begin(), l.populated.end(), 0u);
    }
    seq_len_ = 0;
    isolation_salt_.clear();
    isolation_tag_ = 0;
    swa_skips_.clear();
}

const SparseKvLayerBuffer* SparseGlobalKvCache::find_layer(uint16_t layer_id) const {
    for (const auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

SparseKvLayerBuffer* SparseGlobalKvCache::find_layer_mut(uint16_t layer_id) {
    for (auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

bool SparseGlobalKvCache::append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems) {
    auto* l = find_layer_mut(layer_id);
    if (!l || seq_len_ >= max_tokens_) return false;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * l->cfg.head_dim;
    if (elems != stride || !k_row || !v_row) return false;
    const size_t off = static_cast<size_t>(seq_len_) * stride;
    std::memcpy(l->k.data() + off, k_row, stride * sizeof(float));
    std::memcpy(l->v.data() + off, v_row, stride * sizeof(float));
    l->populated[seq_len_] = 1u;
    return true;
}

void SparseGlobalKvCache::advance_seq_len(uint32_t new_len) {
    if (new_len <= max_tokens_) seq_len_ = new_len;
}

Status SparseGlobalKvCache::hydrate_mkkv(const uint8_t* wire,
                                         size_t wire_len,
                                         int64_t pos_offset,
                                         int64_t captured_token_origin,
                                         const RopeConfig& rope,
                                         const std::string& isolation_salt,
                                         bool strict_bolt_geometry,
                                         std::string& err,
                                         glimmer::PromptKey* glimmer_prompt_key) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MKKV payload";
        return Status::InvalidRequest;
    }
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "pos_offset and captured_token_origin must be in [0, 2^32 - 1]";
        return Status::InvalidRequest;
    }

    MkkvGuard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, strict_bolt_geometry ? 1 : 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    mg.active = true;

    const uint32_t n_tokens = mg.page.n_tokens;
    if (n_tokens == 0 ||
        static_cast<uint64_t>(pos_offset) > static_cast<uint64_t>(max_tokens_) ||
        static_cast<uint64_t>(n_tokens) > static_cast<uint64_t>(max_tokens_) - static_cast<uint64_t>(pos_offset)) {
        err = "MKKV page token span exceeds KV cache capacity";
        return Status::CapacityExceeded;
    }
    const int64_t end_pos = pos_offset + static_cast<int64_t>(n_tokens);

    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool has_local_scope = (mg.page.scope != MK_SCOPE_FA_5_11_17_23 && mg.page.scope != MK_SCOPE_DONOR_23_ONLY);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        if (!mg.page.layers[li].is_global) has_local_scope = true;
    }
    if (has_local_scope && (delta_pos != 0 || pos_offset > 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return Status::InvalidRequest;
    }
    if (delta_pos != 0) {
        if (rope.post_rope_k_norm) {
            err = "UnsupportedArchitecture: RoPE rebasing is forbidden when K-norm is applied after RoPE";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "UnsupportedArchitecture: YaRN non-zero ext_factor RoPE rebasing is unsupported";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.freq_base) || rope.freq_base <= 1.0 ||
            !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0) {
            err = "invalid RoPE freq_base or freq_scale";
            return Status::InvalidRequest;
        }
    }

    struct StagedLayer {
        size_t cache_idx = 0;
        std::vector<float> k;
        std::vector<float> v;
    };
    std::vector<StagedLayer> staged;
    staged.reserve(mg.page.n_layers);

    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        size_t cidx = SIZE_MAX;
        for (size_t j = 0; j < layers_.size(); ++j) {
            if (layers_[j].cfg.layer_id == ml.layer_id) {
                cidx = j;
                break;
            }
        }
        if (cidx == SIZE_MAX) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " not present in model cache";
            return Status::UnsupportedArchitecture;
        }
        const auto& cfg = layers_[cidx].cfg;
        if (static_cast<bool>(ml.is_global) != cfg.is_global) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) +
                  (ml.is_global ? " is global but target layer is local SWA"
                                : " is local SWA but target layer is global");
            return Status::UnsupportedArchitecture;
        }
        if (cfg.n_kv_heads != mg.page.n_kv_heads || cfg.head_dim != ml.head_dim) {
            err = "MKKV layer geometry mismatch on layer " + std::to_string(ml.layer_id);
            return Status::UnsupportedArchitecture;
        }
        const size_t elems = static_cast<size_t>(n_tokens) * mg.page.n_kv_heads * ml.head_dim;
        StagedLayer sl;
        sl.cache_idx = cidx;
        sl.k.resize(elems);
        sl.v.resize(elems);
        const mk_status_t dst = mk_mkkv_dequantize_layer(&mg.page, li, sl.k.data(), sl.v.data(), elems);
        if (dst != MK_OK) {
            err = std::string("MKKV dequantize failed: ") + mk_status_str(dst);
            return map_mk_status(dst);
        }
        // rot_dim == 0 is pure NoPE (NEVER coerce 0 to head_dim!).
        const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml.head_dim;
        if (rope.rot_dim > 0) {
            if (eff_hd != ml.head_dim || rope.rot_dim > eff_hd || (rope.rot_dim % 2u) != 0u) {
                err = "invalid RoPE head_dim / rot_dim for layer " + std::to_string(ml.layer_id);
                return Status::UnsupportedArchitecture;
            }
        }
        if (delta_pos != 0 && rope.style != RopeStyle::None && rope.rot_dim > 0) {
            mk_rope_params_t rp{};
            rp.style = to_mk_rope_style(rope.style);
            rp.head_dim = eff_hd;
            rp.rope_dim = rope.rot_dim;
            rp.rope_base = rope.freq_base;
            rp.freq_scale = rope.freq_scale;
            rp.has_k_norm_after_rope = rope.post_rope_k_norm ? 1 : 0;
            const size_t n_vecs = static_cast<size_t>(n_tokens) * mg.page.n_kv_heads;
            const mk_status_t rst = mk_rope_rebase_keys_f32(sl.k.data(), n_vecs, delta_pos, &rp);
            if (rst != MK_OK) {
                err = std::string("RoPE rebasing failed: ") + mk_status_str(rst);
                return map_mk_status(rst);
            }
        }
        staged.push_back(std::move(sl));
    }

    // Phase 2: atomic commit (scrub ALL prior-tenant SWA data including [0, pos_offset) on new isolation context).
    const bool new_isolation_ctx = isolation_salt.empty() || isolation_salt != isolation_salt_;
    if (new_isolation_ctx) {
        swa_skips_.clear();
        seq_len_ = 0;
    }

    std::vector<uint8_t> written(layers_.size(), 0u);
    for (const auto& sl : staged) {
        auto& dst = layers_[sl.cache_idx];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        }
        const size_t off = static_cast<size_t>(pos_offset) * stride;
        std::memcpy(dst.k.data() + off, sl.k.data(), sl.k.size() * sizeof(float));
        std::memcpy(dst.v.data() + off, sl.v.data(), sl.v.size() * sizeof(float));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            dst.populated[static_cast<size_t>(pos_offset) + t] = 1u;
        }
        written[sl.cache_idx] = 1u;
    }

    bool any_omitted_swa = false;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (!written[j]) {
            auto& dst = layers_[j];
            if (new_isolation_ctx) {
                std::fill(dst.k.begin(), dst.k.end(), 0.0f);
                std::fill(dst.v.begin(), dst.v.end(), 0.0f);
                std::fill(dst.populated.begin(), dst.populated.end(), 0u);
            } else {
                const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
                const size_t off = static_cast<size_t>(pos_offset) * stride;
                const size_t count = static_cast<size_t>(n_tokens) * stride;
                std::fill_n(dst.k.data() + off, count, 0.0f);
                std::fill_n(dst.v.data() + off, count, 0.0f);
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    dst.populated[static_cast<size_t>(pos_offset) + t] = 0u;
                }
            }
            if (!dst.cfg.is_global) any_omitted_swa = true;
        }
    }
    if (any_omitted_swa && end_pos > 0) {
        swa_skips_.push_back(SwaSkipSpan{new_isolation_ctx ? 0 : pos_offset, end_pos});
    }

    seq_len_ = std::max(seq_len_, static_cast<uint32_t>(end_pos));
    isolation_salt_ = isolation_salt;
    isolation_tag_ = isolation_tag(isolation_salt);

    if (glimmer_prompt_key) {
        glimmer_prompt_key->mongrel_kv_isolated = true;
        glimmer_prompt_key->isolation_tag = isolation_tag_;
    }
    return Status::Ok;
}

std::vector<int64_t> SparseGlobalKvCache::visible_positions(uint16_t layer_id, int64_t query_pos) const {
    std::vector<int64_t> vis;
    const auto* l = find_layer(layer_id);
    if (!l || query_pos < 0) return vis;
    const int64_t max_p = std::min(query_pos, static_cast<int64_t>(max_tokens_) - 1);
    int64_t start = 0;
    if (!l->cfg.is_global && l->cfg.swa_window > 0) {
        start = std::max<int64_t>(0, max_p - static_cast<int64_t>(l->cfg.swa_window) + 1);
    }
    vis.reserve(static_cast<size_t>(max_p - start + 1));
    for (int64_t p = start; p <= max_p; ++p) {
        if (!l->cfg.is_global) {
            bool skipped = false;
            for (const auto& sp : swa_skips_) {
                if (p >= sp.begin && p < sp.end) {
                    skipped = true;
                    break;
                }
            }
            if (skipped) continue;
        }
        if (l->populated[static_cast<size_t>(p)]) vis.push_back(p);
    }
    return vis;
}

bool SparseGlobalKvCache::attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                                      const float* q_vec, std::vector<float>& out_vec, std::string& err) const {
    err.clear();
    const auto* l = find_layer(layer_id);
    if (!l || !q_vec || kv_head >= l->cfg.n_kv_heads) {
        err = "invalid layer_id, kv_head, or query pointer";
        return false;
    }
    const uint32_t hd = l->cfg.head_dim;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * hd;
    const auto vis = visible_positions(layer_id, query_pos);
    out_vec.assign(hd, 0.0f);
    if (vis.empty()) return true;

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> scores(vis.size(), 0.0);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vis.size(); ++i) {
        const float* k_ptr = l->k.data() + static_cast<size_t>(vis[i]) * stride + static_cast<size_t>(kv_head) * hd;
        double dot = 0.0;
        for (uint32_t d = 0; d < hd; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_ptr[d]);
        scores[i] = dot * inv_sqrt_d;
        if (scores[i] > max_s) max_s = scores[i];
    }
    double denom = 0.0;
    for (double& s : scores) {
        s = std::exp(s - max_s);
        denom += s;
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        err = "non-finite attention softmax denominator";
        return false;
    }
    for (size_t i = 0; i < vis.size(); ++i) {
        const double w = scores[i] / denom;
        const float* v_ptr = l->v.data() + static_cast<size_t>(vis[i]) * stride + static_cast<size_t>(kv_head) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            out_vec[d] += static_cast<float>(w * static_cast<double>(v_ptr[d]));
        }
    }
    return true;
}

Status hydrate_glimmer_mkkv_fp16(const uint8_t* wire,
                                 size_t wire_len,
                                 int64_t pos_offset,
                                 uint32_t n_layers,
                                 uint32_t kv_heads,
                                 uint32_t head_dim,
                                 const std::string& isolation_salt,
                                 GlimmerMkkvHydration& out,
                                 std::string& err,
                                 int64_t captured_token_origin) {
    err.clear();
    if (!wire || wire_len == 0 || pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "invalid Glimmer MKKV arguments";
        return Status::InvalidRequest;
    }
    if (pos_offset != 0) {
        err = "tintero-glimmer requires mongrel_kv_pos_offset == 0 (global attention begins at position 0)";
        return Status::InvalidRequest;
    }
    MkkvGuard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    mg.active = true;
    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool has_local = (mg.page.scope != MK_SCOPE_FA_5_11_17_23 && mg.page.scope != MK_SCOPE_DONOR_23_ONLY);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        if (!mg.page.layers[li].is_global) has_local = true;
    }
    if (has_local && (pos_offset > 0 || delta_pos != 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return Status::InvalidRequest;
    }

    GlimmerMkkvHydration staged;
    staged.n_tokens = mg.page.n_tokens;
    staged.pos_offset = pos_offset;
    staged.swa_min_pos = pos_offset + static_cast<int64_t>(mg.page.n_tokens);
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.global_layers.reserve(mg.page.n_layers);

    std::vector<uint8_t> seen_global(n_layers, 0u);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        if (!ml.is_global || ml.layer_id >= n_layers || (ml.layer_id % 4u) != 3u) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " is not a Glimmer global layer (i % 4 == 3)";
            return Status::UnsupportedArchitecture;
        }
        if (seen_global[ml.layer_id]) {
            err = "duplicate MKKV layer_id " + std::to_string(ml.layer_id);
            return Status::InvalidRequest;
        }
        seen_global[ml.layer_id] = 1u;
        if (mg.page.n_kv_heads != kv_heads || ml.head_dim != head_dim) {
            err = "MKKV layer geometry does not match Glimmer KV dimensions";
            return Status::UnsupportedArchitecture;
        }
        const size_t elems = static_cast<size_t>(mg.page.n_tokens) * kv_heads * head_dim;
        std::vector<float> kf(elems), vf(elems);
        const mk_status_t dst = mk_mkkv_dequantize_layer(&mg.page, li, kf.data(), vf.data(), elems);
        if (dst != MK_OK) {
            err = std::string("MKKV dequantize failed: ") + mk_status_str(dst);
            return map_mk_status(dst);
        }
        GlimmerGlobalLayerFp16 gl;
        gl.layer_id = ml.layer_id;
        gl.k_f16.resize(elems);
        gl.v_f16.resize(elems);
        for (size_t i = 0; i < elems; ++i) {
            if (!std::isfinite(kf[i]) || !std::isfinite(vf[i])) {
                err = "non-finite MKKV float value";
                return Status::InvalidRequest;
            }
            const uint16_t hk = f32_to_f16_bits(kf[i]);
            const uint16_t hv = f32_to_f16_bits(vf[i]);
            if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                err = "MKKV value overflows IEEE FP16";
                return Status::InvalidRequest;
            }
            gl.k_f16[i] = hk;
            gl.v_f16[i] = hv;
        }
        staged.global_layers.push_back(std::move(gl));
    }

    if ((n_layers % 4u) != 0u || staged.global_layers.size() != static_cast<size_t>(n_layers / 4u)) {
        err = "MKKV page must cover all Glimmer global layers (i % 4 == 3)";
        return Status::UnsupportedArchitecture;
    }

    out = std::move(staged);
    return Status::Ok;
}

// ---- Native MHSP v1/v2 <-> Tintero Qwen4 hybrid state & GPU snapshot packing ----

Status hydrate_qwen4_mhsp(const uint8_t* wire,
                          size_t wire_len,
                          const Qwen4Geometry& geom,
                          const Qwen4MhspOptions& opts,
                          int64_t pos_offset,
                          const Policy& policy,
                          const std::string& isolation_salt,
                          Qwen4MhspState& out,
                          std::string& err) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MHSP payload";
        return Status::InvalidRequest;
    }
    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix snapshots and require pos_offset == 0";
        return Status::InvalidRequest;
    }
    if (opts.has_dflash) {
        err = "UnsupportedArchitecture: MHSP hydration is unsupported when DFlash2 speculative ring is active";
        return Status::UnsupportedArchitecture;
    }
    if (opts.has_recent_kv_ring || (opts.target_kv_mode != 0 && opts.target_kv_mode != 1)) {
        err = "UnsupportedArchitecture: Tintero Qwen4 MHSP hydration requires KvMode::F16 or KvMode::Q8 without recent ring";
        return Status::UnsupportedArchitecture;
    }
    if (opts.target_kv_mode == 1 && (geom.head_dim % 32u) != 0u) {
        err = "UnsupportedArchitecture: Tintero KvMode::Q8 requires head_dim divisible by 32";
        return Status::UnsupportedArchitecture;
    }

    MhspGuard mg;
    const mk_status_t dst = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (dst != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(dst);
        return map_mk_status(dst);
    }
    mg.active = true;

    const mk_mhsp_page_t& mp = mg.page;
    const Status fp_st = verify_hybrid_envelope_fps(mp.envelope, policy, err);
    if (fp_st != Status::Ok) return fp_st;

    const auto& mh = mp.header;
    if (mh.enable_thinking != 0u) {
        err = "MHSP header has enable_thinking != 0 (fail closed)";
        return Status::SecurityViolation;
    }
    if (mh.n_layers != geom.n_layers || mh.n_qsa != geom.n_qsa || mh.n_gdn != geom.n_gdn ||
        mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
        mh.gdn_nk != geom.gdn_nk || mh.gdn_nv != geom.gdn_nv ||
        mh.gdn_dk != geom.gdn_dk || mh.gdn_dv != geom.gdn_dv ||
        mh.gdn_dconv != geom.gdn_dconv || mh.idx_hd != geom.idx_hd ||
        mh.hidden != geom.hidden || mh.hc != geom.hc) {
        err = "MHSP geometry does not match Tintero Qwen4 model geometry";
        return Status::UnsupportedArchitecture;
    }
    const uint32_t n_pos = mp.envelope.n_pos;
    if (n_pos == 0 || mp.tok_hist_len != n_pos || !mp.tok_hist) {
        err = "MHSP missing or mismatched tok_hist";
        return Status::InvalidRequest;
    }
    if (geom.vocab > 0) {
        for (uint32_t i = 0; i < n_pos; ++i) {
            if (mp.tok_hist[i] < 0 || static_cast<uint32_t>(mp.tok_hist[i]) >= geom.vocab) {
                err = "MHSP tok_hist token ID out of model vocabulary bounds";
                return Status::InvalidRequest;
            }
        }
    }

    if (opts.verify_prefix_token_sha256) {
        std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
        for (uint32_t i = 0; i < n_pos; ++i) {
            const uint32_t v = static_cast<uint32_t>(mp.tok_hist[i]);
            tok_le[i * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
            tok_le[i * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            tok_le[i * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            tok_le[i * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
        uint8_t got_th[MK_SHA256_BYTES];
        mk_sha256(tok_le.data(), tok_le.size(), got_th);
        if (!mk_ct_eq(got_th, mp.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
            err = "MHSP prefix_token_sha256 does not match tok_hist";
            return Status::SecurityViolation;
        }
    }

    const uint32_t conv_hist = geom.gdn_dconv > 0 ? (geom.gdn_dconv - 1u) : 3u;
    const uint32_t channels = 2u * geom.gdn_nk * geom.gdn_dk + geom.gdn_nv * geom.gdn_dv;
    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_nv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(conv_hist) * channels;
    const uint32_t block = geom.idx_kpool ? geom.idx_kpool : kQwen4IdxBlock;
    if (geom.gdn_nk == 0 || (geom.gdn_nv % geom.gdn_nk) != 0) {
        err = "invalid Tintero Qwen4Geometry GDN head counts";
        return Status::InvalidRequest;
    }
    if (geom.idx_hd > 0 && mh.idx_kpool != block) {
        err = "MHSP idx_kpool does not match Tintero Qwen4Geometry idx_kpool";
        return Status::UnsupportedArchitecture;
    }

    auto decode_kv_to_f32 = [&](const uint8_t* src, size_t len, uint8_t kv_t, std::vector<float>& out_f) -> Status {
        const size_t total = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
        out_f.assign(total, 0.0f);
        if (kv_t == MK_HYBRID_KV_F16) {
            if (len != total * 2u) {
                err = "MHSP F16 K/V byte length mismatch";
                return Status::InvalidRequest;
            }
            for (size_t i = 0; i < total; ++i) {
                const uint16_t h = static_cast<uint16_t>(src[i * 2u]) |
                                   (static_cast<uint16_t>(src[i * 2u + 1u]) << 8);
                const float v = f16_bits_to_f32(h);
                if (!std::isfinite(v)) {
                    err = "non-finite F16 K/V value in MHSP";
                    return Status::InvalidRequest;
                }
                out_f[i] = v;
            }
            return Status::Ok;
        }
        if (kv_t == MK_HYBRID_KV_Q8_0) {
            if ((geom.head_dim % 32u) != 0u) {
                err = "MHSP Q8_0 requires head_dim divisible by 32";
                return Status::InvalidRequest;
            }
            const size_t n_blocks = total / 32u;
            if (len != n_blocks * 34u) {
                err = "MHSP Q8_0 K/V byte length mismatch";
                return Status::InvalidRequest;
            }
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* bp = src + b * 34u;
                const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float sc = f16_bits_to_f32(sh);
                if (!std::isfinite(sc)) {
                    err = "non-finite Q8_0 scale in MHSP";
                    return Status::InvalidRequest;
                }
                for (size_t j = 0; j < 32u; ++j) {
                    const float v = sc * static_cast<float>(static_cast<int8_t>(bp[2u + j]));
                    if (!std::isfinite(v)) {
                        err = "non-finite Q8_0 value in MHSP";
                        return Status::InvalidRequest;
                    }
                    out_f[b * 32u + j] = v;
                }
            }
            return Status::Ok;
        }
        err = "unsupported MHSP kv_type";
        return Status::InvalidRequest;
    };

    Qwen4MhspState staged;
    staged.n_pos = n_pos;
    staged.kv_type = mh.kv_type;
    staged.recurrent_quant = static_cast<uint32_t>(mp.envelope.recurrent_quant);
    staged.mongrel_kv_isolated = true;
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.tok_hist.assign(mp.tok_hist, mp.tok_hist + n_pos);

    // Populate Tintero PLE previous-token window: max(1, ple_ngram - 1) tokens, left-padded with ple_eos.
    if (opts.has_ple) {
        const size_t n_prev = std::max<size_t>(1u, geom.ple_ngram > 1u ? (geom.ple_ngram - 1u) : 1u);
        staged.ple_prev.assign(n_prev, geom.ple_eos);
        for (size_t i = 0; i < n_prev; ++i) {
            const size_t back = n_prev - i;
            if (back <= n_pos) {
                staged.ple_prev[i] = static_cast<int64_t>(mp.tok_hist[n_pos - back]);
            }
        }
    }
    if (mp.last_h_nextn && mp.last_h_nextn_len > 0) {
        for (size_t i = 0; i < mp.last_h_nextn_len; ++i) {
            if (!std::isfinite(mp.last_h_nextn[i])) {
                err = "MHSP last_h_nextn contains non-finite value";
                return Status::InvalidRequest;
            }
        }
        staged.mtp_h.assign(mp.last_h_nextn, mp.last_h_nextn + mp.last_h_nextn_len);
    } else if (opts.has_mtp) {
        staged.mtp_h.assign(static_cast<size_t>(geom.hc) * geom.hidden, 0.0f);
    }

    if (opts.has_ple) {
        if (!mp.ple_conv || mp.ple_conv_len == 0) {
            err = "MHSP missing required PLE conv state";
            return Status::InvalidRequest;
        }
        if (mh.ple_conv_k <= 1u || mh.ple_ngram == 0u || mh.hc == 0u) {
            err = "MHSP invalid ple_conv_k / ple_ngram / hc";
            return Status::InvalidRequest;
        }
        const uint64_t ple_rows_u64 = static_cast<uint64_t>(mh.ple_conv_k - 1u) * static_cast<uint64_t>(mh.ple_ngram);
        const uint64_t geom_ple_rows = (geom.ple_conv_k > 1u && geom.ple_ngram > 0u)
                                           ? (static_cast<uint64_t>(geom.ple_conv_k - 1u) * static_cast<uint64_t>(geom.ple_ngram))
                                           : 0ull;
        const uint64_t hc_dim_u64 = static_cast<uint64_t>(mh.hc) * static_cast<uint64_t>(geom.hidden);
        if (geom_ple_rows > 0 && ple_rows_u64 != geom_ple_rows) {
            err = "MHSP ple_hist ((ple_conv_k - 1) * ple_ngram) does not match Tintero Qwen4Geometry";
            return Status::UnsupportedArchitecture;
        }
        if (ple_rows_u64 * hc_dim_u64 != mp.ple_conv_len) {
            err = "MHSP ple_conv length does not match (ple_conv_k - 1) * ple_ngram * hc * hidden";
            return Status::InvalidRequest;
        }
        for (size_t i = 0; i < mp.ple_conv_len; ++i) {
            if (!std::isfinite(mp.ple_conv[i])) {
                err = "MHSP ple_conv contains non-finite value";
                return Status::InvalidRequest;
            }
        }
        staged.ple_hist.assign(mp.ple_conv, mp.ple_conv + mp.ple_conv_len);
    }

    std::vector<uint8_t> seen_layer(geom.n_layers, 0u);
    for (size_t ri = 0; ri < mp.n_layer_rows; ++ri) {
        const mk_mhsp_layer_t& lr = mp.layers[ri];
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= geom.n_layers) {
                err = "MHSP GDN layer_id out of range";
                return Status::UnsupportedArchitecture;
            }
            if (seen_layer[lr.row.layer_id]) {
                err = "MHSP duplicate layer_id " + std::to_string(lr.row.layer_id);
                return Status::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if ((lr.row.presence & MK_MHSP_PRESENCE_GDN) == 0 ||
                (lr.row.presence & MK_MHSP_PRESENCE_CONV) == 0 ||
                lr.gdn_state_len != gdn_state_elems || lr.gdn_conv_len != gdn_conv_elems) {
                err = "MHSP GDN layer missing state or conv payload";
                return Status::InvalidRequest;
            }
            for (size_t i = 0; i < lr.gdn_state_len; ++i) {
                if (!std::isfinite(lr.gdn_state[i])) {
                    err = "MHSP GDN ssm_state contains non-finite value";
                    return Status::InvalidRequest;
                }
            }
            for (size_t i = 0; i < lr.gdn_conv_len; ++i) {
                if (!std::isfinite(lr.gdn_conv_state[i])) {
                    err = "MHSP GDN conv_state contains non-finite value";
                    return Status::InvalidRequest;
                }
            }
            Qwen4GdnLayerState gs;
            gs.layer_id = lr.row.layer_id;
            gs.ssm_state.assign(lr.gdn_state, lr.gdn_state + lr.gdn_state_len);
            gs.conv_state.assign(lr.gdn_conv_state, lr.gdn_conv_state + lr.gdn_conv_len);
            staged.gdn_layers.push_back(std::move(gs));
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= geom.n_layers) {
                err = "MHSP QSA layer_id out of range";
                return Status::UnsupportedArchitecture;
            }
            if (seen_layer[lr.row.layer_id]) {
                err = "MHSP duplicate layer_id " + std::to_string(lr.row.layer_id);
                return Status::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                err = "MHSP QSA layer missing K/V payload";
                return Status::InvalidRequest;
            }
            Qwen4QsaLayerState qs;
            qs.layer_id = lr.row.layer_id;
            qs.kv_mode = opts.target_kv_mode;
            const size_t total = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
            if (opts.target_kv_mode == 0) {
                if (mh.kv_type == MK_HYBRID_KV_F16) {
                    if (lr.kv_bytes_len != total * 2u) {
                        err = "MHSP F16 K/V byte length mismatch";
                        return Status::InvalidRequest;
                    }
                    for (size_t i = 0; i < total; ++i) {
                        const uint16_t hk = static_cast<uint16_t>(lr.k_bytes[i * 2u]) |
                                            (static_cast<uint16_t>(lr.k_bytes[i * 2u + 1u]) << 8);
                        const uint16_t hv = static_cast<uint16_t>(lr.v_bytes[i * 2u]) |
                                            (static_cast<uint16_t>(lr.v_bytes[i * 2u + 1u]) << 8);
                        if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                            err = "MHSP F16 K/V contains NaN or Inf";
                            return Status::InvalidRequest;
                        }
                    }
                    qs.k_data.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                    qs.v_data.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
                } else {
                    std::vector<float> kf, vf;
                    auto st = decode_kv_to_f32(lr.k_bytes, lr.kv_bytes_len, mh.kv_type, kf);
                    if (st != Status::Ok) return st;
                    st = decode_kv_to_f32(lr.v_bytes, lr.kv_bytes_len, mh.kv_type, vf);
                    if (st != Status::Ok) return st;
                    qs.k_data.resize(total * 2u);
                    qs.v_data.resize(total * 2u);
                    for (size_t i = 0; i < total; ++i) {
                        const uint16_t hk = f32_to_f16_bits(kf[i]);
                        const uint16_t hv = f32_to_f16_bits(vf[i]);
                        if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                            err = "MHSP K/V value overflows FP16";
                            return Status::InvalidRequest;
                        }
                        qs.k_data[i * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                        qs.k_data[i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                        qs.v_data[i * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                        qs.v_data[i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                    }
                }
            } else {
                // Target KvMode::Q8 (32-element groups: de-interleaved int8 data + fp16 scales).
                const size_t n_blocks = total / 32u;
                qs.k_data.resize(total);
                qs.v_data.resize(total);
                qs.k_scales.resize(n_blocks);
                qs.v_scales.resize(n_blocks);
                if (mh.kv_type == MK_HYBRID_KV_Q8_0) {
                    if (lr.kv_bytes_len != n_blocks * 34u) {
                        err = "MHSP Q8_0 K/V byte length mismatch";
                        return Status::InvalidRequest;
                    }
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const uint8_t* kp = lr.k_bytes + b * 34u;
                        const uint8_t* vp = lr.v_bytes + b * 34u;
                        const uint16_t ks = static_cast<uint16_t>(kp[0]) | (static_cast<uint16_t>(kp[1]) << 8);
                        const uint16_t vs = static_cast<uint16_t>(vp[0]) | (static_cast<uint16_t>(vp[1]) << 8);
                        if ((ks & 0x7C00u) == 0x7C00u || (vs & 0x7C00u) == 0x7C00u) {
                            err = "non-finite Q8_0 scale in MHSP";
                            return Status::InvalidRequest;
                        }
                        qs.k_scales[b] = ks;
                        qs.v_scales[b] = vs;
                        std::memcpy(qs.k_data.data() + b * 32u, kp + 2u, 32u);
                        std::memcpy(qs.v_data.data() + b * 32u, vp + 2u, 32u);
                    }
                } else {
                    std::vector<float> kf, vf;
                    auto st = decode_kv_to_f32(lr.k_bytes, lr.kv_bytes_len, mh.kv_type, kf);
                    if (st != Status::Ok) return st;
                    st = decode_kv_to_f32(lr.v_bytes, lr.kv_bytes_len, mh.kv_type, vf);
                    if (st != Status::Ok) return st;
                    auto quant32 = [](const float* src, uint8_t* dst_q, uint16_t& dst_s) -> bool {
                        float amax = 0.0f;
                        for (size_t j = 0; j < 32u; ++j) amax = std::fmax(amax, std::fabs(src[j]));
                        const uint16_t sbits = f32_to_f16_bits(amax / 127.0f);
                        if ((sbits & 0x7C00u) == 0x7C00u) return false;
                        dst_s = sbits;
                        const float sf = f16_bits_to_f32(sbits);
                        for (size_t j = 0; j < 32u; ++j) {
                            int q = 0;
                            if (sf > 0.0f) {
                                const long r = std::lrintf(src[j] / sf);
                                q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                            }
                            dst_q[j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                        }
                        return true;
                    };
                    for (size_t b = 0; b < n_blocks; ++b) {
                        if (!quant32(&kf[b * 32u], &qs.k_data[b * 32u], qs.k_scales[b]) ||
                            !quant32(&vf[b * 32u], &qs.v_data[b * 32u], qs.v_scales[b])) {
                            err = "MHSP K/V scale overflows FP16 for Tintero KvMode::Q8";
                            return Status::InvalidRequest;
                        }
                    }
                }
            }

            // Indexer pooled FP16 keys + partial-block running sum (`d_pool_sum`) from circular 64-slot ring.
            // Fail closed on missing indexer state, wrong pool_stride, or wrong n_pool (never zero-fill!).
            const uint32_t idx_dim = geom.idx_hd;
            qs.pool_sum.assign(idx_dim, 0.0f);
            const uint32_t n_complete = n_pos / block;
            qs.pooled_keys_f16.assign(static_cast<size_t>(n_complete) * idx_dim, 0u);
            if (idx_dim > 0) {
                if ((lr.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0 || !lr.indexer_ring ||
                    lr.indexer_ring_len != static_cast<size_t>(kQwen4IdxRingLen) * idx_dim) {
                    err = "MHSP QSA layer missing required indexer ring state for idx_hd > 0";
                    return Status::InvalidRequest;
                }
                if (lr.row.pool_stride != block) {
                    err = "MHSP QSA layer pool_stride does not match Tintero Qwen4Geometry idx_kpool";
                    return Status::UnsupportedArchitecture;
                }
                if (lr.row.n_pool != n_complete) {
                    err = "MHSP QSA layer n_pool does not match n_pos / idx_kpool";
                    return Status::InvalidRequest;
                }
                if (n_complete > 0u) {
                    const size_t want_pooled = static_cast<size_t>(n_complete) * idx_dim;
                    if (!lr.indexer_pooled_keys || lr.indexer_pooled_len != want_pooled) {
                        err = "MHSP QSA layer pooled indexer keys length mismatch";
                        return Status::InvalidRequest;
                    }
                    for (size_t i = 0; i < want_pooled; ++i) {
                        if (!std::isfinite(lr.indexer_pooled_keys[i])) {
                            err = "MHSP pooled indexer key contains non-finite value";
                            return Status::InvalidRequest;
                        }
                        const uint16_t h = f32_to_f16_bits(lr.indexer_pooled_keys[i]);
                        if ((h & 0x7C00u) == 0x7C00u) {
                            err = "MHSP pooled indexer key overflows FP16";
                            return Status::InvalidRequest;
                        }
                        qs.pooled_keys_f16[i] = h;
                    }
                }
                for (size_t i = 0; i < lr.indexer_ring_len; ++i) {
                    if (!std::isfinite(lr.indexer_ring[i])) {
                        err = "MHSP indexer ring contains non-finite value";
                        return Status::InvalidRequest;
                    }
                }
                qs.indexer_ring.assign(lr.indexer_ring, lr.indexer_ring + lr.indexer_ring_len);
                const uint32_t rem = n_pos % block;
                const uint32_t tail_start = n_complete * block;
                for (uint32_t r = 0; r < rem; ++r) {
                    const uint32_t slot = (tail_start + r) & (kQwen4IdxRingLen - 1u);
                    const float* row = lr.indexer_ring + static_cast<size_t>(slot) * idx_dim;
                    for (uint32_t d = 0; d < idx_dim; ++d) {
                        qs.pool_sum[d] += row[d];
                    }
                }
            }
            staged.qsa_layers.push_back(std::move(qs));
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            staged.has_mtp_layer = true;
            if (lr.k_bytes && lr.v_bytes && lr.kv_bytes_len > 0) {
                staged.mtp_k_bytes.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                staged.mtp_v_bytes.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
            }
        }
    }

    if (staged.gdn_layers.size() != geom.n_gdn || staged.qsa_layers.size() != geom.n_qsa ||
        staged.gdn_layers.size() + staged.qsa_layers.size() != geom.n_layers) {
        err = "MHSP layer counts do not match Tintero Qwen4Geometry";
        return Status::UnsupportedArchitecture;
    }
    // Canonicalize ascending layer_id order so non-ascending MHSP wire tables never scramble GPU slots.
    std::sort(staged.gdn_layers.begin(), staged.gdn_layers.end(),
              [](const Qwen4GdnLayerState& a, const Qwen4GdnLayerState& b) { return a.layer_id < b.layer_id; });
    std::sort(staged.qsa_layers.begin(), staged.qsa_layers.end(),
              [](const Qwen4QsaLayerState& a, const Qwen4QsaLayerState& b) { return a.layer_id < b.layer_id; });

    out = std::move(staged);
    return Status::Ok;
}

Status pack_qwen4_gpu_snapshot(const Qwen4MhspState& state,
                               const Qwen4Geometry& geom,
                               const Qwen4MhspOptions& opts,
                               std::vector<uint8_t>& out_snapshot_bytes,
                               std::string& err) {
    err.clear();
    out_snapshot_bytes.clear();
    if (opts.has_dflash || opts.has_mtp || opts.has_recent_kv_ring || (opts.target_kv_mode != 0 && opts.target_kv_mode != 1)) {
        err = "UnsupportedArchitecture: unsupported Qwen4 GPU snapshot mode (disable MTP/DFlash2/recent-KV/Q4 KV)";
        return Status::UnsupportedArchitecture;
    }
    if (state.gdn_layers.size() != geom.n_gdn || state.qsa_layers.size() != geom.n_qsa) {
        err = "Qwen4MhspState layer counts do not match Qwen4Geometry";
        return Status::InvalidRequest;
    }

    auto append_raw = [&](const void* p, size_t n) {
        if (n == 0) return;
        const size_t off = out_snapshot_bytes.size();
        out_snapshot_bytes.resize(off + n);
        std::memcpy(out_snapshot_bytes.data() + off, p, n);
    };

    // Exact order of qwen4::GpuModel::prefix_buffers():
    //   1. d_ple_prev (if has_ple)
    //   2. d_mtp_h (if has_mtp)
    //   3. For each layer l in [0, n_layers):
    //        {d_ple_hist, d_conv_state, d_ssm_state, d_pool_sum, d_recent_kv}
    //   4. Exact order of qwen4::GpuModel::prefix_kv(n_pos):
    //        For each QSA layer: {d_k_cache, d_v_cache, d_k_scales, d_v_scales, d_pooled_keys}
    if (opts.has_ple) {
        append_raw(state.ple_prev.data(), state.ple_prev.size() * sizeof(int64_t));
    }
    if (opts.has_mtp) {
        const size_t need = static_cast<size_t>(geom.hc) * geom.hidden;
        std::vector<float> mtp_buf(need, 0.0f);
        if (!state.mtp_h.empty()) {
            std::memcpy(mtp_buf.data(), state.mtp_h.data(), std::min(need, state.mtp_h.size()) * sizeof(float));
        }
        append_raw(mtp_buf.data(), mtp_buf.size() * sizeof(float));
    }

    size_t gi = 0, qi = 0;
    const uint32_t vpk = geom.gdn_nk > 0 ? (geom.gdn_nv / geom.gdn_nk) : 1u;
    const uint32_t qk_ch = 2u * geom.gdn_nk * geom.gdn_dk;
    const uint32_t taps = geom.gdn_dconv;
    const uint32_t channels = qk_ch + geom.gdn_nv * geom.gdn_dv;
    const uint32_t ple_rows = (geom.ple_conv_k > 1u && geom.ple_ngram > 0u)
                                  ? ((geom.ple_conv_k - 1u) * geom.ple_ngram)
                                  : 0u;
    const uint32_t ple_hist_cap = ple_rows + 1u;
    const size_t hc_dim = static_cast<size_t>(geom.hc) * geom.hidden;

    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        if (opts.has_ple && l == geom.ple_index) {
            // Tintero GpuModel::d_ple_hist is a circular ring of `ple_hist_cap = (ple_kernel-1)*ple_dilation + 1` rows,
            // indexed as `slot = pos % ple_hist_cap` (gpu_engine.cu:ple_gate_conv_add_kernel).
            std::vector<float> ple_ring(static_cast<size_t>(ple_hist_cap) * hc_dim, 0.0f);
            if (!state.ple_hist.empty() && ple_rows > 0 && state.ple_hist.size() == static_cast<size_t>(ple_rows) * hc_dim) {
                for (uint32_t r = 0; r < ple_rows; ++r) {
                    const int64_t p = static_cast<int64_t>(state.n_pos) - static_cast<int64_t>(ple_rows) + static_cast<int64_t>(r);
                    if (p < 0) continue;
                    const size_t slot = static_cast<size_t>(p % static_cast<int64_t>(ple_hist_cap));
                    std::memcpy(ple_ring.data() + slot * hc_dim,
                                state.ple_hist.data() + static_cast<size_t>(r) * hc_dim,
                                hc_dim * sizeof(float));
                }
            }
            append_raw(ple_ring.data(), ple_ring.size() * sizeof(float));
        }
        const bool is_qsa = (qi < state.qsa_layers.size() && state.qsa_layers[qi].layer_id == l);
        if (is_qsa) {
            const auto& qs = state.qsa_layers[qi++];
            append_raw(qs.pool_sum.data(), qs.pool_sum.size() * sizeof(float));
        } else {
            if (gi >= state.gdn_layers.size()) {
                err = "missing GDN layer during GPU snapshot packing";
                return Status::InvalidRequest;
            }
            const auto& gs = state.gdn_layers[gi++];
            // Tintero GpuModel::d_conv_state is a circular ring `[taps, channels]` where MHSP historical row `r`
            // (`0 <= r < taps-1`) sits at `slot = (n_pos + 1 + r) % taps` and V heads use GGUF-tiled pairing
            // (`dst_vh = v * gdn_nk + qh`, matching `kh = head % key_heads` in recurrent_deltanet_decode_kernel).
            std::vector<float> conv_ring(static_cast<size_t>(taps) * channels, 0.0f);
            if (taps > 1u && gs.conv_state.size() == static_cast<size_t>(taps - 1u) * channels) {
                for (uint32_t r = 0; r < taps - 1u; ++r) {
                    const size_t slot = static_cast<size_t>((state.n_pos + 1u + r) % taps);
                    const float* src_row = gs.conv_state.data() + static_cast<size_t>(r) * channels;
                    float* dst_row = conv_ring.data() + slot * channels;
                    std::memcpy(dst_row, src_row, static_cast<size_t>(qk_ch) * sizeof(float));
                    for (uint32_t qh = 0; qh < geom.gdn_nk; ++qh) {
                        for (uint32_t v = 0; v < vpk; ++v) {
                            const uint32_t src_vh = qh * vpk + v;
                            const uint32_t dst_vh = v * geom.gdn_nk + qh;
                            std::memcpy(dst_row + qk_ch + static_cast<size_t>(dst_vh) * geom.gdn_dv,
                                        src_row + qk_ch + static_cast<size_t>(src_vh) * geom.gdn_dv,
                                        static_cast<size_t>(geom.gdn_dv) * sizeof(float));
                        }
                    }
                }
            }
            append_raw(conv_ring.data(), conv_ring.size() * sizeof(float));

            // Tintero GpuModel::d_ssm_state is `[head, dv, dk]` with GGUF-tiled head pairing (`dst_vh = v * gdn_nk + qh`).
            const size_t head_elems = static_cast<size_t>(geom.gdn_dv) * geom.gdn_dk;
            std::vector<float> ssm_tiled(gs.ssm_state.size(), 0.0f);
            for (uint32_t qh = 0; qh < geom.gdn_nk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = v * geom.gdn_nk + qh;
                    std::memcpy(ssm_tiled.data() + static_cast<size_t>(dst_vh) * head_elems,
                                gs.ssm_state.data() + static_cast<size_t>(src_vh) * head_elems,
                                head_elems * sizeof(float));
                }
            }
            append_raw(ssm_tiled.data(), ssm_tiled.size() * sizeof(float));
        }
    }

    for (const auto& qs : state.qsa_layers) {
        append_raw(qs.k_data.data(), qs.k_data.size());
        append_raw(qs.v_data.data(), qs.v_data.size());
        append_raw(qs.k_scales.data(), qs.k_scales.size() * sizeof(uint16_t));
        append_raw(qs.v_scales.data(), qs.v_scales.size() * sizeof(uint16_t));
        append_raw(qs.pooled_keys_f16.data(), qs.pooled_keys_f16.size() * sizeof(uint16_t));
    }
    return Status::Ok;
}

Status export_qwen4_mhsp(const Qwen4MhspState& state,
                         const Qwen4Geometry& geom,
                         uint8_t kv_type,
                         int recurrent_quant,
                         const uint8_t model_fp[32],
                         const uint8_t tokenizer_fp[32],
                         const uint8_t adapter_fp[32],
                         std::vector<uint8_t>& out_mhsp,
                         std::string& err) {
    err.clear();
    out_mhsp.clear();
    if (state.n_pos == 0 || state.tok_hist.size() != state.n_pos) {
        err = "invalid Qwen4MhspState for MHSP export";
        return Status::InvalidRequest;
    }
    if (kv_type != MK_HYBRID_KV_F16 && kv_type != MK_HYBRID_KV_Q8_0) {
        err = "MHSP kv_type must be F16 (0) or Q8_0 (1)";
        return Status::InvalidRequest;
    }
    mk_hybrid_recurrent_quant_t rquant = MK_RECURRENT_FP32;
    if (recurrent_quant == 1) rquant = MK_RECURRENT_INT8_G32;
    else if (recurrent_quant == 2) rquant = MK_RECURRENT_BF16;
    else if (recurrent_quant != 0) {
        err = "MHSP recurrent_quant must be 0 (FP32), 1 (Int8Group32), or 2 (BF16)";
        return Status::InvalidRequest;
    }

    const uint32_t n_pos = state.n_pos;
    std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
    for (uint32_t i = 0; i < n_pos; ++i) {
        const uint32_t v = static_cast<uint32_t>(state.tok_hist[i]);
        tok_le[i * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
        tok_le[i * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        tok_le[i * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        tok_le[i * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    mk_mhsp_page_t mp{};
    mp.envelope.version = (rquant == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
    mp.envelope.flags = 0u;
    mp.envelope.n_pos = n_pos;
    mp.envelope.tmax = n_pos;
    std::memcpy(mp.envelope.model_fingerprint, model_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.tokenizer_fingerprint, tokenizer_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.adapter_fingerprint, adapter_fp, MK_SHA256_BYTES);
    mk_sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);

    const uint32_t block = geom.idx_kpool ? geom.idx_kpool : kQwen4IdxBlock;
    mp.header.hidden = geom.hidden;
    mp.header.n_layers = geom.n_layers;
    mp.header.n_qsa = geom.n_qsa;
    mp.header.n_gdn = geom.n_gdn;
    mp.header.n_kv_heads = geom.n_kv_heads;
    mp.header.head_dim = geom.head_dim;
    mp.header.idx_hd = geom.idx_hd;
    mp.header.idx_kpool = block;
    mp.header.ple_index = state.ple_hist.empty() ? 0u : geom.ple_index;
    mp.header.hc = geom.hc;
    mp.header.gdn_nk = geom.gdn_nk;
    mp.header.gdn_nv = geom.gdn_nv;
    mp.header.gdn_dk = geom.gdn_dk;
    mp.header.gdn_dv = geom.gdn_dv;
    mp.header.gdn_dconv = geom.gdn_dconv;
    mp.header.ple_conv_k = state.ple_hist.empty() ? 1u : geom.ple_conv_k;
    mp.header.ple_ngram = state.ple_hist.empty() ? 0u : geom.ple_ngram;
    mp.header.vocab = geom.vocab;
    mp.header.kv_type = kv_type;
    mp.header.has_mtp = state.has_mtp_layer ? 1u : 0u;
    mp.header.enable_thinking = 0u;

    std::vector<std::vector<uint8_t>> k_bufs(state.qsa_layers.size());
    std::vector<std::vector<uint8_t>> v_bufs(state.qsa_layers.size());
    std::vector<std::vector<float>> pool_f32_bufs(state.qsa_layers.size());
    std::vector<std::vector<float>> ring_bufs(state.qsa_layers.size());
    std::vector<mk_mhsp_layer_t> rows;
    rows.reserve(geom.n_layers + (state.has_mtp_layer ? 1u : 0u));

    size_t gi = 0, qi = 0;
    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        if (qi < state.qsa_layers.size() && state.qsa_layers[qi].layer_id == l) {
            const auto& qs = state.qsa_layers[qi];
            const size_t total = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
            if (qs.kv_mode == 0 && kv_type == MK_HYBRID_KV_F16) {
                k_bufs[qi] = qs.k_data;
                v_bufs[qi] = qs.v_data;
            } else if (qs.kv_mode == 1 && kv_type == MK_HYBRID_KV_Q8_0) {
                const size_t n_blocks = total / 32u;
                k_bufs[qi].resize(n_blocks * 34u);
                v_bufs[qi].resize(n_blocks * 34u);
                for (size_t b = 0; b < n_blocks; ++b) {
                    k_bufs[qi][b * 34u + 0u] = static_cast<uint8_t>(qs.k_scales[b] & 0xFFu);
                    k_bufs[qi][b * 34u + 1u] = static_cast<uint8_t>(qs.k_scales[b] >> 8);
                    std::memcpy(&k_bufs[qi][b * 34u + 2u], &qs.k_data[b * 32u], 32u);
                    v_bufs[qi][b * 34u + 0u] = static_cast<uint8_t>(qs.v_scales[b] & 0xFFu);
                    v_bufs[qi][b * 34u + 1u] = static_cast<uint8_t>(qs.v_scales[b] >> 8);
                    std::memcpy(&v_bufs[qi][b * 34u + 2u], &qs.v_data[b * 32u], 32u);
                }
            } else {
                // Cross-format conversion via FP32.
                std::vector<float> kf(total, 0.0f), vf(total, 0.0f);
                if (qs.kv_mode == 0) {
                    for (size_t i = 0; i < total; ++i) {
                        const uint16_t hk = static_cast<uint16_t>(qs.k_data[i * 2u]) |
                                            (static_cast<uint16_t>(qs.k_data[i * 2u + 1u]) << 8);
                        const uint16_t hv = static_cast<uint16_t>(qs.v_data[i * 2u]) |
                                            (static_cast<uint16_t>(qs.v_data[i * 2u + 1u]) << 8);
                        kf[i] = f16_bits_to_f32(hk);
                        vf[i] = f16_bits_to_f32(hv);
                    }
                } else {
                    const size_t n_blocks = total / 32u;
                    for (size_t b = 0; b < n_blocks; ++b) {
                        const float sk = f16_bits_to_f32(qs.k_scales[b]);
                        const float sv = f16_bits_to_f32(qs.v_scales[b]);
                        for (size_t j = 0; j < 32u; ++j) {
                            kf[b * 32u + j] = sk * static_cast<float>(static_cast<int8_t>(qs.k_data[b * 32u + j]));
                            vf[b * 32u + j] = sv * static_cast<float>(static_cast<int8_t>(qs.v_data[b * 32u + j]));
                        }
                    }
                }
                if (kv_type == MK_HYBRID_KV_F16) {
                    k_bufs[qi].resize(total * 2u);
                    v_bufs[qi].resize(total * 2u);
                    for (size_t i = 0; i < total; ++i) {
                        const uint16_t hk = f32_to_f16_bits(kf[i]);
                        const uint16_t hv = f32_to_f16_bits(vf[i]);
                        k_bufs[qi][i * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                        k_bufs[qi][i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                        v_bufs[qi][i * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                        v_bufs[qi][i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                    }
                } else {
                    const size_t n_blocks = total / 32u;
                    k_bufs[qi].resize(n_blocks * 34u);
                    v_bufs[qi].resize(n_blocks * 34u);
                    auto enc32 = [](const float* src, uint8_t* dst) {
                        float amax = 0.0f;
                        for (size_t j = 0; j < 32u; ++j) amax = std::fmax(amax, std::fabs(src[j]));
                        const uint16_t sh = f32_to_f16_bits(amax / 127.0f);
                        dst[0] = static_cast<uint8_t>(sh & 0xFFu);
                        dst[1] = static_cast<uint8_t>(sh >> 8);
                        const float sf = f16_bits_to_f32(sh);
                        for (size_t j = 0; j < 32u; ++j) {
                            int q = 0;
                            if (sf > 0.0f) {
                                const long r = std::lrintf(src[j] / sf);
                                q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                            }
                            dst[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                        }
                    };
                    for (size_t b = 0; b < n_blocks; ++b) {
                        enc32(&kf[b * 32u], &k_bufs[qi][b * 34u]);
                        enc32(&vf[b * 32u], &v_bufs[qi][b * 34u]);
                    }
                }
            }

            mk_mhsp_layer_t lr{};
            lr.row.layer_id = qs.layer_id;
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
            lr.row.presence = MK_MHSP_PRESENCE_KV;
            lr.k_bytes = k_bufs[qi].data();
            lr.v_bytes = v_bufs[qi].data();
            lr.kv_bytes_len = k_bufs[qi].size();
            if (geom.idx_hd > 0) {
                lr.row.presence |= MK_MHSP_PRESENCE_INDEXER;
                const uint32_t n_complete = n_pos / block;
                lr.row.pool_stride = block;
                lr.row.n_pool = n_complete;
                pool_f32_bufs[qi].resize(qs.pooled_keys_f16.size());
                for (size_t i = 0; i < qs.pooled_keys_f16.size(); ++i) {
                    pool_f32_bufs[qi][i] = f16_bits_to_f32(qs.pooled_keys_f16[i]);
                }
                lr.indexer_pooled_keys = pool_f32_bufs[qi].empty() ? nullptr : pool_f32_bufs[qi].data();
                lr.indexer_pooled_len = pool_f32_bufs[qi].size();
                if (qs.indexer_ring.size() == static_cast<size_t>(kQwen4IdxRingLen) * geom.idx_hd) {
                    ring_bufs[qi] = qs.indexer_ring;
                } else {
                    ring_bufs[qi].assign(static_cast<size_t>(kQwen4IdxRingLen) * geom.idx_hd, 0.0f);
                }
                lr.indexer_ring = ring_bufs[qi].data();
                lr.indexer_ring_len = ring_bufs[qi].size();
            } else {
                lr.row.pool_stride = 1u;
                lr.row.n_pool = n_pos;
            }
            rows.push_back(lr);
            ++qi;
        } else {
            if (gi >= state.gdn_layers.size()) {
                err = "missing GDN layer during MHSP export";
                return Status::InvalidRequest;
            }
            const auto& gs = state.gdn_layers[gi++];
            mk_mhsp_layer_t lr{};
            lr.row.layer_id = gs.layer_id;
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
            lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            lr.gdn_state = const_cast<float*>(gs.ssm_state.data());
            lr.gdn_state_len = gs.ssm_state.size();
            lr.gdn_conv_state = const_cast<float*>(gs.conv_state.data());
            lr.gdn_conv_len = gs.conv_state.size();
            rows.push_back(lr);
        }
    }

    if (state.has_mtp_layer && !state.mtp_k_bytes.empty()) {
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(geom.n_layers);
        lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        lr.row.presence = MK_MHSP_PRESENCE_KV;
        lr.row.pool_stride = 1u;
        lr.row.n_pool = n_pos;
        lr.k_bytes = const_cast<uint8_t*>(state.mtp_k_bytes.data());
        lr.v_bytes = const_cast<uint8_t*>(state.mtp_v_bytes.data());
        lr.kv_bytes_len = state.mtp_k_bytes.size();
        rows.push_back(lr);
    }

    std::vector<float> last_h = state.mtp_h;
    if (last_h.empty()) last_h.assign(static_cast<size_t>(geom.hc) * geom.hidden, 0.0f);

    mp.layers = rows.data();
    mp.n_layer_rows = rows.size();
    mp.ple_conv = state.ple_hist.empty() ? nullptr : const_cast<float*>(state.ple_hist.data());
    mp.ple_conv_len = state.ple_hist.size();
    mp.tok_hist = const_cast<int32_t*>(state.tok_hist.data());
    mp.tok_hist_len = state.tok_hist.size();
    mp.last_h_nextn = last_h.data();
    mp.last_h_nextn_len = last_h.size();

    MkBufGuard encoded;
    size_t encoded_len = 0;
    const mk_status_t est = mk_mhsp_encode(&mp, rquant, &encoded.ptr, &encoded_len);
    if (est != MK_OK) {
        err = std::string("mk_mhsp_encode failed: ") + mk_status_str(est);
        return map_mk_status(est);
    }
    out_mhsp.assign(encoded.ptr, encoded.ptr + encoded_len);
    return Status::Ok;
}

}  // namespace tintero::mongrelkv
