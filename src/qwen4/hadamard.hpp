#pragma once

// prism.hadamard: weights folded with a block Walsh-Hadamard rotation.
//
// A folded weight W_f replaces W, and the matmul input x is transformed so that W·x = W_f·T(x).
// Along the last dimension of x (the input features of W), in blocks of `block` elements:
//
//   H               normalized Sylvester Walsh-Hadamard, H[r][c] = (-1)^popcount(r & c) / sqrt(block).
//                   H is symmetric and H·H = I. Block b covers features [b·block, (b + 1)·block).
//   D               diagonal of +1/-1, one vector per input width (sign_widths, sign_values).
//
//   identity        W_f = W·H      T(x) = H·x
//   explicit        W_f = W·D·H    T(x) = H·(D·x)
//   explicit-post   W_f = W·H·D    T(x) = D·(H·x)
//
// gdn_v_grouped: the fold of blk.N.ssm_out.weight used the value heads of the gated delta net
// in grouped order, and the runtime produces them in tiled order. With hd = width / value_heads,
// nk = key_heads and rep = value_heads / key_heads, and for d < hd, k < nk, r < rep:
//
//   tiled feature    d + hd·(k + nk·r)     value head k + nk·r
//   grouped feature  d + hd·(r + rep·k)    value head r + rep·k
//
// The input is permuted first, p[d + hd·(r + rep·k)] = x[d + hd·(k + nk·r)], and T applies to p.
// Only ssm_out inputs are permuted.
//
// This header is host code: the metadata, its checks and a reference transform. The GPU kernels
// are in hadamard.cuh.

#include "../ik2/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// HadamardTransform is also read inside kernels, where nvcc only calls functions marked for the device.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define QWEN4_HADAMARD_DEVICE __host__ __device__
#else
#define QWEN4_HADAMARD_DEVICE
#endif

namespace qwen4 {

constexpr int hadamard_block = 1024;

enum class HadamardSigns : int {
    None,   // identity
    Before, // explicit
    After,  // explicit-post
};

// The input transform of one folded weight. Plain data, also passed to the kernels.
struct HadamardTransform {
    int width = 0;       // input features of the weight, a multiple of hadamard_block
    HadamardSigns signs = HadamardSigns::None;
    int sign_offset = 0; // first element of this width's vector in HadamardPlan::signs()
    // rep > 1: permute tiled to grouped value heads first.
    int perm_hd = 0, perm_nk = 0, perm_rep = 1;

    QWEN4_HADAMARD_DEVICE constexpr bool permuted() const { return perm_rep > 1; }
    // The input feature that position `col` of the permuted vector reads.
    QWEN4_HADAMARD_DEVICE constexpr int source(int col) const {
        if (!permuted()) return col;
        const int d = col % perm_hd, head = col / perm_hd;
        return d + perm_hd * (head / perm_rep + perm_nk * (head % perm_rep));
    }
};

// The prism.hadamard.* metadata as stored, before any check.
struct HadamardMeta {
    bool present = false; // prism.hadamard.version exists
    int64_t version = 0;
    bool tied_output = false;
    int64_t block_size = 0;
    std::string transform, axis, sign_mode;
    std::vector<std::string> weight_names;
    std::vector<int64_t> weight_widths; // first dimension of each weight, -1 if the tensor is missing
    std::vector<std::string> inverse_weight_names;
    std::vector<int64_t> sign_widths, sign_values;
    bool gdn_v_grouped = false;
    int64_t gdn_value_heads = 0, gdn_key_heads = 0; // <arch>.ssm.time_step_rank, <arch>.ssm.group_count
};

namespace hadamard_detail {

inline const strata::MetaValue& required(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue* value = file.get(key);
    if (!value) throw std::runtime_error("prism.hadamard: missing metadata " + key);
    return *value;
}

inline int64_t integer(const strata::MetaValue& value, const std::string& key) {
    using M = strata::MetaType;
    if (!value.is_num() || value.type == M::F32 || value.type == M::F64)
        throw std::runtime_error("prism.hadamard: " + key + " is not an integer");
    return int64_t(value.u);
}

inline std::string string(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue& value = required(file, key);
    if (value.type != strata::MetaType::STRING) throw std::runtime_error("prism.hadamard: " + key + " is not a string");
    return value.s;
}

inline bool boolean(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue* value = file.get(key);
    if (!value) return false;
    if (value->type != strata::MetaType::BOOL) throw std::runtime_error("prism.hadamard: " + key + " is not a bool");
    return value->u != 0;
}

inline strata::MetaValue array(const strata::GgufFile& file, const std::string& key, bool strings) {
    strata::MetaValue full;
    if (!file.get_full(key, full)) throw std::runtime_error("prism.hadamard: missing metadata " + key);
    if (full.type != strata::MetaType::ARRAY || (full.elem == strata::MetaType::STRING) != strings)
        throw std::runtime_error("prism.hadamard: " + key + " is not an array of " + (strings ? "strings" : "integers"));
    return full;
}

inline std::vector<std::string> strings(const strata::GgufFile& file, const std::string& key) {
    std::vector<std::string> out;
    for (auto& item : array(file, key, true).items) out.push_back(std::move(item.s));
    return out;
}

inline std::vector<int64_t> integers(const strata::GgufFile& file, const std::string& key) {
    std::vector<int64_t> out;
    for (const auto& item : array(file, key, false).items) out.push_back(integer(item, key));
    return out;
}

// The kinds of blk.N.<kind>.weight (and output.weight) that the reference accepts as folded.
inline bool foldable(std::string_view name) {
    static constexpr std::string_view kinds[] = {
        "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
        "ffn_gate", "ffn_up", "ffn_down",
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
        "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
        "ssm_out", "shortconv.in_proj", "shortconv.out_proj",
    };
    if (name == "output.weight") return true;
    if (name.substr(0, 4) != "blk.") return false;
    size_t pos = 4;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') ++pos;
    if (pos == 4 || pos >= name.size() || name[pos] != '.') return false;
    name.remove_prefix(pos + 1);
    if (name.size() < 7 || name.substr(name.size() - 7) != ".weight") return false;
    name.remove_suffix(7);
    for (std::string_view kind : kinds)
        if (name == kind) return true;
    return false;
}

} // namespace hadamard_detail

inline HadamardMeta read_hadamard_meta(const strata::GgufFile& file) {
    using namespace hadamard_detail;
    const std::string p = "prism.hadamard.";
    HadamardMeta meta;
    meta.tied_output = boolean(file, p + "tied_output");
    const strata::MetaValue* version = file.get(p + "version");
    if (!version) return meta;
    meta.present = true;
    meta.version = integer(*version, p + "version");
    meta.block_size = integer(required(file, p + "block_size"), p + "block_size");
    meta.transform = string(file, p + "transform");
    meta.axis = string(file, p + "axis");
    meta.sign_mode = string(file, p + "sign_mode");
    meta.weight_names = strings(file, p + "weight_names");
    for (const std::string& name : meta.weight_names) {
        const strata::TensorInfo* tensor = file.find(name);
        meta.weight_widths.push_back(tensor ? int64_t(tensor->shape[0]) : -1);
    }
    if (file.get(p + "inverse_weight_names")) meta.inverse_weight_names = strings(file, p + "inverse_weight_names");
    if (file.get(p + "sign_widths")) meta.sign_widths = integers(file, p + "sign_widths");
    if (file.get(p + "sign_values")) meta.sign_values = integers(file, p + "sign_values");
    meta.gdn_v_grouped = boolean(file, p + "gdn_v_grouped");
    if (meta.gdn_v_grouped) {
        const std::string arch = string(file, "general.architecture");
        meta.gdn_value_heads = integer(required(file, arch + ".ssm.time_step_rank"), arch + ".ssm.time_step_rank");
        meta.gdn_key_heads = integer(required(file, arch + ".ssm.group_count"), arch + ".ssm.group_count");
    }
    return meta;
}

class HadamardPlan {
public:
    // No folded weights.
    HadamardPlan() = default;

    // Throws std::runtime_error naming the first metadata entry that is invalid or unsupported.
    explicit HadamardPlan(const HadamardMeta& meta) {
        const auto fail = [](const std::string& what) { throw std::runtime_error("prism.hadamard: " + what); };
        if (!meta.present) {
            if (meta.tied_output) fail("tied_output without version");
            return;
        }
        if (meta.version == 2 || meta.tied_output) fail("version 2 (tied output) is not supported");
        if (meta.version != 1) fail("unsupported version " + std::to_string(meta.version));
        if (!meta.inverse_weight_names.empty()) fail("inverse_weight_names (latent lookup tables) is not supported");
        if (meta.block_size != hadamard_block)
            fail("unsupported block_size " + std::to_string(meta.block_size) + ", expected " + std::to_string(hadamard_block));
        if (meta.transform != "normalized-sylvester-walsh-hadamard") fail("unsupported transform '" + meta.transform + "'");
        if (meta.axis != "input-last-dimension") fail("unsupported axis '" + meta.axis + "'");
        HadamardSigns signs = HadamardSigns::None;
        if (meta.sign_mode == "explicit") signs = HadamardSigns::Before;
        else if (meta.sign_mode == "explicit-post") signs = HadamardSigns::After;
        else if (meta.sign_mode != "identity") fail("unsupported sign_mode '" + meta.sign_mode + "'");
        if (meta.weight_names.empty()) fail("weight_names is empty");
        if (meta.weight_widths.size() != meta.weight_names.size()) fail("weight_widths does not match weight_names");

        std::unordered_map<int64_t, int> sign_offsets;
        if (signs != HadamardSigns::None) {
            // Explicit signs without a table would act as identity and change the model.
            if (meta.sign_widths.empty()) fail("sign_mode is " + meta.sign_mode + " but sign_widths is empty");
            size_t offset = 0;
            for (const int64_t width : meta.sign_widths) {
                if (width <= 0 || width % hadamard_block != 0 || width > int64_t(meta.sign_values.size() - offset))
                    fail("invalid sign width " + std::to_string(width));
                if (!sign_offsets.emplace(width, int(offset)).second) fail("duplicate sign width " + std::to_string(width));
                offset += size_t(width);
            }
            if (offset != meta.sign_values.size())
                fail("sign_values has " + std::to_string(meta.sign_values.size()) + " entries, sign_widths add up to " +
                     std::to_string(offset));
            signs_.reserve(meta.sign_values.size());
            for (const int64_t value : meta.sign_values) {
                if (value != 1 && value != -1) fail("sign value " + std::to_string(value) + " is not +1 or -1");
                signs_.push_back(int8_t(value));
            }
        }

        for (size_t i = 0; i < meta.weight_names.size(); ++i) {
            const std::string& name = meta.weight_names[i];
            const int64_t width = meta.weight_widths[i];
            if (!hadamard_detail::foldable(name)) fail("weight '" + name + "' is not a matmul weight that can be folded");
            if (width < 0) fail("weight not found: " + name);
            if (width == 0 || width % hadamard_block != 0 || width > INT32_MAX)
                fail("block size " + std::to_string(hadamard_block) + " does not divide input dimension " +
                     std::to_string(width) + " of " + name);
            HadamardTransform t;
            t.width = int(width);
            t.signs = signs;
            if (signs != HadamardSigns::None) {
                const auto it = sign_offsets.find(width);
                if (it == sign_offsets.end()) fail("no sign vector for width " + std::to_string(width) + " (" + name + ")");
                t.sign_offset = it->second;
            }
            if (meta.gdn_v_grouped && name.find(".ssm_out.") != std::string::npos) {
                const int64_t nv = meta.gdn_value_heads, nk = meta.gdn_key_heads;
                if (nk <= 0 || nv <= 0 || nv % nk != 0 || width % nv != 0)
                    fail("bad GDN head geometry for " + name + ": width " + std::to_string(width) + ", " +
                         std::to_string(nv) + " value heads, " + std::to_string(nk) + " key heads");
                t.perm_hd = int(width / nv);
                t.perm_nk = int(nk);
                t.perm_rep = int(nv / nk);
            }
            if (!transforms_.emplace(name, t).second) fail("duplicate weight " + name);
        }
    }

    explicit HadamardPlan(const strata::GgufFile& file) : HadamardPlan(read_hadamard_meta(file)) {}

    bool empty() const { return transforms_.empty(); }
    size_t size() const { return transforms_.size(); }
    const std::unordered_map<std::string, HadamardTransform>& transforms() const { return transforms_; }

    // The transform of the input of `weight`, or nullptr if the weight is stored unrotated.
    const HadamardTransform* find(const std::string& weight) const {
        const auto it = transforms_.find(weight);
        return it == transforms_.end() ? nullptr : &it->second;
    }
    bool rotated(const std::string& weight) const { return find(weight) != nullptr; }

    // Every sign vector, +1 or -1 per input feature. Index with HadamardTransform::sign_offset.
    const std::vector<int8_t>& signs() const { return signs_; }
    // The same table for the kernels: bit i of word i / 32 is set where the sign is -1.
    std::vector<uint32_t> sign_words() const {
        std::vector<uint32_t> words(signs_.size() / 32);
        for (size_t i = 0; i < signs_.size(); ++i)
            if (signs_[i] < 0) words[i / 32] |= 1u << (i % 32);
        return words;
    }

    // Host reference of T on `rows` vectors of t.width features. src and dst must not overlap.
    void apply(const HadamardTransform& t, const float* src, float* dst, size_t rows) const {
        const float scale = 1.0f / std::sqrt(float(hadamard_block));
        const int8_t* sign = signs_.data() + t.sign_offset;
        for (size_t row = 0; row < rows; ++row, src += t.width, dst += t.width) {
            for (int i = 0; i < t.width; ++i) {
                dst[i] = src[t.source(i)];
                if (t.signs == HadamardSigns::Before) dst[i] *= float(sign[i]);
            }
            for (int base = 0; base < t.width; base += hadamard_block) {
                float* v = dst + base;
                for (int step = 1; step < hadamard_block; step *= 2)
                    for (int i = 0; i < hadamard_block; i += 2 * step)
                        for (int j = i; j < i + step; ++j) {
                            const float a = v[j], b = v[j + step];
                            v[j] = a + b;
                            v[j + step] = a - b;
                        }
            }
            for (int i = 0; i < t.width; ++i) {
                dst[i] *= scale;
                if (t.signs == HadamardSigns::After) dst[i] *= float(sign[i]);
            }
        }
    }

private:
    std::unordered_map<std::string, HadamardTransform> transforms_;
    std::vector<int8_t> signs_;
};

} // namespace qwen4
