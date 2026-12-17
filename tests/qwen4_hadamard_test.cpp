// Host checks of the prism.hadamard plan. Without arguments: the metadata checks. With the
// directory written by qwen4_hadamard_reference.py: the plan of each GGUF against NumPy.

#include "../src/qwen4/hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

using namespace qwen4;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    ++failures;
}

HadamardMeta valid_meta() {
    HadamardMeta meta;
    meta.present = true;
    meta.version = 1;
    meta.block_size = 1024;
    meta.transform = "normalized-sylvester-walsh-hadamard";
    meta.axis = "input-last-dimension";
    meta.sign_mode = "explicit-post";
    meta.weight_names = {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.12.ffn_down.weight", "output.weight"};
    meta.weight_widths = {2048, 6144, 1024, 2048};
    meta.sign_widths = {1024, 2048, 6144};
    meta.sign_values.assign(1024 + 2048 + 6144, 1);
    meta.sign_values[1024 + 33] = -1;
    meta.gdn_v_grouped = true;
    meta.gdn_value_heads = 48;
    meta.gdn_key_heads = 16;
    return meta;
}

void rejects(const char* what, const std::function<void(HadamardMeta&)>& edit, const char* message) {
    HadamardMeta meta = valid_meta();
    edit(meta);
    try {
        HadamardPlan plan(meta);
    } catch (const std::runtime_error& error) {
        if (!std::strstr(error.what(), message)) {
            std::printf("FAIL %s: unexpected message '%s'\n", what, error.what());
            ++failures;
        }
        return;
    }
    std::printf("FAIL %s: accepted\n", what);
    ++failures;
}

void check_metadata() {
    expect(HadamardPlan().empty() && HadamardPlan(HadamardMeta{}).empty(), "a model without prism.hadamard has an empty plan");

    const HadamardPlan plan(valid_meta());
    expect(plan.size() == 4 && plan.rotated("output.weight") && !plan.rotated("blk.0.ssm_alpha.weight"), "rotated weights");
    const HadamardTransform* qkv = plan.find("blk.0.attn_qkv.weight");
    expect(qkv && qkv->width == 2048 && qkv->signs == HadamardSigns::After && qkv->sign_offset == 1024 && !qkv->permuted(),
           "attn_qkv transform");
    const HadamardTransform* out = plan.find("blk.0.ssm_out.weight");
    expect(out && out->sign_offset == 3072 && out->perm_hd == 128 && out->perm_nk == 16 && out->perm_rep == 3, "ssm_out transform");
    // Grouped head r + 3k reads tiled head k + 16r.
    expect(out && out->source(5) == 5 && out->source(128 + 5) == 16 * 128 + 5 && out->source(3 * 128) == 128 &&
               out->source(6143) == 6143, "ssm_out permutation");
    const std::vector<uint32_t> words = plan.sign_words();
    expect(words.size() == 288 && words[33] == 2 && std::count(words.begin(), words.end(), 0u) == 287, "sign words");

    HadamardMeta meta = valid_meta();
    meta.sign_mode = "explicit";
    expect(HadamardPlan(meta).find("output.weight")->signs == HadamardSigns::Before, "explicit signs go before");
    meta.sign_mode = "identity";
    meta.sign_widths.clear();
    meta.sign_values.clear();
    expect(HadamardPlan(meta).find("output.weight")->signs == HadamardSigns::None && HadamardPlan(meta).signs().empty(),
           "identity has no signs");
    meta = valid_meta();
    meta.gdn_v_grouped = false;
    expect(!HadamardPlan(meta).find("blk.0.ssm_out.weight")->permuted(), "no permutation without gdn_v_grouped");

    rejects("version", [](HadamardMeta& m) { m.version = 3; }, "unsupported version 3");
    rejects("version 2", [](HadamardMeta& m) { m.version = 2; }, "tied output");
    rejects("tied output", [](HadamardMeta& m) { m.tied_output = true; }, "tied output");
    rejects("tied output alone", [](HadamardMeta& m) { m.present = false; m.tied_output = true; }, "tied_output without version");
    rejects("inverse", [](HadamardMeta& m) { m.inverse_weight_names = {"token_embd.weight"}; }, "inverse_weight_names");
    rejects("block size", [](HadamardMeta& m) { m.block_size = 512; }, "unsupported block_size 512");
    rejects("transform", [](HadamardMeta& m) { m.transform = "dct"; }, "unsupported transform 'dct'");
    rejects("axis", [](HadamardMeta& m) { m.axis = "output"; }, "unsupported axis 'output'");
    rejects("sign mode", [](HadamardMeta& m) { m.sign_mode = "random"; }, "unsupported sign_mode 'random'");
    rejects("no weights", [](HadamardMeta& m) { m.weight_names.clear(); m.weight_widths.clear(); }, "weight_names is empty");
    rejects("no widths", [](HadamardMeta& m) { m.sign_widths.clear(); }, "sign_widths is empty");
    rejects("width not a block multiple", [](HadamardMeta& m) { m.sign_widths[0] = 1000; }, "invalid sign width 1000");
    rejects("width past the values", [](HadamardMeta& m) { m.sign_widths[2] = 8192; }, "invalid sign width 8192");
    rejects("duplicate width", [](HadamardMeta& m) { m.sign_widths = {1024, 1024}; }, "duplicate sign width 1024");
    rejects("extra values", [](HadamardMeta& m) { m.sign_values.push_back(1); }, "sign_values has 9217 entries");
    rejects("sign value", [](HadamardMeta& m) { m.sign_values[7] = 0; }, "sign value 0 is not +1 or -1");
    rejects("kind", [](HadamardMeta& m) { m.weight_names[0] = "blk.0.ssm_alpha.weight"; }, "that can be folded");
    rejects("name", [](HadamardMeta& m) { m.weight_names[0] = "blk.x.attn_q.weight"; }, "that can be folded");
    rejects("missing tensor", [](HadamardMeta& m) { m.weight_widths[0] = -1; }, "weight not found: blk.0.attn_qkv.weight");
    rejects("input width", [](HadamardMeta& m) { m.weight_widths[0] = 1536; }, "does not divide input dimension 1536");
    rejects("no signs for width", [](HadamardMeta& m) { m.weight_widths[0] = 4096; }, "no sign vector for width 4096");
    rejects("duplicate weight", [](HadamardMeta& m) { m.weight_names[3] = m.weight_names[0]; }, "duplicate weight");
    rejects("GDN heads", [](HadamardMeta& m) { m.gdn_key_heads = 5; }, "bad GDN head geometry");
    rejects("GDN width", [](HadamardMeta& m) { m.gdn_value_heads = 80; m.gdn_key_heads = 16; }, "bad GDN head geometry");
}

std::vector<float> tensor(const strata::GgufFile& file, const std::string& name, size_t expected) {
    const strata::TensorInfo* info = file.find(name);
    if (!info || info->type != 0) throw std::runtime_error("missing F32 tensor " + name);
    size_t count = 1;
    for (const uint64_t d : info->shape) count *= d;
    if (expected && count != expected) throw std::runtime_error("unexpected size of " + name);
    std::vector<float> out(count);
    std::memcpy(out.data(), file.tensor_data(*info), count * sizeof(float));
    return out;
}

void check_reference(const std::string& dir, const char* sign_mode, HadamardSigns signs) {
    const strata::GgufFile file(dir + "/hadamard-" + sign_mode + ".gguf");
    const HadamardPlan plan(file);
    expect(plan.size() == 4, "four folded weights");
    for (const auto& [name, t] : plan.transforms()) {
        expect(t.signs == signs, "sign mode");
        expect(t.permuted() == (name.find(".ssm_out.") != std::string::npos), "only ssm_out is permuted");
        const std::vector<float> x = tensor(file, "test." + name + ".x", 0);
        const size_t rows = x.size() / t.width;
        const std::vector<float> want = tensor(file, "test." + name + ".rotated", x.size());
        const std::vector<float> folded = tensor(file, name, 0);
        const size_t out = folded.size() / t.width;
        const std::vector<float> product = tensor(file, "test." + name + ".product", out * rows);
        std::vector<float> got(x.size());
        plan.apply(t, x.data(), got.data(), rows);
        double rotation_error = 0, product_error = 0;
        for (size_t i = 0; i < got.size(); ++i) rotation_error = std::max(rotation_error, std::fabs(double(got[i]) - want[i]));
        // W·x = W_f·T(x): the weight before folding only exists in the NumPy product.
        for (size_t row = 0; row < rows; ++row)
            for (size_t o = 0; o < out; ++o) {
                double sum = 0;
                for (int i = 0; i < t.width; ++i) sum += double(folded[o * t.width + i]) * got[row * t.width + i];
                product_error = std::max(product_error, std::fabs(sum - product[row * out + o]));
            }
        std::printf("%-13s %-25s width %5d  |T - numpy| %.2e  |W_f·T(x) - W·x| %.2e\n", sign_mode, name.c_str(), t.width,
                    rotation_error, product_error);
        expect(rotation_error < 2e-5, "T(x) matches NumPy");
        expect(product_error < 2e-3, "W·x = W_f·T(x)");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        check_metadata();
        if (argc > 1) {
            check_reference(argv[1], "identity", HadamardSigns::None);
            check_reference(argv[1], "explicit", HadamardSigns::Before);
            check_reference(argv[1], "explicit-post", HadamardSigns::After);
        }
    } catch (const std::exception& error) {
        std::printf("FAIL %s\n", error.what());
        return 1;
    }
    if (!failures) std::printf("ok\n");
    return failures != 0;
}
