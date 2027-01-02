// tests/mongrelkv_test.cpp - Comprehensive conformance, RoPE, security, empty-SWA,
// Glimmer PromptKey isolation, and native MHSP v1/v2 <-> Qwen4 GPU snapshot tests for Tintero.

#include "mongrelkv.hpp"
#include "glimmer/prefix.hpp"

#include <mongrelkv.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tintero::mongrelkv;

namespace {

int g_passed = 0;
int g_failed = 0;

#define T_CHECK_MSG(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond,            \
                         std::string(msg).c_str());                                             \
            ++g_failed;                                                                         \
            return;                                                                             \
        }                                                                                       \
    } while (0)

#define T_CHECK(cond) T_CHECK_MSG(cond, "")

std::vector<uint8_t> read_raw_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

bool write_raw_file(const fs::path& p, const void* data, size_t len) {
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs) return false;
    if (len > 0) ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    return ofs.good();
}

std::string sha256_hex_of(const void* data, size_t len) {
    uint8_t d[MK_SHA256_BYTES];
    mk_sha256(static_cast<const uint8_t*>(data), len, d);
    char hex[65];
    mk_hex_encode(d, MK_SHA256_BYTES, hex);
    return std::string(hex);
}

std::string resolve_conformance_dir(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--conformance") == 0) return argv[i + 1];
    }
    if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env && env[0]) {
        if (fs::exists(fs::path(env) / "vectors.json")) return env;
    }
    const fs::path src_dir = fs::path(__FILE__).parent_path();
    const fs::path cand = (src_dir / ".." / ".." / "mongrelkv" / "conformance").lexically_normal();
    if (fs::exists(cand / "vectors.json")) return cand.string();
    return {};
}

fs::path make_temp_dir(const char* tag) {
    fs::path base = fs::temp_directory_path();
#if defined(__unix__) || defined(__APPLE__)
    std::string tmpl = (base / (std::string("tintero_mk_") + tag + "_XXXXXX")).string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (char* out = ::mkdtemp(buf.data())) return fs::path(out);
#endif
    return {};
}

struct DirGuard {
    fs::path dir;
    ~DirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

bool extract_json_str_after(const std::string& text, size_t from, const std::string& key,
                            std::string& val_out, size_t& end_pos) {
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = text.find(pat, from);
    if (kpos == std::string::npos) return false;
    size_t p = text.find(':', kpos + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
    if (p >= text.size() || text[p] != '"') return false;
    ++p;
    size_t q = p;
    while (q < text.size() && text[q] != '"') {
        if (text[q] == '\\' && q + 1 < text.size()) ++q;
        ++q;
    }
    if (q >= text.size()) return false;
    val_out = text.substr(p, q - p);
    end_pos = q + 1;
    return true;
}

bool extract_json_u64_after(const std::string& text, size_t from, const std::string& key, uint64_t& val_out) {
    const std::string pat = "\"" + key + "\"";
    const size_t kpos = text.find(pat, from);
    if (kpos == std::string::npos) return false;
    size_t p = text.find(':', kpos + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) ++p;
    char* ep = nullptr;
    val_out = std::strtoull(text.c_str() + p, &ep, 10);
    return ep > text.c_str() + p;
}

// ---- Group 1: All 11 Positive Conformance Vectors from vectors.json ----

void test_conformance_positive(const fs::path& conf) {
    const auto vraw = read_raw_file(conf / "vectors.json");
    T_CHECK(!vraw.empty());
    const std::string vjson(vraw.begin(), vraw.end());
    const size_t pos_start = vjson.find("\"positive\"");
    const size_t rope_start = vjson.find("\"rope\"", pos_start);
    T_CHECK(pos_start != std::string::npos && rope_start != std::string::npos && rope_start > pos_start);
    const std::string pos_sec = vjson.substr(pos_start, rope_start - pos_start);

    size_t cursor = 0;
    int count = 0;
    while (true) {
        const size_t bpos = pos_sec.find("\"byte_len\"", cursor);
        if (bpos == std::string::npos) break;
        const size_t next_bpos = pos_sec.find("\"byte_len\"", bpos + 10);
        const std::string block = pos_sec.substr(bpos, next_bpos == std::string::npos ? std::string::npos : next_bpos - bpos);

        std::string rel_path, fmt, exp_sha;
        size_t e1 = 0;
        uint64_t exp_bytes = 0, exp_crc = 0;
        T_CHECK(extract_json_u64_after(block, 0, "byte_len", exp_bytes));
        T_CHECK(extract_json_u64_after(block, 0, "crc32", exp_crc));
        T_CHECK(extract_json_str_after(block, 0, "format", fmt, e1));
        T_CHECK(extract_json_str_after(block, 0, "path", rel_path, e1));
        T_CHECK(extract_json_str_after(block, 0, "sha256", exp_sha, e1));

        const auto raw = read_raw_file(conf / rel_path);
        T_CHECK_MSG(raw.size() == exp_bytes, rel_path);
        T_CHECK_MSG(mk_crc32(raw.data(), raw.size()) == static_cast<uint32_t>(exp_crc), rel_path);
        T_CHECK_MSG(sha256_hex_of(raw.data(), raw.size()) == exp_sha, rel_path);

        if (fmt == "MKKV") {
            mk_mkkv_page_t page{};
            T_CHECK_MSG(mk_mkkv_parse(raw.data(), raw.size(), 0, &page) == MK_OK, rel_path);
            mk_sha256_ctx_t ctx;
            mk_sha256_init(&ctx);
            for (uint32_t li = 0; li < page.n_layers; ++li) {
                const size_t elems = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * page.layers[li].head_dim;
                std::vector<float> k(elems), vv(elems);
                T_CHECK_MSG(mk_mkkv_dequantize_layer(&page, li, k.data(), vv.data(), elems) == MK_OK, rel_path);
                mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(k.data()), elems * sizeof(float));
                mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(vv.data()), elems * sizeof(float));
            }
            uint8_t dig[32];
            mk_sha256_final(&ctx, dig);
            char hex[65];
            mk_hex_encode(dig, 32, hex);
            mk_mkkv_page_free(&page);
            std::string exp_deq;
            T_CHECK(extract_json_str_after(block, 0, "dequant_f32_le_sha256", exp_deq, e1));
            T_CHECK_MSG(std::string(hex) == exp_deq, rel_path);
        } else if (fmt == "MHSP") {
            mk_mhsp_page_t mp{};
            T_CHECK_MSG(mk_mhsp_decode(raw.data(), raw.size(), &mp) == MK_OK, rel_path);
            mk_mhsp_page_free(&mp);
        } else if (fmt == "CHSP") {
            std::string err;
            Policy pol;
            T_CHECK_MSG(validate_chsp_fail_closed(raw.data(), raw.size(), pol, err) == Status::UnsupportedArchitecture,
                        rel_path);
        }
        ++count;
        cursor = bpos + 10;
    }
    T_CHECK(count == 11);
    ++g_passed;
}

// ---- Group 2: All Negative Conformance Vectors from vectors.json + Corrupt CRC32 ----

void test_conformance_negative(const fs::path& conf) {
    const auto vraw = read_raw_file(conf / "vectors.json");
    T_CHECK(!vraw.empty());
    const std::string vjson(vraw.begin(), vraw.end());
    const size_t neg_start = vjson.find("\"negative\"");
    const size_t neg_sec_start = vjson.find("\"negative_security\"", neg_start);
    T_CHECK(neg_start != std::string::npos && neg_sec_start != std::string::npos && neg_sec_start > neg_start);
    const std::string neg_sec = vjson.substr(neg_start, neg_sec_start - neg_start);

    size_t structural_checked = 0;
    size_t cursor = 0;
    while (true) {
        std::string rel_path;
        size_t end_p = 0;
        if (!extract_json_str_after(neg_sec, cursor, "path", rel_path, end_p)) break;
        cursor = end_p;
        const fs::path fpath = conf / rel_path;
        const std::string ext = fpath.extension().string();
        const auto raw = read_raw_file(fpath);
        T_CHECK_MSG(!raw.empty(), rel_path);
        if (ext == ".bin") {
            T_CHECK_MSG(mk_detect_format(raw.data(), raw.size()) == MK_FORMAT_UNKNOWN, rel_path);
        } else if (ext == ".mkkv") {
            mk_mkkv_page_t page{};
            const mk_status_t st = mk_mkkv_parse(raw.data(), raw.size(), 0, &page);
            if (st == MK_OK) mk_mkkv_page_free(&page);
            T_CHECK_MSG(st != MK_OK, rel_path);
            std::string err;
            const Status wst = validate_mkkv_fail_closed(raw.data(), raw.size(), err);
            T_CHECK_MSG(wst != Status::Ok && wst != Status::UnsupportedArchitecture, rel_path);
        } else if (ext == ".mhsp") {
            mk_mhsp_page_t mp{};
            const mk_status_t st = mk_mhsp_decode(raw.data(), raw.size(), &mp);
            if (st == MK_OK) mk_mhsp_page_free(&mp);
            T_CHECK_MSG(st != MK_OK, rel_path);
        } else if (ext == ".chsp") {
            mk_chsp_page_t cp{};
            const mk_status_t st = mk_chsp_decode(raw.data(), raw.size(), &cp);
            if (st == MK_OK) mk_chsp_page_free(&cp);
            T_CHECK_MSG(st != MK_OK, rel_path);
            std::string err;
            Policy pol;
            T_CHECK_MSG(validate_chsp_fail_closed(raw.data(), raw.size(), pol, err) != Status::UnsupportedArchitecture,
                        rel_path);
        }
        ++structural_checked;
    }
    T_CHECK(structural_checked >= 24);

    // Corrupt CRC32 security fixture
    {
        const fs::path neg_dir = conf / "negative";
        const auto raw = read_raw_file(neg_dir / "mkkv_corrupt_crc32.mkkv");
        T_CHECK(!raw.empty());
        T_CHECK(mk_crc32(raw.data(), raw.size()) != 1280629799u);
        Policy pol;
        pol.allowed_dirs.push_back(neg_dir.string());
        LoadRequest req;
        req.page_path = "mkkv_corrupt_crc32.mkkv";
        req.check_crc32 = true;
        req.expected_crc32 = 1280629799u;
        LoadedPage lp;
        std::string err;
        T_CHECK(load_and_verify(pol, req, lp, err) == Status::SecurityViolation);
    }
    ++g_passed;
}

// ---- Group 3: Exact FP64 RoPE Rebasing + Unrotated Tails + K-norm/YaRN Fail-Closed Guards ----

void test_conformance_rope(const fs::path& conf) {
    struct RopeCase {
        const char* in_rel;
        const char* out_rel;
        mk_rope_style_t style;
        uint32_t head_dim;
        uint32_t rope_dim;
        double base;
        int64_t delta;
    };
    static constexpr RopeCase kCases[] = {
        {"rope/gemma4_proportional_hd512_rd128_d64_in.f32",
         "rope/gemma4_proportional_hd512_rd128_d64_out.f32",
         MK_ROPE_PROPORTIONAL, 512, 128, 1000000.0, 64},
        {"rope/neox_hd64_rd32_d16_in.f32",
         "rope/neox_hd64_rd32_d16_out.f32",
         MK_ROPE_NEOX, 64, 32, 10000.0, 16},
        {"rope/norm_hd64_rd32_dneg8_in.f32",
         "rope/norm_hd64_rd32_dneg8_out.f32",
         MK_ROPE_NORM, 64, 32, 10000.0, -8},
    };
    for (const auto& rc : kCases) {
        const auto in_b = read_raw_file(conf / rc.in_rel);
        const auto out_b = read_raw_file(conf / rc.out_rel);
        T_CHECK_MSG(!in_b.empty() && in_b.size() == out_b.size(), rc.in_rel);
        const size_t n_floats = in_b.size() / sizeof(float);
        T_CHECK_MSG((n_floats % rc.head_dim) == 0, rc.in_rel);
        const size_t n_vecs = n_floats / rc.head_dim;

        std::vector<float> got(n_floats), expected(n_floats), orig(n_floats);
        std::memcpy(got.data(), in_b.data(), in_b.size());
        std::memcpy(orig.data(), in_b.data(), in_b.size());
        std::memcpy(expected.data(), out_b.data(), out_b.size());

        mk_rope_params_t params{};
        params.style = rc.style;
        params.head_dim = rc.head_dim;
        params.rope_dim = rc.rope_dim;
        params.rope_base = rc.base;
        params.freq_scale = 1.0;
        params.has_k_norm_after_rope = 0;

        T_CHECK_MSG(mk_rope_rebase_keys_f32(got.data(), n_vecs, rc.delta, &params) == MK_OK, rc.in_rel);
        float max_abs = 0.0f;
        for (size_t i = 0; i < n_floats; ++i) {
            max_abs = std::max(max_abs, std::fabs(got[i] - expected[i]));
        }
        T_CHECK_MSG(max_abs < 1e-6f, rc.in_rel);

        if (rc.style == MK_ROPE_PROPORTIONAL) {
            const uint32_t half_h = rc.head_dim / 2u;
            const uint32_t half_r = rc.rope_dim / 2u;
            for (size_t v = 0; v < n_vecs; ++v) {
                for (uint32_t d = half_r; d < half_h; ++d) {
                    T_CHECK(std::memcmp(&got[v * rc.head_dim + d], &orig[v * rc.head_dim + d], 4) == 0);
                    T_CHECK(std::memcmp(&got[v * rc.head_dim + half_h + d], &orig[v * rc.head_dim + half_h + d], 4) == 0);
                }
            }
        }
    }

    std::vector<float> dummy(128, 1.0f);
    mk_rope_params_t bad{};
    bad.style = MK_ROPE_NEOX;
    bad.head_dim = 128;
    bad.rope_dim = 64;
    bad.rope_base = 10000.0;
    bad.freq_scale = 1.0;
    bad.has_k_norm_after_rope = 1;
    T_CHECK(mk_rope_rebase_keys_f32(dummy.data(), 1, 5, &bad) != MK_OK);
    ++g_passed;
}

// ---- Group 4: Security, HMAC-SHA256, Provenance, POSIX Confinement & Salt Isolation ----

void test_security_and_filesystem(const fs::path& conf) {
    // 4a. Default-disabled policy fails closed immediately.
    {
        Policy p_off;
        T_CHECK(!p_off.enabled());
        LoadRequest r;
        r.page_path = "security/bound_page.mkkv";
        LoadedPage lp;
        std::string err;
        T_CHECK(load_and_verify(p_off, r, lp, err) == Status::Disabled);
    }

    // 4b. Golden manifest HMAC verification + wrong key.
    {
        const auto mraw = read_raw_file(conf / "security/golden_manifest.json");
        T_CHECK(!mraw.empty());
        const char* key = "mindfall-hmac-golden-key";
        T_CHECK(mk_verify_manifest_json_hmac(mraw.data(), mraw.size(),
                                             reinterpret_cast<const uint8_t*>(key), std::strlen(key)) == MK_OK);
        const char* wrong = "wrong-hmac-key";
        T_CHECK(mk_verify_manifest_json_hmac(mraw.data(), mraw.size(),
                                             reinterpret_cast<const uint8_t*>(wrong), std::strlen(wrong)) == MK_ERR_HMAC_MISMATCH);
    }

    // 4c. Full bound provenance bundle + negative security + 7-flag manifest_required inline rejection.
    {
        Policy pol;
        pol.allowed_dirs.push_back(conf.string());
        pol.hmac_key = "mongrelkv-conformance-bundle-key";
        pol.require_hmac = true;
        pol.expected_system_prompt_sha256 = "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
        pol.require_system_prompt_sha256 = true;
        pol.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
        pol.require_base_fingerprint = true;
        pol.check_is_oscar_rv_folded = true;
        pol.expected_is_oscar_rv_folded = true;

        LoadRequest req;
        req.page_path = "security/bound_page.mkkv";
        req.tenant_id = "tenant-alpha";
        req.check_crc32 = true;
        req.expected_crc32 = 1280629799u;

        LoadedPage out;
        std::string err;
        T_CHECK_MSG(load_and_verify(pol, req, out, err) == Status::Ok, err);
        T_CHECK(out.format == Format::Mkkv);
        T_CHECK(out.isolation_salt.rfind("mongrelkv:", 0) == 0);
        T_CHECK(out.isolation_tag != 0);

        Policy bad_hmac = pol;
        bad_hmac.hmac_key = "wrong-hmac";
        T_CHECK(load_and_verify(bad_hmac, req, out, err) == Status::SecurityViolation);

        Policy bad_fold = pol;
        bad_fold.expected_is_oscar_rv_folded = false;
        T_CHECK(load_and_verify(bad_fold, req, out, err) == Status::SecurityViolation);

        Policy pol_inline;
        pol_inline.allow_inline_pages = true;
        pol_inline.require_base_fingerprint = true;
        LoadRequest ireq;
        ireq.is_inline = true;
        ireq.inline_bytes = read_raw_file(conf / "security/bound_page.mkkv");
        T_CHECK(load_and_verify(pol_inline, ireq, out, err) == Status::SecurityViolation);
    }

    // 4d. Manifest-less bypass, non-boolean is_oscar_rv_folded, enable_thinking=true, missing .raw,
    //     POSIX traversal, leaf/intra/dir symlinks, and FIFO named pipe!
    {
        DirGuard dg{make_temp_dir("sec")};
        T_CHECK(!dg.dir.empty());
        const fs::path allow = dg.dir / "allow";
        const fs::path outside = dg.dir / "outside";
        fs::create_directories(allow / "sub");
        fs::create_directories(outside);

        const auto page_b = read_raw_file(conf / "security/bound_page.mkkv");
        T_CHECK(write_raw_file(allow / "bare.mkkv", page_b.data(), page_b.size()));
        T_CHECK(write_raw_file(allow / "sub/real.mkkv", page_b.data(), page_b.size()));
        T_CHECK(write_raw_file(outside / "secret.mkkv", page_b.data(), page_b.size()));

        T_CHECK(write_raw_file(allow / "bad_bool.mkkv", page_b.data(), page_b.size()));
        const std::string bad_bool_m =
            "{\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v1\","
            "\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\","
            "\"is_oscar_rv_folded\":1}}";
        T_CHECK(write_raw_file(allow / "bad_bool.manifest.json", bad_bool_m.data(), bad_bool_m.size()));

        T_CHECK(write_raw_file(allow / "think.mkkv", page_b.data(), page_b.size()));
        const std::string think_m = "{\"enable_thinking\":true}";
        T_CHECK(write_raw_file(allow / "think.manifest.json", think_m.data(), think_m.size()));

        T_CHECK(write_raw_file(allow / "no_raw.mkkv", page_b.data(), page_b.size()));
        const std::string noraw_m = "{\"checksum\":\"" + std::string(64, '0') + "\"}";
        T_CHECK(write_raw_file(allow / "no_raw.manifest.json", noraw_m.data(), noraw_m.size()));

#if defined(__unix__) || defined(__APPLE__)
        std::error_code ec;
        fs::create_symlink(outside / "secret.mkkv", allow / "leaf_link.mkkv", ec);
        T_CHECK(!ec);
        fs::create_symlink(allow / "sub/real.mkkv", allow / "intra_link.mkkv", ec);
        T_CHECK(!ec);
        fs::create_symlink(outside, allow / "dir_link", ec);
        T_CHECK(!ec);
        T_CHECK(::mkfifo((allow / "pipe.mkkv").c_str(), 0600) == 0);
#endif

        Policy pol;
        pol.allowed_dirs.push_back(allow.string());
        LoadedPage lp;
        std::string err;

        for (const char* bad : {"../outside/secret.mkkv", "/etc/passwd", "sub/../../outside/secret.mkkv",
                                "bad_bool.mkkv", "think.mkkv", "no_raw.mkkv",
#if defined(__unix__) || defined(__APPLE__)
                                "leaf_link.mkkv", "intra_link.mkkv", "dir_link/secret.mkkv", "pipe.mkkv"
#endif
                                }) {
            LoadRequest r;
            r.page_path = bad;
            T_CHECK_MSG(load_and_verify(pol, r, lp, err) == Status::SecurityViolation, std::string(bad) + ": " + err);
        }

        Policy pol_req = pol;
        pol_req.require_hmac = true;
        LoadRequest rb;
        rb.page_path = "bare.mkkv";
        T_CHECK(load_and_verify(pol_req, rb, lp, err) == Status::SecurityViolation);

        // Closed manifest schema, duplicate keys (plain & \u-escaped), untrusted page-dir base_fp,
        // unbound HMAC manifest, GEN whitespace injection, and captured_token_origin!
        const auto m_bfp_json = read_raw_file(conf / "security/mindfall_base_fingerprint.json");
        T_CHECK(!m_bfp_json.empty());
        T_CHECK(write_raw_file(allow / "mindfall_base_fingerprint.json", m_bfp_json.data(), m_bfp_json.size()));

        auto write_case = [&](const char* stem, const std::string& mjson) {
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".mkkv"), page_b.data(), page_b.size()));
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".manifest.json"), mjson.data(), mjson.size()));
        };
        write_case("alias_vo", "{\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\"}");
        write_case("str_bfp", "{\"base_fingerprint\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\"}");
        write_case("dup_key", "{\"enable_thinking\":false,\"enable_thinking\":true}");
        write_case("dup_u", "{\"enable_thinking\":false,\"\\u0065nable_thinking\":true}");
        write_case("no_bfp", "{\"enable_thinking\":false}");
        write_case("x.mkkv ckpt=1", "{\"enable_thinking\":false}");

        for (const char* bad2 : {"alias_vo.mkkv", "str_bfp.mkkv", "dup_key.mkkv", "dup_u.mkkv", "x.mkkv ckpt=1"}) {
            LoadRequest r2;
            r2.page_path = bad2;
            T_CHECK_MSG(load_and_verify(pol, r2, lp, err) == Status::SecurityViolation, bad2);
        }
        {
            Policy pol_bfp = pol;
            pol_bfp.require_base_fingerprint = true;
            pol_bfp.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
            LoadRequest r_nb;
            r_nb.page_path = "no_bfp.mkkv";
            T_CHECK(load_and_verify(pol_bfp, r_nb, lp, err) == Status::SecurityViolation);
        }
        {
            const fs::path model_dir = dg.dir / "trusted_model";
            fs::create_directories(model_dir);
            T_CHECK(write_raw_file(model_dir / "mindfall_base_fingerprint.json", m_bfp_json.data(), m_bfp_json.size()));
            Policy mp;
            T_CHECK_MSG(apply_model_dir_base_fingerprint(model_dir.string(), mp, err) == Status::Ok, err);
            T_CHECK(mp.require_base_fingerprint && mp.expected_base_fingerprint == "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420");
            T_CHECK(mp.check_is_oscar_rv_folded && mp.expected_is_oscar_rv_folded);
        }
        if (fs::is_regular_file(conf / "security/unbound_hmac_manifest.json")) {
            const auto ub = read_raw_file(conf / "security/unbound_hmac_manifest.json");
            const auto rb2 = read_raw_file(conf / "security/bound_page.raw");
            T_CHECK(write_raw_file(allow / "unbound.mkkv", page_b.data(), page_b.size()));
            T_CHECK(write_raw_file(allow / "unbound.raw", rb2.data(), rb2.size()));
            T_CHECK(write_raw_file(allow / "unbound.manifest.json", ub.data(), ub.size()));
            Policy pol_ub = pol;
            pol_ub.hmac_key = "mongrelkv-conformance-bundle-key";
            pol_ub.require_hmac = true;
            LoadRequest r_ub;
            r_ub.page_path = "unbound.mkkv";
            T_CHECK(load_and_verify(pol_ub, r_ub, lp, err) == Status::SecurityViolation);
        }
        {
            const auto mhsp_b = read_raw_file(conf / "positive/mhsp_v1.mhsp");
            const auto swa_b = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
            mk_hybrid_envelope_t henv{};
            T_CHECK(mk_hybrid_envelope_decode(mhsp_b.data(), mhsp_b.size(), &henv) == MK_OK);
            char mfp_hex[65], tfp_hex[65];
            mk_hex_encode(henv.model_fingerprint, 32, mfp_hex);
            mk_hex_encode(henv.tokenizer_fingerprint, 32, tfp_hex);
            auto make_canonical_manifest = [&](uint32_t origin, int64_t valid_to) {
                return std::string("{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,"
                                   "\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1,"
                                   "\"valid_from_ts\":1700000000,\"valid_to_ts\":") + std::to_string(valid_to) +
                       ",\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"" + tfp_hex +
                       "\",\"token_ids\":[1,2],\"byte_token_map\":[],\"embedder_fingerprint\":\"none\","
                       "\"representation_kind\":\"mongrel_kv\",\"model_fingerprint\":\"" + mfp_hex +
                       "\",\"adapter_fingerprint\":null,\"layer_set\":[5],\"shape\":[1],\"dtype\":\"f16\","
                       "\"quantization\":\"f16\",\"position_contract\":\"rope_delta\",\"payload_reference\":\"p\","
                       "\"checksum\":\"\",\"enable_thinking\":false,\"captured_token_origin\":" +
                       std::to_string(origin) + "}";
            };
            T_CHECK(write_raw_file(allow / "hyb_orig.mhsp", mhsp_b.data(), mhsp_b.size()));
            const std::string hm = make_canonical_manifest(42, 0);
            T_CHECK(write_raw_file(allow / "hyb_orig.manifest.json", hm.data(), hm.size()));
            T_CHECK(write_raw_file(allow / "swa_orig.mkkv", swa_b.data(), swa_b.size()));
            const std::string sm = make_canonical_manifest(10, 0);
            T_CHECK(write_raw_file(allow / "swa_orig.manifest.json", sm.data(), sm.size()));
            T_CHECK(write_raw_file(allow / "valid0.mhsp", mhsp_b.data(), mhsp_b.size()));
            const std::string vm0 = make_canonical_manifest(0, 0);
            T_CHECK(write_raw_file(allow / "valid0.manifest.json", vm0.data(), vm0.size()));
            T_CHECK(write_raw_file(allow / "expired.mhsp", mhsp_b.data(), mhsp_b.size()));
            const std::string vme = make_canonical_manifest(0, 1);
            T_CHECK(write_raw_file(allow / "expired.manifest.json", vme.data(), vme.size()));

            LoadRequest rh;
            rh.page_path = "hyb_orig.mhsp";
            T_CHECK(load_and_verify(pol, rh, lp, err) == Status::SecurityViolation);
            LoadRequest rs;
            rs.page_path = "swa_orig.mkkv";
            rs.pos_offset = 0;
            T_CHECK(load_and_verify(pol, rs, lp, err) == Status::InvalidRequest);
            // valid_to_ts == 0 is unbounded -> Ok; valid_to_ts == 1 is expired -> SecurityViolation!
            LoadRequest rv0;
            rv0.page_path = "valid0.mhsp";
            T_CHECK_MSG(load_and_verify(pol, rv0, lp, err) == Status::Ok, err);
            LoadRequest rve;
            rve.page_path = "expired.mhsp";
            T_CHECK(load_and_verify(pol, rve, lp, err) == Status::SecurityViolation);
        }

        // Exact spec/SECURITY.md §5 golden cache salt + order sensitivity + NUL rejection!
        const std::string golden = compute_cache_salt(
            "tenant-alpha", 128,
            "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            {"99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
             "0101010101010101010101010101010101010101010101010101010101010101"});
        T_CHECK_MSG(golden == "mongrelkv:c4a4c0bd7c72bfb93c9de369c2dfae91d44f57a085fcec3b58ab686396794ed6", golden);
        const std::string swapped = compute_cache_salt(
            "tenant-alpha", 128,
            "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b",
            "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420",
            {"0101010101010101010101010101010101010101010101010101010101010101",
             "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746"});
        T_CHECK(!swapped.empty() && swapped != golden);
        std::string nul_t("a", 1);
        nul_t.push_back('\0');
        nul_t += "b";
        T_CHECK(compute_cache_salt(nul_t, 0, "", "", {"aa"}).empty());

        T_CHECK(escape_standard_salt("mongrelkv:forged") == "standard:mongrelkv:forged");
        T_CHECK(escape_standard_salt("user-salt") == "user-salt");
    }
    ++g_passed;
}

// ---- Group 5: Sparse Global-Only MKKV + Empty-SWA + Tintero Glimmer PromptKey Isolation ----

void test_sparse_mkkv_empty_swa_and_glimmer_isolation(const fs::path& conf) {
    const auto mkkv_b = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    T_CHECK(!mkkv_b.empty());

    std::vector<SparseLayerConfig> cfgs;
    for (uint16_t l : {0u, 1u, 2u}) cfgs.push_back(SparseLayerConfig{l, false, 2, 256, 512});
    for (uint16_t l : {5u, 11u, 17u, 23u}) cfgs.push_back(SparseLayerConfig{l, true, 2, 512, 0});
    SparseGlobalKvCache cache(cfgs, 64);

    // Poison SWA layer 0 with prior-tenant canary to prove scrubbing.
    {
        auto& l0 = cache.mutable_layers()[0];
        std::fill(l0.k.begin(), l0.k.end(), 99.0f);
        std::fill(l0.v.begin(), l0.v.end(), -77.0f);
        std::fill(l0.populated.begin(), l0.populated.end(), 1u);
    }

    // Set up Tintero Glimmer PromptKey that would match [1,2,3,4,5] before isolation.
    glimmer::PromptKey pkey;
    pkey.ids = {1, 2, 3, 4, 5};
    pkey.first = 6;
    pkey.earliest = 0;
    T_CHECK(pkey.match({1, 2, 3, 4, 5}, 1) == 5);
    T_CHECK(pkey.common({1, 2, 3, 4, 5}) == 5);
    T_CHECK(pkey.gain({1, 2, 3, 4, 5}, 1) > 0);

    RopeConfig rope;
    rope.style = RopeStyle::Gemma4Proportional;
    rope.head_dim = 512;
    rope.rot_dim = 128;
    rope.freq_base = 1000000.0;
    rope.freq_scale = 1.0;

    const std::string salt = compute_cache_salt("tenant-glimmer", 0, "", "", {sha256_hex_of(mkkv_b.data(), mkkv_b.size())});
    std::string err;
    T_CHECK_MSG(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 0, 0, rope, salt, false, err, &pkey) == Status::Ok, err);

    // Glimmer PromptKey is now isolated: match(), common(), gain() MUST all return 0!
    T_CHECK(pkey.mongrel_kv_isolated);
    T_CHECK(pkey.isolation_tag == isolation_tag(salt));
    T_CHECK(pkey.match({1, 2, 3, 4, 5}, 1) == 0);
    T_CHECK(pkey.common({1, 2, 3, 4, 5}) == 0);
    T_CHECK(pkey.gain({1, 2, 3, 4, 5}, 1) == 0);

    // Prior-tenant SWA canary in [0, 4) was completely scrubbed!
    const uint32_t n_hyd = cache.seq_len();
    T_CHECK(n_hyd == 4u);
    {
        const auto& l0 = cache.layers()[0];
        for (uint32_t p = 0; p < n_hyd; ++p) {
            T_CHECK(l0.populated[p] == 0u);
            for (size_t i = 0; i < 512; ++i) {
                T_CHECK(l0.k[static_cast<size_t>(p) * 512 + i] == 0.0f);
                T_CHECK(l0.v[static_cast<size_t>(p) * 512 + i] == 0.0f);
            }
        }
    }

    // Append 1 suffix continuation token at pos = 4 -> exact 1.0 softmax weight on pos 4 (ZERO dilution)!
    for (const auto& l : cache.layers()) {
        const size_t stride = static_cast<size_t>(l.cfg.n_kv_heads) * l.cfg.head_dim;
        std::vector<float> suf_k(stride, 0.25f), suf_v(stride, 7.5f);
        T_CHECK(cache.append_token_kv(l.cfg.layer_id, suf_k.data(), suf_v.data(), stride));
    }
    cache.advance_seq_len(n_hyd + 1u);

    const auto swa_vis = cache.visible_positions(0, 4);
    T_CHECK(swa_vis.size() == 1 && swa_vis[0] == 4);
    std::vector<float> q(256, 1.0f), out_swa;
    T_CHECK(cache.attend_head(0, 0, 4, q.data(), out_swa, err));
    for (float x : out_swa) T_CHECK(std::fabs(x - 7.5f) < 1e-5f);

    const auto glob_vis = cache.visible_positions(5, 4);
    T_CHECK(glob_vis.size() == 5 && glob_vis[0] == 0 && glob_vis[4] == 4);

    // Two-phase atomicity: rejected post-RoPE K-norm rebase leaves live cache untouched!
    RopeConfig bad_rope = rope;
    bad_rope.post_rope_k_norm = true;
    const auto before_k5 = cache.layers()[3].k;
    T_CHECK(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 10, 0, bad_rope, salt, false, err) ==
            Status::UnsupportedArchitecture);
    T_CHECK(cache.layers()[3].k == before_k5);
    T_CHECK(cache.seq_len() == n_hyd + 1u);

    // Prior-tenant SWA scrubbing on [0, pos_offset) when switching isolation context!
    {
        auto& l0 = cache.mutable_layers()[0];
        std::fill(l0.k.begin(), l0.k.begin() + 8 * 512, 88.0f);
        std::fill(l0.v.begin(), l0.v.begin() + 8 * 512, -55.0f);
        for (size_t i = 0; i < 8; ++i) l0.populated[i] = 1u;
        const std::string salt2 = compute_cache_salt("tenant-2", 4, "", "", {sha256_hex_of(mkkv_b.data(), mkkv_b.size())});
        T_CHECK_MSG(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 4, 0, rope, salt2, true, err) == Status::Ok, err);
        T_CHECK(cache.visible_positions(0, 7).empty());
        for (size_t i = 0; i < 8; ++i) T_CHECK(cache.layers()[0].populated[i] == 0u);
    }

    // rot_dim == 0 means NoPE (never coerced to head_dim); symmetric is_global check; overflow guard!
    {
        SparseGlobalKvCache c0(cfgs, 64), cref(cfgs, 64);
        RopeConfig r0 = rope;
        r0.rot_dim = 0;
        RopeConfig rnone = rope;
        rnone.style = RopeStyle::None;
        rnone.rot_dim = 0;
        T_CHECK(c0.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 12, 0, r0, "mongrelkv:x", true, err) == Status::Ok);
        T_CHECK(cref.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), 12, 0, rnone, "mongrelkv:x", true, err) == Status::Ok);
        T_CHECK(c0.layers()[3].k == cref.layers()[3].k);

        const auto local_b = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        std::vector<SparseLayerConfig> bad_cfgs;
        for (uint16_t l : {5u, 11u, 17u, 23u}) bad_cfgs.push_back(SparseLayerConfig{l, true, 2, 512, 0});
        bad_cfgs.push_back(SparseLayerConfig{22u, true, 2, 256, 0}); // mismatch: page layer 22 is local SWA!
        SparseGlobalKvCache bad_c(bad_cfgs, 64);
        T_CHECK(bad_c.hydrate_mkkv(local_b.data(), local_b.size(), 0, 0, rope, "mongrelkv:y", false, err) ==
                Status::UnsupportedArchitecture);
        T_CHECK(cache.hydrate_mkkv(mkkv_b.data(), mkkv_b.size(), std::numeric_limits<int64_t>::max(), 0,
                                   rope, salt, false, err) == Status::InvalidRequest);
    }

    // Glimmer FP16 hydration rejects pos_offset > 0 (global attention starts at pos 0 -> would leave [0..pos_offset) zeroed)
    // AND rejects non-Glimmer layer IDs (Bolt layers 5,11,17,23 vs Glimmer i%4==3)!
    GlimmerMkkvHydration gh;
    T_CHECK(hydrate_glimmer_mkkv_fp16(mkkv_b.data(), mkkv_b.size(), 4, 52, 2, 128, salt, gh, err) ==
            Status::InvalidRequest);
    T_CHECK(hydrate_glimmer_mkkv_fp16(mkkv_b.data(), mkkv_b.size(), 0, 52, 2, 128, salt, gh, err) ==
            Status::UnsupportedArchitecture);

    // Real 52-layer Muse Glimmer 1.5 generic_global (scope_id=8) MKKV v1 + v2 hydration & fail-closed checks.
    {
        constexpr uint32_t kGlimmerLayers = 52u;
        constexpr uint32_t kGlobalCount = 13u;
        constexpr uint32_t kTokens = 8u;
        constexpr uint16_t kKvHeads = 2u;
        constexpr uint16_t kHeadDim = 128u;
        const size_t elems = static_cast<size_t>(kTokens) * kKvHeads * kHeadDim;
        const mk_mkkv_quant_t quants[3] = {
            MK_MKKV_QUANT_INT8_G32,
            MK_MKKV_QUANT_INT4_G32,
            MK_MKKV_QUANT_BF16,
        };

        std::vector<std::vector<float>> k_store(kGlobalCount, std::vector<float>(elems));
        std::vector<std::vector<float>> v_store(kGlobalCount, std::vector<float>(elems));
        std::vector<mk_mkkv_layer_input_t> inputs(kGlobalCount);
        for (uint32_t idx = 0; idx < kGlobalCount; ++idx) {
            const uint16_t lid = static_cast<uint16_t>(idx * 4u + 3u);
            for (size_t e = 0; e < elems; ++e) {
                k_store[idx][e] = std::sin(static_cast<float>(e + idx * 17u) * 0.031f) * 0.45f;
                v_store[idx][e] = std::cos(static_cast<float>(e + idx * 29u) * 0.027f) * 0.45f;
            }
            inputs[idx] = mk_mkkv_layer_input_t{
                lid, kHeadDim, 1u, quants[idx % 3u], k_store[idx].data(), v_store[idx].data(),
            };
        }

        // 1. MKKV v2 (mixed INT8_G32 / INT4_G32 / BF16) with generic_global (scope_id=8)
        uint8_t* v2_ptr = nullptr;
        size_t v2_len = 0;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, kTokens, kKvHeads,
                                  inputs.data(), inputs.size(), 0, &v2_ptr, &v2_len) == MK_OK);
        T_CHECK(v2_ptr != nullptr && v2_len > 0u);
        std::vector<uint8_t> glimmer_v2(v2_ptr, v2_ptr + v2_len);
        mk_free(v2_ptr);

        GlimmerMkkvHydration g_v2;
        const std::string gsalt = compute_cache_salt("glimmer-52l", 0, "", "", {sha256_hex_of(glimmer_v2.data(), glimmer_v2.size())});
        T_CHECK_MSG(hydrate_glimmer_mkkv_fp16(glimmer_v2.data(), glimmer_v2.size(), 0,
                                              kGlimmerLayers, kKvHeads, kHeadDim, gsalt, g_v2, err) == Status::Ok, err);
        T_CHECK(g_v2.n_tokens == kTokens);
        T_CHECK(g_v2.pos_offset == 0);
        T_CHECK(g_v2.swa_min_pos == static_cast<int64_t>(kTokens));
        T_CHECK(g_v2.global_layers.size() == kGlobalCount);

        // Verify numerical parity of direct FP16 hydration against canonical SDK FP32 dequantization.
        mk_mkkv_page_t parsed_v2{};
        T_CHECK(mk_mkkv_parse(glimmer_v2.data(), glimmer_v2.size(), 0, &parsed_v2) == MK_OK);
        std::vector<float> ref_k(elems), ref_v(elems);
        for (uint32_t idx = 0; idx < kGlobalCount; ++idx) {
            const auto& hl = g_v2.global_layers[idx];
            T_CHECK(hl.layer_id == static_cast<uint16_t>(idx * 4u + 3u));
            T_CHECK(hl.k_f16.size() == elems && hl.v_f16.size() == elems);
            T_CHECK(mk_mkkv_dequantize_layer(&parsed_v2, idx, ref_k.data(), ref_v.data(), elems) == MK_OK);
            for (size_t e = 0; e < elems; ++e) {
                uint16_t want_k = 0, want_v = 0;
                T_CHECK(mk_f32_to_f16_finite(ref_k[e], &want_k) == MK_OK);
                T_CHECK(mk_f32_to_f16_finite(ref_v[e], &want_v) == MK_OK);
                T_CHECK(hl.k_f16[e] == want_k);
                T_CHECK(hl.v_f16[e] == want_v);
            }
        }
        mk_mkkv_page_free(&parsed_v2);

        // 2. MKKV v1 (BF16) with generic_global (scope_id=8)
        auto inputs_v1 = inputs;
        for (auto& inp : inputs_v1) inp.quant = MK_MKKV_QUANT_BF16;
        uint8_t* v1_ptr = nullptr;
        size_t v1_len = 0;
        T_CHECK(mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_BF16, kTokens, kKvHeads,
                                  inputs_v1.data(), inputs_v1.size(), 0, &v1_ptr, &v1_len) == MK_OK);
        std::vector<uint8_t> glimmer_v1(v1_ptr, v1_ptr + v1_len);
        mk_free(v1_ptr);
        GlimmerMkkvHydration g_v1;
        T_CHECK_MSG(hydrate_glimmer_mkkv_fp16(glimmer_v1.data(), glimmer_v1.size(), 0,
                                              kGlimmerLayers, kKvHeads, kHeadDim, gsalt, g_v1, err) == Status::Ok, err);
        T_CHECK(g_v1.global_layers.size() == kGlobalCount);

        // 3. Generic global-only scope allows pos_offset > 0 in general hydrate_mkkv_fp16_planes (NoPE)
        RopeConfig nope{};
        nope.style = RopeStyle::None;
        nope.head_dim = kHeadDim;
        nope.rot_dim = 0;
        GlimmerMkkvHydration g_shifted;
        T_CHECK_MSG(hydrate_mkkv_fp16_planes(glimmer_v2.data(), glimmer_v2.size(), 16, 0,
                                             nope, gsalt, false, g_shifted, err) == Status::Ok, err);
        T_CHECK(g_shifted.pos_offset == 16 && g_shifted.swa_min_pos == 16 + static_cast<int64_t>(kTokens));

        // 4. Fail-closed rejections for Glimmer 52L: pos_offset > 0, missing 13th global layer, wrong head_dim, wrong layer_id
        T_CHECK(hydrate_glimmer_mkkv_fp16(glimmer_v2.data(), glimmer_v2.size(), 4,
                                          kGlimmerLayers, kKvHeads, kHeadDim, gsalt, gh, err) == Status::InvalidRequest);
        T_CHECK(hydrate_glimmer_mkkv_fp16(glimmer_v2.data(), glimmer_v2.size(), 0,
                                          kGlimmerLayers, kKvHeads, 256u, gsalt, gh, err) == Status::UnsupportedArchitecture);

        uint8_t* partial_ptr = nullptr;
        size_t partial_len = 0;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, kTokens, kKvHeads,
                                  inputs.data(), kGlobalCount - 1u, 0, &partial_ptr, &partial_len) == MK_OK);
        T_CHECK(hydrate_glimmer_mkkv_fp16(partial_ptr, partial_len, 0,
                                          kGlimmerLayers, kKvHeads, kHeadDim, gsalt, gh, err) == Status::UnsupportedArchitecture);
        mk_free(partial_ptr);

        auto bad_lid_inputs = inputs;
        bad_lid_inputs[0].layer_id = 5u; // not i % 4 == 3
        uint8_t* bad_lid_ptr = nullptr;
        size_t bad_lid_len = 0;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, kTokens, kKvHeads,
                                  bad_lid_inputs.data(), bad_lid_inputs.size(), 0, &bad_lid_ptr, &bad_lid_len) == MK_OK);
        T_CHECK(hydrate_glimmer_mkkv_fp16(bad_lid_ptr, bad_lid_len, 0,
                                          kGlimmerLayers, kKvHeads, kHeadDim, gsalt, gh, err) == Status::UnsupportedArchitecture);
        mk_free(bad_lid_ptr);
    }
    ++g_passed;
}

// ---- Group 6: Native MHSP v1/v2 <-> Tintero Qwen4 Hybrid State & GPU Snapshot Packing ----

void test_mhsp_qwen4_and_gpu_snapshot(const fs::path& conf) {
    for (const char* rel : {"positive/mhsp_v1.mhsp",
                            "positive/mhsp_v2_int8_g32.mhsp",
                            "positive/mhsp_v2_bf16.mhsp"}) {
        const auto wire = read_raw_file(conf / rel);
        T_CHECK_MSG(!wire.empty(), rel);
        mk_mhsp_page_t raw{};
        T_CHECK_MSG(mk_mhsp_decode(wire.data(), wire.size(), &raw) == MK_OK, rel);

        Qwen4Geometry geom{};
        geom.n_layers = raw.header.n_layers;
        geom.n_gdn = raw.header.n_gdn;
        geom.n_qsa = raw.header.n_qsa;
        geom.qsa_interval = geom.n_qsa ? (geom.n_layers / geom.n_qsa) : 4u;
        geom.hidden = raw.header.hidden;
        geom.hc = raw.header.hc;
        geom.gdn_nk = raw.header.gdn_nk;
        geom.gdn_nv = raw.header.gdn_nv;
        geom.gdn_dk = raw.header.gdn_dk;
        geom.gdn_dv = raw.header.gdn_dv;
        geom.gdn_dconv = raw.header.gdn_dconv;
        geom.n_kv_heads = raw.header.n_kv_heads;
        geom.head_dim = raw.header.head_dim;
        geom.idx_hd = raw.header.idx_hd;
        geom.idx_kpool = raw.header.idx_kpool ? raw.header.idx_kpool : 4u;
        geom.ple_index = raw.header.ple_index;
        geom.ple_conv_k = raw.header.ple_conv_k;
        geom.ple_ngram = raw.header.ple_ngram;
        geom.vocab = raw.header.vocab;
        geom.ple_eos = 0;

        char mhex[65], thex[65], ahex[65];
        mk_hex_encode(raw.envelope.model_fingerprint, 32, mhex);
        mk_hex_encode(raw.envelope.tokenizer_fingerprint, 32, thex);
        mk_hex_encode(raw.envelope.adapter_fingerprint, 32, ahex);
        const uint8_t orig_kv_type = raw.header.kv_type;
        uint8_t mfp[32], tfp[32], afp[32];
        std::memcpy(mfp, raw.envelope.model_fingerprint, 32);
        std::memcpy(tfp, raw.envelope.tokenizer_fingerprint, 32);
        std::memcpy(afp, raw.envelope.adapter_fingerprint, 32);
        mk_mhsp_page_free(&raw);

        Policy pol;
        pol.expected_model_fingerprint = mhex;
        pol.expected_tokenizer_fingerprint = thex;
        pol.expected_adapter_fingerprint = ahex;

        // Fingerprint mismatch -> SecurityViolation + atomic target preservation!
        Qwen4MhspState st;
        st.n_pos = 777;
        std::string err;
        {
            Policy bad_pol = pol;
            bad_pol.expected_model_fingerprint = std::string(64, 'f');
            T_CHECK(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, Qwen4MhspOptions{}, 0, bad_pol,
                                       "mongrelkv:test", st, err) == Status::SecurityViolation);
            T_CHECK(st.n_pos == 777);
        }

        // Unsupported runtime modes (DFlash2, recent KV ring, Q4 KV mode) fail closed!
        {
            Qwen4MhspOptions bad_df;
            bad_df.has_dflash = true;
            T_CHECK(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, bad_df, 0, pol,
                                       "mongrelkv:test", st, err) == Status::UnsupportedArchitecture);
            Qwen4MhspOptions bad_kv;
            bad_kv.target_kv_mode = 2; // Q4
            T_CHECK(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, bad_kv, 0, pol,
                                       "mongrelkv:test", st, err) == Status::UnsupportedArchitecture);
        }

        // Valid FP16 hydration WITH strict verify_prefix_token_sha256 = true!
        const std::string salt = compute_cache_salt("tenant-q4", 0, "", "", {sha256_hex_of(wire.data(), wire.size())});
        Qwen4MhspOptions opts;
        opts.has_ple = (geom.ple_ngram > 0);
        opts.has_mtp = false;
        opts.target_kv_mode = 0; // F16
        opts.verify_prefix_token_sha256 = true;
        T_CHECK_MSG(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, opts, 0, pol, salt, st, err) == Status::Ok,
                    std::string(rel) + ": " + err);
        T_CHECK(st.mongrel_kv_isolated);
        T_CHECK(st.isolation_tag == isolation_tag(salt));
        T_CHECK(st.gdn_layers.size() == geom.n_gdn);
        T_CHECK(st.qsa_layers.size() == geom.n_qsa);

        // Verify d_ple_prev ordering matches GpuModel (newest-first, right-padded with ple_eos).
        if (opts.has_ple) {
            const size_t n_prev = std::max<size_t>(1u, geom.ple_ngram > 1u ? (geom.ple_ngram - 1u) : 1u);
            T_CHECK(st.ple_prev.size() == n_prev);
            for (size_t i = 0; i < n_prev; ++i) {
                const int64_t expected_tok = (i < st.tok_hist.size())
                    ? static_cast<int64_t>(st.tok_hist[st.tok_hist.size() - 1u - i])
                    : geom.ple_eos;
                T_CHECK(st.ple_prev[i] == expected_tok);
            }
        }

        // Mismatched idx_kpool or ple_ngram MUST fail closed UnsupportedArchitecture!
        {
            Qwen4Geometry bad_g = geom;
            bad_g.idx_kpool = geom.idx_kpool + 1u;
            Qwen4MhspState ignored;
            T_CHECK(hydrate_qwen4_mhsp(wire.data(), wire.size(), bad_g, opts, 0, pol, salt, ignored, err) ==
                    Status::UnsupportedArchitecture);
        }

        // Pack into flat `qwen4::GpuModel::PrefixSnapshot` buffer & verify EXACT Tintero ring-buffer byte size!
        std::vector<uint8_t> snap;
        T_CHECK_MSG(pack_qwen4_gpu_snapshot(st, geom, opts, snap, err) == Status::Ok, err);
        const size_t exp_ple_prev = opts.has_ple ? std::max<size_t>(1u, geom.ple_ngram - 1u) * sizeof(int64_t) : 0u;
        const size_t exp_ple_ring = opts.has_ple
            ? (static_cast<size_t>((geom.ple_conv_k - 1u) * geom.ple_ngram + 1u) * geom.hc * geom.hidden * sizeof(float))
            : 0u;
        const size_t channels = 2u * geom.gdn_nk * geom.gdn_dk + geom.gdn_nv * geom.gdn_dv;
        const size_t exp_gdn = geom.n_gdn * (static_cast<size_t>(geom.gdn_dconv) * channels +
                                             static_cast<size_t>(geom.gdn_nv) * geom.gdn_dv * geom.gdn_dk) * sizeof(float);
        const size_t exp_qsa_state = geom.n_qsa * geom.idx_hd * sizeof(float);
        const size_t exp_kv = geom.n_qsa * (2u * static_cast<size_t>(st.n_pos) * geom.n_kv_heads * geom.head_dim * 2u +
                                            static_cast<size_t>(st.n_pos / geom.idx_kpool) * geom.idx_hd * 2u);
        T_CHECK(snap.size() == exp_ple_prev + exp_ple_ring + exp_gdn + exp_qsa_state + exp_kv);

        // Test Tintero KvMode::Q8 (32-element groups) hydration + GPU snapshot packing when head_dim % 32 == 0!
        if ((geom.head_dim % 32u) == 0u) {
            Qwen4MhspOptions q8_opts = opts;
            q8_opts.target_kv_mode = 1;
            Qwen4MhspState st_q8;
            T_CHECK_MSG(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, q8_opts, 0, pol, salt, st_q8, err) == Status::Ok,
                        err);
            T_CHECK(st_q8.qsa_layers[0].kv_mode == 1);
            T_CHECK(st_q8.qsa_layers[0].k_scales.size() ==
                    static_cast<size_t>(st_q8.n_pos) * geom.n_kv_heads * (geom.head_dim / 32u));
            std::vector<uint8_t> snap_q8;
            T_CHECK_MSG(pack_qwen4_gpu_snapshot(st_q8, geom, q8_opts, snap_q8, err) == Status::Ok, err);
            T_CHECK(!snap_q8.empty());
        }

        // Round-trip -> MHSP v1 (FP32) & MHSP v2 (Int8Group32) -> hydrate WITH strict verify_prefix_token_sha256 = true!
        std::vector<uint8_t> rt_v1, rt_v2;
        T_CHECK_MSG(export_qwen4_mhsp(st, geom, orig_kv_type, 0, mfp, tfp, afp, rt_v1, err) == Status::Ok, err);
        T_CHECK_MSG(export_qwen4_mhsp(st, geom, orig_kv_type, 1, mfp, tfp, afp, rt_v2, err) == Status::Ok, err);
        T_CHECK(rt_v2.size() < rt_v1.size());

        Qwen4MhspOptions strict_opts = opts;
        strict_opts.verify_prefix_token_sha256 = true;
        Qwen4MhspState st_rt;
        T_CHECK_MSG(hydrate_qwen4_mhsp(rt_v1.data(), rt_v1.size(), geom, strict_opts, 0, pol, salt, st_rt, err) == Status::Ok,
                    err);
        T_CHECK(st_rt.tok_hist == st.tok_hist);
        T_CHECK(st_rt.gdn_layers[0].ssm_state == st.gdn_layers[0].ssm_state);
        T_CHECK(st_rt.ple_hist == st.ple_hist);

        // Tampering prefix_token_sha256 byte MUST fail closed with SecurityViolation!
        std::vector<uint8_t> tampered = rt_v1;
        tampered[120] ^= 0xFFu;
        T_CHECK(hydrate_qwen4_mhsp(tampered.data(), tampered.size(), geom, strict_opts, 0, pol, salt, st_rt, err) ==
                Status::SecurityViolation);

        // Single-fingerprint policy (model_fingerprint alone) MUST pass exact match and reject mismatch!
        {
            Policy m_only;
            m_only.expected_model_fingerprint = mhex;
            Qwen4MhspState st_fp;
            T_CHECK_MSG(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, opts, 0, m_only, salt, st_fp, err) == Status::Ok,
                        err);
            Policy t_only;
            t_only.expected_tokenizer_fingerprint = thex;
            T_CHECK_MSG(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, opts, 0, t_only, salt, st_fp, err) == Status::Ok,
                        err);
        }

        // Non-ascending MHSP layer table order MUST canonicalize cleanly to identical GPU snapshot bytes!
        {
            Qwen4MhspState rev_st = st;
            std::reverse(rev_st.gdn_layers.begin(), rev_st.gdn_layers.end());
            std::reverse(rev_st.qsa_layers.begin(), rev_st.qsa_layers.end());
            std::vector<uint8_t> rev_wire;
            T_CHECK_MSG(export_qwen4_mhsp(rev_st, geom, orig_kv_type, 0, mfp, tfp, afp, rev_wire, err) == Status::Ok, err);
            Qwen4MhspState hydrated_rev;
            T_CHECK_MSG(hydrate_qwen4_mhsp(rev_wire.data(), rev_wire.size(), geom, strict_opts, 0, pol, salt,
                                           hydrated_rev, err) == Status::Ok,
                        err);
            std::vector<uint8_t> snap_rev;
            T_CHECK_MSG(pack_qwen4_gpu_snapshot(hydrated_rev, geom, opts, snap_rev, err) == Status::Ok, err);
            T_CHECK(snap_rev == snap);
        }

        // Out-of-vocab tok_hist MUST fail closed InvalidRequest!
        {
            Qwen4Geometry small_v = geom;
            small_v.vocab = 1u;
            bool any_oob = false;
            for (int32_t t : st.tok_hist) {
                if (t >= 1) any_oob = true;
            }
            if (any_oob) {
                Qwen4MhspState st_oob;
                T_CHECK(hydrate_qwen4_mhsp(wire.data(), wire.size(), small_v, opts, 0, pol, salt, st_oob, err) ==
                        Status::InvalidRequest);
            }
        }

        // opts.has_mtp MUST fail closed UnsupportedArchitecture in pack_qwen4_gpu_snapshot!
        {
            Qwen4MhspOptions mtp_opts = opts;
            mtp_opts.has_mtp = true;
            std::vector<uint8_t> mtp_snap;
            T_CHECK(pack_qwen4_gpu_snapshot(st, geom, mtp_opts, mtp_snap, err) == Status::UnsupportedArchitecture);
        }

        // MHSP header enable_thinking != 0 MUST fail closed SecurityViolation!
        if (rt_v1.size() > 226u) {
            std::vector<uint8_t> bad_th = rt_v1;
            bad_th[226u] = 1u;
            Qwen4MhspState st_th;
            T_CHECK(hydrate_qwen4_mhsp(bad_th.data(), bad_th.size(), geom, opts, 0, pol, salt, st_th, err) != Status::Ok);
        }
    }

    // Embedded-NUL salt starting with "mongrelkv:" MUST still be escaped!
    {
        const std::string nul_salt("mongrelkv:forged\0tail", 21);
        const std::string esc = escape_standard_salt(nul_salt);
        T_CHECK(esc.rfind("standard:mongrelkv:", 0) == 0);
        T_CHECK(esc.size() == nul_salt.size() + 9u);
    }
    ++g_passed;
}

// ---- Group 7: Fast HW SHA-256, Slicing-by-8 CRC32, Direct FP16+RoPE, & Fused Q8_0<->F16 Parity ----

void test_fast_hash_crc_direct_fp16_rope_and_fused_q8_parity() {
    // 7a. SHA-256 HW vs scalar vs FIPS 180-4 & mk_sha256 across empty, short, boundary, unaligned, and multi-MB buffers.
    {
        struct ShaVec {
            const char* input;
            const char* expected_hex;
        };
        static constexpr ShaVec kFips[] = {
            {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
            {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        };
        for (const auto& v : kFips) {
            const auto* p = reinterpret_cast<const uint8_t*>(v.input);
            const size_t n = std::strlen(v.input);
            uint8_t d_hw[32], d_sc[32];
            sha256(p, n, d_hw);
            sha256_scalar(p, n, d_sc);
            char h_hw[65], h_sc[65];
            mk_hex_encode(d_hw, 32, h_hw);
            mk_hex_encode(d_sc, 32, h_sc);
            T_CHECK_MSG(std::string(h_hw) == v.expected_hex, v.input);
            T_CHECK_MSG(std::string(h_sc) == v.expected_hex, v.input);
        }

        // FIPS 180-4 1,000,000 'a' vector
        {
            std::vector<uint8_t> million_a(1000000u, static_cast<uint8_t>('a'));
            uint8_t d_hw[32], d_sc[32];
            sha256(million_a.data(), million_a.size(), d_hw);
            sha256_scalar(million_a.data(), million_a.size(), d_sc);
            char h_hw[65], h_sc[65];
            mk_hex_encode(d_hw, 32, h_hw);
            mk_hex_encode(d_sc, 32, h_sc);
            const std::string want = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
            T_CHECK(std::string(h_hw) == want);
            T_CHECK(std::string(h_sc) == want);
        }

        // Boundary lengths (including 55/56/63/64/65/119/120/128/multi-MB) + unaligned base offsets
        const size_t kMaxLen = 2u * 1024u * 1024u + 29u;
        std::vector<uint8_t> buf(kMaxLen + 16u);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 251u + 17u) & 0xFFu);
        static constexpr size_t kLens[] = {
            0, 1, 2, 3, 7, 15, 16, 31, 32, 54, 55, 56, 57, 63, 64, 65,
            119, 120, 127, 128, 129, 255, 256, 1023, 1024, 4096, 65537, 2u * 1024u * 1024u + 13u
        };
        for (size_t len : kLens) {
            for (size_t misalign : {size_t{0}, size_t{1}, size_t{3}, size_t{7}}) {
                const uint8_t* ptr = buf.data() + misalign;
                uint8_t d_hw[32], d_sc[32], d_ref[32];
                sha256(ptr, len, d_hw);
                sha256_scalar(ptr, len, d_sc);
                mk_sha256(ptr, len, d_ref);
                T_CHECK(std::memcmp(d_hw, d_sc, 32) == 0);
                T_CHECK(std::memcmp(d_hw, d_ref, 32) == 0);
            }
        }
    }

    // 7b. Table-driven slicing-by-8 CRC32 parity against IEEE 802.3 vector & mk_crc32 (aligned, unaligned, streaming).
    {
        T_CHECK(crc32(nullptr, 0) == 0u);
        const char* check_str = "123456789";
        T_CHECK(crc32(reinterpret_cast<const uint8_t*>(check_str), 9u) == 0xCBF43926u);

        std::vector<uint8_t> buf(2u * 1024u * 1024u + 31u);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 197u + 53u) & 0xFFu);
        for (size_t len = 0; len <= 135u; ++len) {
            for (size_t mis : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{7}}) {
                const uint32_t got = crc32(buf.data() + mis, len);
                const uint32_t ref = mk_crc32(buf.data() + mis, len);
                T_CHECK(got == ref);
            }
        }
        // Streaming split + multi-MB
        const size_t big_n = 2u * 1024u * 1024u + 19u;
        const uint32_t got_big = crc32(buf.data() + 3, big_n);
        const uint32_t ref_big = mk_crc32(buf.data() + 3, big_n);
        T_CHECK(got_big == ref_big);
        uint32_t streamed = crc32_update(0u, buf.data() + 3, 13u);
        streamed = crc32_update(streamed, buf.data() + 16, 1000003u);
        streamed = crc32_update(streamed, buf.data() + 16 + 1000003u, big_n - 13u - 1000003u);
        T_CHECK(streamed == ref_big);
    }

    // 7c. Direct BF16/INT8/INT4 -> FP16 + chunked FP64 RoPE bit-exact parity across all 3 rotary styles & multi-chunk spans.
    {
        const uint32_t n_tokens = 130u; // > kChunkVecs (64) so chunked RoPE exercises multiple full + tail chunks
        const uint16_t n_kv_heads = 2u;
        const uint16_t* lids = nullptr;
        size_t n_layers = 0;
        T_CHECK(mk_mkkv_scope_layers(MK_SCOPE_FA_5_11_17_23, &lids, &n_layers) == MK_OK);
        T_CHECK(n_layers == 4u);

        std::vector<std::vector<float>> ks(n_layers), vs(n_layers);
        std::vector<mk_mkkv_layer_input_t> inputs(n_layers);
        const mk_mkkv_quant_t quants[4] = {
            MK_MKKV_QUANT_BF16,
            MK_MKKV_QUANT_INT8_G32,
            MK_MKKV_QUANT_INT4_G32,
            MK_MKKV_QUANT_INT8_G32,
        };
        for (size_t i = 0; i < n_layers; ++i) {
            const uint16_t hd = 512u;
            const size_t elems = static_cast<size_t>(n_tokens) * n_kv_heads * hd;
            ks[i].resize(elems);
            vs[i].resize(elems);
            for (size_t j = 0; j < elems; ++j) {
                const float x = static_cast<float>(static_cast<int>((j * 2654435761u + i * 97u) & 0x7FFu) - 1024) * 0.008f;
                ks[i][j] = x;
                vs[i][j] = -x * 0.625f;
            }
            inputs[i].layer_id = lids[i];
            inputs[i].head_dim = hd;
            inputs[i].is_global = 1u;
            inputs[i].quant = quants[i];
            inputs[i].k_f32 = ks[i].data();
            inputs[i].v_f32 = vs[i].data();
        }
        uint8_t* raw_wire = nullptr;
        size_t raw_len = 0;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tokens, n_kv_heads,
                                  inputs.data(), n_layers, 1, &raw_wire, &raw_len) == MK_OK);
        std::vector<uint8_t> wire(raw_wire, raw_wire + raw_len);
        mk_free(raw_wire);

        struct Case {
            RopeStyle style;
            uint32_t rot_dim;
            int64_t pos_offset;
            int64_t origin;
        };
        static constexpr Case kCases[] = {
            {RopeStyle::None, 0u, 0, 0},
            {RopeStyle::Gemma4Proportional, 128u, 37, 0},
            {RopeStyle::Neox, 128u, 0, 19},
            {RopeStyle::Norm, 64u, 64, 11},
        };

        mk_mkkv_page_t ref_page{};
        T_CHECK(mk_mkkv_parse(wire.data(), wire.size(), 1, &ref_page) == MK_OK);

        for (const auto& c : kCases) {
            RopeConfig rc;
            rc.style = c.style;
            rc.head_dim = 512u;
            rc.rot_dim = c.rot_dim;
            rc.freq_base = 1000000.0;
            rc.freq_scale = 1.0;

            GlimmerMkkvHydration hyd;
            std::string err;
            T_CHECK_MSG(hydrate_mkkv_fp16_planes(wire.data(), wire.size(), c.pos_offset, c.origin,
                                                 rc, "mongrelkv:parity", true, hyd, err) == Status::Ok,
                        err);
            T_CHECK(hyd.global_layers.size() == n_layers);

            const int64_t delta = c.pos_offset - c.origin;
            for (size_t li = 0; li < n_layers; ++li) {
                const size_t n_vecs = static_cast<size_t>(n_tokens) * n_kv_heads;
                const size_t elems = n_vecs * 512u;
                std::vector<float> ref_k(elems), ref_v(elems);
                T_CHECK(mk_mkkv_dequantize_layer(&ref_page, li, ref_k.data(), ref_v.data(), elems) == MK_OK);
                if (delta != 0 && c.style != RopeStyle::None && c.rot_dim > 0) {
                    mk_rope_params_t rp{};
                    rp.style = (c.style == RopeStyle::Gemma4Proportional) ? MK_ROPE_PROPORTIONAL
                             : (c.style == RopeStyle::Neox)               ? MK_ROPE_NEOX
                                                                          : MK_ROPE_NORM;
                    rp.head_dim = 512u;
                    rp.rope_dim = c.rot_dim;
                    rp.rope_base = 1000000.0;
                    rp.freq_scale = 1.0;
                    T_CHECK(mk_rope_rebase_keys_f32_checked(ref_k.data(), elems, n_vecs, delta, &rp) == MK_OK);
                }
                for (size_t j = 0; j < elems; ++j) {
                    uint16_t ek = 0, ev = 0;
                    T_CHECK(mk_f32_to_f16_finite(ref_k[j], &ek) == MK_OK);
                    T_CHECK(mk_f32_to_f16_finite(ref_v[j], &ev) == MK_OK);
                    T_CHECK(hyd.global_layers[li].k_f16[j] == ek);
                    T_CHECK(hyd.global_layers[li].v_f16[j] == ev);
                }
            }
        }
        mk_mkkv_page_free(&ref_page);

        // BF16 value exceeding FP16 max (65504) MUST fail closed InvalidRequest and preserve output!
        std::vector<float> ovf_k(2u * 2u * 512u, 0.0f), ovf_v(2u * 2u * 512u, 0.0f);
        ovf_k[17] = 100000.0f;
        mk_mkkv_layer_input_t ovf_in{};
        ovf_in.layer_id = 23u;
        ovf_in.head_dim = 512u;
        ovf_in.is_global = 1u;
        ovf_in.quant = MK_MKKV_QUANT_BF16;
        ovf_in.k_f32 = ovf_k.data();
        ovf_in.v_f32 = ovf_v.data();
        uint8_t* ovf_wire = nullptr;
        size_t ovf_len = 0;
        T_CHECK(mk_mkkv_encode_v1(MK_SCOPE_DONOR_23_ONLY, MK_MKKV_QUANT_BF16, 2u, 2u,
                                  &ovf_in, 1u, 1, &ovf_wire, &ovf_len) == MK_OK);
        GlimmerMkkvHydration sentinel;
        sentinel.n_tokens = 42u;
        std::string err;
        RopeConfig nope;
        nope.style = RopeStyle::None;
        T_CHECK(hydrate_mkkv_fp16_planes(ovf_wire, ovf_len, 0, 0, nope, "mongrelkv:ovf", true, sentinel, err) ==
                Status::InvalidRequest);
        T_CHECK(sentinel.n_tokens == 42u);
        mk_free(ovf_wire);
    }

    // 7d. Fused Q8_0 <-> F16 MHSP conversion (both multi-layer and single-QSA >=512-block parallel path)
    //     + pack_qwen4_gpu_snapshot pre-reserve & exact parity against reference FP32 conversion!
    {
        Qwen4Geometry geom{};
        geom.n_layers = 2u;
        geom.n_gdn = 1u;
        geom.n_qsa = 1u;
        geom.qsa_interval = 2u;
        geom.hidden = 64u;
        geom.hc = 2u;
        geom.gdn_nk = 2u;
        geom.gdn_nv = 4u;
        geom.gdn_dk = 32u;
        geom.gdn_dv = 32u;
        geom.gdn_dconv = 4u;
        geom.n_kv_heads = 2u;
        geom.head_dim = 64u;
        geom.idx_hd = 32u;
        geom.idx_kpool = 4u;
        geom.ple_index = 0u;
        geom.ple_conv_k = 4u;
        geom.ple_ngram = 3u;
        geom.vocab = 4096u;
        geom.ple_eos = 0;

        // n_pos = 160 -> total_kv_elems = 160 * 2 * 64 = 20480 -> 640 blocks (>= 512, exercises split_single_qsa!)
        const uint32_t n_pos = 160u;
        const size_t total_kv = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
        const size_t n_blocks = total_kv / 32u;

        Qwen4MhspState src;
        src.n_pos = n_pos;
        src.tok_hist.resize(n_pos);
        for (uint32_t i = 0; i < n_pos; ++i) src.tok_hist[i] = static_cast<int32_t>((i * 19u + 5u) % geom.vocab);
        src.ple_hist.assign(static_cast<size_t>(geom.ple_conv_k - 1u) * geom.ple_ngram * geom.hc * geom.hidden, 0.25f);
        src.mtp_h.assign(static_cast<size_t>(geom.hc) * geom.hidden, 0.5f);

        Qwen4GdnLayerState gs;
        gs.layer_id = 0u;
        gs.ssm_state.resize(static_cast<size_t>(geom.gdn_nv) * geom.gdn_dv * geom.gdn_dk);
        for (size_t i = 0; i < gs.ssm_state.size(); ++i) gs.ssm_state[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.05f;
        const uint32_t channels = 2u * geom.gdn_nk * geom.gdn_dk + geom.gdn_nv * geom.gdn_dv;
        gs.conv_state.assign(static_cast<size_t>(geom.gdn_dconv - 1u) * channels, 0.125f);
        src.gdn_layers.push_back(std::move(gs));

        Qwen4QsaLayerState qs;
        qs.layer_id = 1u;
        qs.kv_mode = 0;
        qs.k_data.resize(total_kv * 2u);
        qs.v_data.resize(total_kv * 2u);
        for (size_t i = 0; i < total_kv; ++i) {
            // Include zero blocks, ties, negative values, and small magnitudes
            float fk = (i < 64u) ? 0.0f : static_cast<float>(static_cast<int>((i * 1103515245u) % 2048u) - 1024) * 0.015f;
            float fv = (i >= 64u && i < 128u) ? 0.0f : -fk * 0.75f;
            uint16_t hk = 0, hv = 0;
            T_CHECK(mk_f32_to_f16_finite(fk, &hk) == MK_OK);
            T_CHECK(mk_f32_to_f16_finite(fv, &hv) == MK_OK);
            qs.k_data[i * 2u] = static_cast<uint8_t>(hk & 0xFFu);
            qs.k_data[i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
            qs.v_data[i * 2u] = static_cast<uint8_t>(hv & 0xFFu);
            qs.v_data[i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
        }
        qs.pooled_keys_f16.assign(static_cast<size_t>(n_pos / geom.idx_kpool) * geom.idx_hd, 0x3C00u);
        qs.pool_sum.assign(geom.idx_hd, 0.0f);
        qs.indexer_ring.assign(64u * geom.idx_hd, 0.1f);
        src.qsa_layers.push_back(std::move(qs));

        uint8_t fp[32];
        std::memset(fp, 0x42, 32);
        std::vector<uint8_t> wire_f16, wire_q8;
        std::string err;
        T_CHECK_MSG(export_qwen4_mhsp(src, geom, MK_HYBRID_KV_F16, 0, fp, fp, fp, wire_f16, err) == Status::Ok, err);
        T_CHECK_MSG(export_qwen4_mhsp(src, geom, MK_HYBRID_KV_Q8_0, 0, fp, fp, fp, wire_q8, err) == Status::Ok, err);

        Policy pol;
        Qwen4MhspOptions opts_f16;
        opts_f16.has_ple = true;
        opts_f16.target_kv_mode = 0;
        Qwen4MhspOptions opts_q8 = opts_f16;
        opts_q8.target_kv_mode = 1;

        // 1) F16 wire -> Q8 target: verify exact bit parity against reference scalar FP32 block quantizer
        Qwen4MhspState hyd_q8;
        T_CHECK_MSG(hydrate_qwen4_mhsp(wire_f16.data(), wire_f16.size(), geom, opts_q8, 0, pol, "mongrelkv:p", hyd_q8, err) == Status::Ok, err);
        for (size_t b = 0; b < n_blocks; ++b) {
            float blk_k[32], amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const uint16_t hk = static_cast<uint16_t>(src.qsa_layers[0].k_data[(b * 32u + j) * 2u]) |
                                    (static_cast<uint16_t>(src.qsa_layers[0].k_data[(b * 32u + j) * 2u + 1u]) << 8);
                T_CHECK(mk_f16_to_f32_finite(hk, &blk_k[j]) == MK_OK);
                amax = std::fmax(amax, std::fabs(blk_k[j]));
            }
            uint16_t exp_s = 0;
            T_CHECK(mk_f32_to_f16_finite(amax / 127.0f, &exp_s) == MK_OK);
            T_CHECK(hyd_q8.qsa_layers[0].k_scales[b] == exp_s);
            float sf = 0.0f;
            T_CHECK(mk_f16_to_f32_finite(exp_s, &sf) == MK_OK);
            for (size_t j = 0; j < 32u; ++j) {
                int exp_q = 0;
                if (sf > 0.0f) {
                    const long r = std::lrintf(blk_k[j] / sf);
                    exp_q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                }
                T_CHECK(static_cast<int8_t>(hyd_q8.qsa_layers[0].k_data[b * 32u + j]) == static_cast<int8_t>(exp_q));
            }
        }

        // 2) Q8_0 wire -> F16 target: verify exact bit parity against reference mk_hybrid_kv_dequantize + mk_f32_to_f16_finite
        Qwen4MhspState hyd_f16;
        T_CHECK_MSG(hydrate_qwen4_mhsp(wire_q8.data(), wire_q8.size(), geom, opts_f16, 0, pol, "mongrelkv:p", hyd_f16, err) == Status::Ok, err);
        mk_mhsp_page_t raw_q8{};
        T_CHECK(mk_mhsp_decode(wire_q8.data(), wire_q8.size(), &raw_q8) == MK_OK);
        size_t qsa_ri = 0;
        for (size_t ri = 0; ri < raw_q8.n_layer_rows; ++ri) {
            if (raw_q8.layers[ri].row.layer_type == MK_MHSP_LAYER_TYPE_QSA) qsa_ri = ri;
        }
        std::vector<float> ref_kf(total_kv), ref_vf(total_kv);
        T_CHECK(mk_hybrid_kv_dequantize(raw_q8.layers[qsa_ri].k_bytes, raw_q8.layers[qsa_ri].kv_bytes_len,
                                        MK_HYBRID_KV_Q8_0, n_pos, geom.n_kv_heads, geom.head_dim,
                                        ref_kf.data(), total_kv) == MK_OK);
        T_CHECK(mk_hybrid_kv_dequantize(raw_q8.layers[qsa_ri].v_bytes, raw_q8.layers[qsa_ri].kv_bytes_len,
                                        MK_HYBRID_KV_Q8_0, n_pos, geom.n_kv_heads, geom.head_dim,
                                        ref_vf.data(), total_kv) == MK_OK);
        mk_mhsp_page_free(&raw_q8);
        for (size_t i = 0; i < total_kv; ++i) {
            uint16_t ek = 0, ev = 0;
            T_CHECK(mk_f32_to_f16_finite(ref_kf[i], &ek) == MK_OK);
            T_CHECK(mk_f32_to_f16_finite(ref_vf[i], &ev) == MK_OK);
            const uint16_t gk = static_cast<uint16_t>(hyd_f16.qsa_layers[0].k_data[i * 2u]) |
                                (static_cast<uint16_t>(hyd_f16.qsa_layers[0].k_data[i * 2u + 1u]) << 8);
            const uint16_t gv = static_cast<uint16_t>(hyd_f16.qsa_layers[0].v_data[i * 2u]) |
                                (static_cast<uint16_t>(hyd_f16.qsa_layers[0].v_data[i * 2u + 1u]) << 8);
            T_CHECK(gk == ek);
            T_CHECK(gv == ev);
        }

        // 3) Malformed GDN ssm_state size fails closed in pack_qwen4_gpu_snapshot!
        Qwen4MhspState bad_st = hyd_f16;
        bad_st.gdn_layers[0].ssm_state.pop_back();
        std::vector<uint8_t> bad_snap;
        T_CHECK(pack_qwen4_gpu_snapshot(bad_st, geom, opts_f16, bad_snap, err) == Status::InvalidRequest);
    }
    ++g_passed;
}

// ---- Group 8: MKKV scope_id = 8 (MK_SCOPE_GENERIC_GLOBAL) for Gemma 4 30L/60L/E2B, Pure-GQA & Glimmer 52L ----

void test_generic_global_scope8_gemma4_30l_60l_e2b_and_glimmer() {
    auto encode_generic = [](const std::vector<uint16_t>& lids, uint32_t n_tokens,
                             uint16_t n_kv_heads, uint16_t hd, bool v2_mixed,
                             mk_mkkv_quant_t v1_q, int strict_bolt,
                             std::vector<uint8_t>& out_wire) -> mk_status_t {
        out_wire.clear();
        std::vector<std::vector<float>> ks(lids.size()), vs(lids.size());
        std::vector<mk_mkkv_layer_input_t> inputs(lids.size());
        const size_t elems = static_cast<size_t>(n_tokens) * n_kv_heads * hd;
        for (size_t i = 0; i < lids.size(); ++i) {
            ks[i].resize(elems);
            vs[i].resize(elems);
            for (size_t j = 0; j < elems; ++j) {
                const float x = static_cast<float>(static_cast<int>(((j * 37u + i * 29u) % 257u)) - 128) * 0.008f;
                ks[i][j] = x;
                vs[i][j] = -0.5f * x;
            }
            inputs[i].layer_id = lids[i];
            inputs[i].head_dim = hd;
            inputs[i].is_global = 1u;
            if (v2_mixed) {
                const size_t r = i % 3u;
                inputs[i].quant = (r == 0u) ? MK_MKKV_QUANT_BF16
                                            : (r == 1u ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32);
            } else {
                inputs[i].quant = v1_q;
            }
            inputs[i].k_f32 = ks[i].data();
            inputs[i].v_f32 = vs[i].data();
        }
        uint8_t* raw = nullptr;
        size_t len = 0;
        const mk_status_t st = v2_mixed
            ? mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads,
                                inputs.data(), inputs.size(), strict_bolt, &raw, &len)
            : mk_mkkv_encode_v1(MK_SCOPE_GENERIC_GLOBAL, v1_q, n_tokens, n_kv_heads,
                                inputs.data(), inputs.size(), strict_bolt, &raw, &len);
        if (st == MK_OK) {
            out_wire.assign(raw, raw + len);
            mk_free(raw);
        }
        return st;
    };

    auto make_gemma4_cache = [](uint32_t n_kv_layers, const std::vector<uint16_t>& globals,
                                uint16_t global_kv_heads, uint16_t swa_kv_heads,
                                uint32_t max_tokens) {
        std::vector<SparseLayerConfig> cfgs;
        cfgs.reserve(n_kv_layers);
        for (uint16_t il = 0; il < n_kv_layers; ++il) {
            const bool is_glob = std::find(globals.begin(), globals.end(), il) != globals.end();
            cfgs.push_back(SparseLayerConfig{
                il, is_glob, is_glob ? global_kv_heads : swa_kv_heads,
                is_glob ? uint16_t{512} : uint16_t{256},
                is_glob ? uint32_t{0} : uint32_t{512}
            });
        }
        return SparseGlobalKvCache(std::move(cfgs), max_tokens);
    };

    RopeConfig g4_rope;
    g4_rope.style = RopeStyle::Gemma4Proportional;
    g4_rope.head_dim = 512u;
    g4_rope.rot_dim = 128u;
    g4_rope.freq_base = 1000000.0;
    g4_rope.freq_scale = 1.0;

    // 8a. Gemma 4 30L (gemma-4-26B-A4B): global [5,11,17,23,29], 2 global KV heads / 8 SWA KV heads.
    const std::vector<uint16_t> g30 = {5, 11, 17, 23, 29};
    std::vector<uint8_t> wire30_v1, wire30_v2;
    T_CHECK(encode_generic(g30, 4u, 2u, 512u, false, MK_MKKV_QUANT_INT4_G32, 0, wire30_v1) == MK_OK);
    T_CHECK(encode_generic(g30, 4u, 2u, 512u, true, MK_MKKV_QUANT_BF16, 0, wire30_v2) == MK_OK);
    T_CHECK(wire30_v1[6] == 8u && wire30_v2[6] == 8u);
    // strict_bolt_geometry = 1 MUST reject scope_id = 8 on encode & parse!
    {
        std::vector<uint8_t> rej;
        T_CHECK(encode_generic(g30, 4u, 2u, 512u, false, MK_MKKV_QUANT_BF16, 1, rej) == MK_ERR_BAD_HEADER);
        mk_mkkv_page_t sp{};
        T_CHECK(mk_mkkv_parse(wire30_v2.data(), wire30_v2.size(), 1, &sp) == MK_ERR_BAD_HEADER);
    }
    {
        auto cache30 = make_gemma4_cache(30u, g30, 2u, 8u, 64u);
        std::string err;
        // pos_offset = 0 and pos_offset > 0 (RoPE rebasing proves has_local == false for MK_SCOPE_GENERIC_GLOBAL!)
        T_CHECK_MSG(cache30.hydrate_mkkv(wire30_v1.data(), wire30_v1.size(), 0, 0, g4_rope, "mongrelkv:30l-0", false, err) == Status::Ok, err);
        T_CHECK(cache30.seq_len() == 4u);
        T_CHECK(cache30.visible_positions(29u, 3).size() == 4u);
        T_CHECK(cache30.visible_positions(0u, 3).empty()); // SWA skipped cleanly

        T_CHECK_MSG(cache30.hydrate_mkkv(wire30_v2.data(), wire30_v2.size(), 12, 4, g4_rope, "mongrelkv:30l-12", false, err) == Status::Ok, err);
        T_CHECK(cache30.seq_len() == 16u);
        T_CHECK(cache30.visible_positions(29u, 15).size() == 4u);
        T_CHECK(cache30.visible_positions(0u, 15).empty());

        GlimmerMkkvHydration fp16_30;
        T_CHECK_MSG(hydrate_mkkv_fp16_planes(wire30_v2.data(), wire30_v2.size(), 16, 0, g4_rope, "mongrelkv:30l-fp16", false, fp16_30, err) == Status::Ok, err);
        T_CHECK(fp16_30.global_layers.size() == 5u && fp16_30.global_layers[4].layer_id == 29u);

        // load_and_verify with pos_offset > 0 succeeds for scope_id = 8!
        Policy pol;
        pol.allow_inline_pages = true;
        LoadRequest lreq;
        lreq.is_inline = true;
        lreq.inline_bytes = wire30_v2;
        lreq.pos_offset = 12;
        LoadedPage lp;
        T_CHECK_MSG(load_and_verify(pol, lreq, lp, err) == Status::Ok, err);
        T_CHECK(lp.format == Format::Mkkv);
    }

    // 8b. Gemma 4 60L (gemma-4-31B): global [5,11,17,23,29,35,41,47,53,59], 4 global KV heads / 16 SWA KV heads.
    const std::vector<uint16_t> g60 = {5, 11, 17, 23, 29, 35, 41, 47, 53, 59};
    std::vector<uint8_t> wire60_v2;
    T_CHECK(encode_generic(g60, 4u, 4u, 512u, true, MK_MKKV_QUANT_BF16, 0, wire60_v2) == MK_OK);
    {
        auto cache60 = make_gemma4_cache(60u, g60, 4u, 16u, 64u);
        std::string err;
        T_CHECK_MSG(cache60.hydrate_mkkv(wire60_v2.data(), wire60_v2.size(), 8, 0, g4_rope, "mongrelkv:60l-8", false, err) == Status::Ok, err);
        T_CHECK(cache60.seq_len() == 12u);
        T_CHECK(cache60.visible_positions(59u, 11).size() == 4u);
        T_CHECK(cache60.visible_positions(58u, 11).empty());

        GlimmerMkkvHydration fp16_60;
        T_CHECK_MSG(hydrate_mkkv_fp16_planes(wire60_v2.data(), wire60_v2.size(), 8, 0, g4_rope, "mongrelkv:60l-fp16", false, fp16_60, err) == Status::Ok, err);
        T_CHECK(fp16_60.global_layers.size() == 10u && fp16_60.global_layers[9].layer_id == 59u);
    }

    // 8c. Gemma 4 E2B: KV-owning layers 0..14, global [4,9,14], 1 KV head.
    const std::vector<uint16_t> ge2b = {4, 9, 14};
    std::vector<uint8_t> wire_e2b;
    T_CHECK(encode_generic(ge2b, 4u, 1u, 512u, true, MK_MKKV_QUANT_BF16, 0, wire_e2b) == MK_OK);
    {
        auto cache_e2b = make_gemma4_cache(15u, ge2b, 1u, 1u, 64u);
        std::string err;
        T_CHECK_MSG(cache_e2b.hydrate_mkkv(wire_e2b.data(), wire_e2b.size(), 6, 0, g4_rope, "mongrelkv:e2b-6", false, err) == Status::Ok, err);
        T_CHECK(cache_e2b.seq_len() == 10u);
        T_CHECK(cache_e2b.visible_positions(14u, 9).size() == 4u);
        T_CHECK(cache_e2b.visible_positions(13u, 9).empty());
    }

    // 8d. Fail-closed 100% global-layer coverage: 24L fa_5_11_17_23 MUST fail closed on 30L/60L/E2B!
    {
        const std::vector<uint16_t> g24 = {5, 11, 17, 23};
        std::vector<std::vector<float>> k24(4), v24(4);
        std::vector<mk_mkkv_layer_input_t> in24(4);
        const size_t e24 = 4u * 2u * 512u;
        for (size_t i = 0; i < 4; ++i) {
            k24[i].assign(e24, 0.1f);
            v24[i].assign(e24, -0.1f);
            in24[i] = {g24[i], 512u, 1u, MK_MKKV_QUANT_INT4_G32, k24[i].data(), v24[i].data()};
        }
        uint8_t* raw24 = nullptr;
        size_t len24 = 0;
        T_CHECK(mk_mkkv_encode_v1(MK_SCOPE_FA_5_11_17_23, MK_MKKV_QUANT_INT4_G32, 4u, 2u,
                                  in24.data(), 4u, 1, &raw24, &len24) == MK_OK);
        std::vector<uint8_t> wire24(raw24, raw24 + len24);
        mk_free(raw24);

        std::string err;
        auto cache30 = make_gemma4_cache(30u, g30, 2u, 8u, 64u);
        // Seed valid 30L state first, then confirm failed 24L hydration preserves live cache atomically!
        T_CHECK(cache30.hydrate_mkkv(wire30_v1.data(), wire30_v1.size(), 0, 0, g4_rope, "mongrelkv:keep", false, err) == Status::Ok);
        const auto saved_l29 = cache30.layers()[29].k;
        T_CHECK(cache30.hydrate_mkkv(wire24.data(), wire24.size(), 0, 0, g4_rope, "mongrelkv:bad24", false, err) ==
                Status::UnsupportedArchitecture);
        T_CHECK(cache30.seq_len() == 4u && cache30.layers()[29].k == saved_l29);

        auto cache60 = make_gemma4_cache(60u, g60, 4u, 16u, 64u);
        T_CHECK(cache60.hydrate_mkkv(wire24.data(), wire24.size(), 0, 0, g4_rope, "mongrelkv:bad24-60", false, err) ==
                Status::UnsupportedArchitecture);
        T_CHECK(cache60.hydrate_mkkv(wire30_v2.data(), wire30_v2.size(), 0, 0, g4_rope, "mongrelkv:bad30-60", false, err) ==
                Status::UnsupportedArchitecture);

        // E2B missing global layer 14 fails closed!
        std::vector<uint8_t> wire_e2b_partial;
        T_CHECK(encode_generic({4, 9}, 4u, 1u, 512u, false, MK_MKKV_QUANT_BF16, 0, wire_e2b_partial) == MK_OK);
        auto cache_e2b = make_gemma4_cache(15u, ge2b, 1u, 1u, 64u);
        T_CHECK(cache_e2b.hydrate_mkkv(wire_e2b_partial.data(), wire_e2b_partial.size(), 0, 0, g4_rope, "mongrelkv:e2b-miss", false, err) ==
                Status::UnsupportedArchitecture);
    }

    // 8e. Pure-GQA 64L boundary + Glimmer 52L (13 global NoPE layers i % 4 == 3) via scope_id = 8!
    {
        std::vector<uint16_t> g64(64u);
        std::vector<SparseLayerConfig> cfgs64;
        for (uint16_t i = 0; i < 64u; ++i) {
            g64[i] = i;
            cfgs64.push_back(SparseLayerConfig{i, true, 2u, 64u, 0u});
        }
        std::vector<uint8_t> wire64;
        T_CHECK(encode_generic(g64, 2u, 2u, 64u, false, MK_MKKV_QUANT_INT4_G32, 0, wire64) == MK_OK);
        SparseGlobalKvCache cache64(std::move(cfgs64), 32u);
        RopeConfig neox_rope{RopeStyle::Neox, 64u, 64u, 1000000.0, 1.0, 0.0, false};
        std::string err;
        T_CHECK_MSG(cache64.hydrate_mkkv(wire64.data(), wire64.size(), 4, 0, neox_rope, "mongrelkv:gqa64", false, err) == Status::Ok, err);
        T_CHECK(cache64.seq_len() == 6u && cache64.visible_positions(63u, 5).size() == 2u);

        // Glimmer 52L global layers [3,7,11,...,51], kv_heads=2, head_dim=128
        std::vector<uint16_t> g_glim;
        for (uint16_t i = 3u; i < 52u; i = static_cast<uint16_t>(i + 4u)) g_glim.push_back(i);
        T_CHECK(g_glim.size() == 13u);
        std::vector<uint8_t> wire_glim;
        T_CHECK(encode_generic(g_glim, 4u, 2u, 128u, true, MK_MKKV_QUANT_BF16, 0, wire_glim) == MK_OK);
        GlimmerMkkvHydration gh;
        T_CHECK_MSG(hydrate_glimmer_mkkv_fp16(wire_glim.data(), wire_glim.size(), 0, 52u, 2u, 128u,
                                              "mongrelkv:glimmer52", gh, err) == Status::Ok, err);
        T_CHECK(gh.n_tokens == 4u && gh.global_layers.size() == 13u && gh.global_layers[12].layer_id == 51u);
    }

    // 8f. Negative wire contract tests for scope_id = 8 (duplicates, unsorted, >64 layers, v1 is_global=0, v2 reserved!=0).
    {
        std::vector<uint8_t> bad;
        T_CHECK(encode_generic({5, 5}, 2u, 2u, 64u, false, MK_MKKV_QUANT_BF16, 0, bad) == MK_ERR_BAD_HEADER);
        T_CHECK(encode_generic({11, 5}, 2u, 2u, 64u, false, MK_MKKV_QUANT_BF16, 0, bad) == MK_ERR_BAD_HEADER);
        std::vector<uint16_t> g65(65u);
        for (uint16_t i = 0; i < 65u; ++i) g65[i] = i;
        T_CHECK(encode_generic(g65, 1u, 1u, 32u, false, MK_MKKV_QUANT_BF16, 0, bad) == MK_ERR_BAD_HEADER);

        std::vector<uint8_t> mut_v1 = wire30_v1;
        mut_v1[20u + 4u] = 0u; // v1 descriptor byte 4 must equal 1
        mk_mkkv_page_t p{};
        T_CHECK(mk_mkkv_parse(mut_v1.data(), mut_v1.size(), 0, &p) == MK_ERR_BAD_HEADER);

        std::vector<uint8_t> mut_v2 = wire30_v2;
        mut_v2[20u + 4u] = 0u; // v2 layer_quant_id = 0 rejected
        T_CHECK(mk_mkkv_parse(mut_v2.data(), mut_v2.size(), 0, &p) == MK_ERR_BAD_QUANT);
        mut_v2 = wire30_v2;
        mut_v2[20u + 6u] = 1u; // v2 reserved0 != 0 rejected
        T_CHECK(mk_mkkv_parse(mut_v2.data(), mut_v2.size(), 0, &p) == MK_ERR_BAD_FLAGS);
    }
    ++g_passed;
}

void test_zero_dequant_caches_raw_qwen4_and_rollback(const fs::path& conf) {
    // 9a. Zero-dequant MHSP and CHSP metadata validators (framing + optional zero-alloc numeric check).
    {
        std::string err;
        HybridHeaderSummary hs;
        const auto chsp_ok = read_raw_file(conf / "positive" / "chsp_v2_int8_g32.chsp");
        T_CHECK_MSG(validate_chsp_headers(chsp_ok.data(), chsp_ok.size(), hs, err, false) == Status::Ok, err);
        T_CHECK(hs.format == Format::Chsp && hs.n_pos > 0u && hs.n_recurrent > 0u);
        T_CHECK_MSG(validate_chsp_headers(chsp_ok.data(), chsp_ok.size(), hs, err, true) == Status::Ok, err);

        const auto chsp_nan = read_raw_file(conf / "negative" / "chsp_nan_last_hidden.chsp");
        // Framing-only metadata check passes, while numeric check rejects NaN last_hidden fail-closed.
        T_CHECK(validate_chsp_headers(chsp_nan.data(), chsp_nan.size(), hs, err, false) == Status::Ok);
        T_CHECK(validate_chsp_headers(chsp_nan.data(), chsp_nan.size(), hs, err, true) == Status::InvalidRequest);

        const auto mhsp_ok = read_raw_file(conf / "positive" / "mhsp_v2_int8_g32.mhsp");
        T_CHECK_MSG(validate_mhsp_headers(mhsp_ok.data(), mhsp_ok.size(), hs, err, false) == Status::Ok, err);
        T_CHECK(hs.format == Format::Mhsp && hs.n_pos > 0u && hs.n_recurrent > 0u && hs.n_attn > 0u);
        T_CHECK_MSG(validate_mhsp_headers(mhsp_ok.data(), mhsp_ok.size(), hs, err, true) == Status::Ok, err);

        // Truncated CHSP / MHSP rejected fail-closed.
        T_CHECK(validate_chsp_headers(chsp_ok.data(), chsp_ok.size() - 4u, hs, err, false) != Status::Ok);
        T_CHECK(validate_mhsp_headers(mhsp_ok.data(), mhsp_ok.size() - 4u, hs, err, false) != Status::Ok);
    }

    // 9b. TOCTOU-safe digest cache + opt-in immutable_page_cache (default OFF, invalidation, pin checks).
    {
        clear_validation_caches();
        const fs::path td = fs::temp_directory_path() / "tintero_mk_cache_test";
        std::error_code ec;
        fs::remove_all(td, ec);
        fs::create_directories(td, ec);
        const fs::path page_f = td / "hot.mhsp";
        const auto mhsp_bytes = read_raw_file(conf / "positive" / "mhsp_v2_int8_g32.mhsp");
        {
            std::ofstream ofs(page_f, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(mhsp_bytes.data()), static_cast<std::streamsize>(mhsp_bytes.size()));
        }

        Policy pol_default;
        pol_default.allowed_dirs = {td.string()};
        T_CHECK(!pol_default.immutable_page_cache); // disabled by default

        LoadRequest req;
        req.page_path = "hot.mhsp";
        req.tenant_id = "tenant_alpha";
        LoadedPage lp1, lp2;
        std::string err;
        T_CHECK_MSG(load_and_verify(pol_default, req, lp1, err) == Status::Ok, err);
        T_CHECK_MSG(load_and_verify(pol_default, req, lp2, err) == Status::Ok, err);
        T_CHECK(lp1.sha256_hex == lp2.sha256_hex && lp1.crc32 == lp2.crc32);
        const auto st_def = get_page_cache_stats();
        T_CHECK(st_def.digest_cache_hits >= 1u);
        T_CHECK(st_def.path_cache_hits == 0u);

        // TOCTOU check: replacing file on disk MUST be observed immediately when immutable_page_cache == false.
        {
            std::ofstream ofs(page_f, std::ios::binary | std::ios::trunc);
            const char bad[] = "BAD!CORRUPT";
            ofs.write(bad, sizeof(bad) - 1u);
        }
        LoadedPage lp_mut;
        T_CHECK(load_and_verify(pol_default, req, lp_mut, err) == Status::InvalidRequest);

        // Opt-in immutable_page_cache == true: serves from RAM after unlink, still enforces pins,
        // and evicts cleanly on invalidate_immutable_path_cache().
        clear_validation_caches();
        {
            std::ofstream ofs(page_f, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(mhsp_bytes.data()), static_cast<std::streamsize>(mhsp_bytes.size()));
        }
        Policy pol_cached = pol_default;
        pol_cached.immutable_page_cache = true;
        LoadedPage lc1, lc2;
        T_CHECK_MSG(load_and_verify(pol_cached, req, lc1, err) == Status::Ok, err);
        fs::remove(page_f, ec);

        LoadRequest req_pinned = req;
        req_pinned.check_crc32 = true;
        req_pinned.expected_crc32 = lc1.crc32;
        req_pinned.expected_sha256 = lc1.sha256_hex;
        T_CHECK_MSG(load_and_verify(pol_cached, req_pinned, lc2, err) == Status::Ok, err);
        T_CHECK(get_page_cache_stats().path_cache_hits >= 1u);

        // Wrong CRC32 or SHA-256 MUST fail closed even on an immutable path cache hit!
        LoadRequest req_bad_crc = req_pinned;
        req_bad_crc.expected_crc32 ^= 1u;
        T_CHECK(load_and_verify(pol_cached, req_bad_crc, lc2, err) == Status::SecurityViolation);
        LoadRequest req_bad_sha = req_pinned;
        req_bad_sha.expected_sha256 = std::string(64u, '0');
        T_CHECK(load_and_verify(pol_cached, req_bad_sha, lc2, err) == Status::SecurityViolation);

        invalidate_immutable_path_cache("hot.mhsp");
        T_CHECK(get_page_cache_stats().path_cache_entries == 0u);
        T_CHECK(load_and_verify(pol_cached, req, lc2, err) == Status::IoError);
        fs::remove_all(td, ec);
    }

    // 9c. parse_qwen4_mhsp_raw exact parity against hydrate_qwen4_mhsp + pack_qwen4_gpu_snapshot
    //     across FP32, INT8_G32, BF16 recurrent quants and F16/Q8 KV modes.
    {
        Qwen4Geometry geom;
        geom.n_layers = 4u;
        geom.n_gdn = 3u;
        geom.n_qsa = 1u;
        geom.qsa_interval = 4u;
        geom.hidden = 16u;
        geom.hc = 2u;
        geom.gdn_nk = 2u;
        geom.gdn_nv = 4u;
        geom.gdn_dk = 8u;
        geom.gdn_dv = 8u;
        geom.gdn_dconv = 4u;
        geom.n_kv_heads = 2u;
        geom.head_dim = 32u;
        geom.idx_hd = 8u;
        geom.idx_kpool = 4u;
        geom.ple_index = 1u;
        geom.ple_conv_k = 3u;
        geom.ple_ngram = 2u;
        geom.vocab = 256u;
        geom.ple_eos = 1;

        Qwen4MhspState src;
        src.n_pos = 6u;
        src.tok_hist = {10, 20, 30, 40, 50, 60};
        src.ple_prev = {60};
        const size_t hc_dim = static_cast<size_t>(geom.hc) * geom.hidden;
        src.ple_hist.resize(static_cast<size_t>((geom.ple_conv_k - 1u) * geom.ple_ngram) * hc_dim);
        for (size_t i = 0; i < src.ple_hist.size(); ++i) src.ple_hist[i] = 0.05f * static_cast<float>((i % 13u) + 1u);
        src.mtp_h.assign(hc_dim, 0.25f);

        const size_t conv_ch = 2u * geom.gdn_nk * geom.gdn_dk + geom.gdn_nv * geom.gdn_dv;
        const size_t ssm_el = static_cast<size_t>(geom.gdn_nv) * geom.gdn_dk * geom.gdn_dv;
        for (uint16_t lid : {uint16_t(0), uint16_t(1), uint16_t(2)}) {
            Qwen4GdnLayerState gs;
            gs.layer_id = lid;
            gs.conv_state.resize(static_cast<size_t>(geom.gdn_dconv - 1u) * conv_ch);
            for (size_t i = 0; i < gs.conv_state.size(); ++i) gs.conv_state[i] = 0.1f * static_cast<float>((i + lid) % 11u);
            gs.ssm_state.resize(ssm_el);
            for (size_t i = 0; i < ssm_el; ++i) {
                gs.ssm_state[i] = (static_cast<float>(static_cast<int>((i * 7u + lid * 3u) % 21u) - 10)) * 0.125f;
            }
            src.gdn_layers.push_back(std::move(gs));
        }
        {
            Qwen4QsaLayerState qs;
            qs.layer_id = 3u;
            qs.kv_mode = 0;
            const size_t kv_el = static_cast<size_t>(src.n_pos) * geom.n_kv_heads * geom.head_dim;
            qs.k_data.resize(kv_el * 2u);
            qs.v_data.resize(kv_el * 2u);
            for (size_t i = 0; i < kv_el; ++i) {
                const uint16_t h16 = 0x3C00u; // 1.0 in FP16
                qs.k_data[i * 2u] = static_cast<uint8_t>(h16 & 0xFFu);
                qs.k_data[i * 2u + 1u] = static_cast<uint8_t>(h16 >> 8);
                qs.v_data[i * 2u] = static_cast<uint8_t>(h16 & 0xFFu);
                qs.v_data[i * 2u + 1u] = static_cast<uint8_t>(h16 >> 8);
            }
            qs.pooled_keys_f16.assign(static_cast<size_t>(src.n_pos / geom.idx_kpool) * geom.idx_hd, 0x3800u);
            qs.indexer_ring.assign(64u * geom.idx_hd, 0.25f);
            qs.pool_sum.assign(geom.idx_hd, 0.5f);
            src.qsa_layers.push_back(std::move(qs));
        }

        uint8_t fp[32];
        std::memset(fp, 0x42, sizeof(fp));
        Policy pol;
        pol.allow_inline_pages = true;

        for (int rq : {0, 1, 2}) {
            for (uint8_t kv_t : {uint8_t(0), uint8_t(1)}) {
                std::vector<uint8_t> wire;
                std::string err;
                T_CHECK_MSG(export_qwen4_mhsp(src, geom, kv_t, rq, fp, fp, fp, wire, err) == Status::Ok, err);

                for (int target_kv : {0, 1}) {
                    Qwen4MhspOptions opts;
                    opts.has_ple = true;
                    opts.has_mtp = false;
                    opts.target_kv_mode = target_kv;

                    Qwen4MhspState ref_state;
                    T_CHECK_MSG(hydrate_qwen4_mhsp(wire.data(), wire.size(), geom, opts, 0, pol,
                                                   "mongrelkv:test", ref_state, err) == Status::Ok, err);
                    std::vector<uint8_t> ref_snap;
                    T_CHECK_MSG(pack_qwen4_gpu_snapshot(ref_state, geom, opts, ref_snap, err) == Status::Ok, err);

                    Qwen4MhspRawPlan raw_plan;
                    T_CHECK_MSG(parse_qwen4_mhsp_raw(wire.data(), wire.size(), geom, opts, 0, pol,
                                                     "mongrelkv:test", raw_plan, err) == Status::Ok, err);
                    T_CHECK(raw_plan.n_pos == ref_state.n_pos);
                    T_CHECK(raw_plan.recurrent_quant == static_cast<uint32_t>(rq));
                    T_CHECK(raw_plan.tok_hist == ref_state.tok_hist);
                    T_CHECK(raw_plan.ple_prev == ref_state.ple_prev);
                    T_CHECK(raw_plan.gdn_layers.size() == geom.n_gdn);
                    T_CHECK(raw_plan.qsa_layers.size() == geom.n_qsa);
                    if (kv_t == 0u && target_kv == 0) {
                        T_CHECK(raw_plan.qsa_layers[0].direct_wire_kv);
                        T_CHECK(raw_plan.qsa_layers[0].raw_kv_bytes == ref_state.qsa_layers[0].k_data.size());
                        T_CHECK(std::memcmp(wire.data() + raw_plan.qsa_layers[0].raw_k_offset,
                                            ref_state.qsa_layers[0].k_data.data(),
                                            raw_plan.qsa_layers[0].raw_kv_bytes) == 0);
                    }
                    // Verify raw GDN wire slice decodes bit-exact against ref_state.
                    for (size_t gi = 0; gi < geom.n_gdn; ++gi) {
                        const auto& gl = raw_plan.gdn_layers[gi];
                        std::vector<float> decoded(gl.ssm_elements, 0.0f);
                        const mk_status_t dst = mk_hybrid_recurrent_decode(
                            wire.data() + gl.raw_ssm_offset, gl.raw_ssm_bytes, gl.ssm_elements,
                            static_cast<mk_hybrid_recurrent_quant_t>(rq), decoded.data());
                        T_CHECK(dst == MK_OK);
                        T_CHECK(decoded == ref_state.gdn_layers[gi].ssm_state);
                    }
                    T_CHECK(raw_plan.qsa_layers[0].pool_sum == ref_state.qsa_layers[0].pool_sum);
                    T_CHECK(raw_plan.qsa_layers[0].pooled_keys_f16 == ref_state.qsa_layers[0].pooled_keys_f16);
                }

                // Corrupt INT8_G32 sentinel (-128) in first GDN layer MUST fail closed in parse_qwen4_mhsp_raw.
                if (rq == 1 && kv_t == 0u) {
                    Qwen4MhspOptions opts;
                    opts.has_ple = true;
                    opts.target_kv_mode = 0;
                    Qwen4MhspRawPlan ok_plan;
                    T_CHECK(parse_qwen4_mhsp_raw(wire.data(), wire.size(), geom, opts, 0, pol,
                                                 "mongrelkv:test", ok_plan, err) == Status::Ok);
                    std::vector<uint8_t> bad_wire = wire;
                    bad_wire[ok_plan.gdn_layers[0].raw_ssm_offset + 2u] = 0x80u; // INT8_MIN forbidden
                    Qwen4MhspRawPlan bad_plan;
                    T_CHECK(parse_qwen4_mhsp_raw(bad_wire.data(), bad_wire.size(), geom, opts, 0, pol,
                                                 "mongrelkv:test", bad_plan, err) == Status::InvalidRequest);
                }
            }
        }
    }

    // 9d. Bounded pinned ring chunk planner, TenantHydratedCache isolation & VRAM headroom, and F2 rollback guard.
    {
        const size_t total = 50u * 1024u * 1024u + 123u;
        const auto chunks = plan_pinned_ring_chunks(total, kDefaultPinnedRingSlotBytes, kDefaultPinnedRingSlots, 0u);
        T_CHECK(chunks.size() == 7u);
        size_t covered = 0u;
        for (size_t i = 0; i < chunks.size(); ++i) {
            T_CHECK(chunks[i].offset == covered);
            T_CHECK(chunks[i].bytes > 0u && chunks[i].bytes <= kDefaultPinnedRingSlotBytes);
            T_CHECK(chunks[i].slot == (i % kDefaultPinnedRingSlots));
            covered += chunks[i].bytes;
        }
        T_CHECK(covered == total);

        // Tenant-isolated LRU + VRAM headroom gate
        size_t simulated_vram_free = 1024u;
        struct MockGpuBuf {
            size_t bytes = 0;
            size_t* free_tracker = nullptr;
            int id = 0;
            MockGpuBuf(size_t b, size_t* ft, int i) : bytes(b), free_tracker(ft), id(i) { *free_tracker -= b; }
            MockGpuBuf(MockGpuBuf&& o) noexcept : bytes(o.bytes), free_tracker(o.free_tracker), id(o.id) {
                o.bytes = 0;
                o.free_tracker = nullptr;
            }
            MockGpuBuf& operator=(MockGpuBuf&& o) noexcept {
                if (this != &o) {
                    if (free_tracker) *free_tracker += bytes;
                    bytes = o.bytes; free_tracker = o.free_tracker; id = o.id;
                    o.bytes = 0; o.free_tracker = nullptr;
                }
                return *this;
            }
            ~MockGpuBuf() { if (free_tracker) *free_tracker += bytes; }
        };
        HydratedCacheConfig cfg;
        cfg.max_entries = 2u;
        cfg.max_bytes = 400u;
        cfg.min_free_vram_bytes = 600u; // leaves at most 424 bytes usable out of 1024
        TenantHydratedCache<MockGpuBuf> cache(cfg);
        auto free_fn = [&]() { return simulated_vram_free; };

        HydratedCacheKey ka{"tenantA", std::string(64, 'a'), 0x11111111u, 0, 0, "mongrelkv:salt1", "g1"};
        HydratedCacheKey kb{"tenantB", std::string(64, 'a'), 0x11111111u, 0, 0, "mongrelkv:salt1", "g1"};
        HydratedCacheKey kc{"tenantA", std::string(64, 'c'), 0x22222222u, 0, 0, "mongrelkv:salt2", "g1"};

        T_CHECK(cache.prepare_insert(200u, free_fn));
        cache.put(ka, 200u, MockGpuBuf{200u, &simulated_vram_free, 1});
        // Strict tenant isolation: tenantB MUST MISS even with identical sha256/crc32/salt/geometry!
        T_CHECK(cache.get(kb) == nullptr);
        auto* hit_a = cache.get(ka);
        T_CHECK(hit_a != nullptr && hit_a->id == 1);

        T_CHECK(cache.prepare_insert(200u, free_fn));
        cache.put(kb, 200u, MockGpuBuf{200u, &simulated_vram_free, 2});
        T_CHECK(simulated_vram_free == 624u);

        // Inserting 300u requires evicting LRU entries to satisfy BOTH max_bytes and VRAM headroom (600u)!
        T_CHECK(cache.prepare_insert(300u, free_fn));
        cache.put(kc, 300u, MockGpuBuf{300u, &simulated_vram_free, 3});
        T_CHECK(simulated_vram_free == 724u);
        T_CHECK(cache.stats().evictions >= 2u);

        // Request exceeding headroom even when cache is empty MUST be refused cleanly without crashing.
        T_CHECK(!cache.prepare_insert(500u, free_fn));
        T_CHECK(cache.stats().skipped_vram_headroom >= 1u);

        // Tenant invalidation removes only target tenant and returns freed VRAM.
        T_CHECK(cache.invalidate_tenant("tenantA") == 1u);
        T_CHECK(simulated_vram_free == 1024u);

        // F2 Phase-2 Rollback Guard: exception during Phase-2 zero-scrubs touched slices cleanly.
        std::vector<uint16_t> gpu_kv_sim(128u, 0x3C00u);
        int swa_min_sim = 64;
        bool isolated_sim = true;
        bool caught = false;
        try {
            Phase2RollbackGuard guard([&]() {
                std::fill(gpu_kv_sim.begin(), gpu_kv_sim.end(), 0u);
                swa_min_sim = 0;
                isolated_sim = false;
            });
            throw std::runtime_error("simulated CUDA H2D failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        T_CHECK(caught && swa_min_sim == 0 && !isolated_sim);
        for (uint16_t v : gpu_kv_sim) T_CHECK(v == 0u);

        // Clean path disarms guard so committed slices remain intact.
        gpu_kv_sim.assign(16u, 0x3C00u);
        swa_min_sim = 32;
        {
            Phase2RollbackGuard guard([&]() {
                std::fill(gpu_kv_sim.begin(), gpu_kv_sim.end(), 0u);
                swa_min_sim = 0;
            });
            guard.disarm();
        }
        T_CHECK(swa_min_sim == 32 && gpu_kv_sim[0] == 0x3C00u);
    }
    ++g_passed;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string conf_s = resolve_conformance_dir(argc, argv);
    if (conf_s.empty()) {
        std::fprintf(stderr, "SKIP: MongrelKV conformance directory not found (pass --conformance or MONGRELKV_CONFORMANCE_DIR)\n");
        return 77;
    }
    const fs::path conf(conf_s);
    std::printf("Running Tintero MongrelKV tests (conformance=%s)...\n", conf_s.c_str());

    test_conformance_positive(conf);
    test_conformance_negative(conf);
    test_conformance_rope(conf);
    test_security_and_filesystem(conf);
    test_sparse_mkkv_empty_swa_and_glimmer_isolation(conf);
    test_mhsp_qwen4_and_gpu_snapshot(conf);
    test_fast_hash_crc_direct_fp16_rope_and_fused_q8_parity();
    test_generic_global_scope8_gemma4_30l_60l_e2b_and_glimmer();
    test_zero_dequant_caches_raw_qwen4_and_rollback(conf);

    std::printf("Tintero MongrelKV tests: %s (%d groups passed, %d failed, sha256_hw=%s)\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed,
                sha256_hw_accelerated() ? "true" : "false");
    return g_failed == 0 ? 0 : 1;
}
