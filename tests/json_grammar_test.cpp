#include "json_grammar.hpp"
#include "ik2/ik2_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace tintero::json_grammar;
using namespace ik2::engine;

namespace {

int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void check_throws_schema_error(std::string_view schema, bool strict_root = false, const char* label = "") {
    ++g_checks;
    try {
        (void)CompiledSchema::compile(schema, strict_root);
        std::cerr << "FAIL: expected SchemaError for " << label << " (" << schema << ")\n";
        std::exit(1);
    } catch (const SchemaError&) {
        // expected
    }
}

// Build a byte-level vocabulary (tokens 0..255 = raw single bytes, 256 = EOS, 257 = <think>, 258 = </think>,
// plus selected multi-byte / partial-UTF-8 BPE pieces).
struct TestVocab {
    Vocab vocab;
    int eos_id = 256;
    int think_start_id = 257;
    int think_end_id = 258;
    int tok_ni_prefix = -1;     // "\xe4\xbd" (first 2 bytes of '你')
    int tok_ni_suffix_q = -1;   // "\xa0\"" (last byte of '你' + closing quote)
    int tok_wave_prefix = -1;   // "\xf0\x9f\x8c" (first 3 bytes of '🌊')
    int tok_wave_suffix = -1;   // "\x8a" (last byte of '🌊')
    int tok_key_count = -1;     // "{\"count\":"
    int tok_num_close = -1;     // "42}"
    int tok_fence = -1;         // "```json\n"
    int tok_think_end_nl = -1;  // "</think>\n\n"
    int tok_think_end_json = -1;// "</think>\n{\"count\":"

    TestVocab() {
        std::vector<std::string> pieces;
        std::vector<bool> special;
        for (int b = 0; b < 256; ++b) {
            pieces.emplace_back(1, static_cast<char>(b));
            special.push_back(false);
        }
        pieces.push_back("<|im_end|>"); special.push_back(true);   // 256
        pieces.push_back("<think>");    special.push_back(false);  // 257
        pieces.push_back("</think>");   special.push_back(false);  // 258

        auto add = [&](std::string s) {
            const int id = static_cast<int>(pieces.size());
            pieces.push_back(std::move(s));
            special.push_back(false);
            return id;
        };
        tok_ni_prefix = add(std::string("\xe4\xbd", 2));
        tok_ni_suffix_q = add(std::string("\xa0\"", 2));
        tok_wave_prefix = add(std::string("\xf0\x9f\x8c", 3));
        tok_wave_suffix = add(std::string("\x8a", 1));
        tok_key_count = add("{\"count\":");
        tok_num_close = add("42}");
        tok_fence = add("```json\n");
        tok_think_end_nl = add("</think>\n\n");
        tok_think_end_json = add("</think>\n{\"count\":");

        vocab = Vocab::from_raw_pieces(pieces, special);
    }
};

bool matches_full_json(const CompiledSchema& schema, const TestVocab& tv, std::string_view json) {
    GrammarSession sess(schema, tv.vocab, {tv.eos_id});
    if (!sess.accept_bytes(json)) return false;
    return sess.is_complete() && sess.is_token_allowed(tv.eos_id);
}

void assert_mask_matches_pointwise(const GrammarSession& sess, const char* label) {
    std::vector<uint8_t> mask;
    sess.compute_allowed_mask(mask);
    check(mask.size() == sess.vocab_size(), "mask size matches vocab");
    for (size_t i = 0; i < mask.size(); ++i) {
        const bool expected = sess.is_token_allowed(static_cast<int>(i));
        if ((mask[i] != 0) != expected) {
            std::cerr << "FAIL [" << label << "]: mask mismatch at token " << i
                      << " mask=" << int(mask[i]) << " pointwise=" << int(expected) << '\n';
            std::exit(1);
        }
    }
    ++g_checks;
}

void test_basic_types_and_objects(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 0, "maximum": 10},
            "label": {"type": "string", "minLength": 2, "maxLength": 5},
            "ok": {"type": "boolean"},
            "opt": {"type": ["string", "null"]}
        },
        "required": ["count", "label"],
        "additionalProperties": false
    })", true);

    check(matches_full_json(schema, tv, R"({"count":3,"label":"abc"})"), "basic valid object");
    check(matches_full_json(schema, tv, R"( { "label" : "hi" , "count" : 10 , "ok" : true , "opt" : null } )"),
          "reordered keys with whitespace");
    check(matches_full_json(schema, tv, R"({"count":0,"label":"12345","opt":"yes"})"), "boundary values");

    // Violations
    check(!matches_full_json(schema, tv, R"({"count":3})"), "missing required label");
    check(!matches_full_json(schema, tv, R"({"count":11,"label":"ab"})"), "exceeds maximum");
    check(!matches_full_json(schema, tv, R"({"count":-1,"label":"ab"})"), "below minimum");
    check(!matches_full_json(schema, tv, R"({"count":3.5,"label":"ab"})"), "float for integer");
    check(!matches_full_json(schema, tv, R"({"count":true,"label":"ab"})"), "bool for integer");
    check(!matches_full_json(schema, tv, R"({"count":3,"label":"a"})"), "below minLength");
    check(!matches_full_json(schema, tv, R"({"count":3,"label":"abcdef"})"), "above maxLength");
    check(!matches_full_json(schema, tv, R"({"count":3,"label":"ab","extra":1})"), "additionalProperties=false");
    check(!matches_full_json(schema, tv, R"({"count":3,"count":4,"label":"ab"})"), "duplicate key rejected");
    check(!matches_full_json(schema, tv, R"([])"), "array for object root");
    check(!matches_full_json(schema, tv, R"(```json
{"count":3,"label":"ab"}
```)"), "markdown fence rejected");

    // Early rejection on invalid integer prefixes
    GrammarSession sess(schema, tv.vocab, {tv.eos_id});
    check(sess.accept_bytes(R"({"count":)"), "prefix to count value");
    assert_mask_matches_pointwise(sess, "object int value start");
    check(!sess.can_accept_byte('-'), "negative sign rejected immediately when minimum=0");
    check(sess.accept_byte('1'), "digit 1 accepted");
    check(sess.can_accept_byte('0'), "10 accepted");
    check(!sess.can_accept_byte('1'), "11 rejected immediately when maximum=10");
    check(sess.accept_byte('0'), "10 accepted");
    check(!sess.can_accept_byte('0'), "100 rejected immediately");
    check(sess.accept_byte(','), "comma closes number 10");
}

void test_additional_properties_schema_and_arrays(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": ["integer", "null"], "minimum": 0, "maximum": 10}
            }
        },
        "required": ["items"],
        "additionalProperties": {"type": "boolean"}
    })");

    check(matches_full_json(schema, tv, R"({"items":[1,null,10]})"), "nullable array valid");
    check(matches_full_json(schema, tv, R"({"items":[0],"flag":true,"other":false})"), "additionalProperties schema");
    check(!matches_full_json(schema, tv, R"({"items":[]})"), "minItems=1");
    check(!matches_full_json(schema, tv, R"({"items":[1,2,3,4]})"), "maxItems=3");
    check(!matches_full_json(schema, tv, R"({"items":[true]})"), "wrong array element type");
    check(!matches_full_json(schema, tv, R"({"items":[1],"flag":123})"), "additionalProperties schema mismatch");
}

void test_enum_const_combinators_and_refs(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "required": ["code", "date", "choice", "tag", "union", "merged"],
        "additionalProperties": false,
        "properties": {
            "code": {"$ref": "#/$defs/Code~1Type"},
            "date": {"$ref": "#/definitions/Date"},
            "choice": {"type": "integer", "oneOf": [{"minimum": 0}, {"maximum": 0}]},
            "tag": {"enum": ["alpha", "alphabet", null, 7]},
            "union": {
                "anyOf": [
                    {"type": "object", "properties": {"kind": {"const": "a"}, "x": {"type": "integer"}},
                     "required": ["kind", "x"], "additionalProperties": false},
                    {"type": "object", "properties": {"kind": {"const": "b"}, "y": {"type": "string"}},
                     "required": ["kind", "y"], "additionalProperties": false}
                ]
            },
            "merged": {
                "allOf": [
                    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                    {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}
                ]
            }
        },
        "$defs": {
            "Code/Type": {"type": "string", "allOf": [{"pattern": "^[A-Z]+$"}, {"minLength": 2}]}
        },
        "definitions": {
            "Date": {"type": "string", "format": "date"}
        }
    })");

    const std::string valid =
        R"({"code":"AB","date":"2024-02-29","choice":1,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1,"b":"ok"}})";
    check(matches_full_json(schema, tv, valid), "complex refs+combinators+format+pattern valid");
    check(matches_full_json(schema, tv,
        R"({"code":"XYZ","date":"2024-01-31","choice":-2,"tag":"alphabet","union":{"kind":"b","y":"hi"},"merged":{"b":"ok","a":2}})"),
        "complex alternate branch valid");
    check(matches_full_json(schema, tv,
        R"({"code":"ZZ","date":"2024-02-28","choice":5,"tag":7,"union":{"kind":"a","x":0},"merged":{"a":0,"b":""}})"),
        "enum integer valid");

    // oneOf rejects 0 because both minimum:0 and maximum:0 match!
    check(!matches_full_json(schema, tv,
        R"({"code":"AB","date":"2024-02-29","choice":0,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1,"b":"ok"}})"),
        "oneOf rejects ambiguous 0");
    // pattern rejects lowercase
    check(!matches_full_json(schema, tv,
        R"({"code":"Ab","date":"2024-02-29","choice":1,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1,"b":"ok"}})"),
        "pattern rejects lowercase");
    // minLength rejects 1 char
    check(!matches_full_json(schema, tv,
        R"({"code":"A","date":"2024-02-29","choice":1,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1,"b":"ok"}})"),
        "allOf minLength rejects 1 char");
    // format date rejects non-leap 2023-02-29
    check(!matches_full_json(schema, tv,
        R"({"code":"AB","date":"2023-02-29","choice":1,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1,"b":"ok"}})"),
        "date format rejects 2023-02-29");
    // union branch mismatch
    check(!matches_full_json(schema, tv,
        R"({"code":"AB","date":"2024-02-29","choice":1,"tag":"alpha","union":{"kind":"a","y":"nope"},"merged":{"a":1,"b":"ok"}})"),
        "anyOf rejects mismatched property");
    // allOf missing required key from second branch
    check(!matches_full_json(schema, tv,
        R"({"code":"AB","date":"2024-02-29","choice":1,"tag":"alpha","union":{"kind":"a","x":5},"merged":{"a":1}})"),
        "allOf rejects missing b");

    // Object/array enum values
    const auto obj_enum = CompiledSchema::compile(R"({"enum":[{"a":1},[true,false]]})");
    check(matches_full_json(obj_enum, tv, R"({ "a" : 1 })"), "object enum matches with whitespace");
    check(matches_full_json(obj_enum, tv, R"([true, false])"), "array enum matches");
    check(!matches_full_json(obj_enum, tv, R"({"a":2})"), "object enum rejects wrong value");
    check(!matches_full_json(obj_enum, tv, R"([true])"), "array enum rejects wrong length");
}

void test_numeric_bounds_and_multiple_of(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {
            "step": {"type": "integer", "minimum": -10, "maximum": 10, "multipleOf": 5},
            "prob": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
        },
        "required": ["step", "prob"],
        "additionalProperties": false
    })");

    check(matches_full_json(schema, tv, R"({"step":-10,"prob":0.5})"), "multipleOf & exclusive bounds valid");
    check(matches_full_json(schema, tv, R"({"step":0,"prob":0.001})"), "0 multipleOf 5 valid");
    check(matches_full_json(schema, tv, R"({"step":5,"prob":0.999})"), "5 multipleOf 5 valid");
    check(!matches_full_json(schema, tv, R"({"step":3,"prob":0.5})"), "3 not multipleOf 5");
    check(!matches_full_json(schema, tv, R"({"step":5,"prob":0})"), "exclusiveMinimum 0 rejects 0");
    check(!matches_full_json(schema, tv, R"({"step":5,"prob":1})"), "exclusiveMaximum 1 rejects 1");
    check(!matches_full_json(schema, tv, R"({"step":5,"prob":-0.1})"), "negative rejected for exclusiveMinimum 0");
}

void test_unsupported_keywords_and_bad_schemas() {
    check_throws_schema_error(R"({"type":"object","patternProperties":{"^a":{"type":"string"}}})", true, "patternProperties");
    check_throws_schema_error(R"({"type":"object","not":{"type":"null"}})", true, "not");
    check_throws_schema_error(R"({"type":"object","if":{"type":"object"},"then":{}})", true, "if/then");
    check_throws_schema_error(R"({"type":"array","uniqueItems":true})", false, "uniqueItems");
    check_throws_schema_error(R"({"type":"object","dependentRequired":{"a":["b"]}})", true, "dependentRequired");
    check_throws_schema_error(R"({"type":"array"})", true, "strict root object");
    check_throws_schema_error(R"({"type":"bogus"})", false, "invalid type");
    check_throws_schema_error(R"({"type":"object","$ref":"https://example.test/schema"})", false, "external ref");
    check_throws_schema_error(R"({"type":"object","properties":{"x":{"$ref":"#/$defs/missing"}}})", false, "missing ref");
    check_throws_schema_error(R"({"type":"object","properties":{"x":{"$ref":"#/$defs/loop"}},"$defs":{"loop":{"items":{"$ref":"#/$defs/loop"}}}})",
                              false, "cyclic ref");
    check_throws_schema_error(R"({"type":"object","properties":{"x":{"$ref":"#/$defs/a"}},"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}})",
                              false, "mutual cyclic ref");
    check_throws_schema_error(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["missing"],"additionalProperties":false})",
                              false, "unsatisfiable required");
    check_throws_schema_error(R"({"type":"string","minLength":5,"maxLength":2})", false, "minLength > maxLength");
    check_throws_schema_error(R"({"type":"string","pattern":"("})", false, "invalid regex");
    check_throws_schema_error(R"json({"type":"string","pattern":"(?=abc)"})json", false, "unsupported lookahead");
    check_throws_schema_error(R"({bad json)", false, "malformed JSON");
    check_throws_schema_error(R"({"type":"string","format":"nonexistent_format"})", false, "unknown format");

    // Deep non-cyclic reference chain > 24 levels
    std::string chain = R"({"type":"object","properties":{"v":{"$ref":"#/$defs/n0"}},"$defs":{)";
    for (int i = 0; i < 26; ++i) {
        if (i) chain += ",";
        chain += "\"n" + std::to_string(i) + "\":";
        if (i < 25) chain += R"({"$ref":"#/$defs/n)" + std::to_string(i + 1) + R"("})";
        else chain += R"({"type":"integer"})";
    }
    chain += "}}";
    check_throws_schema_error(chain, true, "depth > 24");
}

void test_multibyte_utf8_and_escapes(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 2}},
        "required": ["s"],
        "additionalProperties": false
    })");

    // Split 3-byte '你' (E4 BD A0) + 4-byte '🌊' (F0 9F 8C 8A) across BPE token boundaries!
    GrammarSession sess(schema, tv.vocab, {tv.eos_id});
    check(sess.accept_bytes(R"({"s":")"), "open string");
    assert_mask_matches_pointwise(sess, "simple string start");
    // Feed 3 bytes of 🌊 (incomplete 4-byte UTF-8)
    check(sess.accept_token(tv.tok_wave_prefix), "3-byte prefix of 4-byte emoji accepted");
    // Closing quote must be rejected mid-UTF-8!
    check(!sess.is_token_allowed(static_cast<int>('"')), "quote rejected mid-UTF-8");
    assert_mask_matches_pointwise(sess, "mid 4-byte utf8");
    // Complete 🌊 (char_count == 1)
    check(sess.accept_token(tv.tok_wave_suffix), "4th byte of emoji accepted");
    // Still minLength == 2, so closing quote must be rejected!
    check(!sess.is_token_allowed(static_cast<int>('"')), "quote rejected at len 1 < minLength 2");
    // Feed 2 bytes of '你'
    check(sess.accept_token(tv.tok_ni_prefix), "2-byte prefix of CJK char accepted");
    // Complete '你' AND close quote in a single token! (char_count == 2 == maxLength)
    check(sess.accept_token(tv.tok_ni_suffix_q), "final UTF-8 byte + quote accepted");
    check(sess.accept_byte('}'), "close object");
    check(sess.is_complete() && sess.is_token_allowed(tv.eos_id), "complete after split UTF-8");

    // Surrogate pair \uD83D\uDE00 counts as 1 codepoint + 'a' = 2 codepoints
    check(matches_full_json(schema, tv, R"({"s":"\uD83D\uDE00a"})"), "surrogate pair counts as 1 char");
    check(!matches_full_json(schema, tv, R"({"s":"\uD83D\uDE00"})"), "surrogate pair alone is 1 char < minLength 2");
    check(!matches_full_json(schema, tv, R"({"s":"\uD83Da"})"), "unpaired high surrogate rejected");
    check(!matches_full_json(schema, tv, R"({"s":"\uDC00a"})"), "unpaired low surrogate rejected");

    // Invalid UTF-8 bytes inside string rejected immediately
    GrammarSession bad(schema, tv.vocab, {tv.eos_id});
    check(bad.accept_bytes(R"({"s":")"), "open bad string");
    check(!bad.can_accept_byte(0xC0), "overlong 0xC0 rejected");
    check(!bad.can_accept_byte(0x80), "stray continuation 0x80 rejected");
    check(!bad.can_accept_byte(0x0A), "unescaped newline rejected");
    check(bad.accept_byte(0xED), "0xED lead byte allowed for non-surrogates");
    check(!bad.can_accept_byte(0xA0), "UTF-8 surrogate 0xED 0xA0 rejected");
    check(bad.can_accept_byte(0x9F), "0xED 0x9F valid");
}

void test_thinking_blocks_and_rollback(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
        "additionalProperties": false
    })");

    // Mode 1: Prompt already opened <think> (ThinkMode::InThink)
    ThinkConfig tc_in;
    tc_in.mode = ThinkMode::InThink;
    tc_in.think_start_id = tv.think_start_id;
    tc_in.think_end_id = tv.think_end_id;
    GrammarSession s1(schema, tv.vocab, {tv.eos_id}, tc_in);
    check(s1.in_think(), "starts in think");
    check(!s1.is_token_allowed(tv.eos_id), "EOS forbidden while thinking");
    check(s1.accept_bytes("Let me reason: 1 + 2 = 3. Not JSON yet! ```"), "arbitrary text allowed in think");
    assert_mask_matches_pointwise(s1, "inside think");

    // Snapshot before closing think, speculate past </think> into invalid JSON, then rollback!
    const auto snap_think = s1.snapshot();
    check(s1.accept_token(tv.think_end_id), "think_end_id closes think");
    check(!s1.in_think(), "left think after think_end_id");
    check(!s1.is_token_allowed(tv.tok_fence), "markdown fence forbidden after </think>");
    check(s1.accept_token(tv.tok_key_count), "json object allowed after </think>");
    const auto snap_mid = s1.snapshot();
    check(s1.accept_token(tv.tok_num_close), "42} completes json");
    check(s1.is_complete() && s1.is_token_allowed(tv.eos_id), "complete after json");

    // Rollback to mid-JSON and emit a different number
    s1.restore(snap_mid);
    check(!s1.is_complete(), "not complete after mid rollback");
    check(s1.accept_bytes("7}"), "different value after rollback");
    check(s1.is_complete(), "complete after rolled-back branch");

    // Rollback all the way back into <think> and close via multi-byte token "</think>\n{\"count\":"
    s1.restore(snap_think);
    check(s1.in_think(), "back in think after rollback");
    check(s1.accept_token(tv.tok_think_end_json), "combined </think>+json token works");
    check(!s1.in_think(), "left think via byte end_tag");
    check(s1.accept_bytes("99}"), "finish json after combined token");
    check(s1.is_complete(), "complete");

    // Mode 2: Optional <think>...</think>
    ThinkConfig tc_opt;
    tc_opt.mode = ThinkMode::Optional;
    tc_opt.think_start_id = tv.think_start_id;
    tc_opt.think_end_id = tv.think_end_id;

    // Path A: starts with <think>
    GrammarSession s2(schema, tv.vocab, {tv.eos_id}, tc_opt);
    assert_mask_matches_pointwise(s2, "optional think start");
    check(s2.accept_token(tv.think_start_id), "optional think opens via token id");
    check(s2.in_think(), "entered think");
    check(s2.accept_bytes("planning..."), "think body");
    check(s2.accept_token(tv.tok_think_end_nl), "close think + newlines");
    check(!s2.in_think(), "exited think");
    check(s2.accept_bytes(R"({"count":5})"), "json after optional think");
    check(s2.is_complete(), "optional think path complete");

    // Path B: skips <think> and goes directly to JSON
    GrammarSession s3(schema, tv.vocab, {tv.eos_id}, tc_opt);
    check(s3.accept_bytes(R"({"count":5})"), "direct json without think");
    check(s3.is_complete(), "direct json complete");
}

void test_lazy_rejection_and_parity(const TestVocab& tv) {
    const auto schema = CompiledSchema::compile(R"({
        "type": "object",
        "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 9}},
        "required": ["count"],
        "additionalProperties": false
    })");

    const int V = static_cast<int>(tv.vocab.size());
    const uint64_t seed = 123456789ULL;

    // 1. Parity when grammar NEVER rejects: zero logit syncs, bit-identical RNG & tokens.
    {
        GrammarSession sess(schema, tv.vocab, {tv.eos_id});
        LazySampleStats stats;
        std::mt19937_64 primary_rng(seed), ref_rng(seed);
        SampleCfg sc;
        sc.temp = 0.8;
        sc.top_p = 0.95;

        const std::vector<int> legal_seq = {tv.tok_key_count, static_cast<int>('5'), static_cast<int>('}'), tv.eos_id};
        for (size_t pos = 0; pos < legal_seq.size(); ++pos) {
            // Simulate GPU proposing a legal token directly (no logits D2H needed).
            std::vector<float> fake_logits(V, -10.0f);
            fake_logits[legal_seq[pos]] = 10.0f;
            auto c1 = logit_candidates(fake_logits.data(), V, sc, PenaltyHistory{});
            auto c2 = logit_candidates(fake_logits.data(), V, sc, PenaltyHistory{});
            const int gpu_tok = pick_weighted(c1, sc, primary_rng);
            const int ref_tok = pick_weighted(c2, sc, ref_rng);
            check(gpu_tok == ref_tok, "reference draw matches");

            const int chosen = lazy_reject_or_accept(
                sess, gpu_tok, seed, pos,
                [&]() -> const float* {
                    check(false, "fetch_full_logits MUST NOT be called when GPU token is legal");
                    return nullptr;
                },
                [&](const float*, int, std::mt19937_64&) -> int {
                    check(false, "masked_sample MUST NOT be called when GPU token is legal");
                    return -1;
                },
                &stats);
            check(chosen == ref_tok, "parity token matches unconstrained");
            check(primary_rng == ref_rng, "primary RNG untouched on happy path");
        }
        check(stats.checked == 4 && stats.rejected == 0 && stats.logit_syncs == 0,
              "zero rejections and zero logit syncs on happy path");
    }

    // 2. Cold rejection path: adversarial logits prefer illegal tokens, grammar forces valid JSON,
    //    and position-derived RNG makes redraws deterministic.
    auto run_adversarial = [&](uint64_t run_seed, LazySampleStats& stats) -> std::string {
        GrammarSession sess(schema, tv.vocab, {tv.eos_id});
        std::mt19937_64 logit_gen(999);
        SampleCfg sc;
        sc.temp = 0.7;
        sc.top_p = 0.9;
        std::string output;

        for (uint64_t pos = 0; pos < 64; ++pos) {
            std::vector<float> logits(V);
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            for (int i = 0; i < V; ++i) logits[i] = dist(logit_gen);
            // Bias strongly toward an illegal markdown fence so GPU almost always proposes illegal!
            logits[tv.tok_fence] = 20.0f;
            const int gpu_proposed = tv.tok_fence;

            const int chosen = lazy_reject_or_accept(
                sess, gpu_proposed, run_seed, pos,
                [&]() -> const float* { return logits.data(); },
                [&](const float* masked, int vocab_size, std::mt19937_64& rng) -> int {
                    std::vector<std::pair<float, int>> cands;
                    cands.reserve(vocab_size);
                    for (int i = 0; i < vocab_size; ++i) {
                        if (std::isfinite(masked[i])) cands.emplace_back(masked[i], i);
                    }
                    return pick_weighted(cands, sc, rng);
                },
                &stats);
            if (chosen == tv.eos_id) break;
            output += std::string(tv.vocab.piece(chosen));
        }
        check(sess.is_complete(), "adversarial constrained decode reached complete valid JSON");
        return output;
    };

    LazySampleStats s_a, s_b;
    const std::string out_a = run_adversarial(seed, s_a);
    const std::string out_b = run_adversarial(seed, s_b);
    check(out_a == out_b, "deterministic redraws produce identical JSON for same seed");
    check(s_a.rejected > 0 && s_a.rejected == s_a.logit_syncs, "every rejection triggered exactly one logit sync");
    check(matches_full_json(schema, tv, out_a), "adversarial output satisfies schema");
}

void test_gguf_tokenizer_decoding_and_hex() {
    // Hex round-trip
    const std::string orig = R"({"type":"object","properties":{"x":{"type":"integer"}}})";
    const std::string hex = hex_encode_schema(orig);
    check(hex_decode_schema(hex) == orig, "hex round-trip");
    bool threw = false;
    try { (void)hex_decode_schema("zz"); } catch (const SchemaError&) { threw = true; }
    check(threw, "invalid hex throws SchemaError");

    // GPT-2 byte-level BPE decoding: 'Ġ' (C4 A0, U+0120) -> ' ', 'Ċ' (C4 8A, U+010A) -> '\n'
    check(decode_gpt2_token("\xC4\xA0hello\xC4\x8A") == " hello\n", "gpt2 space & newline decode");
    // SentencePiece decoding: '▁' (E2 96 81) -> ' ', "<0x0A>" -> '\n'
    check(decode_spm_token("\xE2\x96\x81world") == " world", "spm space decode");
    check(decode_spm_token("<0x0A>") == "\n", "spm byte token decode");

    const std::vector<std::string> toks = {"{", "\xC4\xA0\"a\":", "1", "}", "<|im_end|>", "</think>"};
    const std::vector<int32_t> types = {1, 1, 1, 1, 3, 4};
    const Vocab v = Vocab::from_gguf(toks, types, "gpt2");
    check(v.piece(1) == " \"a\":", "gguf gpt2 vocab piece");
    check(v.is_special(4) && !v.is_special(0) && !v.is_special(5), "gguf token types");
    check(v.find_token_id("</think>") == 5, "find_token_id locates </think>");
}

}  // namespace

int main() {
    TestVocab tv;
    test_basic_types_and_objects(tv);
    test_additional_properties_schema_and_arrays(tv);
    test_enum_const_combinators_and_refs(tv);
    test_numeric_bounds_and_multiple_of(tv);
    test_unsupported_keywords_and_bad_schemas();
    test_multibyte_utf8_and_escapes(tv);
    test_thinking_blocks_and_rollback(tv);
    test_lazy_rejection_and_parity(tv);
    test_gguf_tokenizer_decoding_and_hex();
    std::printf("json_grammar_test: %d checks passed\n", g_checks);
    return 0;
}
