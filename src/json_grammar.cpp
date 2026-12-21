#include "json_grammar.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tintero::json_grammar {

namespace {

constexpr size_t kMaxSchemaBytes = 65536;
constexpr size_t kMaxSchemaNodes = 512;
constexpr int kMaxSchemaDepth = 24;
constexpr int kMaxJsonNesting = 48;
constexpr size_t kMaxWhitespaceRun = 64;
constexpr size_t kMaxTrailingWhitespace = 16;
constexpr size_t kMaxNumberBytes = 64;
constexpr size_t kMaxNfaStates = 512;

// -----------------------------------------------------------------------------
// Hex and GGUF tokenizer decoding helpers
// -----------------------------------------------------------------------------

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Decode one UTF-8 codepoint from `s[pos..]`. Returns false on invalid UTF-8.
bool decode_utf8_cp(std::string_view s, size_t& pos, uint32_t& cp) noexcept {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        pos += 1;
        return true;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        if (pos + 1 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0) != 0x80) return false;
        cp = ((uint32_t(b0 & 0x1F)) << 6) | uint32_t(b1 & 0x3F);
        pos += 2;
        return true;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
        if (pos + 2 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
        if (b0 == 0xE0 && b1 < 0xA0) return false;
        if (b0 == 0xED && b1 >= 0xA0) return false;
        cp = ((uint32_t(b0 & 0x0F)) << 12) | ((uint32_t(b1 & 0x3F)) << 6) | uint32_t(b2 & 0x3F);
        pos += 3;
        return true;
    }
    if (b0 >= 0xF0 && b0 <= 0xF4) {
        if (pos + 3 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
        if (b0 == 0xF0 && b1 < 0x90) return false;
        if (b0 == 0xF4 && b1 >= 0x90) return false;
        cp = ((uint32_t(b0 & 0x07)) << 18) | ((uint32_t(b1 & 0x3F)) << 12) |
             ((uint32_t(b2 & 0x3F)) << 6) | uint32_t(b3 & 0x3F);
        pos += 4;
        return true;
    }
    return false;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

const std::array<int16_t, 512>& gpt2_unicode_to_byte() {
    static const std::array<int16_t, 512> table = [] {
        std::array<int16_t, 512> t;
        t.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) t[b] = static_cast<int16_t>(b);
        }
        int shifted = 256;
        for (int b = 0; b < 256; ++b) {
            if (!direct[b]) t[shifted++] = static_cast<int16_t>(b);
        }
        return t;
    }();
    return table;
}

// -----------------------------------------------------------------------------
// Clean-room RFC 8259 JSON parser (for parsing JSON Schema documents)
// -----------------------------------------------------------------------------

struct JsonMember;

struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Int, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::vector<JsonMember> obj;

    JsonValue();
    ~JsonValue();
    JsonValue(const JsonValue&);
    JsonValue& operator=(const JsonValue&);
    JsonValue(JsonValue&&) noexcept;
    JsonValue& operator=(JsonValue&&) noexcept;

    bool is_null() const { return kind == Kind::Null; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_int() const { return kind == Kind::Int; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Number; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    double as_double() const { return kind == Kind::Int ? static_cast<double>(ival) : nval; }
    const JsonValue* find(std::string_view key) const;
    bool equals_json(const JsonValue& o) const;
};

struct JsonMember {
    std::string first;
    JsonValue second;
};

JsonValue::JsonValue() = default;
JsonValue::~JsonValue() = default;
JsonValue::JsonValue(const JsonValue&) = default;
JsonValue& JsonValue::operator=(const JsonValue&) = default;
JsonValue::JsonValue(JsonValue&&) noexcept = default;
JsonValue& JsonValue::operator=(JsonValue&&) noexcept = default;

const JsonValue* JsonValue::find(std::string_view key) const {
    if (kind != Kind::Object) return nullptr;
    for (const auto& [k, v] : obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

bool JsonValue::equals_json(const JsonValue& o) const {
    if (is_number() && o.is_number()) return as_double() == o.as_double();
    if (kind != o.kind) return false;
    switch (kind) {
        case Kind::Null: return true;
        case Kind::Bool: return bval == o.bval;
        case Kind::String: return sval == o.sval;
        case Kind::Array:
            if (arr.size() != o.arr.size()) return false;
            for (size_t i = 0; i < arr.size(); ++i) {
                if (!arr[i].equals_json(o.arr[i])) return false;
            }
            return true;
        case Kind::Object:
            if (obj.size() != o.obj.size()) return false;
            for (const auto& [k, v] : obj) {
                const auto* ov = o.find(k);
                if (!ov || !v.equals_json(*ov)) return false;
            }
            return true;
        default:
            return false;
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) throw SchemaError("invalid JSON Schema: trailing characters");
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw SchemaError("invalid JSON Schema: unexpected end of input");
        return s_[pos_];
    }

    void expect(char c) {
        if (peek() != c) throw SchemaError(std::string("invalid JSON Schema: expected '") + c + "'");
        ++pos_;
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxJsonNesting) throw SchemaError("invalid JSON Schema: nesting too deep");
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            JsonValue v;
            v.kind = JsonValue::Kind::String;
            v.sval = parse_string();
            return v;
        }
        if (c == 't') {
            if (s_.substr(pos_, 4) != "true") throw SchemaError("invalid JSON Schema: bad literal");
            pos_ += 4;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.bval = true;
            return v;
        }
        if (c == 'f') {
            if (s_.substr(pos_, 5) != "false") throw SchemaError("invalid JSON Schema: bad literal");
            pos_ += 5;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.bval = false;
            return v;
        }
        if (c == 'n') {
            if (s_.substr(pos_, 4) != "null") throw SchemaError("invalid JSON Schema: bad literal");
            pos_ += 4;
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw SchemaError("invalid JSON Schema: unexpected character");
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw SchemaError("invalid JSON Schema: truncated \\u escape");
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int d = hex_nibble(s_[pos_++]);
            if (d < 0) throw SchemaError("invalid JSON Schema: invalid \\u hex digit");
            v = static_cast<uint16_t>((v << 4) | d);
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const uint8_t c = static_cast<uint8_t>(s_[pos_]);
            if (c == '"') {
                ++pos_;
                return out;
            }
            if (c < 0x20) throw SchemaError("invalid JSON Schema: unescaped control character in string");
            if (c == '\\') {
                ++pos_;
                if (pos_ >= s_.size()) throw SchemaError("invalid JSON Schema: truncated string escape");
                const char e = s_[pos_++];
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
                        const uint16_t u1 = parse_hex4();
                        if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
                                throw SchemaError("invalid JSON Schema: unpaired high surrogate");
                            pos_ += 2;
                            const uint16_t u2 = parse_hex4();
                            if (u2 < 0xDC00 || u2 > 0xDFFF)
                                throw SchemaError("invalid JSON Schema: invalid low surrogate");
                            const uint32_t cp = 0x10000u + ((uint32_t(u1 - 0xD800) << 10) | uint32_t(u2 - 0xDC00));
                            append_utf8_cp(out, cp);
                        } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
                            throw SchemaError("invalid JSON Schema: unpaired low surrogate");
                        } else {
                            append_utf8_cp(out, u1);
                        }
                        break;
                    }
                    default:
                        throw SchemaError("invalid JSON Schema: invalid string escape");
                }
            } else {
                uint32_t cp = 0;
                if (!decode_utf8_cp(s_, pos_, cp))
                    throw SchemaError("invalid JSON Schema: invalid UTF-8 in string");
                append_utf8_cp(out, cp);
            }
        }
        throw SchemaError("invalid JSON Schema: unterminated string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) throw SchemaError("invalid JSON Schema: incomplete number");
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            throw SchemaError("invalid JSON Schema: invalid number");
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                throw SchemaError("invalid JSON Schema: invalid fractional number");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                throw SchemaError("invalid JSON Schema: invalid exponent");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string token(s_.substr(start, pos_ - start));
        JsonValue v;
        if (!is_float) {
            char* end = nullptr;
            errno = 0;
            const long long iv = std::strtoll(token.c_str(), &end, 10);
            if (errno == 0 && end == token.c_str() + token.size()) {
                v.kind = JsonValue::Kind::Int;
                v.ival = static_cast<int64_t>(iv);
                v.nval = static_cast<double>(iv);
                return v;
            }
        }
        char* end = nullptr;
        errno = 0;
        const double dv = std::strtod(token.c_str(), &end);
        if (errno != 0 || end != token.c_str() + token.size() || !std::isfinite(dv))
            throw SchemaError("invalid JSON Schema: out-of-range number");
        v.kind = JsonValue::Kind::Number;
        v.nval = dv;
        return v;
    }

    JsonValue parse_array(int depth) {
        expect('[');
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        for (;;) {
            v.arr.push_back(parse_value(depth));
            skip_ws();
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return v;
            }
            if (c != ',') throw SchemaError("invalid JSON Schema: expected ',' or ']'");
            ++pos_;
        }
    }

    JsonValue parse_object(int depth) {
        expect('{');
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        for (;;) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            expect(':');
            JsonValue val = parse_value(depth);
            bool replaced = false;
            for (auto& [k, existing] : v.obj) {
                if (k == key) {
                    existing = std::move(val);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) v.obj.push_back(JsonMember{std::move(key), std::move(val)});
            skip_ws();
            const char c = peek();
            if (c == '}') {
                ++pos_;
                return v;
            }
            if (c != ',') throw SchemaError("invalid JSON Schema: expected ',' or '}'");
            ++pos_;
        }
    }
};

// -----------------------------------------------------------------------------
// Clean-room Thompson Regex NFA (for JSON Schema `pattern`)
// -----------------------------------------------------------------------------

struct NfaBits {
    static constexpr size_t kWords = (kMaxNfaStates + 63) / 64;
    std::array<uint64_t, kWords> w{};

    void set(size_t i) noexcept { w[i >> 6] |= (uint64_t(1) << (i & 63)); }
    bool test(size_t i) const noexcept { return (w[i >> 6] & (uint64_t(1) << (i & 63))) != 0; }
    bool any() const noexcept {
        for (uint64_t x : w) if (x) return true;
        return false;
    }
    bool intersects(const NfaBits& o) const noexcept {
        for (size_t i = 0; i < kWords; ++i) if (w[i] & o.w[i]) return true;
        return false;
    }
    void or_with(const NfaBits& o) noexcept {
        for (size_t i = 0; i < kWords; ++i) w[i] |= o.w[i];
    }
    bool operator==(const NfaBits& o) const noexcept = default;
};

struct CharClass {
    bool negated = false;
    bool any_char = false;       // `.` (all except '\n')
    bool any_including_nl = false; // `[\s\S]`
    std::vector<std::pair<uint32_t, uint32_t>> ranges;

    bool matches(uint32_t cp) const noexcept {
        if (any_including_nl) return true;
        if (any_char) return cp != '\n' && cp != '\r';
        bool hit = false;
        for (const auto& [lo, hi] : ranges) {
            if (cp >= lo && cp <= hi) {
                hit = true;
                break;
            }
        }
        return negated ? !hit : hit;
    }
};

struct RegexNfa {
    struct State {
        bool is_eps = true;
        int out1 = -1;
        int out2 = -1;
        CharClass cls;
    };

    std::vector<State> states;
    int start = 0;
    int accept = 0;
    std::vector<NfaBits> eps_closure;
    NfaBits can_reach_accept;

    NfaBits initial_states() const noexcept {
        NfaBits b = eps_closure[start];
        for (size_t i = 0; i < NfaBits::kWords; ++i) b.w[i] &= can_reach_accept.w[i];
        return b;
    }

    NfaBits step(const NfaBits& cur, uint32_t cp) const noexcept {
        NfaBits next;
        for (size_t word = 0; word < NfaBits::kWords; ++word) {
            uint64_t bits = cur.w[word];
            while (bits) {
                const unsigned tz = static_cast<unsigned>(std::countr_zero(bits));
                bits &= bits - 1;
                const size_t sid = (word << 6) + tz;
                if (sid >= states.size()) break;
                const auto& st = states[sid];
                if (!st.is_eps && st.out1 >= 0 && st.cls.matches(cp)) {
                    next.or_with(eps_closure[st.out1]);
                }
            }
        }
        for (size_t i = 0; i < NfaBits::kWords; ++i) next.w[i] &= can_reach_accept.w[i];
        return next;
    }

    bool accepts(const NfaBits& cur) const noexcept {
        return cur.test(static_cast<size_t>(accept));
    }

    static RegexNfa compile(std::string_view pattern) {
        // Strip leading ^ and trailing $ to determine anchoring.
        bool anchor_start = false;
        bool anchor_end = false;
        std::string_view body = pattern;
        if (!body.empty() && body.front() == '^') {
            anchor_start = true;
            body.remove_prefix(1);
        }
        if (!body.empty() && body.back() == '$') {
            // Check that '$' is not escaped by an odd number of backslashes.
            size_t bs = 0;
            for (size_t i = body.size() - 1; i > 0 && body[i - 1] == '\\'; --i) ++bs;
            if ((bs & 1) == 0) {
                anchor_end = true;
                body.remove_suffix(1);
            }
        }

        RegexNfa nfa;
        auto add_state = [&](State st) -> int {
            if (nfa.states.size() >= kMaxNfaStates)
                throw SchemaError("invalid JSON Schema: pattern exceeds NFA state limit");
            const int id = static_cast<int>(nfa.states.size());
            nfa.states.push_back(std::move(st));
            return id;
        };

        struct Frag { int start; int end; };
        size_t pos = 0;

        auto make_any_star = [&]() -> Frag {
            State c;
            c.is_eps = false;
            c.cls.any_including_nl = true;
            const int mid = add_state(std::move(c));
            const int s = add_state({true, mid, -1, {}});
            const int e = add_state({true, -1, -1, {}});
            nfa.states[s].out2 = e;
            nfa.states[mid].out1 = s;
            return {s, e};
        };

        auto add_escape_class = [](char c, CharClass& cc) {
            auto push_digit = [&]() { cc.ranges.emplace_back('0', '9'); };
            auto push_word = [&]() {
                cc.ranges.emplace_back('0', '9');
                cc.ranges.emplace_back('A', 'Z');
                cc.ranges.emplace_back('a', 'z');
                cc.ranges.emplace_back('_', '_');
            };
            auto push_space = [&]() {
                cc.ranges.emplace_back(' ', ' ');
                cc.ranges.emplace_back('\t', '\t');
                cc.ranges.emplace_back('\n', '\n');
                cc.ranges.emplace_back('\r', '\r');
                cc.ranges.emplace_back('\f', '\f');
                cc.ranges.emplace_back('\v', '\v');
            };
            switch (c) {
                case 'd': push_digit(); break;
                case 'D': cc.negated = !cc.negated; push_digit(); break;
                case 'w': push_word(); break;
                case 'W': cc.negated = !cc.negated; push_word(); break;
                case 's': push_space(); break;
                case 'S': cc.negated = !cc.negated; push_space(); break;
                case 'n': cc.ranges.emplace_back('\n', '\n'); break;
                case 'r': cc.ranges.emplace_back('\r', '\r'); break;
                case 't': cc.ranges.emplace_back('\t', '\t'); break;
                case 'f': cc.ranges.emplace_back('\f', '\f'); break;
                case 'v': cc.ranges.emplace_back('\v', '\v'); break;
                default:
                    if (c >= '1' && c <= '9')
                        throw SchemaError("unsupported pattern construct: backreferences");
                    cc.ranges.emplace_back(static_cast<uint8_t>(c), static_cast<uint8_t>(c));
                    break;
            }
        };

        auto parse_char_class = [&]() -> CharClass {
            ++pos; // consume '['
            CharClass cc;
            if (pos < body.size() && body[pos] == '^') {
                cc.negated = true;
                ++pos;
            }
            bool first = true;
            bool saw_s = false, saw_S = false, saw_d = false, saw_D = false, saw_w = false, saw_W = false;
            auto read_item = [&](uint32_t& cp, bool& is_shorthand, char& shorthand) {
                is_shorthand = false;
                if (pos >= body.size()) throw SchemaError("invalid JSON Schema: unterminated character class");
                if (body[pos] == '\\') {
                    ++pos;
                    if (pos >= body.size()) throw SchemaError("invalid JSON Schema: trailing backslash in pattern");
                    const char e = body[pos++];
                    if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
                        is_shorthand = true;
                        shorthand = e;
                        return;
                    }
                    switch (e) {
                        case 'n': cp = '\n'; break;
                        case 'r': cp = '\r'; break;
                        case 't': cp = '\t'; break;
                        case 'f': cp = '\f'; break;
                        case 'v': cp = '\v'; break;
                        default: cp = static_cast<uint8_t>(e); break;
                    }
                    return;
                }
                if (!decode_utf8_cp(body, pos, cp))
                    throw SchemaError("invalid JSON Schema: invalid UTF-8 in pattern");
            };
            while (pos < body.size() && (first || body[pos] != ']')) {
                first = false;
                uint32_t lo = 0;
                bool is_sh = false;
                char sh = 0;
                read_item(lo, is_sh, sh);
                if (is_sh) {
                    if (sh == 's') saw_s = true;
                    else if (sh == 'S') saw_S = true;
                    else if (sh == 'd') saw_d = true;
                    else if (sh == 'D') saw_D = true;
                    else if (sh == 'w') saw_w = true;
                    else if (sh == 'W') saw_W = true;
                    if (sh == 'd' || sh == 'w' || sh == 's') {
                        CharClass tmp;
                        add_escape_class(sh, tmp);
                        cc.ranges.insert(cc.ranges.end(), tmp.ranges.begin(), tmp.ranges.end());
                    } else if ((saw_s && saw_S) || (saw_d && saw_D) || (saw_w && saw_W)) {
                        cc.any_including_nl = true;
                    } else {
                        // Negated shorthand inside positive class like [\D]: expand ASCII complements
                        CharClass tmp;
                        add_escape_class(static_cast<char>(std::tolower(static_cast<unsigned char>(sh))), tmp);
                        for (uint32_t c = 0; c < 128; ++c) {
                            if (!tmp.matches(c)) cc.ranges.emplace_back(c, c);
                        }
                        cc.ranges.emplace_back(128, 0x10FFFFu);
                    }
                    continue;
                }
                if (pos + 1 < body.size() && body[pos] == '-' && body[pos + 1] != ']') {
                    ++pos; // '-'
                    uint32_t hi = 0;
                    bool hi_sh = false;
                    char hi_c = 0;
                    read_item(hi, hi_sh, hi_c);
                    if (hi_sh || hi < lo) throw SchemaError("invalid JSON Schema: invalid character range in pattern");
                    cc.ranges.emplace_back(lo, hi);
                } else {
                    cc.ranges.emplace_back(lo, lo);
                }
            }
            if (pos >= body.size() || body[pos] != ']')
                throw SchemaError("invalid JSON Schema: unterminated character class in pattern");
            ++pos;
            if ((saw_s && saw_S) || (saw_d && saw_D) || (saw_w && saw_W)) {
                cc.any_including_nl = true;
                cc.negated = false;
            }
            return cc;
        };

        std::function<Frag()> parse_alt;
        auto clone_frag = [&](Frag src) -> Frag {
            // Collect reachable states in [src.start .. src.end] and duplicate them.
            std::unordered_map<int, int> remap;
            std::vector<int> q{src.start};
            remap[src.start] = -1;
            for (size_t i = 0; i < q.size(); ++i) {
                const int u = q[i];
                const auto st = nfa.states[u];
                if (u != src.end) {
                    if (st.out1 >= 0 && !remap.count(st.out1)) { remap[st.out1] = -1; q.push_back(st.out1); }
                    if (st.out2 >= 0 && !remap.count(st.out2)) { remap[st.out2] = -1; q.push_back(st.out2); }
                }
            }
            for (int u : q) {
                remap[u] = add_state(nfa.states[u]);
            }
            for (int u : q) {
                auto& dst = nfa.states[remap[u]];
                if (u == src.end) {
                    dst.out1 = -1;
                    dst.out2 = -1;
                } else {
                    if (dst.out1 >= 0) dst.out1 = remap[dst.out1];
                    if (dst.out2 >= 0) dst.out2 = remap[dst.out2];
                }
            }
            return {remap[src.start], remap[src.end]};
        };

        auto concat = [&](Frag a, Frag b) -> Frag {
            nfa.states[a.end].out1 = b.start;
            return {a.start, b.end};
        };

        auto parse_atom = [&]() -> Frag {
            if (pos >= body.size()) throw SchemaError("invalid JSON Schema: unexpected end of pattern");
            const char c = body[pos];
            if (c == '(') {
                ++pos;
                if (pos < body.size() && body[pos] == '?') {
                    if (pos + 1 < body.size() && body[pos + 1] == ':') {
                        pos += 2;
                    } else {
                        throw SchemaError("unsupported pattern construct: lookaround or extended group");
                    }
                }
                Frag inner = parse_alt();
                if (pos >= body.size() || body[pos] != ')')
                    throw SchemaError("invalid JSON Schema: unmatched '(' in pattern");
                ++pos;
                return inner;
            }
            if (c == '[') {
                State st;
                st.is_eps = false;
                st.cls = parse_char_class();
                const int s = add_state(std::move(st));
                const int e = add_state({true, -1, -1, {}});
                nfa.states[s].out1 = e;
                return {s, e};
            }
            if (c == '.') {
                ++pos;
                State st;
                st.is_eps = false;
                st.cls.any_char = true;
                const int s = add_state(std::move(st));
                const int e = add_state({true, -1, -1, {}});
                nfa.states[s].out1 = e;
                return {s, e};
            }
            if (c == '\\') {
                ++pos;
                if (pos >= body.size()) throw SchemaError("invalid JSON Schema: trailing backslash in pattern");
                const char esc = body[pos++];
                State st;
                st.is_eps = false;
                add_escape_class(esc, st.cls);
                const int s = add_state(std::move(st));
                const int e = add_state({true, -1, -1, {}});
                nfa.states[s].out1 = e;
                return {s, e};
            }
            if (c == '*' || c == '+' || c == '?' || c == ')' || c == '|')
                throw SchemaError("invalid JSON Schema: unexpected metacharacter in pattern");
            if (c == '^' || c == '$') {
                // Mid-pattern anchors are unsupported; reject cleanly rather than mis-matching.
                throw SchemaError("unsupported pattern construct: mid-pattern anchor");
            }
            uint32_t cp = 0;
            if (!decode_utf8_cp(body, pos, cp))
                throw SchemaError("invalid JSON Schema: invalid UTF-8 in pattern");
            State st;
            st.is_eps = false;
            st.cls.ranges.emplace_back(cp, cp);
            const int s = add_state(std::move(st));
            const int e = add_state({true, -1, -1, {}});
            nfa.states[s].out1 = e;
            return {s, e};
        };

        auto parse_quant = [&]() -> Frag {
            Frag f = parse_atom();
            while (pos < body.size()) {
                const char c = body[pos];
                if (c == '*') {
                    ++pos;
                    if (pos < body.size() && body[pos] == '?') ++pos; // non-greedy has same language
                    const int s = add_state({true, f.start, -1, {}});
                    const int e = add_state({true, -1, -1, {}});
                    nfa.states[s].out2 = e;
                    nfa.states[f.end].out1 = f.start;
                    nfa.states[f.end].out2 = e;
                    f = {s, e};
                } else if (c == '+') {
                    ++pos;
                    if (pos < body.size() && body[pos] == '?') ++pos;
                    const int s = add_state({true, f.start, -1, {}});
                    const int e = add_state({true, -1, -1, {}});
                    nfa.states[f.end].out1 = f.start;
                    nfa.states[f.end].out2 = e;
                    f = {s, e};
                } else if (c == '?') {
                    ++pos;
                    if (pos < body.size() && body[pos] == '?') ++pos;
                    const int s = add_state({true, f.start, -1, {}});
                    const int e = add_state({true, -1, -1, {}});
                    nfa.states[s].out2 = e;
                    nfa.states[f.end].out1 = e;
                    f = {s, e};
                } else if (c == '{') {
                    const size_t save = pos;
                    ++pos;
                    auto read_num = [&]() -> std::optional<int> {
                        if (pos >= body.size() || !std::isdigit(static_cast<unsigned char>(body[pos])))
                            return std::nullopt;
                        int val = 0;
                        while (pos < body.size() && std::isdigit(static_cast<unsigned char>(body[pos]))) {
                            val = val * 10 + (body[pos++] - '0');
                            if (val > 64) throw SchemaError("invalid JSON Schema: quantifier repeat exceeds 64");
                        }
                        return val;
                    };
                    auto lo = read_num();
                    if (!lo) { pos = save; break; }
                    std::optional<int> hi = lo;
                    if (pos < body.size() && body[pos] == ',') {
                        ++pos;
                        if (pos < body.size() && body[pos] == '}') hi = std::nullopt;
                        else hi = read_num();
                    }
                    if (pos >= body.size() || body[pos] != '}') { pos = save; break; }
                    ++pos;
                    if (pos < body.size() && body[pos] == '?') ++pos;
                    if (hi && *hi < *lo) throw SchemaError("invalid JSON Schema: invalid quantifier bounds");
                    const int empty_s = add_state({true, -1, -1, {}});
                    Frag res{empty_s, empty_s};
                    for (int i = 0; i < *lo; ++i) {
                        res = concat(res, clone_frag(f));
                    }
                    if (!hi) {
                        Frag star_base = clone_frag(f);
                        const int s = add_state({true, star_base.start, -1, {}});
                        const int e = add_state({true, -1, -1, {}});
                        nfa.states[s].out2 = e;
                        nfa.states[star_base.end].out1 = star_base.start;
                        nfa.states[star_base.end].out2 = e;
                        res = concat(res, {s, e});
                    } else {
                        for (int i = *lo; i < *hi; ++i) {
                            Frag opt = clone_frag(f);
                            const int s = add_state({true, opt.start, -1, {}});
                            const int e = add_state({true, -1, -1, {}});
                            nfa.states[s].out2 = e;
                            nfa.states[opt.end].out1 = e;
                            res = concat(res, {s, e});
                        }
                    }
                    f = res;
                } else {
                    break;
                }
            }
            return f;
        };

        auto parse_seq = [&]() -> Frag {
            const int s = add_state({true, -1, -1, {}});
            Frag res{s, s};
            while (pos < body.size() && body[pos] != '|' && body[pos] != ')') {
                res = concat(res, parse_quant());
            }
            return res;
        };

        parse_alt = [&]() -> Frag {
            Frag lhs = parse_seq();
            while (pos < body.size() && body[pos] == '|') {
                ++pos;
                Frag rhs = parse_seq();
                const int s = add_state({true, lhs.start, rhs.start, {}});
                const int e = add_state({true, -1, -1, {}});
                nfa.states[lhs.end].out1 = e;
                nfa.states[rhs.end].out1 = e;
                lhs = {s, e};
            }
            return lhs;
        };

        Frag full = parse_alt();
        if (pos != body.size()) throw SchemaError("invalid JSON Schema: unmatched ')' in pattern");
        if (!anchor_start) full = concat(make_any_star(), full);
        if (!anchor_end) full = concat(full, make_any_star());
        nfa.start = full.start;
        nfa.accept = full.end;

        // Precompute epsilon closures.
        const size_t n = nfa.states.size();
        nfa.eps_closure.resize(n);
        for (size_t i = 0; i < n; ++i) {
            std::vector<int> stack{static_cast<int>(i)};
            NfaBits visited;
            visited.set(i);
            while (!stack.empty()) {
                const int u = stack.back();
                stack.pop_back();
                const auto& st = nfa.states[u];
                if (st.is_eps) {
                    if (st.out1 >= 0 && !visited.test(st.out1)) { visited.set(st.out1); stack.push_back(st.out1); }
                    if (st.out2 >= 0 && !visited.test(st.out2)) { visited.set(st.out2); stack.push_back(st.out2); }
                }
            }
            nfa.eps_closure[i] = visited;
        }

        // Precompute reverse reachability from accept state for dead-end pruning.
        std::vector<std::vector<int>> rev(n);
        for (size_t u = 0; u < n; ++u) {
            if (nfa.states[u].out1 >= 0) rev[nfa.states[u].out1].push_back(static_cast<int>(u));
            if (nfa.states[u].out2 >= 0) rev[nfa.states[u].out2].push_back(static_cast<int>(u));
        }
        std::vector<int> stack{nfa.accept};
        nfa.can_reach_accept.set(nfa.accept);
        while (!stack.empty()) {
            const int v = stack.back();
            stack.pop_back();
            for (int u : rev[v]) {
                if (!nfa.can_reach_accept.test(u)) {
                    nfa.can_reach_accept.set(u);
                    stack.push_back(u);
                }
            }
        }
        return nfa;
    }
};

// -----------------------------------------------------------------------------
// String format byte-level validators (date, time, date-time, uuid)
// -----------------------------------------------------------------------------

enum class StringFormat : uint8_t {
    None = 0,
    Date,
    Time,
    DateTime,
    Uuid,
};

bool is_leap_year(int y) noexcept {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

int days_in_month(int y, int m) noexcept {
    static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m < 1 || m > 12) return 0;
    return m == 2 && is_leap_year(y) ? 29 : kDays[m - 1];
}

// Returns {prefix_valid, complete_valid} for supported string formats.
std::pair<bool, bool> check_format_prefix(StringFormat fmt, std::string_view s) noexcept {
    auto is_dig = [](char c) { return c >= '0' && c <= '9'; };
    auto is_hex = [](char c) { return hex_nibble(c) >= 0; };

    auto check_date = [&](std::string_view d) -> std::pair<bool, bool> {
        // YYYY-MM-DD (10 chars)
        if (d.size() > 10) return {false, false};
        for (size_t i = 0; i < d.size(); ++i) {
            if (i == 4 || i == 7) {
                if (d[i] != '-') return {false, false};
            } else if (!is_dig(d[i])) {
                return {false, false};
            }
        }
        if (d.size() >= 6) {
            const int m0 = d[5] - '0';
            if (m0 > 1) return {false, false};
        }
        if (d.size() >= 7) {
            const int m = (d[5] - '0') * 10 + (d[6] - '0');
            if (m < 1 || m > 12) return {false, false};
        }
        if (d.size() >= 9) {
            const int y = (d[0] - '0') * 1000 + (d[1] - '0') * 100 + (d[2] - '0') * 10 + (d[3] - '0');
            const int m = (d[5] - '0') * 10 + (d[6] - '0');
            const int max_d = days_in_month(y, m);
            const int d0 = d[8] - '0';
            if (d0 * 10 > max_d) return {false, false};
            if (d.size() == 10) {
                const int day = d0 * 10 + (d[9] - '0');
                if (day < 1 || day > max_d) return {false, false};
                return {true, true};
            }
        }
        return {true, false};
    };

    auto check_time = [&](std::string_view t) -> std::pair<bool, bool> {
        // HH:MM:SS(.frac)?(Z|[+-]HH:MM)
        size_t i = 0;
        auto need_dig = [&](size_t idx) { return idx < t.size() && is_dig(t[idx]); };
        if (i < t.size()) {
            if (!is_dig(t[i]) || t[i] > '2') return {false, false};
            ++i;
        }
        if (i < t.size()) {
            if (!is_dig(t[i])) return {false, false};
            const int hh = (t[0] - '0') * 10 + (t[1] - '0');
            if (hh > 23) return {false, false};
            ++i;
        }
        if (i < t.size()) { if (t[i] != ':') return {false, false}; ++i; }
        if (i < t.size()) { if (!is_dig(t[i]) || t[i] > '5') return {false, false}; ++i; }
        if (i < t.size()) { if (!is_dig(t[i])) return {false, false}; ++i; }
        if (i < t.size()) { if (t[i] != ':') return {false, false}; ++i; }
        if (i < t.size()) { if (!is_dig(t[i]) || t[i] > '6') return {false, false}; ++i; }
        if (i < t.size()) {
            if (!is_dig(t[i])) return {false, false};
            const int ss = (t[6] - '0') * 10 + (t[7] - '0');
            if (ss > 60) return {false, false};
            ++i;
        }
        if (i < 8) return {true, false};
        // Optional fractional seconds
        if (i < t.size() && t[i] == '.') {
            ++i;
            if (i == t.size()) return {true, false};
            size_t frac = 0;
            while (i < t.size() && is_dig(t[i])) {
                ++i;
                if (++frac > 9) return {false, false};
            }
            if (frac == 0) return {false, false};
        }
        if (i == t.size()) return {true, false}; // timezone required by RFC 3339
        if (t[i] == 'Z' || t[i] == 'z') {
            return {i + 1 == t.size(), i + 1 == t.size()};
        }
        if (t[i] == '+' || t[i] == '-') {
            ++i;
            const size_t tz_start = i;
            if (i < t.size()) { if (!is_dig(t[i]) || t[i] > '2') return {false, false}; ++i; }
            if (i < t.size()) {
                if (!is_dig(t[i])) return {false, false};
                const int hh = (t[tz_start] - '0') * 10 + (t[tz_start + 1] - '0');
                if (hh > 23) return {false, false};
                ++i;
            }
            if (i < t.size()) { if (t[i] != ':') return {false, false}; ++i; }
            if (i < t.size()) { if (!is_dig(t[i]) || t[i] > '5') return {false, false}; ++i; }
            if (i < t.size()) { if (!is_dig(t[i])) return {false, false}; ++i; }
            if (i < t.size()) return {false, false};
            return {true, i - tz_start == 5};
        }
        (void)need_dig;
        return {false, false};
    };

    switch (fmt) {
        case StringFormat::None:
            return {true, true};
        case StringFormat::Date:
            return check_date(s);
        case StringFormat::Time:
            return check_time(s);
        case StringFormat::DateTime: {
            if (s.size() <= 10) {
                auto [ok, _] = check_date(s);
                return {ok, false};
            }
            auto [dok, ddone] = check_date(s.substr(0, 10));
            if (!dok || !ddone) return {false, false};
            if (s[10] != 'T' && s[10] != 't') return {false, false};
            return check_time(s.substr(11));
        }
        case StringFormat::Uuid: {
            // 8-4-4-4-12 (36 chars)
            if (s.size() > 36) return {false, false};
            for (size_t i = 0; i < s.size(); ++i) {
                if (i == 8 || i == 13 || i == 18 || i == 23) {
                    if (s[i] != '-') return {false, false};
                } else if (!is_hex(s[i])) {
                    return {false, false};
                }
            }
            return {true, s.size() == 36};
        }
    }
    return {true, true};
}

// -----------------------------------------------------------------------------
// Compiled Schema IR
// -----------------------------------------------------------------------------

enum TypeBit : uint8_t {
    kTypeNull = 1 << 0,
    kTypeBool = 1 << 1,
    kTypeInt = 1 << 2,
    kTypeNumber = 1 << 3,
    kTypeString = 1 << 4,
    kTypeArray = 1 << 5,
    kTypeObject = 1 << 6,
    kTypeAll = 0x7F,
};

enum class AdditionalPropsMode : uint8_t {
    AllowAny = 0,
    Forbid = 1,
    Schema = 2,
};

struct NumberBounds {
    std::optional<double> minimum;
    std::optional<double> maximum;
    std::optional<double> exclusive_minimum;
    std::optional<double> exclusive_maximum;
    std::optional<double> multiple_of;

    bool active() const noexcept {
        return minimum || maximum || exclusive_minimum || exclusive_maximum || multiple_of;
    }

    bool satisfies(double v) const noexcept {
        if (!std::isfinite(v)) return false;
        if (minimum && v < *minimum) return false;
        if (maximum && v > *maximum) return false;
        if (exclusive_minimum && v <= *exclusive_minimum) return false;
        if (exclusive_maximum && v >= *exclusive_maximum) return false;
        if (multiple_of) {
            const double m = *multiple_of;
            if (m <= 0.0) return false;
            const double q = v / m;
            const double nearest = std::round(q);
            const double tol = 1e-9 * std::max(1.0, std::abs(q));
            if (std::abs(q - nearest) > tol) return false;
        }
        return true;
    }

    // Effective inclusive integer range [lo, hi]. Returns false if empty.
    bool integer_range(int64_t& lo, int64_t& hi) const noexcept {
        double dlo = -9e18;
        double dhi = 9e18;
        if (minimum) dlo = std::max(dlo, std::ceil(*minimum));
        if (exclusive_minimum) {
            const double c = std::floor(*exclusive_minimum) + 1.0;
            dlo = std::max(dlo, c);
        }
        if (maximum) dhi = std::min(dhi, std::floor(*maximum));
        if (exclusive_maximum) {
            const double f = std::ceil(*exclusive_maximum) - 1.0;
            dhi = std::min(dhi, f);
        }
        if (dlo > dhi) return false;
        lo = static_cast<int64_t>(dlo);
        hi = static_cast<int64_t>(dhi);
        return true;
    }
};

struct SchemaNode {
    uint8_t type_mask = kTypeAll;

    // Primitive literal restrictions (from const or enum of primitives).
    bool has_literal_filter = false;
    bool allow_null_lit = false;
    bool allow_true_lit = false;
    bool allow_false_lit = false;
    std::vector<std::string> allowed_strings;
    std::vector<double> allowed_numbers;

    // String constraints
    size_t min_length = 0;
    std::optional<size_t> max_length;
    std::optional<RegexNfa> pattern;
    StringFormat format = StringFormat::None;

    // Number constraints
    NumberBounds num_bounds;

    // Array constraints
    int items_node = -1; // -1 means unconstrained any JSON
    size_t min_items = 0;
    std::optional<size_t> max_items;
    // Exact tuple elements (used when synthesizing array const/enum values)
    std::vector<int> prefix_items;

    // Object constraints
    std::vector<std::pair<std::string, int>> properties;
    std::vector<std::string> required;
    AdditionalPropsMode additional_mode = AdditionalPropsMode::AllowAny;
    int additional_schema = -1;

    // Combinators
    std::vector<int> all_of;
    std::vector<int> any_of;
    std::vector<int> one_of;

    int find_property(std::string_view key) const noexcept {
        for (size_t i = 0; i < properties.size(); ++i) {
            if (properties[i].first == key) return static_cast<int>(i);
        }
        return -1;
    }

    int find_required_index(std::string_view key) const noexcept {
        for (size_t i = 0; i < required.size(); ++i) {
            if (required[i] == key) return static_cast<int>(i);
        }
        return -1;
    }
};

}  // namespace

struct CompiledSchema::Impl {
    std::vector<SchemaNode> nodes;
    int root_id = 0;
    int any_id = 0;
};

namespace {

const std::unordered_set<std::string_view>& supported_keywords() {
    static const std::unordered_set<std::string_view> kw = {
        "type", "properties", "required", "additionalProperties", "items",
        "enum", "const",
        "minItems", "maxItems", "minLength", "maxLength",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "description", "title",
        "$ref", "$defs", "definitions",
        "pattern", "format",
        "anyOf", "oneOf", "allOf",
    };
    return kw;
}

std::string unescape_pointer_segment(std::string_view seg) {
    std::string out;
    out.reserve(seg.size());
    for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '~' && i + 1 < seg.size()) {
            if (seg[i + 1] == '1') { out.push_back('/'); ++i; continue; }
            if (seg[i + 1] == '0') { out.push_back('~'); ++i; continue; }
        }
        out.push_back(seg[i]);
    }
    return out;
}

const JsonValue* resolve_local_ref(const JsonValue& root, std::string_view ref) {
    if (!ref.starts_with("#/$defs/") && !ref.starts_with("#/definitions/"))
        throw SchemaError("$ref must point to a local $defs or definitions schema");
    std::string_view rest = ref.substr(2); // after "#/"
    const JsonValue* cur = &root;
    while (!rest.empty()) {
        const size_t slash = rest.find('/');
        const std::string seg = unescape_pointer_segment(rest.substr(0, slash));
        if (cur->is_object()) {
            cur = cur->find(seg);
        } else if (cur->is_array()) {
            char* end = nullptr;
            const long idx = std::strtol(seg.c_str(), &end, 10);
            if (!end || *end != '\0' || idx < 0 || static_cast<size_t>(idx) >= cur->arr.size())
                cur = nullptr;
            else
                cur = &cur->arr[static_cast<size_t>(idx)];
        } else {
            cur = nullptr;
        }
        if (!cur) throw SchemaError("$ref cannot resolve '" + std::string(ref) + "'");
        if (slash == std::string_view::npos) break;
        rest.remove_prefix(slash + 1);
    }
    if (!cur->is_object()) throw SchemaError("$ref must point to a schema: '" + std::string(ref) + "'");
    return cur;
}

uint8_t parse_type_name(std::string_view name) {
    if (name == "null") return kTypeNull;
    if (name == "boolean") return kTypeBool;
    if (name == "integer") return kTypeInt;
    if (name == "number") return kTypeInt | kTypeNumber;
    if (name == "string") return kTypeString;
    if (name == "array") return kTypeArray;
    if (name == "object") return kTypeObject;
    throw SchemaError("invalid JSON Schema: unsupported type '" + std::string(name) + "'");
}

size_t parse_nonneg_size(const JsonValue& v, std::string_view kw) {
    if (!v.is_int() || v.ival < 0)
        throw SchemaError("invalid JSON Schema: " + std::string(kw) + " must be a non-negative integer");
    return static_cast<size_t>(v.ival);
}

double parse_finite_number(const JsonValue& v, std::string_view kw) {
    if (!v.is_number() || !std::isfinite(v.as_double()))
        throw SchemaError("invalid JSON Schema: " + std::string(kw) + " must be a number");
    return v.as_double();
}

StringFormat parse_format_name(std::string_view fmt) {
    if (fmt == "date") return StringFormat::Date;
    if (fmt == "time") return StringFormat::Time;
    if (fmt == "date-time") return StringFormat::DateTime;
    if (fmt == "uuid") return StringFormat::Uuid;
    // Standard Draft 2020-12 string formats without a custom byte FSM are allowed as strings
    // (validated post-generation by jsonschema when available).
    static const std::unordered_set<std::string_view> known = {
        "email", "idn-email", "hostname", "idn-hostname", "ipv4", "ipv6",
        "uri", "uri-reference", "iri", "iri-reference", "uri-template",
        "json-pointer", "relative-json-pointer", "regex", "duration",
    };
    if (known.count(fmt)) return StringFormat::None;
    throw SchemaError("unsupported schema format: " + std::string(fmt));
}

class SchemaCompiler {
public:
    explicit SchemaCompiler(const JsonValue& root) : root_(root) {
        impl_ = std::make_shared<CompiledSchema::Impl>();
        // Node 0: unconstrained any JSON
        impl_->nodes.push_back(SchemaNode{});
        impl_->any_id = 0;
    }

    std::shared_ptr<const CompiledSchema::Impl> compile(bool strict_object_root) {
        if (!root_.is_object()) throw SchemaError("schema root must be an object");
        if (strict_object_root) {
            const auto* ty = root_.find("type");
            if (!ty || !ty->is_string() || ty->sval != "object")
                throw SchemaError("schema root must be an object");
        }
        // Validate every reachable node including $defs/definitions up front so bad
        // keywords or broken $defs fail immediately with 400.
        validate_tree(root_, 0);
        impl_->root_id = compile_node(root_, 0);
        return impl_;
    }

private:
    const JsonValue& root_;
    std::shared_ptr<CompiledSchema::Impl> impl_;
    size_t visited_count_ = 0;
    std::unordered_set<const JsonValue*> valid_schema_ptrs_;
    std::unordered_set<const JsonValue*> active_refs_;

    int alloc_node(SchemaNode node = {}) {
        if (impl_->nodes.size() >= kMaxSchemaNodes * 4)
            throw SchemaError("schema exceeds supported node limits");
        const int id = static_cast<int>(impl_->nodes.size());
        impl_->nodes.push_back(std::move(node));
        return id;
    }

    void validate_tree(const JsonValue& node, int depth) {
        if (++visited_count_ > kMaxSchemaNodes || depth > kMaxSchemaDepth || !node.is_object())
            throw SchemaError("schema exceeds supported node/depth limits or contains a non-object schema");
        valid_schema_ptrs_.insert(&node);

        const auto& allowed = supported_keywords();
        for (const auto& [k, _] : node.obj) {
            if (!allowed.count(k))
                throw SchemaError("unsupported schema keywords: " + k);
        }
        if (const auto* props = node.find("properties")) {
            if (!props->is_object()) throw SchemaError("schema properties must be an object");
            for (const auto& [_, child] : props->obj) validate_tree(child, depth + 1);
        }
        if (const auto* items = node.find("items")) {
            validate_tree(*items, depth + 1);
        }
        if (const auto* ap = node.find("additionalProperties")) {
            if (ap->is_object()) validate_tree(*ap, depth + 1);
            else if (!ap->is_bool()) throw SchemaError("additionalProperties must be a boolean or schema object");
        }
        for (std::string_view comb : {"anyOf", "oneOf", "allOf"}) {
            if (const auto* arr = node.find(comb)) {
                if (!arr->is_array() || arr->arr.empty())
                    throw SchemaError(std::string(comb) + " must be a non-empty array");
                for (const auto& child : arr->arr) validate_tree(child, depth + 1);
            }
        }
        for (std::string_view defs : {"$defs", "definitions"}) {
            if (const auto* d = node.find(defs)) {
                if (!d->is_object()) throw SchemaError(std::string(defs) + " must be an object");
                for (const auto& [_, child] : d->obj) validate_tree(child, depth + 1);
            }
        }
        if (const auto* pat = node.find("pattern")) {
            if (!pat->is_string()) throw SchemaError("pattern must be a string");
            (void)RegexNfa::compile(pat->sval);
        }
        if (const auto* fmt = node.find("format")) {
            if (!fmt->is_string()) throw SchemaError("format must be a string");
            (void)parse_format_name(fmt->sval);
        }
    }

    int synthesize_exact_value(const JsonValue& val) {
        SchemaNode n;
        switch (val.kind) {
            case JsonValue::Kind::Null:
                n.type_mask = kTypeNull;
                n.has_literal_filter = true;
                n.allow_null_lit = true;
                return alloc_node(std::move(n));
            case JsonValue::Kind::Bool:
                n.type_mask = kTypeBool;
                n.has_literal_filter = true;
                n.allow_true_lit = val.bval;
                n.allow_false_lit = !val.bval;
                return alloc_node(std::move(n));
            case JsonValue::Kind::Int:
                n.type_mask = kTypeInt;
                n.has_literal_filter = true;
                n.allowed_numbers.push_back(static_cast<double>(val.ival));
                n.num_bounds.minimum = static_cast<double>(val.ival);
                n.num_bounds.maximum = static_cast<double>(val.ival);
                return alloc_node(std::move(n));
            case JsonValue::Kind::Number:
                n.type_mask = kTypeInt | kTypeNumber;
                n.has_literal_filter = true;
                n.allowed_numbers.push_back(val.nval);
                n.num_bounds.minimum = val.nval;
                n.num_bounds.maximum = val.nval;
                return alloc_node(std::move(n));
            case JsonValue::Kind::String:
                n.type_mask = kTypeString;
                n.has_literal_filter = true;
                n.allowed_strings.push_back(val.sval);
                return alloc_node(std::move(n));
            case JsonValue::Kind::Array: {
                n.type_mask = kTypeArray;
                n.min_items = val.arr.size();
                n.max_items = val.arr.size();
                const int id = alloc_node(std::move(n));
                std::vector<int> elems;
                elems.reserve(val.arr.size());
                for (const auto& item : val.arr) elems.push_back(synthesize_exact_value(item));
                impl_->nodes[id].prefix_items = std::move(elems);
                return id;
            }
            case JsonValue::Kind::Object: {
                n.type_mask = kTypeObject;
                n.additional_mode = AdditionalPropsMode::Forbid;
                const int id = alloc_node(std::move(n));
                std::vector<std::pair<std::string, int>> props;
                std::vector<std::string> req;
                props.reserve(val.obj.size());
                req.reserve(val.obj.size());
                for (const auto& [k, v] : val.obj) {
                    const int cid = synthesize_exact_value(v);
                    props.emplace_back(k, cid);
                    req.push_back(k);
                }
                impl_->nodes[id].properties = std::move(props);
                impl_->nodes[id].required = std::move(req);
                return id;
            }
        }
        return impl_->any_id;
    }

    int compile_node(const JsonValue& obj, int depth) {
        if (depth > kMaxSchemaDepth)
            throw SchemaError("schema exceeds supported depth after resolving references");

        // Handle $ref (with sibling keywords supported via allOf per Draft 2020-12).
        int ref_target_id = -1;
        if (const auto* ref = obj.find("$ref")) {
            if (!ref->is_string()) throw SchemaError("$ref must be a string");
            const JsonValue* target = resolve_local_ref(root_, ref->sval);
            if (!valid_schema_ptrs_.count(target))
                throw SchemaError("$ref must point to a schema: '" + ref->sval + "'");
            if (!active_refs_.insert(target).second)
                throw SchemaError("recursive schema references are unsupported");
            ref_target_id = compile_node(*target, depth + 1);
            active_refs_.erase(target);
        }

        const int id = alloc_node();
        SchemaNode node;
        if (ref_target_id >= 0) node.all_of.push_back(ref_target_id);

        if (const auto* ty = obj.find("type")) {
            if (ty->is_string()) {
                node.type_mask = parse_type_name(ty->sval);
            } else if (ty->is_array() && !ty->arr.empty()) {
                uint8_t mask = 0;
                for (const auto& item : ty->arr) {
                    if (!item.is_string()) throw SchemaError("type array entries must be strings");
                    mask |= parse_type_name(item.sval);
                }
                node.type_mask = mask;
            } else {
                throw SchemaError("type must be a string or non-empty array of type names");
            }
        }

        // String bounds & pattern & format
        if (const auto* v = obj.find("minLength")) node.min_length = parse_nonneg_size(*v, "minLength");
        if (const auto* v = obj.find("maxLength")) node.max_length = parse_nonneg_size(*v, "maxLength");
        if (node.max_length && *node.max_length < node.min_length)
            throw SchemaError("invalid JSON Schema: maxLength < minLength");
        if (const auto* v = obj.find("pattern")) node.pattern = RegexNfa::compile(v->sval);
        if (const auto* v = obj.find("format")) node.format = parse_format_name(v->sval);

        // Numeric bounds
        if (const auto* v = obj.find("minimum")) node.num_bounds.minimum = parse_finite_number(*v, "minimum");
        if (const auto* v = obj.find("maximum")) node.num_bounds.maximum = parse_finite_number(*v, "maximum");
        if (const auto* v = obj.find("exclusiveMinimum"))
            node.num_bounds.exclusive_minimum = parse_finite_number(*v, "exclusiveMinimum");
        if (const auto* v = obj.find("exclusiveMaximum"))
            node.num_bounds.exclusive_maximum = parse_finite_number(*v, "exclusiveMaximum");
        if (const auto* v = obj.find("multipleOf")) {
            const double m = parse_finite_number(*v, "multipleOf");
            if (m <= 0.0) throw SchemaError("invalid JSON Schema: multipleOf must be > 0");
            node.num_bounds.multiple_of = m;
        }
        if (node.num_bounds.minimum && node.num_bounds.maximum &&
            *node.num_bounds.minimum > *node.num_bounds.maximum)
            throw SchemaError("invalid JSON Schema: minimum > maximum");
        if (node.num_bounds.exclusive_minimum && node.num_bounds.exclusive_maximum &&
            *node.num_bounds.exclusive_minimum >= *node.num_bounds.exclusive_maximum)
            throw SchemaError("invalid JSON Schema: exclusiveMinimum >= exclusiveMaximum");

        // Array bounds & items
        if (const auto* v = obj.find("minItems")) node.min_items = parse_nonneg_size(*v, "minItems");
        if (const auto* v = obj.find("maxItems")) node.max_items = parse_nonneg_size(*v, "maxItems");
        if (node.max_items && *node.max_items < node.min_items)
            throw SchemaError("invalid JSON Schema: maxItems < minItems");
        if (const auto* items = obj.find("items")) {
            node.items_node = compile_node(*items, depth + 1);
        }

        // Object properties / required / additionalProperties
        if (const auto* props = obj.find("properties")) {
            for (const auto& [k, v] : props->obj) {
                const int cid = compile_node(v, depth + 1);
                node.properties.emplace_back(k, cid);
            }
        }
        if (const auto* req = obj.find("required")) {
            if (!req->is_array()) throw SchemaError("required must be an array of strings");
            std::unordered_set<std::string> seen;
            for (const auto& r : req->arr) {
                if (!r.is_string()) throw SchemaError("required entries must be strings");
                if (seen.insert(r.sval).second) node.required.push_back(r.sval);
            }
        }
        if (const auto* ap = obj.find("additionalProperties")) {
            if (ap->is_bool()) {
                node.additional_mode = ap->bval ? AdditionalPropsMode::AllowAny : AdditionalPropsMode::Forbid;
            } else if (ap->is_object()) {
                node.additional_mode = AdditionalPropsMode::Schema;
                node.additional_schema = compile_node(*ap, depth + 1);
            }
        }
        if (node.additional_mode == AdditionalPropsMode::Forbid && (node.type_mask & kTypeObject)) {
            for (const auto& r : node.required) {
                if (node.find_property(r) < 0) {
                    throw SchemaError("unsatisfiable schema: required property '" + r +
                                      "' is not declared and additionalProperties is false");
                }
            }
        }

        // const / enum
        if (const auto* cval = obj.find("const")) {
            const int cid = synthesize_exact_value(*cval);
            node.all_of.push_back(cid);
        }
        if (const auto* eval = obj.find("enum")) {
            if (!eval->is_array() || eval->arr.empty())
                throw SchemaError("enum must be a non-empty array");
            bool all_primitives = true;
            for (const auto& item : eval->arr) {
                if (item.is_array() || item.is_object()) {
                    all_primitives = false;
                    break;
                }
            }
            if (all_primitives) {
                // Fast primitive filter directly on this node!
                uint8_t enum_types = 0;
                node.has_literal_filter = true;
                for (const auto& item : eval->arr) {
                    switch (item.kind) {
                        case JsonValue::Kind::Null:
                            enum_types |= kTypeNull;
                            node.allow_null_lit = true;
                            break;
                        case JsonValue::Kind::Bool:
                            enum_types |= kTypeBool;
                            if (item.bval) node.allow_true_lit = true;
                            else node.allow_false_lit = true;
                            break;
                        case JsonValue::Kind::Int:
                            enum_types |= kTypeInt;
                            node.allowed_numbers.push_back(static_cast<double>(item.ival));
                            break;
                        case JsonValue::Kind::Number:
                            enum_types |= (kTypeInt | kTypeNumber);
                            node.allowed_numbers.push_back(item.nval);
                            break;
                        case JsonValue::Kind::String:
                            enum_types |= kTypeString;
                            node.allowed_strings.push_back(item.sval);
                            break;
                        default:
                            break;
                    }
                }
                node.type_mask &= enum_types;
            } else {
                // General enum with objects/arrays: compile as an allOf wrapper around an anyOf of exact values.
                SchemaNode enum_union;
                for (const auto& item : eval->arr) {
                    enum_union.any_of.push_back(synthesize_exact_value(item));
                }
                const int uid = alloc_node(std::move(enum_union));
                node.all_of.push_back(uid);
            }
        }

        // Combinators: allOf, anyOf, oneOf
        if (const auto* arr = obj.find("allOf")) {
            for (const auto& sub : arr->arr) node.all_of.push_back(compile_node(sub, depth + 1));
        }
        if (const auto* arr = obj.find("anyOf")) {
            for (const auto& sub : arr->arr) node.any_of.push_back(compile_node(sub, depth + 1));
        }
        if (const auto* arr = obj.find("oneOf")) {
            for (const auto& sub : arr->arr) node.one_of.push_back(compile_node(sub, depth + 1));
        }

        impl_->nodes[id] = std::move(node);
        return id;
    }
};

// -----------------------------------------------------------------------------
// Byte-level incremental number prefix feasibility checker
// -----------------------------------------------------------------------------

enum class NumFsm : uint8_t {
    Sign,       // just saw '-'
    Zero,       // saw '0' or '-0'
    IntDigits,  // saw non-zero integer digits
    Dot,        // just saw '.'
    FracDigits, // saw fractional digits
    ExpStart,   // just saw 'e'/'E'
    ExpSign,    // just saw 'e+'/'e-'
    ExpDigits,  // saw exponent digits
};

bool is_num_fsm_complete(NumFsm s) noexcept {
    return s == NumFsm::Zero || s == NumFsm::IntDigits || s == NumFsm::FracDigits || s == NumFsm::ExpDigits;
}

bool parse_double_strict(const std::string& buf, double& out) noexcept {
    if (buf.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(buf.c_str(), &end);
    if (errno != 0 || end != buf.c_str() + buf.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool int_prefix_can_hit_range(const std::string& prefix, int64_t lo, int64_t hi) noexcept {
    if (prefix.empty()) return lo <= hi;
    if (prefix == "-") return lo < 0;
    if (prefix == "-0" || prefix == "0") return 0 >= lo && 0 <= hi;

    const bool neg = prefix[0] == '-';
    // Parse magnitude of prefix into uint64_t (max 18 digits fits safely in uint64_t).
    uint64_t mag = 0;
    const size_t start = neg ? 1 : 0;
    if (prefix.size() - start > 18) return false;
    for (size_t i = start; i < prefix.size(); ++i) {
        mag = mag * 10u + static_cast<uint64_t>(prefix[i] - '0');
    }

    // Check 0 additional digits, 1 additional digit, ..., up to 18 total digits.
    uint64_t p10 = 1;
    const size_t max_extra = 18 - (prefix.size() - start);
    for (size_t k = 0; k <= max_extra; ++k) {
        int64_t a, b;
        if (!neg) {
            const uint64_t ua = mag * p10;
            if (ua > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) break;
            a = static_cast<int64_t>(ua);
            const uint64_t span = p10 - 1;
            b = (ua > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - span)
                    ? std::numeric_limits<int64_t>::max()
                    : static_cast<int64_t>(ua + span);
            if (a > hi) break;
        } else {
            const uint64_t ub_mag = mag * p10;
            if (ub_mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) break;
            b = -static_cast<int64_t>(ub_mag);
            const uint64_t span = p10 - 1;
            a = (ub_mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - span)
                    ? std::numeric_limits<int64_t>::min()
                    : -static_cast<int64_t>(ub_mag + span);
            if (b < lo) break;
        }
        if (a <= hi && b >= lo) return true;
        if (k < max_extra) p10 *= 10u;
    }
    return false;
}

bool number_prefix_feasible(const std::string& buf, NumFsm fsm, bool integer_only,
                            const SchemaNode& node) noexcept {
    if (buf.size() > kMaxNumberBytes) return false;

    if (node.has_literal_filter) {
        // Check if any allowed number could still match this prefix.
        bool any = false;
        for (double target : node.allowed_numbers) {
            if (target < 0.0 && buf[0] != '-') continue;
            if (target > 0.0 && buf[0] == '-') continue;
            if (is_num_fsm_complete(fsm)) {
                double v = 0.0;
                if (parse_double_strict(buf, v) && v == target) {
                    any = true;
                    break;
                }
            }
            // Check stringified prefix match for integer targets or float prefixes.
            if (integer_only && std::floor(target) == target &&
                target >= -9e18 && target <= 9e18) {
                const int64_t ti = static_cast<int64_t>(target);
                if (int_prefix_can_hit_range(buf, ti, ti)) {
                    any = true;
                    break;
                }
            } else {
                // Allow prefix if decimal representation could extend to target.
                char tmp[64];
                std::snprintf(tmp, sizeof(tmp), "%.17g", target);
                const std::string_view ts(tmp);
                if (ts.starts_with(buf) || buf == "-" || (buf == "0" && target == 0.0)) {
                    any = true;
                    break;
                }
                // Also allow partial decimal prefixes like "1." for 1.5
                if (buf.find('e') == std::string::npos && buf.find('E') == std::string::npos) {
                    const size_t dot = buf.find('.');
                    if (dot != std::string::npos) {
                        double lo_v = 0.0;
                        std::string clean = buf;
                        if (clean.back() == '.') clean.push_back('0');
                        if (parse_double_strict(clean, lo_v)) {
                            const size_t frac_digits = buf.size() - dot - 1;
                            const double step = std::pow(10.0, -static_cast<double>(frac_digits));
                            const double a = buf[0] == '-' ? lo_v - step : lo_v;
                            const double b = buf[0] == '-' ? lo_v : lo_v + step;
                            if (target >= a - 1e-12 && target <= b + 1e-12) {
                                any = true;
                                break;
                            }
                        }
                    } else if (buf != "-") {
                        double base = 0.0;
                        if (parse_double_strict(buf, base)) {
                            if (buf[0] == '-') {
                                if (target <= base && target > base - 1.0) { any = true; break; }
                            } else {
                                if (target >= base && target < base + 1.0) { any = true; break; }
                            }
                        }
                    }
                }
            }
        }
        if (!any) return false;
    }

    if (!node.num_bounds.active()) return true;

    if (integer_only) {
        int64_t lo = 0, hi = 0;
        if (!node.num_bounds.integer_range(lo, hi)) return false;
        if (!int_prefix_can_hit_range(buf, lo, hi)) return false;
        return true;
    }

    // Float bounds: fast sign / prefix feasibility checks to avoid dead-ends.
    const double dlo = node.num_bounds.minimum
        ? *node.num_bounds.minimum
        : (node.num_bounds.exclusive_minimum ? *node.num_bounds.exclusive_minimum
                                             : -std::numeric_limits<double>::infinity());
    const double dhi = node.num_bounds.maximum
        ? *node.num_bounds.maximum
        : (node.num_bounds.exclusive_maximum ? *node.num_bounds.exclusive_maximum
                                             : std::numeric_limits<double>::infinity());
    const bool strict_lo = !node.num_bounds.minimum && node.num_bounds.exclusive_minimum.has_value();
    const bool strict_hi = !node.num_bounds.maximum && node.num_bounds.exclusive_maximum.has_value();

    if (buf[0] == '-') {
        if (dlo >= 0.0) return false;
    } else {
        if (dhi < 0.0 || (strict_hi && dhi <= 0.0)) return false;
    }

    // If there is no exponent yet, check if the decimal prefix can still reach [dlo, dhi]
    // (either directly or with further digits/fraction; we keep plain decimals within bounds).
    if (buf.find('e') == std::string::npos && buf.find('E') == std::string::npos && buf != "-") {
        const size_t dot = buf.find('.');
        if (dot != std::string::npos) {
            std::string clean = buf;
            if (clean.back() == '.') clean.push_back('0');
            double base = 0.0;
            if (parse_double_strict(clean, base)) {
                const size_t frac = buf.size() - dot - 1;
                const double span = std::pow(10.0, -static_cast<double>(frac));
                const double a = buf[0] == '-' ? base - span : base;
                const double b = buf[0] == '-' ? base : base + span;
                if (b < dlo || (strict_lo && b <= dlo)) return false;
                if (a > dhi || (strict_hi && a >= dhi)) return false;
            }
        } else if (buf == "0") {
            // "0" can extend to [0, 1)
            if (1.0 <= dlo) return false;
            if (0.0 > dhi || (strict_hi && 0.0 >= dhi)) return false;
        } else if (buf == "-0") {
            // "-0" can extend to (-1, 0]
            if (0.0 < dlo || (strict_lo && 0.0 <= dlo)) return false;
            if (-1.0 >= dhi) return false;
        } else {
            double val = 0.0;
            if (parse_double_strict(buf, val)) {
                if (buf[0] != '-' && val > dhi && !std::isinf(dhi)) {
                    // Positive integer prefix already exceeds maximum (without exponent).
                    return false;
                }
                if (buf[0] == '-' && val < dlo && !std::isinf(dlo)) {
                    // Negative integer prefix already below minimum.
                    return false;
                }
            }
        }
    }
    return true;
}

bool number_complete_valid(const std::string& buf, NumFsm fsm, const SchemaNode& node) noexcept {
    if (!is_num_fsm_complete(fsm)) return false;
    double v = 0.0;
    if (!parse_double_strict(buf, v)) return false;
    if (!node.num_bounds.satisfies(v)) return false;
    if (node.has_literal_filter) {
        for (double allowed : node.allowed_numbers) {
            if (v == allowed) return true;
        }
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Byte-level incremental JSON String state
// -----------------------------------------------------------------------------

enum class EscapeState : uint8_t {
    None = 0,
    Backslash,
    Hex0,
    Hex1,
    Hex2,
    Hex3,
    NeedLowSlash,
    NeedLowU,
    LowHex0,
    LowHex1,
    LowHex2,
    LowHex3,
};

struct StringState {
    uint8_t utf8_rem = 0;
    uint8_t utf8_b0 = 0;
    uint32_t utf8_cp = 0;
    uint8_t utf8_buf[4] = {};
    uint8_t utf8_len = 0;
    EscapeState esc = EscapeState::None;
    uint16_t u16_acc = 0;
    uint16_t high_surrogate = 0;
    size_t char_count = 0;
    bool track_decoded = false;
    std::string decoded;
    bool has_nfa = false;
    NfaBits nfa_bits;

    bool is_clean_boundary() const noexcept {
        return utf8_rem == 0 && esc == EscapeState::None && high_surrogate == 0;
    }

    std::string decoded_with_partial() const {
        if (utf8_len == 0) return decoded;
        std::string out = decoded;
        out.append(reinterpret_cast<const char*>(utf8_buf), utf8_len);
        return out;
    }

    // Feed a single byte into string contents. Returns:
    //   0 = rejected, 1 = in-progress (byte consumed), 2 = closing quote `"` seen (caller checks close validity)
    int feed_byte(uint8_t b, bool& emitted_cp, uint32_t& out_cp, bool forbid_redundant_u_escape) {
        emitted_cp = false;
        // Mid UTF-8 sequence
        if (utf8_rem > 0) {
            if ((b & 0xC0) != 0x80) return 0;
            if (utf8_b0 != 0) {
                if (utf8_b0 == 0xE0 && b < 0xA0) return 0;
                if (utf8_b0 == 0xED && b >= 0xA0) return 0;
                if (utf8_b0 == 0xF0 && b < 0x90) return 0;
                if (utf8_b0 == 0xF4 && b >= 0x90) return 0;
                utf8_b0 = 0;
            }
            if (utf8_len < 4) utf8_buf[utf8_len++] = b;
            utf8_cp = (utf8_cp << 6) | uint32_t(b & 0x3F);
            if (--utf8_rem == 0) {
                utf8_len = 0;
                ++char_count;
                emitted_cp = true;
                out_cp = utf8_cp;
                if (track_decoded) append_utf8_cp(decoded, utf8_cp);
            }
            return 1;
        }

        // Mid escape sequence
        if (esc != EscapeState::None) {
            switch (esc) {
                case EscapeState::Backslash: {
                    uint32_t cp = 0;
                    switch (b) {
                        case '"': cp = '"'; break;
                        case '\\': cp = '\\'; break;
                        case '/': cp = '/'; break;
                        case 'b': cp = '\b'; break;
                        case 'f': cp = '\f'; break;
                        case 'n': cp = '\n'; break;
                        case 'r': cp = '\r'; break;
                        case 't': cp = '\t'; break;
                        case 'u':
                            if (forbid_redundant_u_escape) return 0;
                            esc = EscapeState::Hex0;
                            u16_acc = 0;
                            return 1;
                        default:
                            return 0;
                    }
                    esc = EscapeState::None;
                    ++char_count;
                    emitted_cp = true;
                    out_cp = cp;
                    if (track_decoded) append_utf8_cp(decoded, cp);
                    return 1;
                }
                case EscapeState::Hex0:
                case EscapeState::Hex1:
                case EscapeState::Hex2:
                case EscapeState::Hex3: {
                    const int d = hex_nibble(static_cast<char>(b));
                    if (d < 0) return 0;
                    u16_acc = static_cast<uint16_t>((u16_acc << 4) | d);
                    if (esc != EscapeState::Hex3) {
                        esc = static_cast<EscapeState>(static_cast<uint8_t>(esc) + 1);
                        return 1;
                    }
                    if (u16_acc >= 0xDC00 && u16_acc <= 0xDFFF) return 0; // unpaired low surrogate
                    if (u16_acc >= 0xD800 && u16_acc <= 0xDBFF) {
                        high_surrogate = u16_acc;
                        esc = EscapeState::NeedLowSlash;
                        return 1;
                    }
                    esc = EscapeState::None;
                    ++char_count;
                    emitted_cp = true;
                    out_cp = u16_acc;
                    if (track_decoded) append_utf8_cp(decoded, u16_acc);
                    return 1;
                }
                case EscapeState::NeedLowSlash:
                    if (b != '\\') return 0;
                    esc = EscapeState::NeedLowU;
                    return 1;
                case EscapeState::NeedLowU:
                    if (b != 'u') return 0;
                    esc = EscapeState::LowHex0;
                    u16_acc = 0;
                    return 1;
                case EscapeState::LowHex0:
                case EscapeState::LowHex1:
                case EscapeState::LowHex2:
                case EscapeState::LowHex3: {
                    const int d = hex_nibble(static_cast<char>(b));
                    if (d < 0) return 0;
                    u16_acc = static_cast<uint16_t>((u16_acc << 4) | d);
                    if (esc == EscapeState::LowHex0 && d != 0xD) return 0;
                    if (esc == EscapeState::LowHex1 && (d < 0xC || d > 0xF)) return 0;
                    if (esc != EscapeState::LowHex3) {
                        esc = static_cast<EscapeState>(static_cast<uint8_t>(esc) + 1);
                        return 1;
                    }
                    const uint32_t cp = 0x10000u + ((uint32_t(high_surrogate - 0xD800) << 10) |
                                                    uint32_t(u16_acc - 0xDC00));
                    high_surrogate = 0;
                    esc = EscapeState::None;
                    ++char_count;
                    emitted_cp = true;
                    out_cp = cp;
                    if (track_decoded) append_utf8_cp(decoded, cp);
                    return 1;
                }
                case EscapeState::None:
                    break;
            }
        }

        // Normal string body
        if (b == '"') return 2;
        if (b == '\\') {
            esc = EscapeState::Backslash;
            return 1;
        }
        if (b < 0x20) return 0; // unescaped control char forbidden by RFC 8259
        if (b < 0x80) {
            ++char_count;
            emitted_cp = true;
            out_cp = b;
            if (track_decoded) decoded.push_back(static_cast<char>(b));
            return 1;
        }
        if (b >= 0xC2 && b <= 0xDF) {
            utf8_rem = 1;
            utf8_b0 = 0;
            utf8_cp = b & 0x1F;
            utf8_buf[0] = b;
            utf8_len = 1;
            return 1;
        }
        if (b >= 0xE0 && b <= 0xEF) {
            utf8_rem = 2;
            utf8_b0 = (b == 0xE0 || b == 0xED) ? b : 0;
            utf8_cp = b & 0x0F;
            utf8_buf[0] = b;
            utf8_len = 1;
            return 1;
        }
        if (b >= 0xF0 && b <= 0xF4) {
            utf8_rem = 3;
            utf8_b0 = (b == 0xF0 || b == 0xF4) ? b : 0;
            utf8_cp = b & 0x07;
            utf8_buf[0] = b;
            utf8_len = 1;
            return 1;
        }
        return 0;
    }
};

// -----------------------------------------------------------------------------
// Schema-Guided Incremental JSON Byte Automaton (NodeExec + BaseExec)
// -----------------------------------------------------------------------------

enum class FeedResult : uint8_t {
    Rejected = 0,
    InProgress = 1,
    Finished = 2,
    ClosedNumberReplay = 3,
};

struct NodeExec;

enum class BaseStage : uint8_t {
    ExpectValue = 0,
    InLiteral,
    InNumber,
    InString,
    InArray,
    InObject,
    Done,
};

enum class ArraySub : uint8_t {
    AfterOpen = 0,
    InElem,
    AfterElem,
    AfterComma,
};

enum class ObjectSub : uint8_t {
    AfterOpen = 0,
    InKey,
    AfterKey,
    AfterColon,
    InValue,
    AfterValue,
    AfterComma,
};

bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

bool is_number_byte(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || b == '-' || b == '+' || b == '.' || b == 'e' || b == 'E';
}

struct BaseExec {
    int node_id = 0;
    BaseStage stage = BaseStage::ExpectValue;
    uint8_t ws_run = 0;

    // Literal state
    const char* lit_target = nullptr;
    uint8_t lit_pos = 0;
    uint8_t lit_len = 0;

    // Number state
    NumFsm num_fsm = NumFsm::Zero;
    bool num_int_only = false;
    std::string num_buf;

    // String / object key state
    StringState str;

    // Array / Object container state
    ArraySub arr_sub = ArraySub::AfterOpen;
    size_t arr_count = 0;

    ObjectSub obj_sub = ObjectSub::AfterOpen;
    std::vector<uint8_t> seen_props;
    std::vector<uint8_t> seen_required;
    size_t seen_required_count = 0;
    std::vector<std::string> seen_extra_keys;
    int current_val_node = 0;

    std::unique_ptr<NodeExec> child;

    BaseExec() = default;
    explicit BaseExec(int nid) : node_id(nid) {}
    BaseExec(const BaseExec& o);
    BaseExec& operator=(const BaseExec& o);
    BaseExec(BaseExec&&) noexcept = default;
    BaseExec& operator=(BaseExec&&) noexcept = default;

    bool is_number_open() const noexcept { return stage == BaseStage::InNumber; }
    bool can_close_number(const CompiledSchema::Impl& s) const noexcept;
    bool can_continue_number(const CompiledSchema::Impl& s) const noexcept;
    FeedResult feed(const CompiledSchema::Impl& s, uint8_t b);

private:
    bool all_required_seen(const SchemaNode& n) const noexcept {
        return seen_required_count >= n.required.size();
    }
    bool can_add_another_key(const SchemaNode& n) const noexcept {
        if (n.additional_mode != AdditionalPropsMode::Forbid) return true;
        for (size_t i = 0; i < n.properties.size(); ++i) {
            if (i >= seen_props.size() || !seen_props[i]) return true;
        }
        return false;
    }
    bool key_prefix_allowed(const SchemaNode& n, std::string_view prefix, bool exact, bool pending_escape) const;
    bool string_prefix_allowed(const SchemaNode& n, std::string_view prefix, bool exact, bool pending_escape) const;
};

struct NodeExec {
    int node_id = 0;
    BaseExec base;
    std::vector<NodeExec> all_of;
    std::vector<NodeExec> any_of;
    std::vector<NodeExec> one_of;
    bool alive = true;

    NodeExec() = default;
    NodeExec(const CompiledSchema::Impl& s, int nid) : node_id(nid), base(nid) {
        const auto& n = s.nodes[nid];
        all_of.reserve(n.all_of.size());
        for (int c : n.all_of) all_of.emplace_back(s, c);
        any_of.reserve(n.any_of.size());
        for (int c : n.any_of) any_of.emplace_back(s, c);
        one_of.reserve(n.one_of.size());
        for (int c : n.one_of) one_of.emplace_back(s, c);
    }

    bool is_done() const noexcept { return alive && base.stage == BaseStage::Done; }
    bool is_number_open() const noexcept { return alive && base.is_number_open(); }

    bool can_close_number(const CompiledSchema::Impl& s) const noexcept {
        if (!alive || !base.can_close_number(s)) return false;
        for (const auto& c : all_of) {
            if (!c.can_close_number(s)) return false;
        }
        if (!any_of.empty()) {
            bool ok = false;
            for (const auto& c : any_of) {
                if (c.can_close_number(s)) { ok = true; break; }
            }
            if (!ok) return false;
        }
        if (!one_of.empty()) {
            int ok_count = 0;
            for (const auto& c : one_of) {
                if (c.can_close_number(s)) ++ok_count;
            }
            if (ok_count != 1) return false;
        }
        return true;
    }

    bool can_continue_number(const CompiledSchema::Impl& s) const noexcept {
        if (!alive || !base.can_continue_number(s)) return false;
        for (const auto& c : all_of) {
            if (!c.can_continue_number(s)) return false;
        }
        if (!any_of.empty()) {
            bool ok = false;
            for (const auto& c : any_of) {
                if (c.can_continue_number(s)) { ok = true; break; }
            }
            if (!ok) return false;
        }
        if (!one_of.empty()) {
            bool ok = false;
            for (const auto& c : one_of) {
                if (c.can_continue_number(s)) { ok = true; break; }
            }
            if (!ok) return false;
        }
        return true;
    }

    FeedResult feed(const CompiledSchema::Impl& s, uint8_t b) {
        if (!alive) return FeedResult::Rejected;

        // Handle closing an open number cleanly across all combinators in lockstep.
        if (base.is_number_open() && !is_number_byte(b)) {
            if (!can_close_number(s)) {
                alive = false;
                return FeedResult::Rejected;
            }
            mark_done();
            return FeedResult::ClosedNumberReplay;
        }

        const FeedResult br = base.feed(s, b);
        if (br == FeedResult::Rejected) {
            alive = false;
            return FeedResult::Rejected;
        }

        for (auto& c : all_of) {
            const FeedResult r = c.feed(s, b);
            if (r == FeedResult::Rejected || (br == FeedResult::Finished && r != FeedResult::Finished)) {
                alive = false;
                return FeedResult::Rejected;
            }
        }

        if (!any_of.empty()) {
            int alive_cnt = 0;
            int fin_cnt = 0;
            for (auto& c : any_of) {
                if (!c.alive) continue;
                const FeedResult r = c.feed(s, b);
                if (r == FeedResult::Rejected) continue;
                ++alive_cnt;
                if (r == FeedResult::Finished) ++fin_cnt;
            }
            if (alive_cnt == 0 || (br == FeedResult::Finished && fin_cnt == 0)) {
                alive = false;
                return FeedResult::Rejected;
            }
        }

        if (!one_of.empty()) {
            int alive_cnt = 0;
            int fin_cnt = 0;
            for (auto& c : one_of) {
                if (!c.alive) continue;
                const FeedResult r = c.feed(s, b);
                if (r == FeedResult::Rejected) continue;
                ++alive_cnt;
                if (r == FeedResult::Finished) ++fin_cnt;
            }
            if (alive_cnt == 0 || (br == FeedResult::Finished && fin_cnt != 1)) {
                alive = false;
                return FeedResult::Rejected;
            }
        }

        // Prevent number dead-ends (e.g. '0' in oneOf:[{minimum:0},{maximum:0}] where
        // no more digits are legal AND finishing right now violates oneOf!).
        if (br == FeedResult::InProgress && base.is_number_open()) {
            if (!can_continue_number(s) && !can_close_number(s)) {
                alive = false;
                return FeedResult::Rejected;
            }
        }

        return br;
    }

    // Check if the current state is inside an unconstrained simple JSON string
    // (no combinators, no enum/const, no pattern, no format, clean UTF-8/escape boundary)
    // so we can apply the O(1) plain-string-safe fast path when computing full-vocab masks.
    bool is_simple_string(const CompiledSchema::Impl& s, size_t& out_char_count,
                          size_t& out_max_length) const noexcept {
        if (!alive || !all_of.empty() || !any_of.empty() || !one_of.empty()) return false;
        const auto& n = s.nodes[node_id];
        if (base.stage == BaseStage::InString) {
            if (n.has_literal_filter || n.pattern.has_value() || n.format != StringFormat::None) return false;
            if (!base.str.is_clean_boundary()) return false;
            out_char_count = base.str.char_count;
            out_max_length = n.max_length.value_or(std::numeric_limits<size_t>::max());
            return true;
        }
        if ((base.stage == BaseStage::InArray && base.arr_sub == ArraySub::InElem && base.child) ||
            (base.stage == BaseStage::InObject && base.obj_sub == ObjectSub::InValue && base.child)) {
            return base.child->is_simple_string(s, out_char_count, out_max_length);
        }
        return false;
    }

private:
    void mark_done() noexcept {
        base.stage = BaseStage::Done;
        for (auto& c : all_of) c.mark_done();
        for (auto& c : any_of) if (c.alive) c.mark_done();
        for (auto& c : one_of) if (c.alive) c.mark_done();
    }
};

BaseExec::BaseExec(const BaseExec& o)
    : node_id(o.node_id), stage(o.stage), ws_run(o.ws_run),
      lit_target(o.lit_target), lit_pos(o.lit_pos), lit_len(o.lit_len),
      num_fsm(o.num_fsm), num_int_only(o.num_int_only), num_buf(o.num_buf),
      str(o.str), arr_sub(o.arr_sub), arr_count(o.arr_count),
      obj_sub(o.obj_sub), seen_props(o.seen_props), seen_required(o.seen_required),
      seen_required_count(o.seen_required_count), seen_extra_keys(o.seen_extra_keys),
      current_val_node(o.current_val_node),
      child(o.child ? std::make_unique<NodeExec>(*o.child) : nullptr) {}

BaseExec& BaseExec::operator=(const BaseExec& o) {
    if (this == &o) return *this;
    node_id = o.node_id;
    stage = o.stage;
    ws_run = o.ws_run;
    lit_target = o.lit_target;
    lit_pos = o.lit_pos;
    lit_len = o.lit_len;
    num_fsm = o.num_fsm;
    num_int_only = o.num_int_only;
    num_buf = o.num_buf;
    str = o.str;
    arr_sub = o.arr_sub;
    arr_count = o.arr_count;
    obj_sub = o.obj_sub;
    seen_props = o.seen_props;
    seen_required = o.seen_required;
    seen_required_count = o.seen_required_count;
    seen_extra_keys = o.seen_extra_keys;
    current_val_node = o.current_val_node;
    child = o.child ? std::make_unique<NodeExec>(*o.child) : nullptr;
    return *this;
}

bool BaseExec::can_close_number(const CompiledSchema::Impl& s) const noexcept {
    if (stage != BaseStage::InNumber) return false;
    return number_complete_valid(num_buf, num_fsm, s.nodes[node_id]);
}

bool BaseExec::can_continue_number(const CompiledSchema::Impl& s) const noexcept {
    if (stage != BaseStage::InNumber || num_buf.size() >= kMaxNumberBytes) return false;
    const auto& n = s.nodes[node_id];
    const auto try_next = [&](char c, NumFsm next_fsm) {
        std::string tmp = num_buf;
        tmp.push_back(c);
        return number_prefix_feasible(tmp, next_fsm, num_int_only, n);
    };
    switch (num_fsm) {
        case NumFsm::Sign:
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, d == '0' ? NumFsm::Zero : NumFsm::IntDigits)) return true;
            return false;
        case NumFsm::Zero:
            if (num_int_only) return false;
            return try_next('.', NumFsm::Dot) || try_next('e', NumFsm::ExpStart) || try_next('E', NumFsm::ExpStart);
        case NumFsm::IntDigits:
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, NumFsm::IntDigits)) return true;
            if (!num_int_only) {
                if (try_next('.', NumFsm::Dot) || try_next('e', NumFsm::ExpStart) || try_next('E', NumFsm::ExpStart))
                    return true;
            }
            return false;
        case NumFsm::Dot:
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, NumFsm::FracDigits)) return true;
            return false;
        case NumFsm::FracDigits:
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, NumFsm::FracDigits)) return true;
            return try_next('e', NumFsm::ExpStart) || try_next('E', NumFsm::ExpStart);
        case NumFsm::ExpStart:
            if (try_next('+', NumFsm::ExpSign) || try_next('-', NumFsm::ExpSign)) return true;
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, NumFsm::ExpDigits)) return true;
            return false;
        case NumFsm::ExpSign:
        case NumFsm::ExpDigits:
            for (char d = '0'; d <= '9'; ++d)
                if (try_next(d, NumFsm::ExpDigits)) return true;
            return false;
    }
    return false;
}

bool char_needs_json_escape(char c) noexcept {
    const uint8_t u = static_cast<uint8_t>(c);
    return u < 0x20 || c == '"' || c == '\\' || c == '/';
}

bool BaseExec::key_prefix_allowed(const SchemaNode& n, std::string_view prefix, bool exact,
                                  bool pending_escape) const {
    if (n.additional_mode == AdditionalPropsMode::Forbid) {
        for (size_t i = 0; i < n.properties.size(); ++i) {
            if (i < seen_props.size() && seen_props[i]) continue;
            const std::string_view candidate = n.properties[i].first;
            if (exact) {
                if (candidate == prefix) return true;
            } else if (candidate.starts_with(prefix)) {
                if (!pending_escape) return true;
                if (candidate.size() > prefix.size() && char_needs_json_escape(candidate[prefix.size()]))
                    return true;
            }
        }
        return false;
    }
    // additionalProperties allowed: disallow duplicate keys.
    if (exact) {
        const int pidx = n.find_property(prefix);
        if (pidx >= 0 && static_cast<size_t>(pidx) < seen_props.size() && seen_props[pidx]) return false;
        for (const auto& k : seen_extra_keys) {
            if (k == prefix) return false;
        }
    }
    return true;
}

bool BaseExec::string_prefix_allowed(const SchemaNode& n, std::string_view prefix, bool exact,
                                     bool pending_escape) const {
    if (!n.has_literal_filter) return true;
    for (const auto& cand : n.allowed_strings) {
        if (exact) {
            if (cand == prefix) return true;
        } else if (cand.starts_with(prefix)) {
            if (!pending_escape) return true;
            if (cand.size() > prefix.size() && char_needs_json_escape(cand[prefix.size()]))
                return true;
        }
    }
    return false;
}

FeedResult BaseExec::feed(const CompiledSchema::Impl& s, uint8_t b) {
    const auto& n = s.nodes[node_id];

    switch (stage) {
        case BaseStage::Done:
            return FeedResult::Rejected;

        case BaseStage::ExpectValue: {
            if (is_json_ws(b)) {
                if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                return FeedResult::InProgress;
            }
            ws_run = 0;
            if (b == 'n') {
                if (!(n.type_mask & kTypeNull)) return FeedResult::Rejected;
                if (n.has_literal_filter && !n.allow_null_lit) return FeedResult::Rejected;
                stage = BaseStage::InLiteral;
                lit_target = "null";
                lit_pos = 1;
                lit_len = 4;
                return FeedResult::InProgress;
            }
            if (b == 't') {
                if (!(n.type_mask & kTypeBool)) return FeedResult::Rejected;
                if (n.has_literal_filter && !n.allow_true_lit) return FeedResult::Rejected;
                stage = BaseStage::InLiteral;
                lit_target = "true";
                lit_pos = 1;
                lit_len = 4;
                return FeedResult::InProgress;
            }
            if (b == 'f') {
                if (!(n.type_mask & kTypeBool)) return FeedResult::Rejected;
                if (n.has_literal_filter && !n.allow_false_lit) return FeedResult::Rejected;
                stage = BaseStage::InLiteral;
                lit_target = "false";
                lit_pos = 1;
                lit_len = 5;
                return FeedResult::InProgress;
            }
            if (b == '-' || (b >= '0' && b <= '9')) {
                if (!(n.type_mask & (kTypeInt | kTypeNumber))) return FeedResult::Rejected;
                if (n.has_literal_filter && n.allowed_numbers.empty()) return FeedResult::Rejected;
                num_int_only = (n.type_mask & kTypeNumber) == 0;
                num_buf.assign(1, static_cast<char>(b));
                num_fsm = (b == '-') ? NumFsm::Sign : (b == '0' ? NumFsm::Zero : NumFsm::IntDigits);
                if (!number_prefix_feasible(num_buf, num_fsm, num_int_only, n)) return FeedResult::Rejected;
                stage = BaseStage::InNumber;
                if (!can_continue_number(s) && !can_close_number(s)) return FeedResult::Rejected;
                return FeedResult::InProgress;
            }
            if (b == '"') {
                if (!(n.type_mask & kTypeString)) return FeedResult::Rejected;
                if (n.has_literal_filter && n.allowed_strings.empty()) return FeedResult::Rejected;
                str = StringState{};
                str.track_decoded = n.has_literal_filter || n.format != StringFormat::None;
                if (n.pattern) {
                    str.has_nfa = true;
                    str.nfa_bits = n.pattern->initial_states();
                    if (!str.nfa_bits.any()) return FeedResult::Rejected;
                }
                stage = BaseStage::InString;
                return FeedResult::InProgress;
            }
            if (b == '[') {
                if (!(n.type_mask & kTypeArray)) return FeedResult::Rejected;
                stage = BaseStage::InArray;
                arr_sub = ArraySub::AfterOpen;
                arr_count = 0;
                child.reset();
                return FeedResult::InProgress;
            }
            if (b == '{') {
                if (!(n.type_mask & kTypeObject)) return FeedResult::Rejected;
                stage = BaseStage::InObject;
                obj_sub = ObjectSub::AfterOpen;
                seen_props.assign(n.properties.size(), 0);
                seen_required.assign(n.required.size(), 0);
                seen_required_count = 0;
                seen_extra_keys.clear();
                child.reset();
                return FeedResult::InProgress;
            }
            return FeedResult::Rejected;
        }

        case BaseStage::InLiteral: {
            if (b != static_cast<uint8_t>(lit_target[lit_pos])) return FeedResult::Rejected;
            if (++lit_pos == lit_len) {
                stage = BaseStage::Done;
                return FeedResult::Finished;
            }
            return FeedResult::InProgress;
        }

        case BaseStage::InNumber: {
            if (!is_number_byte(b)) {
                if (!can_close_number(s)) return FeedResult::Rejected;
                stage = BaseStage::Done;
                return FeedResult::ClosedNumberReplay;
            }
            if (num_buf.size() >= kMaxNumberBytes) return FeedResult::Rejected;
            NumFsm next = num_fsm;
            switch (num_fsm) {
                case NumFsm::Sign:
                    if (b == '0') next = NumFsm::Zero;
                    else if (b >= '1' && b <= '9') next = NumFsm::IntDigits;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::Zero:
                    if (num_int_only) return FeedResult::Rejected;
                    if (b == '.') next = NumFsm::Dot;
                    else if (b == 'e' || b == 'E') next = NumFsm::ExpStart;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::IntDigits:
                    if (b >= '0' && b <= '9') next = NumFsm::IntDigits;
                    else if (!num_int_only && b == '.') next = NumFsm::Dot;
                    else if (!num_int_only && (b == 'e' || b == 'E')) next = NumFsm::ExpStart;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::Dot:
                    if (b >= '0' && b <= '9') next = NumFsm::FracDigits;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::FracDigits:
                    if (b >= '0' && b <= '9') next = NumFsm::FracDigits;
                    else if (b == 'e' || b == 'E') next = NumFsm::ExpStart;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::ExpStart:
                    if (b == '+' || b == '-') next = NumFsm::ExpSign;
                    else if (b >= '0' && b <= '9') next = NumFsm::ExpDigits;
                    else return FeedResult::Rejected;
                    break;
                case NumFsm::ExpSign:
                case NumFsm::ExpDigits:
                    if (b >= '0' && b <= '9') next = NumFsm::ExpDigits;
                    else return FeedResult::Rejected;
                    break;
            }
            num_buf.push_back(static_cast<char>(b));
            num_fsm = next;
            if (!number_prefix_feasible(num_buf, num_fsm, num_int_only, n)) return FeedResult::Rejected;
            if (!can_continue_number(s) && !can_close_number(s)) return FeedResult::Rejected;
            return FeedResult::InProgress;
        }

        case BaseStage::InString: {
            // Check maxLength before consuming another character (except closing quote).
            if (n.max_length && str.is_clean_boundary() && str.char_count >= *n.max_length && b != '"')
                return FeedResult::Rejected;
            const bool forbid_u = n.has_literal_filter || n.format != StringFormat::None;
            bool emitted_cp = false;
            uint32_t cp = 0;
            const int r = str.feed_byte(b, emitted_cp, cp, forbid_u);
            if (r == 0) return FeedResult::Rejected;
            if (r == 2) {
                if (str.char_count < n.min_length) return FeedResult::Rejected;
                if (n.max_length && str.char_count > *n.max_length) return FeedResult::Rejected;
                if (n.has_literal_filter && !string_prefix_allowed(n, str.decoded, true, false))
                    return FeedResult::Rejected;
                if (n.format != StringFormat::None) {
                    auto [ok, complete] = check_format_prefix(n.format, str.decoded);
                    if (!ok || !complete) return FeedResult::Rejected;
                }
                if (str.has_nfa && !n.pattern->accepts(str.nfa_bits)) return FeedResult::Rejected;
                stage = BaseStage::Done;
                return FeedResult::Finished;
            }
            if (n.has_literal_filter) {
                const bool pending_esc = (str.esc == EscapeState::Backslash);
                if (!string_prefix_allowed(n, str.decoded_with_partial(), false, pending_esc))
                    return FeedResult::Rejected;
            }
            if (emitted_cp) {
                if (n.max_length && str.char_count > *n.max_length) return FeedResult::Rejected;
                if (n.format != StringFormat::None) {
                    auto [ok, _] = check_format_prefix(n.format, str.decoded);
                    if (!ok) return FeedResult::Rejected;
                }
                if (str.has_nfa) {
                    str.nfa_bits = n.pattern->step(str.nfa_bits, cp);
                    if (!str.nfa_bits.any()) return FeedResult::Rejected;
                }
            } else if (n.format != StringFormat::None && str.esc == EscapeState::Backslash) {
                // Supported formats (date/time/date-time/uuid) never contain escaped characters.
                return FeedResult::Rejected;
            }
            return FeedResult::InProgress;
        }

        case BaseStage::InArray: {
            auto start_elem = [&]() -> FeedResult {
                if (n.max_items && arr_count >= *n.max_items) return FeedResult::Rejected;
                int elem_node = s.any_id;
                if (!n.prefix_items.empty()) {
                    if (arr_count >= n.prefix_items.size()) return FeedResult::Rejected;
                    elem_node = n.prefix_items[arr_count];
                } else if (n.items_node >= 0) {
                    elem_node = n.items_node;
                }
                child = std::make_unique<NodeExec>(s, elem_node);
                arr_sub = ArraySub::InElem;
                const FeedResult r = child->feed(s, b);
                if (r == FeedResult::Rejected) return FeedResult::Rejected;
                if (r == FeedResult::Finished) {
                    ++arr_count;
                    child.reset();
                    arr_sub = ArraySub::AfterElem;
                }
                return FeedResult::InProgress;
            };

            switch (arr_sub) {
                case ArraySub::AfterOpen:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == ']') {
                        if (arr_count < n.min_items) return FeedResult::Rejected;
                        stage = BaseStage::Done;
                        return FeedResult::Finished;
                    }
                    return start_elem();

                case ArraySub::InElem: {
                    const FeedResult r = child->feed(s, b);
                    if (r == FeedResult::Rejected) return FeedResult::Rejected;
                    if (r == FeedResult::Finished) {
                        ++arr_count;
                        child.reset();
                        arr_sub = ArraySub::AfterElem;
                        return FeedResult::InProgress;
                    }
                    if (r == FeedResult::ClosedNumberReplay) {
                        ++arr_count;
                        child.reset();
                        arr_sub = ArraySub::AfterElem;
                        ws_run = 0;
                        return feed(s, b);
                    }
                    return FeedResult::InProgress;
                }

                case ArraySub::AfterElem:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == ']') {
                        if (arr_count < n.min_items) return FeedResult::Rejected;
                        stage = BaseStage::Done;
                        return FeedResult::Finished;
                    }
                    if (b == ',') {
                        if (n.max_items && arr_count >= *n.max_items) return FeedResult::Rejected;
                        arr_sub = ArraySub::AfterComma;
                        return FeedResult::InProgress;
                    }
                    return FeedResult::Rejected;

                case ArraySub::AfterComma:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    return start_elem();
            }
            return FeedResult::Rejected;
        }

        case BaseStage::InObject: {
            switch (obj_sub) {
                case ObjectSub::AfterOpen:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == '}') {
                        if (!all_required_seen(n)) return FeedResult::Rejected;
                        stage = BaseStage::Done;
                        return FeedResult::Finished;
                    }
                    if (b == '"') {
                        if (!can_add_another_key(n)) return FeedResult::Rejected;
                        str = StringState{};
                        str.track_decoded = true;
                        obj_sub = ObjectSub::InKey;
                        return FeedResult::InProgress;
                    }
                    return FeedResult::Rejected;

                case ObjectSub::AfterComma:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == '"') {
                        if (!can_add_another_key(n)) return FeedResult::Rejected;
                        str = StringState{};
                        str.track_decoded = true;
                        obj_sub = ObjectSub::InKey;
                        return FeedResult::InProgress;
                    }
                    return FeedResult::Rejected;

                case ObjectSub::InKey: {
                    const bool forbid_u = (n.additional_mode == AdditionalPropsMode::Forbid);
                    bool emitted_cp = false;
                    uint32_t cp = 0;
                    const int r = str.feed_byte(b, emitted_cp, cp, forbid_u);
                    if (r == 0) return FeedResult::Rejected;
                    if (r == 2) {
                        if (!key_prefix_allowed(n, str.decoded, true, false)) return FeedResult::Rejected;
                        const int pidx = n.find_property(str.decoded);
                        if (pidx >= 0) {
                            seen_props[static_cast<size_t>(pidx)] = 1;
                            current_val_node = n.properties[static_cast<size_t>(pidx)].second;
                        } else {
                            seen_extra_keys.push_back(str.decoded);
                            current_val_node = (n.additional_mode == AdditionalPropsMode::Schema)
                                                   ? n.additional_schema
                                                   : s.any_id;
                        }
                        const int ridx = n.find_required_index(str.decoded);
                        if (ridx >= 0 && !seen_required[static_cast<size_t>(ridx)]) {
                            seen_required[static_cast<size_t>(ridx)] = 1;
                            ++seen_required_count;
                        }
                        obj_sub = ObjectSub::AfterKey;
                        ws_run = 0;
                        return FeedResult::InProgress;
                    }
                    const bool pending_esc = (str.esc == EscapeState::Backslash);
                    if (!key_prefix_allowed(n, str.decoded_with_partial(), false, pending_esc))
                        return FeedResult::Rejected;
                    return FeedResult::InProgress;
                }

                case ObjectSub::AfterKey:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == ':') {
                        obj_sub = ObjectSub::AfterColon;
                        return FeedResult::InProgress;
                    }
                    return FeedResult::Rejected;

                case ObjectSub::AfterColon: {
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    child = std::make_unique<NodeExec>(s, current_val_node);
                    obj_sub = ObjectSub::InValue;
                    const FeedResult r = child->feed(s, b);
                    if (r == FeedResult::Rejected) return FeedResult::Rejected;
                    if (r == FeedResult::Finished) {
                        child.reset();
                        obj_sub = ObjectSub::AfterValue;
                    }
                    return FeedResult::InProgress;
                }

                case ObjectSub::InValue: {
                    const FeedResult r = child->feed(s, b);
                    if (r == FeedResult::Rejected) return FeedResult::Rejected;
                    if (r == FeedResult::Finished) {
                        child.reset();
                        obj_sub = ObjectSub::AfterValue;
                        ws_run = 0;
                        return FeedResult::InProgress;
                    }
                    if (r == FeedResult::ClosedNumberReplay) {
                        child.reset();
                        obj_sub = ObjectSub::AfterValue;
                        ws_run = 0;
                        return feed(s, b);
                    }
                    return FeedResult::InProgress;
                }

                case ObjectSub::AfterValue:
                    if (is_json_ws(b)) {
                        if (++ws_run > kMaxWhitespaceRun) return FeedResult::Rejected;
                        return FeedResult::InProgress;
                    }
                    ws_run = 0;
                    if (b == '}') {
                        if (!all_required_seen(n)) return FeedResult::Rejected;
                        stage = BaseStage::Done;
                        return FeedResult::Finished;
                    }
                    if (b == ',') {
                        if (!can_add_another_key(n)) return FeedResult::Rejected;
                        obj_sub = ObjectSub::AfterComma;
                        return FeedResult::InProgress;
                    }
                    return FeedResult::Rejected;
            }
            return FeedResult::Rejected;
        }
    }
    return FeedResult::Rejected;
}

// -----------------------------------------------------------------------------
// Vocab implementation with compact Byte Prefix Trie
// -----------------------------------------------------------------------------

struct TrieEdge {
    uint8_t byte;
    uint32_t child;
};

struct TrieNode {
    uint32_t edge_begin = 0;
    uint32_t edge_count = 0;
    uint32_t tok_begin = 0;
    uint32_t tok_count = 0;
};

// Analyze a token's raw bytes to see if it can safely appear anywhere inside an
// unconstrained JSON string without triggering escapes, quotes, or invalid UTF-8.
void analyze_plain_string(std::string_view bytes, bool& safe, uint32_t& cp_count) noexcept {
    safe = false;
    cp_count = 0;
    if (bytes.empty()) return;
    size_t pos = 0;
    while (pos < bytes.size()) {
        const uint8_t b = static_cast<uint8_t>(bytes[pos]);
        if (b < 0x20 || b == '"' || b == '\\') return;
        uint32_t cp = 0;
        if (!decode_utf8_cp(bytes, pos, cp)) return;
        ++cp_count;
    }
    safe = true;
}

}  // namespace

struct Vocab::Impl {
    std::vector<std::string> pieces;
    std::vector<uint8_t> special;
    std::vector<uint8_t> plain_string_safe;
    std::vector<uint32_t> plain_cp_count;
    std::unordered_map<std::string, int> exact_lookup;

    // Flat byte-level prefix trie over non-special, non-empty tokens.
    std::vector<TrieNode> nodes;
    std::vector<TrieEdge> edges;
    std::vector<int> trie_tokens;

    void build_index() {
        const size_t n = pieces.size();
        plain_string_safe.assign(n, 0);
        plain_cp_count.assign(n, 0);
        exact_lookup.reserve(n);

        // Temporary trie builder nodes
        struct BuildNode {
            std::vector<std::pair<uint8_t, uint32_t>> children;
            std::vector<int> tokens;
        };
        std::vector<BuildNode> build(1);

        for (size_t id = 0; id < n; ++id) {
            exact_lookup.try_emplace(pieces[id], static_cast<int>(id));
            if (special[id] || pieces[id].empty()) continue;

            bool safe = false;
            uint32_t cps = 0;
            analyze_plain_string(pieces[id], safe, cps);
            plain_string_safe[id] = safe ? 1 : 0;
            plain_cp_count[id] = cps;

            uint32_t cur = 0;
            for (unsigned char uc : pieces[id]) {
                const uint8_t b = static_cast<uint8_t>(uc);
                uint32_t next = 0;
                bool found = false;
                for (const auto& [eb, ec] : build[cur].children) {
                    if (eb == b) {
                        next = ec;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    next = static_cast<uint32_t>(build.size());
                    build[cur].children.emplace_back(b, next);
                    build.emplace_back();
                }
                cur = next;
            }
            build[cur].tokens.push_back(static_cast<int>(id));
        }

        // Flatten trie into compact cache-friendly arrays.
        nodes.resize(build.size());
        size_t total_edges = 0;
        size_t total_toks = 0;
        for (const auto& bn : build) {
            total_edges += bn.children.size();
            total_toks += bn.tokens.size();
        }
        edges.reserve(total_edges);
        trie_tokens.reserve(total_toks);

        for (size_t i = 0; i < build.size(); ++i) {
            auto& bn = build[i];
            std::sort(bn.children.begin(), bn.children.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            nodes[i].edge_begin = static_cast<uint32_t>(edges.size());
            nodes[i].edge_count = static_cast<uint32_t>(bn.children.size());
            for (const auto& [eb, ec] : bn.children) edges.push_back({eb, ec});
            nodes[i].tok_begin = static_cast<uint32_t>(trie_tokens.size());
            nodes[i].tok_count = static_cast<uint32_t>(bn.tokens.size());
            for (int tid : bn.tokens) trie_tokens.push_back(tid);
        }
    }
};

// -----------------------------------------------------------------------------
// GrammarSession implementation (including ThinkMode + Snapshot/Restore)
// -----------------------------------------------------------------------------

namespace {

enum class ThinkPhase : uint8_t {
    Json = 0,          // Actively parsing JSON document
    InThink = 1,       // Inside <think>...</think>
    BeforeJsonOrThink = 2, // Optional thinking: leading ws, '<think>', or JSON start
    MatchingOpenTag = 3,   // Matched a non-empty prefix of start_tag ("<think>")
};

struct SessionState {
    ThinkPhase think_phase = ThinkPhase::Json;
    size_t open_tag_pos = 0;
    std::string think_tail;
    uint8_t leading_ws = 0;
    uint8_t trailing_ws = 0;
    bool json_done = false;
    NodeExec root;

    SessionState() = default;
    SessionState(const CompiledSchema::Impl& schema, ThinkMode mode)
        : root(schema, schema.root_id) {
        if (mode == ThinkMode::InThink) think_phase = ThinkPhase::InThink;
        else if (mode == ThinkMode::Optional) think_phase = ThinkPhase::BeforeJsonOrThink;
        else think_phase = ThinkPhase::Json;
    }

    bool is_complete(const CompiledSchema::Impl& schema) const noexcept {
        if (think_phase != ThinkPhase::Json) return false;
        if (json_done) return true;
        return root.is_number_open() && root.can_close_number(schema);
    }

    bool feed_json_byte(const CompiledSchema::Impl& schema, uint8_t b) {
        if (json_done) {
            if (is_json_ws(b) && trailing_ws < kMaxTrailingWhitespace) {
                ++trailing_ws;
                return true;
            }
            return false;
        }
        const FeedResult r = root.feed(schema, b);
        if (r == FeedResult::Rejected) return false;
        if (r == FeedResult::Finished) {
            json_done = true;
            return true;
        }
        if (r == FeedResult::ClosedNumberReplay) {
            json_done = true;
            if (is_json_ws(b) && trailing_ws < kMaxTrailingWhitespace) {
                ++trailing_ws;
                return true;
            }
            return false;
        }
        return true;
    }

    bool feed_byte(const CompiledSchema::Impl& schema, const ThinkConfig& tc, uint8_t b) {
        switch (think_phase) {
            case ThinkPhase::Json:
                return feed_json_byte(schema, b);

            case ThinkPhase::InThink: {
                if (!tc.end_tag.empty()) {
                    think_tail.push_back(static_cast<char>(b));
                    if (think_tail.size() > tc.end_tag.size()) {
                        think_tail.erase(0, think_tail.size() - tc.end_tag.size());
                    }
                    if (think_tail == tc.end_tag) {
                        think_phase = ThinkPhase::Json;
                        think_tail.clear();
                    }
                }
                return true;
            }

            case ThinkPhase::BeforeJsonOrThink: {
                if (is_json_ws(b)) {
                    if (++leading_ws > kMaxWhitespaceRun) return false;
                    return true;
                }
                if (!tc.start_tag.empty() && b == static_cast<uint8_t>(tc.start_tag[0])) {
                    open_tag_pos = 1;
                    if (open_tag_pos == tc.start_tag.size()) {
                        think_phase = ThinkPhase::InThink;
                        think_tail.clear();
                    } else {
                        think_phase = ThinkPhase::MatchingOpenTag;
                    }
                    return true;
                }
                think_phase = ThinkPhase::Json;
                return feed_json_byte(schema, b);
            }

            case ThinkPhase::MatchingOpenTag: {
                if (open_tag_pos < tc.start_tag.size() &&
                    b == static_cast<uint8_t>(tc.start_tag[open_tag_pos])) {
                    ++open_tag_pos;
                    if (open_tag_pos == tc.start_tag.size()) {
                        think_phase = ThinkPhase::InThink;
                        think_tail.clear();
                    }
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    bool feed_token(const CompiledSchema::Impl& schema, const Vocab::Impl& vocab,
                    const std::vector<uint8_t>& is_stop, const ThinkConfig& tc, int token_id) {
        if (token_id < 0 || static_cast<size_t>(token_id) >= vocab.pieces.size()) return false;

        // Stop / EOS token check.
        if (is_stop[static_cast<size_t>(token_id)]) {
            return is_complete(schema);
        }

        // Explicit token-ID transitions for special <think> / </think> tokens.
        if (tc.think_end_id >= 0 && token_id == tc.think_end_id) {
            if (think_phase == ThinkPhase::InThink) {
                think_phase = ThinkPhase::Json;
                think_tail.clear();
                return true;
            }
            return false;
        }
        if (tc.think_start_id >= 0 && token_id == tc.think_start_id) {
            if (think_phase == ThinkPhase::BeforeJsonOrThink) {
                think_phase = ThinkPhase::InThink;
                think_tail.clear();
                return true;
            }
            // Inside thinking, allow mentioning <think> as ordinary reasoning text.
            return think_phase == ThinkPhase::InThink;
        }

        // While inside thinking, any non-stop token is accepted (checking byte end_tag).
        if (think_phase == ThinkPhase::InThink) {
            if (vocab.special[static_cast<size_t>(token_id)]) {
                // Non-stop special tokens are allowed during thinking unless they are stop tokens.
                return true;
            }
            for (unsigned char uc : vocab.pieces[static_cast<size_t>(token_id)]) {
                if (!feed_byte(schema, tc, static_cast<uint8_t>(uc))) return false;
            }
            return true;
        }

        // Outside thinking: special tokens (control/unused) are forbidden.
        if (vocab.special[static_cast<size_t>(token_id)]) return false;
        const std::string& bytes = vocab.pieces[static_cast<size_t>(token_id)];
        if (bytes.empty()) return false;
        for (unsigned char uc : bytes) {
            if (!feed_byte(schema, tc, static_cast<uint8_t>(uc))) return false;
        }
        return true;
    }
};

}  // namespace

struct GrammarSession::Snapshot::Impl {
    SessionState state;
};

struct GrammarSession::Impl {
    CompiledSchema schema;
    const Vocab::Impl* vocab = nullptr;
    std::vector<uint8_t> is_stop;
    ThinkConfig think;
    SessionState state;

    Impl(const CompiledSchema& s, const Vocab& v, std::vector<int> stop_ids, ThinkConfig tc)
        : schema(s), vocab(v.impl()), is_stop(v.size(), 0), think(std::move(tc)),
          state(*s.impl(), tc.mode) {
        if (!vocab) throw SchemaError("GrammarSession requires a non-empty Vocab");
        for (int sid : stop_ids) {
            if (sid >= 0 && static_cast<size_t>(sid) < is_stop.size()) {
                is_stop[static_cast<size_t>(sid)] = 1;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Public API definitions
// -----------------------------------------------------------------------------

std::string hex_decode_schema(std::string_view hex) {
    if (hex.empty() || (hex.size() & 1u) != 0)
        throw SchemaError("invalid json_schema hex encoding");
    if (hex.size() > kMaxSchemaBytes * 2)
        throw SchemaError("schema exceeds 64 KiB");
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = hex_nibble(hex[i]);
        const int lo = hex_nibble(hex[i + 1]);
        if (hi < 0 || lo < 0) throw SchemaError("invalid json_schema hex encoding");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

std::string hex_encode_schema(std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char uc : text) {
        out.push_back(kHex[uc >> 4]);
        out.push_back(kHex[uc & 0x0Fu]);
    }
    return out;
}

std::string decode_gpt2_token(std::string_view token) {
    const auto& tbl = gpt2_unicode_to_byte();
    std::string out;
    out.reserve(token.size());
    size_t pos = 0;
    while (pos < token.size()) {
        const size_t prev = pos;
        uint32_t cp = 0;
        if (!decode_utf8_cp(token, pos, cp)) {
            out.push_back(token[prev]);
            pos = prev + 1;
            continue;
        }
        if (cp < tbl.size() && tbl[cp] >= 0) {
            out.push_back(static_cast<char>(tbl[cp]));
        } else {
            append_utf8_cp(out, cp);
        }
    }
    return out;
}

std::string decode_spm_token(std::string_view token) {
    // SentencePiece byte fallback tokens: "<0xNN>"
    if (token.size() == 6 && token.starts_with("<0x") && token.back() == '>') {
        const int hi = hex_nibble(token[3]);
        const int lo = hex_nibble(token[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }
    // Replace U+2581 ("▁" = E2 96 81) with ASCII space.
    std::string out;
    out.reserve(token.size());
    for (size_t i = 0; i < token.size();) {
        if (i + 2 < token.size() &&
            static_cast<uint8_t>(token[i]) == 0xE2 &&
            static_cast<uint8_t>(token[i + 1]) == 0x96 &&
            static_cast<uint8_t>(token[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(token[i++]);
        }
    }
    return out;
}

Vocab::Vocab() = default;
Vocab::Vocab(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Vocab::~Vocab() = default;
Vocab::Vocab(Vocab&&) noexcept = default;
Vocab& Vocab::operator=(Vocab&&) noexcept = default;

Vocab Vocab::from_raw_pieces(const std::vector<std::string>& pieces,
                             const std::vector<bool>& is_special) {
    auto impl = std::make_unique<Impl>();
    impl->pieces = pieces;
    impl->special.assign(pieces.size(), 0);
    for (size_t i = 0; i < std::min(pieces.size(), is_special.size()); ++i) {
        impl->special[i] = is_special[i] ? 1 : 0;
    }
    impl->build_index();
    return Vocab(std::move(impl));
}

Vocab Vocab::from_gguf(const std::vector<std::string>& tokens,
                       const std::vector<int32_t>& token_types,
                       std::string_view tokenizer_model) {
    auto impl = std::make_unique<Impl>();
    const size_t n = tokens.size();
    impl->pieces.resize(n);
    impl->special.assign(n, 0);
    const bool is_spm = (tokenizer_model == "llama" || tokenizer_model == "spm");
    const bool is_gpt2 = !is_spm; // gpt2 / bpe / qwen / inkling / tekken

    for (size_t i = 0; i < n; ++i) {
        const int32_t tt = i < token_types.size() ? token_types[i] : 1;
        // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
        if (tt == 3 || tt == 5) {
            impl->special[i] = 1;
            impl->pieces[i] = tokens[i];
        } else if (tt == 4) {
            // User-defined tags (e.g. <think>, </think>, <tool_call>): keep raw literal text.
            impl->pieces[i] = tokens[i];
        } else if (is_gpt2) {
            impl->pieces[i] = decode_gpt2_token(tokens[i]);
        } else {
            impl->pieces[i] = decode_spm_token(tokens[i]);
        }
    }
    impl->build_index();
    return Vocab(std::move(impl));
}

size_t Vocab::size() const noexcept { return impl_ ? impl_->pieces.size() : 0; }

std::string_view Vocab::piece(int token_id) const noexcept {
    if (!impl_ || token_id < 0 || static_cast<size_t>(token_id) >= impl_->pieces.size()) return {};
    return impl_->pieces[static_cast<size_t>(token_id)];
}

bool Vocab::is_special(int token_id) const noexcept {
    if (!impl_ || token_id < 0 || static_cast<size_t>(token_id) >= impl_->special.size()) return true;
    return impl_->special[static_cast<size_t>(token_id)] != 0;
}

int Vocab::find_token_id(std::string_view exact_piece) const noexcept {
    if (!impl_) return -1;
    const auto it = impl_->exact_lookup.find(std::string(exact_piece));
    return it == impl_->exact_lookup.end() ? -1 : it->second;
}

CompiledSchema::CompiledSchema() = default;
CompiledSchema::CompiledSchema(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
CompiledSchema::~CompiledSchema() = default;
CompiledSchema::CompiledSchema(const CompiledSchema&) = default;
CompiledSchema& CompiledSchema::operator=(const CompiledSchema&) = default;
CompiledSchema::CompiledSchema(CompiledSchema&&) noexcept = default;
CompiledSchema& CompiledSchema::operator=(CompiledSchema&&) noexcept = default;

CompiledSchema CompiledSchema::compile(std::string_view schema_json, bool strict_object_root) {
    if (schema_json.size() > kMaxSchemaBytes) throw SchemaError("schema exceeds 64 KiB");
    JsonParser parser(schema_json);
    const JsonValue root = parser.parse();
    SchemaCompiler compiler(root);
    return CompiledSchema(compiler.compile(strict_object_root));
}

CompiledSchema CompiledSchema::json_object() {
    static const CompiledSchema kObj = CompiledSchema::compile(R"({"type":"object"})", true);
    return kObj;
}

CompiledSchema CompiledSchema::any_json() {
    static const CompiledSchema kAny = CompiledSchema::compile(R"({})", false);
    return kAny;
}

GrammarSession::GrammarSession(const CompiledSchema& schema, const Vocab& vocab,
                               std::vector<int> stop_ids, ThinkConfig think)
    : impl_(std::make_unique<Impl>(schema, vocab, std::move(stop_ids), std::move(think))) {}

GrammarSession::~GrammarSession() = default;
GrammarSession::GrammarSession(const GrammarSession& o) : impl_(std::make_unique<Impl>(*o.impl_)) {}
GrammarSession& GrammarSession::operator=(const GrammarSession& o) {
    if (this != &o) impl_ = std::make_unique<Impl>(*o.impl_);
    return *this;
}
GrammarSession::GrammarSession(GrammarSession&&) noexcept = default;
GrammarSession& GrammarSession::operator=(GrammarSession&&) noexcept = default;

GrammarSession::Snapshot GrammarSession::snapshot() const {
    auto snap = std::make_shared<Snapshot::Impl>();
    snap->state = impl_->state;
    return Snapshot{std::move(snap)};
}

void GrammarSession::restore(const Snapshot& snap) {
    if (snap.impl) impl_->state = snap.impl->state;
}

bool GrammarSession::is_token_allowed(int token_id) const {
    const auto& v = *impl_->vocab;
    if (token_id < 0 || static_cast<size_t>(token_id) >= v.pieces.size()) return false;
    // Ultra-fast check for thinking mode (no copy unless end_tag could match or stop token).
    if (impl_->state.think_phase == ThinkPhase::InThink) {
        if (impl_->is_stop[static_cast<size_t>(token_id)]) return false;
        if (impl_->think.think_end_id >= 0 && token_id == impl_->think.think_end_id) return true;
        if (v.special[static_cast<size_t>(token_id)]) return true;
        if (impl_->think.end_tag.empty()) return true;
        // Only need to simulate if token bytes could complete end_tag and spill into JSON.
        const std::string_view p = v.pieces[static_cast<size_t>(token_id)];
        if (p.find(impl_->think.end_tag.back()) == std::string_view::npos) return true;
    }
    // Ultra-fast check inside an unconstrained JSON string for plain-string-safe tokens!
    if (impl_->state.think_phase == ThinkPhase::Json && !impl_->state.json_done &&
        !impl_->is_stop[static_cast<size_t>(token_id)] && !v.special[static_cast<size_t>(token_id)] &&
        v.plain_string_safe[static_cast<size_t>(token_id)]) {
        size_t cur_len = 0, max_len = 0;
        if (impl_->state.root.is_simple_string(*impl_->schema.impl(), cur_len, max_len)) {
            return cur_len + v.plain_cp_count[static_cast<size_t>(token_id)] <= max_len;
        }
    }
    SessionState copy = impl_->state;
    return copy.feed_token(*impl_->schema.impl(), v, impl_->is_stop, impl_->think, token_id);
}

bool GrammarSession::accept_token(int token_id) {
    SessionState copy = impl_->state;
    if (!copy.feed_token(*impl_->schema.impl(), *impl_->vocab, impl_->is_stop, impl_->think, token_id))
        return false;
    impl_->state = std::move(copy);
    return true;
}

bool GrammarSession::can_accept_byte(uint8_t byte) const {
    SessionState copy = impl_->state;
    return copy.feed_byte(*impl_->schema.impl(), impl_->think, byte);
}

bool GrammarSession::accept_byte(uint8_t byte) {
    SessionState copy = impl_->state;
    if (!copy.feed_byte(*impl_->schema.impl(), impl_->think, byte)) return false;
    impl_->state = std::move(copy);
    return true;
}

bool GrammarSession::accept_bytes(std::string_view bytes) {
    SessionState copy = impl_->state;
    for (unsigned char uc : bytes) {
        if (!copy.feed_byte(*impl_->schema.impl(), impl_->think, static_cast<uint8_t>(uc)))
            return false;
    }
    impl_->state = std::move(copy);
    return true;
}

bool GrammarSession::is_complete() const {
    return impl_->state.is_complete(*impl_->schema.impl());
}

bool GrammarSession::in_think() const {
    return impl_->state.think_phase == ThinkPhase::InThink;
}

size_t GrammarSession::vocab_size() const noexcept {
    return impl_->vocab ? impl_->vocab->pieces.size() : 0;
}

void GrammarSession::compute_allowed_mask(std::vector<uint8_t>& mask) const {
    const auto& v = *impl_->vocab;
    const auto& s = *impl_->schema.impl();
    const size_t V = v.pieces.size();
    mask.assign(V, 0);

    // Case 1: Inside <think>...</think>
    if (impl_->state.think_phase == ThinkPhase::InThink) {
        for (size_t id = 0; id < V; ++id) {
            if (impl_->is_stop[id]) continue;
            if (impl_->think.think_end_id >= 0 && static_cast<int>(id) == impl_->think.think_end_id) {
                mask[id] = 1;
                continue;
            }
            if (v.special[id] || impl_->think.end_tag.empty() ||
                v.pieces[id].find(impl_->think.end_tag.back()) == std::string::npos) {
                mask[id] = 1;
            } else {
                SessionState copy = impl_->state;
                mask[id] = copy.feed_token(s, v, impl_->is_stop, impl_->think, static_cast<int>(id)) ? 1 : 0;
            }
        }
        return;
    }

    // Stop tokens are allowed iff the JSON document is complete.
    const bool complete = impl_->state.is_complete(s);
    for (size_t id = 0; id < V; ++id) {
        if (impl_->is_stop[id]) mask[id] = complete ? 1 : 0;
    }

    // Optional thinking start token ID
    if (impl_->state.think_phase == ThinkPhase::BeforeJsonOrThink && impl_->think.think_start_id >= 0 &&
        static_cast<size_t>(impl_->think.think_start_id) < V) {
        mask[static_cast<size_t>(impl_->think.think_start_id)] = 1;
    }

    // Fast path: inside an unconstrained JSON string, mark all plain-string-safe tokens in O(V)
    // and only check remaining non-plain-string tokens directly.
    if (impl_->state.think_phase == ThinkPhase::Json && !impl_->state.json_done) {
        size_t cur_len = 0, max_len = 0;
        if (impl_->state.root.is_simple_string(s, cur_len, max_len)) {
            for (size_t id = 0; id < V; ++id) {
                if (impl_->is_stop[id] || v.special[id] || v.pieces[id].empty()) continue;
                if (v.plain_string_safe[id]) {
                    if (cur_len + v.plain_cp_count[id] <= max_len) mask[id] = 1;
                } else {
                    SessionState copy = impl_->state;
                    if (copy.feed_token(s, v, impl_->is_stop, impl_->think, static_cast<int>(id)))
                        mask[id] = 1;
                }
            }
            return;
        }
    }

    // General path: Byte Prefix Trie DFS. Any rejected byte prunes its entire subtree.
    std::function<void(uint32_t, const SessionState&)> dfs = [&](uint32_t node_idx, const SessionState& st) {
        const auto& tn = v.nodes[node_idx];
        for (uint32_t ti = 0; ti < tn.tok_count; ++ti) {
            const int tid = v.trie_tokens[tn.tok_begin + ti];
            if (!impl_->is_stop[static_cast<size_t>(tid)]) {
                mask[static_cast<size_t>(tid)] = 1;
            }
        }
        for (uint32_t ei = 0; ei < tn.edge_count; ++ei) {
            const auto& edge = v.edges[tn.edge_begin + ei];
            SessionState next = st;
            if (next.feed_byte(s, impl_->think, edge.byte)) {
                dfs(edge.child, next);
            }
        }
    };

    if (!v.nodes.empty()) {
        dfs(0, impl_->state);
    }
}

int lazy_check_and_redraw(
    const GrammarSession& session,
    int proposed_token,
    uint64_t base_seed,
    uint64_t pos,
    const std::function<const float*()>& fetch_full_logits,
    const std::function<int(const float* masked_logits, int vocab_size, std::mt19937_64& rng)>& masked_sample,
    LazySampleStats* stats) {
    if (stats) ++stats->checked;
    // Fast path: 0% GPU mask overhead, zero logit D2H, primary RNG untouched.
    if (session.is_token_allowed(proposed_token)) {
        return proposed_token;
    }

    // Cold rejection path: sync full logits to CPU, apply grammar mask, redraw deterministically.
    if (stats) {
        ++stats->rejected;
        ++stats->logit_syncs;
    }
    const float* raw_logits = fetch_full_logits();
    const int vocab_size = static_cast<int>(session.vocab_size());
    std::vector<uint8_t> allowed;
    session.compute_allowed_mask(allowed);

    std::vector<float> masked(static_cast<size_t>(vocab_size), -std::numeric_limits<float>::infinity());
    int allowed_count = 0;
    for (int i = 0; i < vocab_size; ++i) {
        if (allowed[static_cast<size_t>(i)]) {
            masked[static_cast<size_t>(i)] = raw_logits[i];
            ++allowed_count;
        }
    }
    if (allowed_count == 0) {
        return proposed_token;
    }
    std::mt19937_64 redraw_rng(rejection_rng_seed(base_seed, pos));
    return masked_sample(masked.data(), vocab_size, redraw_rng);
}

int lazy_reject_or_accept(
    GrammarSession& session,
    int proposed_token,
    uint64_t base_seed,
    uint64_t pos,
    const std::function<const float*()>& fetch_full_logits,
    const std::function<int(const float* masked_logits, int vocab_size, std::mt19937_64& rng)>& masked_sample,
    LazySampleStats* stats) {
    const int chosen = lazy_check_and_redraw(
        session, proposed_token, base_seed, pos, fetch_full_logits, masked_sample, stats);
    session.accept_token(chosen);
    return chosen;
}

}  // namespace tintero::json_grammar
