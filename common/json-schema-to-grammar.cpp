#include "json-schema-to-grammar.h"
#include "common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::ordered_json;

static std::string sanitize_ref_name(const std::string & text) {
    static const std::regex nonalphanumeric_regex(R"([^a-zA-Z0-9-]+)");
    return std::regex_replace(text, nonalphanumeric_regex, "-");
}

static std::string build_repetition(const std::string & item_rule, int min_items, int max_items, const std::string & separator_rule = "") {
    auto has_max = max_items != std::numeric_limits<int>::max();

    if (max_items == 0) {
        return "";
    }
    if (min_items == 0 && max_items == 1) {
        return item_rule + "?";
    }

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) {
            return item_rule + "+";
        }
        if (min_items == 0 && !has_max) {
            return item_rule + "*";
        }
        return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
    }

    auto result = item_rule + " " + build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : max_items);
    if (min_items == 0) {
        result = "(" + result + ")?";
    }
    return result;
}

// Narrows [lo, hi] to the integers allowed by the bounds of the schema. INT64_MIN and INT64_MAX mean "no bound".
// Returns false if no supported integer is left.
static bool narrow_integer_range(const json & schema, int64_t & lo, int64_t & hi) {
    constexpr int64_t imin = std::numeric_limits<int64_t>::min();
    constexpr int64_t imax = std::numeric_limits<int64_t>::max();
    constexpr double  two63 = 9223372036854775808.0;

    auto lower = [&](const char * key, bool exclusive) {
        if (!schema.contains(key) || !schema[key].is_number()) {
            return true;
        }
        const json & v = schema[key];
        int64_t bound;
        if (v.is_number_float()) {
            const double d = exclusive ? std::floor(v.get<double>()) + 1 : std::ceil(v.get<double>());
            if (d >= two63) {
                return false;
            }
            bound = d < -two63 ? imin : (int64_t) d;
        } else {
            if (v.is_number_unsigned() && v.get<uint64_t>() > (uint64_t) imax) {
                return false;
            }
            bound = v.get<int64_t>();
            if (exclusive) {
                if (bound == imax) {
                    return false;
                }
                bound++;
            }
        }
        lo = std::max(lo, bound);
        return true;
    };
    auto upper = [&](const char * key, bool exclusive) {
        if (!schema.contains(key) || !schema[key].is_number()) {
            return true;
        }
        const json & v = schema[key];
        int64_t bound;
        if (v.is_number_float()) {
            const double d = exclusive ? std::ceil(v.get<double>()) - 1 : std::floor(v.get<double>());
            if (d < -two63) {
                return false;
            }
            bound = d >= two63 ? imax : (int64_t) d;
        } else if (v.is_number_unsigned() && v.get<uint64_t>() > (uint64_t) imax) {
            bound = imax;
        } else {
            bound = v.get<int64_t>();
            if (exclusive) {
                if (bound == imin) {
                    return false;
                }
                bound--;
            }
        }
        hi = std::min(hi, bound);
        return true;
    };
    return lower("minimum", false) && lower("exclusiveMinimum", true) &&
           upper("maximum", false) && upper("exclusiveMaximum", true) &&
           lo <= hi && hi != imin;
}

static void build_min_max_int(int64_t min_value, int64_t max_value, std::stringstream & out, int decimals_left = 16, bool top_level = true) {
    auto has_min = min_value != std::numeric_limits<int64_t>::min();
    auto has_max = max_value != std::numeric_limits<int64_t>::max();

    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](int min_digits, int max_digits) {
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) {
            return;
        }
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << ",";
            if (max_digits != std::numeric_limits<int>::max()) {
                out << max_digits;
            }
        }
        out << "}";
    };
    std::function<void(const std::string_view &, const std::string_view &)> uniform_range =
        [&](const std::string_view & from, const std::string_view & to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) {
                i++;
            }
            if (i > 0) {
                out << "\"" << from.substr(0, i) << "\"";
            }
            if (i < from.length() && i < to.length()) {
                if (i > 0) {
                    out << " ";
                }
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    auto sub_zeros = string_repeat("0", sub_len);
                    auto sub_nines = string_repeat("9", sub_len);

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], to[i] - 1);
                        out << " ";
                        more_digits(sub_len, sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range(from[i] + 1, to[i]);
                                to_reached = true;
                            } else {
                                digit_range(from[i] + 1, to[i] - 1);
                            }
                            out << " ";
                            more_digits(sub_len, sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    if (has_min && has_max) {
        if (min_value < 0 && max_value < 0) {
            out << "\"-\" (";
            build_min_max_int(-max_value, -min_value, out, decimals_left, /* top_level= */ true);
            out << ")";
            return;
        }

        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(0, -min_value, out, decimals_left, /* top_level= */ true);
            out << ") | ";
            min_value = 0;
        }

        auto min_s = std::to_string(min_value);
        auto max_s = std::to_string(max_value);
        auto min_digits = min_s.length();
        auto max_digits = max_s.length();

        for (auto digits = min_digits; digits < max_digits; digits++) {
            uniform_range(min_s, string_repeat("9", digits));
            min_s = "1" + string_repeat("0", digits);
            out << " | ";
        }
        uniform_range(min_s, max_s);
        return;
    }

    auto less_decimals = std::max(decimals_left - 1, 1);

    if (has_min) {
        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(std::numeric_limits<int64_t>::min(), -min_value, out, decimals_left, /* top_level= */ false);
            out << ") | [0] | [1-9] ";
            more_digits(0, decimals_left - 1);
        } else if (min_value == 0) {
            if (top_level) {
                out << "[0] | [1-9] ";
                more_digits(0, less_decimals);
            } else {
                more_digits(1, decimals_left);
            }
        } else if (min_value <= 9) {
            char c = '0' + min_value;
            auto range_start = top_level ? '1' : '0';
            if (c > range_start) {
                digit_range(range_start, c - 1);
                out << " ";
                more_digits(1, less_decimals);
                out << " | ";
            }
            digit_range(c, '9');
            out << " ";
            more_digits(0, less_decimals);
        } else {
            auto min_s = std::to_string(min_value);
            auto len = static_cast<int>(min_s.length());

            uniform_range(min_s, string_repeat("9", len));
            if (len <= less_decimals) {
                out << " | [1-9] ";
                more_digits(len, less_decimals);
            }
        }
        return;
    }

    if (has_max) {
        if (max_value >= 0) {
            if (top_level) {
                out << "\"-\" [1-9] ";
                more_digits(0, less_decimals);
                out << " | ";
            }
            build_min_max_int(0, max_value, out, decimals_left, /* top_level= */ true);
        } else {
            out << "\"-\" (";
            build_min_max_int(-max_value, std::numeric_limits<int64_t>::max(), out, decimals_left, /* top_level= */ true);
            out << ")";
        }
        return;
    }

    throw std::runtime_error("At least one of min_value or max_value must be set");
}

const std::string SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

static std::unordered_map<std::string, BuiltinRule> PRIMITIVE_RULES = {
    {"boolean", {"(\"true\" | \"false\") space", {}}},
    {"decimal-part", {"[0-9]{1,16}", {}}},
    {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
    {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space", {"integral-part", "decimal-part"}}},
    {"integer", {"(\"-\"? integral-part) space", {"integral-part"}}},
    {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
    {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space", {"string", "value"}}},
    {"array", {"\"[\" space ( value (\",\" space value)* )? \"]\" space", {"value"}}},
    {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\" space", {}}},
    {"char",   {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
    {"string", {"\"\\\"\" char* \"\\\"\" space", {"char"}}},
    {"null", {"\"null\" space", {}}},
};

static std::unordered_map<std::string, BuiltinRule> STRING_FORMAT_RULES = {
    {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
    {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
    {"date-time", {"date \"T\" time", {"date", "time"}}},
    {"date-string", {"\"\\\"\" date \"\\\"\" space", {"date"}}},
    {"time-string", {"\"\\\"\" time \"\\\"\" space", {"time"}}},
    {"date-time-string", {"\"\\\"\" date-time \"\\\"\" space", {"date-time"}}}
};

static bool is_reserved_name(const std::string & name) {
    static const std::unordered_set<std::string> RESERVED_NAMES = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        for (const auto & p : PRIMITIVE_RULES) {
            s.insert(p.first);
        }
        for (const auto & p : STRING_FORMAT_RULES) {
            s.insert(p.first);
        }
        return s;
    }();
    return RESERVED_NAMES.find(name) != RESERVED_NAMES.end();
}

static std::regex INVALID_RULE_CHARS_RE("[^a-zA-Z0-9-]+");
static std::regex GRAMMAR_LITERAL_ESCAPE_RE("[\r\n\"\\\\]");
static std::regex GRAMMAR_RANGE_LITERAL_ESCAPE_RE("[\r\n\"\\]\\-\\\\]");
static std::unordered_map<char, std::string> GRAMMAR_LITERAL_ESCAPES = {
    {'\r', "\\r"}, {'\n', "\\n"}, {'"', "\\\""}, {'-', "\\-"}, {']', "\\]"}, {'\\', "\\\\"}
};

static std::unordered_set<char> NON_LITERAL_SET = {'|', '.', '(', ')', '[', ']', '{', '}', '*', '+', '?'};

static std::string replacePattern(const std::string & input, const std::regex & regex, const std::function<std::string(const std::smatch  &)> & replacement) {
    std::smatch match;
    std::string result;

    std::string::const_iterator searchStart(input.cbegin());
    std::string::const_iterator searchEnd(input.cend());

    while (std::regex_search(searchStart, searchEnd, match, regex)) {
        result.append(searchStart, searchStart + match.position());
        result.append(replacement(match));
        searchStart = match.suffix().first;
    }

    result.append(searchStart, searchEnd);

    return result;
}

static std::string format_literal(const std::string & literal) {
    std::string escaped = replacePattern(literal, GRAMMAR_LITERAL_ESCAPE_RE, [&](const std::smatch & match) {
        char c = match.str()[0];
        return GRAMMAR_LITERAL_ESCAPES.at(c);
    });
    return "\"" + escaped + "\"";
}

std::string gbnf_format_literal(const std::string & literal) { return format_literal(literal); }

// True if `i` is escaped by an odd number of backslashes.
static bool is_escaped(const std::string & s, size_t i) {
    size_t backslashes = 0;
    while (i > backslashes && s[i - backslashes - 1] == '\\') {
        backslashes++;
    }
    return backslashes % 2 == 1;
}

// Splits a regex on top-level '|'.
static std::vector<std::string> split_top_level_alternatives(const std::string & pattern) {
    std::vector<std::string> alternatives;
    size_t start = 0;
    int depth = 0;
    bool in_class = false;
    for (size_t i = 0; i < pattern.size(); i++) {
        char c = pattern[i];
        if (c == '\\') {
            i++; // skip escaped char
        } else if (in_class) {
            if (c == ']') {
                in_class = false;
            }
        } else if (c == '[') {
            in_class = true;
        } else if (c == '(') {
            depth++;
        } else if (c == ')') {
            if (depth > 0) {
                depth--;
            }
        } else if (c == '|' && depth == 0) {
            alternatives.push_back(pattern.substr(start, i - start));
            start = i + 1;
        }
    }
    alternatives.push_back(pattern.substr(start));
    return alternatives;
}

// Detects '^' / '$' that are not at pattern boundaries.
static bool has_internal_anchor(const std::string & pattern) {
    bool in_class = false;
    for (size_t i = 0; i < pattern.size(); i++) {
        char c = pattern[i];
        if (c == '\\') {
            i++; // skip escaped char
        } else if (in_class) {
            if (c == ']') {
                in_class = false;
            }
        } else if (c == '[') {
            in_class = true;
        } else if (c == '^' || c == '$') {
            return true;
        }
    }
    return false;
}

// Characters that cannot appear unescaped in a JSON string.
static const char * NON_JSON_CHARS = "\"\\\\\\x7F\\x00-\\x1F";

static bool is_shorthand(char c) {
    return c != '\0' && strchr("dwsDWS", c) != nullptr;
}

static std::string shorthand_chars(char c) {
    switch (c) {
        case 'd': case 'D': return "0-9";
        case 'w': case 'W': return "a-zA-Z0-9_";
        default:            return " ";
    }
}

// \t, \n, \v, \f or \r
static bool is_control_space(int c) {
    return c >= '\t' && c <= '\r';
}

// GBNF literal for the JSON escape of a control character, e.g. a backslash and `n` for a newline.
static std::string format_control_char(char c) {
    const std::string dumped = json(std::string(1, c)).dump();
    return "\\" + dumped.substr(1, dumped.size() - 2);
}

// Writes the GBNF form of the escape at pattern[i] into `out` and returns its length
// in the pattern. Throws std::invalid_argument if the escape is not supported.
static size_t parse_regex_escape(const std::string & pattern, size_t i, bool in_class, bool negated, std::string & out) {
    const char * unsupported = "unsupported escape sequence";
    if (i + 1 >= pattern.size()) {
        throw std::invalid_argument(unsupported);
    }
    const unsigned char c = pattern[i + 1];
    size_t len  = 2;
    int    code = c;
    switch (c) {
        case 't': out = "\\t";   code = '\t'; break;
        case 'n': out = "\\n";   code = '\n'; break;
        case 'r': out = "\\r";   code = '\r'; break;
        case 'f': out = "\\x0C"; code = '\f'; break;
        case 'v': out = "\\x0B"; code = '\v'; break;
        case 'x':
        case 'u': {
            const size_t digits = c == 'x' ? 2 : 4;
            for (size_t k = i + 2; k < i + 2 + digits; k++) {
                if (k >= pattern.size() || !std::isxdigit((unsigned char) pattern[k])) {
                    throw std::invalid_argument(unsupported);
                }
            }
            out  = pattern.substr(i, 2 + digits);
            code = std::stoi(pattern.substr(i + 2, digits), nullptr, 16);
            len  = 2 + digits;
            break;
        }
        default:
            if (c >= 0x80 || std::isalnum(c)) {
                throw std::invalid_argument(unsupported);
            }
            if (c == '"' || c == '\\' || (in_class && (c == '[' || c == ']'))) {
                out = std::string("\\") + (char) c;
            } else if (in_class && c == '-') {
                out = "\\x2D";
            } else if (in_class && c == '^') {
                out = "\\x5E";
            } else {
                out = std::string(1, (char) c);
            }
    }
    // a control character cannot appear raw in a JSON string
    if (!in_class && code < 0x20) {
        out = format_control_char(code);
    } else if (in_class && !negated && is_control_space(code)) {
        throw std::invalid_argument("control character in a character class");
    }
    return len;
}

class common_schema_converter {
private:
    friend class common_schema_info;
    friend std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options);
    std::function<json(const std::string &)> _fetch_json;
    bool _dotall;
    std::map<std::string, std::string> _rules;
    std::unordered_map<std::string, json> _refs;
    std::unordered_set<std::string> _refs_being_resolved;
    std::vector<std::string> _errors;
    std::vector<std::string> _warnings;

    // Thrown when no value matches a schema. Unions and optional parts skip such a schema, otherwise it is an error.
    struct unsatisfiable : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    std::vector<std::string> _added_rules;
    int _visit_depth = 0;

    // Visits the schema; if it is unsatisfiable, removes the rules added on the way and returns false
    bool _try_visit(const json & schema, const std::string & name, std::string & rule) {
        const size_t n_added = _added_rules.size();
        try {
            rule = visit(schema, name);
            return true;
        } catch (const unsatisfiable &) {
            while (_added_rules.size() > n_added) {
                _rules.erase(_added_rules.back());
                _added_rules.pop_back();
            }
            return false;
        }
    }

    std::string _add_rule(const std::string & name, const std::string & rule) {
        std::string esc_name = regex_replace(name, INVALID_RULE_CHARS_RE, "-");
        auto it = _rules.find(esc_name);
        if (it == _rules.end()) {
            _rules[esc_name] = rule;
            _added_rules.push_back(esc_name);
            return esc_name;
        }
        if (it->second == rule) {
            return esc_name;
        }
        int i = 0;
        while (_rules.find(esc_name + std::to_string(i)) != _rules.end() && _rules[esc_name + std::to_string(i)] != rule) {
            i++;
        }
        std::string key = esc_name + std::to_string(i);
        if (_rules.find(key) == _rules.end()) {
            _added_rules.push_back(key);
        }
        _rules[key] = rule;
        return key;
    }

    std::string _generate_union_rule(const std::string & name, const std::vector<json> & alt_schemas) {
        std::vector<std::string> rules;
        rules.reserve(alt_schemas.size());
        for (size_t i = 0; i < alt_schemas.size(); i++) {
            std::string rule;
            if (_try_visit(alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i), rule)) {
                rules.push_back(rule);
            }
        }
        if (rules.empty() && !alt_schemas.empty()) {
            throw unsatisfiable("No alternative can be satisfied: " + json(alt_schemas).dump());
        }
        return string_join(rules, " | ");
    }

    // Builds a rule for a regex body; missing anchors become `char*` prefix/suffix.
    std::string _pattern_rule(const std::string & body, const std::string & name, bool start_anchor, bool end_anchor) {
        // Empty unanchored body matches any string.
        if (body.empty() && !(start_anchor && end_anchor)) {
            return _add_primitive("string", PRIMITIVE_RULES.at("string"));
        }

        std::string char_rule;
        if (!start_anchor || !end_anchor) {
            char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
        }

        std::string rule = "\"\\\"\" ";
        if (!start_anchor) {
            rule += char_rule + "* ";
        }
        rule += "(" + _pattern_body_to_grammar(body, name) + ")";
        if (!end_anchor) {
            rule += " " + char_rule + "*";
        }
        rule += " \"\\\"\" space";
        return rule;
    }

    std::string _visit_pattern(const std::string & pattern, const std::string & name) {
        auto fallback = [&](const char * reason) {
            _warnings.push_back("Pattern " + pattern + " is not supported (" + reason + "), accepting any string");
            return _add_rule(name, _add_primitive("string", PRIMITIVE_RULES.at("string")));
        };

        // Each top-level alternative may have its own anchors.
        struct alternative {
            std::string body;
            bool start_anchor;
            bool end_anchor;
        };
        std::vector<alternative> alternatives;
        for (const auto & raw : split_top_level_alternatives(pattern)) {
            bool alt_start_anchor = !raw.empty() && raw.front() == '^';
            bool alt_end_anchor   = !raw.empty() && raw.back() == '$' && !is_escaped(raw, raw.size() - 1);

            std::string body = raw;
            if (alt_start_anchor) {
                body.erase(0, 1);
            }
            if (alt_end_anchor) {
                body.pop_back();
            }
            if (has_internal_anchor(body)) {
                return fallback("anchor inside the pattern");
            }
            alternatives.push_back({body, alt_start_anchor, alt_end_anchor});
        }

        std::vector<std::string> rules;
        try {
            for (const auto & alt : alternatives) {
                rules.push_back(_pattern_rule(alt.body, name, alt.start_anchor, alt.end_anchor));
            }
        } catch (const std::invalid_argument & e) {
            return fallback(e.what());
        }
        return _add_rule(name, string_join(rules, " | "));
    }

    std::string _pattern_body_to_grammar(const std::string & sub_pattern, const std::string & name) {
        std::unordered_map<std::string, std::string> sub_rule_ids;

        size_t i = 0;
        size_t length = sub_pattern.length();

        using literal_or_rule = std::pair<std::string, bool>;
        auto to_rule = [&](const literal_or_rule & ls) {
            auto is_literal = ls.second;
            auto s = ls.first;
            return is_literal ? "\"" + s + "\"" : s;
        };
        std::function<literal_or_rule()> transform = [&]() -> literal_or_rule {
            size_t start = i;
            std::vector<literal_or_rule> seq;

            auto get_dot = [&]() {
                std::string rule;
                if (_dotall) {
                    rule = "[\\U00000000-\\U0010FFFF]";
                } else {
                    rule = "[^\\x0A\\x0D]";
                }
                return _add_rule("dot", rule);
            };

            // Joins the sequence, merging consecutive literals together.
            auto join_seq = [&]() {
                std::vector<literal_or_rule> ret;

                std::string literal;
                auto flush_literal = [&]() {
                    if (literal.empty()) {
                        return false;
                    }
                    ret.emplace_back(literal, true);
                    literal.clear();
                    return true;
                };

                for (const auto & item : seq) {
                    auto is_literal = item.second;
                    if (is_literal) {
                        literal += item.first;
                    } else {
                        flush_literal();
                        ret.push_back(item);
                    }
                }
                flush_literal();

                std::vector<std::string> results;
                results.reserve(ret.size());
                for (const auto & item : ret) {
                    results.push_back(to_rule(item));
                }
                return std::make_pair(string_join(results, " "), false);
            };

            while (i < length) {
                char c = sub_pattern[i];
                if (c == '.') {
                    seq.emplace_back(get_dot(), false);
                    i++;
                } else if (c == '(') {
                    i++;
                    if (i < length && sub_pattern[i] == '?') {
                        if (i + 1 < length && sub_pattern[i + 1] == ':') {
                            i += 2; // skip "?:" for non-capturing group, treat as regular group
                        } else {
                            // lookahead/lookbehind (?=, ?!, ?<=, ?<!) - not supported
                            _warnings.push_back("Unsupported pattern syntax");
                            // skip to matching ')' to avoid UB on empty seq
                            int depth = 1;
                            while (i < length && depth > 0) {
                                if (sub_pattern[i] == '\\' && i + 1 < length) {
                                    i += 2; // skip escaped character
                                } else {
                                    if (sub_pattern[i] == '(') depth++;
                                    else if (sub_pattern[i] == ')') depth--;
                                    i++;
                                }
                            }
                            continue;
                        }
                    }
                    seq.emplace_back("(" + to_rule(transform()) + ")", false);
                } else if (c == ')') {
                    i++;
                    if (start > 0 && sub_pattern[start - 1] != '(' && (start < 2 || sub_pattern[start - 2] != '?' || sub_pattern[start - 1] != ':')) {
                        _errors.push_back("Unbalanced parentheses");
                    }
                    return join_seq();
                } else if (c == '\\' && i + 1 < length && is_shorthand(sub_pattern[i + 1])) {
                    const char kind = sub_pattern[i + 1];
                    const bool negated = std::isupper((unsigned char) kind);
                    seq.emplace_back((negated ? "[^" + shorthand_chars(kind) + NON_JSON_CHARS : "[" + shorthand_chars(kind)) + "]", false);
                    i += 2;
                } else if (c == '[') {
                    std::string square_brackets = std::string(1, c);
                    i++;
                    const bool negated = i < length && sub_pattern[i] == '^';
                    bool has_escape      = false;
                    bool after_shorthand = false;
                    while (i < length && sub_pattern[i] != ']') {
                        if (sub_pattern[i] == '\\') {
                            has_escape      = true;
                            // \D, \W and \S cannot be merged into a class, parse_regex_escape rejects them
                            after_shorthand = i + 1 < length && is_shorthand(sub_pattern[i + 1]) && std::islower((unsigned char) sub_pattern[i + 1]);
                            if (after_shorthand) {
                                square_brackets += shorthand_chars(sub_pattern[i + 1]);
                                i += 2;
                            } else {
                                std::string atom;
                                i += parse_regex_escape(sub_pattern, i, true, negated, atom);
                                square_brackets += atom;
                            }
                        } else {
                            // a '-' next to a shorthand is a literal, not a range
                            const bool next_shorthand = i + 2 < length && sub_pattern[i + 1] == '\\' && is_shorthand(sub_pattern[i + 2]);
                            if (sub_pattern[i] == '-' && (after_shorthand || next_shorthand)) {
                                square_brackets += "\\x2D";
                            } else if (is_control_space(sub_pattern[i]) && !negated) {
                                throw std::invalid_argument("control character in a character class");
                            } else {
                                square_brackets += sub_pattern[i];
                            }
                            after_shorthand = false;
                            i++;
                        }
                    }
                    if (negated && has_escape) {
                        // inserted first, so that a trailing '-' stays literal
                        square_brackets.insert(2, NON_JSON_CHARS);
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced square brackets");
                    }
                    square_brackets += ']';
                    i++;
                    seq.emplace_back(square_brackets, false);
                } else if (c == '|') {
                    seq.emplace_back("|", false);
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
                    i++;
                } else if (c == '{') {
                    std::string curly_brackets = std::string(1, c);
                    i++;
                    while (i < length && sub_pattern[i] != '}') {
                        curly_brackets += sub_pattern[i];
                        i++;
                    }
                    if (i >= length) {
                        _errors.push_back("Unbalanced curly brackets");
                    }
                    curly_brackets += '}';
                    i++;
                    auto nums = string_split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                    int min_times = 0;
                    int max_times = std::numeric_limits<int>::max();
                    try {
                        if (nums.size() == 1) {
                            min_times = max_times = std::stoi(nums[0]);
                        } else if (nums.size() != 2) {
                            _errors.push_back("Wrong number of values in curly brackets");
                        } else {
                            if (!nums[0].empty()) {
                                min_times = std::stoi(nums[0]);
                            }
                            if (!nums[1].empty()) {
                                max_times = std::stoi(nums[1]);
                            }
                        }
                    } catch (const std::invalid_argument & e) {
                        _errors.push_back("Invalid number in curly brackets");
                        return std::make_pair("", false);
                    }
                    auto &last = seq.back();
                    auto &sub = last.first;
                    auto sub_is_literal = last.second;

                    if (!sub_is_literal) {
                        std::string & sub_id = sub_rule_ids[sub];
                        if (sub_id.empty()) {
                            sub_id = _add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                        }
                        sub = sub_id;
                    }
                    seq.back().first = build_repetition(
                        sub_is_literal ? "\"" + sub + "\"" : sub,
                        min_times,
                        max_times,
                        ""
                    );
                    seq.back().second = false;
                } else {
                    std::string literal;
                    auto is_non_literal = [&](char c) {
                        return NON_LITERAL_SET.find(c) != NON_LITERAL_SET.end();
                    };
                    while (i < length) {
                        if (sub_pattern[i] == '\\') {
                            if (is_shorthand(sub_pattern[i + 1])) {
                                break;
                            }
                            std::string atom;
                            const size_t len = parse_regex_escape(sub_pattern, i, false, false, atom);
                            // a quantifier applies to the escaped character only
                            if (!literal.empty() && i + len < length && strchr("*+?{", sub_pattern[i + len]) != nullptr) {
                                break;
                            }
                            literal += atom;
                            i += len;
                        } else if (sub_pattern[i] == '"') {
                            literal += "\\\"";
                            i++;
                        } else if (!is_non_literal(sub_pattern[i]) &&
                                (i == length - 1 || literal.empty() || sub_pattern[i + 1] == '.' || !is_non_literal(sub_pattern[i + 1]))) {
                            if ((unsigned char) sub_pattern[i] < 0x20) {
                                literal += format_control_char(sub_pattern[i]);
                            } else {
                                literal += sub_pattern[i];
                            }
                            i++;
                        } else {
                            break;
                        }
                    }
                    if (!literal.empty()) {
                        seq.emplace_back(literal, true);
                    }
                }
            }
            return join_seq();
        };
        return to_rule(transform());
    }

    /*
        Returns a rule that matches a JSON string that is none of the provided strings

        not_strings({"a"})
            -> ["] ( [a] char+ | [^"a] char* )? ["] space
        not_strings({"and", "also"})
            -> ["] ( [a] ([l] ([s] ([o] char+ | [^"o] char*) | [^"s] char*) | [n] ([d] char+ | [^"d] char*) | [^"ln] char*) | [^"a] char* )? ["] space
    */
    std::string _not_strings(const std::vector<std::string> & strings) {

        struct TrieNode {
            std::map<char, TrieNode> children;
            bool is_end_of_string;

            TrieNode() : is_end_of_string(false) {}

            void insert(const std::string & string) {
                auto *node = this;
                for (char c : string) {
                    node = &node->children[c];
                }
                node->is_end_of_string = true;
            }
        };

        TrieNode trie;
        for (const auto & s : strings) {
            trie.insert(s);
        }

        std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
        std::ostringstream out;
        out << "[\"] ( ";
        std::function<void(const TrieNode &)> visit = [&](const TrieNode & node) {
            std::ostringstream rejects;
            auto first = true;
            for (const auto & kv : node.children) {
                rejects << kv.first;
                if (first) {
                    first = false;
                } else {
                    out << " | ";
                }
                out << "[" << kv.first << "]";
                if (!kv.second.children.empty()) {
                    out << " (";
                    visit(kv.second);
                    out << ")";
                } else if (kv.second.is_end_of_string) {
                    out << " " << char_rule << "+";
                }
            }
            if (!node.children.empty()) {
                if (!first) {
                    out << " | ";
                }
                out << "[^\"" << rejects.str() << "] " << char_rule << "*";
            }
        };
        visit(trie);

        out << " )";
        if (!trie.is_end_of_string) {
            out << "?";
        }
        out << " [\"] space";
        return out.str();
    }

    std::string _resolve_ref(const std::string & ref) {
        auto it = ref.find('#');
        std::string ref_fragment = it != std::string::npos ? ref.substr(it + 1) : ref;
        std::string ref_base     = it != std::string::npos ? ref.substr(0, it) : std::string();
        std::string ref_name = "ref";
        if (!ref_base.empty()) {
            ref_name += "-" + sanitize_ref_name(ref_base);
        }
        ref_name += sanitize_ref_name(ref_fragment);
        if (_rules.find(ref_name) == _rules.end() && _refs_being_resolved.find(ref) == _refs_being_resolved.end()) {
            _refs_being_resolved.insert(ref);
            json resolved = _refs[ref];
            try {
                ref_name = visit(resolved, ref_name);
            } catch (const unsatisfiable &) {
                _refs_being_resolved.erase(ref);
                throw;
            }
            _refs_being_resolved.erase(ref);
        }
        return ref_name;
    }

    std::string _build_object_rule(
        const std::vector<std::pair<std::string, json>> & properties,
        const std::unordered_set<std::string> & required,
        const std::string & name,
        const json & additional_properties,
        const std::set<std::string> * explicit_required = nullptr) // if set, other required properties may be dropped
    {
        std::vector<std::string> required_props;
        std::vector<std::string> optional_props;
        std::unordered_map<std::string, std::string> prop_kv_rule_names;
        std::vector<std::string> prop_names;
        for (const auto & kv : properties) {
            const auto &prop_name = kv.first;
            const auto &prop_schema = kv.second;

            const std::string prop_rule_base = name + (name.empty() ? "" : "-") + prop_name;
            std::string prop_rule_name;
            if (explicit_required ? explicit_required->count(prop_name) > 0 : required.count(prop_name) > 0) {
                prop_rule_name = visit(prop_schema, prop_rule_base);
            } else if (!_try_visit(prop_schema, prop_rule_base, prop_rule_name)) {
                // the property can only be omitted
                prop_names.push_back(prop_name);
                continue;
            }
            prop_kv_rule_names[prop_name] = _add_rule(
                name + (name.empty() ? "" : "-") + prop_name + "-kv",
                format_literal(json(prop_name).dump()) + " space \":\" space " + prop_rule_name
            );
            if (required.find(prop_name) != required.end()) {
                required_props.push_back(prop_name);
            } else {
                optional_props.push_back(prop_name);
            }
            prop_names.push_back(prop_name);
        }
        const std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
        std::string value_rule;
        bool has_additional = additional_properties == true;
        if (additional_properties.is_object()) {
            has_additional = _try_visit(additional_properties, sub_name + "-value", value_rule);
        } else if (has_additional) {
            value_rule = _add_primitive("value", PRIMITIVE_RULES.at("value"));
        }
        if (has_additional) {
            auto key_rule =
                prop_names.empty() ? _add_primitive("string", PRIMITIVE_RULES.at("string"))
                : _add_rule(sub_name + "-k", _not_strings(prop_names));
            std::string kv_rule = _add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
            prop_kv_rule_names["*"] = kv_rule;
            optional_props.push_back("*");
        }

        std::string rule = "\"{\" space ";
        for (size_t i = 0; i < required_props.size(); i++) {
            if (i > 0) {
                rule += " \",\" space ";
            }
            rule += prop_kv_rule_names[required_props[i]];
        }

        if (!optional_props.empty()) {
            rule += " (";
            if (!required_props.empty()) {
                rule += " \",\" space ( ";
            }

            std::function<std::string(const std::vector<std::string> &, bool)> get_recursive_refs = [&](const std::vector<std::string> & ks, bool first_is_optional) {
                std::string res;
                if (ks.empty()) {
                    return res;
                }
                const std::string& k = ks[0];
                std::string kv_rule_name = prop_kv_rule_names[k];
                std::string comma_ref = "( \",\" space " + kv_rule_name + " )";
                if (first_is_optional) {
                    res = comma_ref + (k == "*" ? "*" : "?");
                } else {
                    res = kv_rule_name + (k == "*" ? " " + comma_ref + "*" : "");
                }
                if (ks.size() > 1) {
                    res += " " + _add_rule(
                        name + (name.empty() ? "" : "-") + k + "-rest",
                        get_recursive_refs(std::vector<std::string>(ks.begin() + 1, ks.end()), true)
                    );
                }
                return res;
            };

            for (size_t i = 0; i < optional_props.size(); i++) {
                if (i > 0) {
                    rule += " | ";
                }
                rule += get_recursive_refs(std::vector<std::string>(optional_props.begin() + i, optional_props.end()), false);
            }
            if (!required_props.empty()) {
                rule += " )";
            }
            rule += " )?";
        }

        rule += " \"}\" space";

        return rule;
    }

    std::string _add_primitive(const std::string & name, const BuiltinRule & rule) {
        auto n = _add_rule(name, rule.content);
        for (const auto & dep : rule.deps) {
            BuiltinRule dep_rule;
            auto it = PRIMITIVE_RULES.find(dep);
            if (it == PRIMITIVE_RULES.end()) {
                it = STRING_FORMAT_RULES.find(dep);
                if (it == STRING_FORMAT_RULES.end()) {
                    _errors.push_back("Rule " + dep + " not known");
                    continue;
                }
            }
            if (_rules.find(dep) == _rules.end()) {
                _add_primitive(dep, it->second);
            }
        }
        return n;
    }

public:
    common_schema_converter(
        const std::function<json(const std::string &)> & fetch_json,
        bool dotall)
          : _fetch_json(fetch_json), _dotall(dotall)
    {
        _rules["space"] = SPACE_RULE;
    }

    void resolve_refs(json & schema, const std::string & url) {
        /*
        * Resolves all $ref fields in the given schema, fetching any remote schemas,
        * replacing each $ref with absolute reference URL and populates _refs with the
        * respective referenced (sub)schema dictionaries.
        */
        auto is_local_ref = [&](const std::string & ref) {
            return ref.find("#/") == 0 ||
                   (!url.empty() && ref.compare(0, url.size() + 2, url + "#/") == 0);
        };

        // Rewrite local refs first so that every stored target already carries the
        // namespaced refs, including recursive references inside $defs.
        if (!url.empty()) {
            std::function<void(json &)> rewrite_refs = [&](json & n) {
                if (n.is_array()) {
                    for (auto & x : n) {
                        rewrite_refs(x);
                    }
                } else if (n.is_object()) {
                    auto ref_it = n.find("$ref");
                    if (ref_it != n.end() && ref_it->is_string()) {
                        const std::string ref = ref_it->get<std::string>();
                        if (ref.find("#/") == 0) {
                            // Namespace local refs per schema so equal fragments in
                            // different schemas do not share a cached definition.
                            *ref_it = url + ref;
                        }
                    }
                    for (auto & kv : n.items()) {
                        rewrite_refs(kv.value());
                    }
                }
            };
            rewrite_refs(schema);
        }

        std::function<void(json &)> visit_refs = [&](json & n) {
            if (n.is_array()) {
                for (auto & x : n) {
                    visit_refs(x);
                }
            } else if (n.is_object()) {
                if (n.contains("$ref") && n["$ref"].is_string()) {
                    std::string ref = n["$ref"];
                    if (_refs.find(ref) == _refs.end()) {
                        json target;
                        bool resolve_fragment = true;
                        if (ref.find("https://") == 0) {
                            std::string base_url = ref.substr(0, ref.find('#'));
                            auto it = _refs.find(base_url);
                            if (it != _refs.end()) {
                                target = it->second;
                            } else {
                                // Fetch the referenced schema and resolve its refs
                                auto referenced = _fetch_json(ref);
                                resolve_refs(referenced, base_url);
                                _refs[base_url] = referenced;
                                target = referenced;
                            }
                            if (ref.find('#') == std::string::npos || ref.substr(ref.find('#') + 1).empty()) {
                                resolve_fragment = false;
                            }
                        } else if (is_local_ref(ref)) {
                            target = schema;
                        } else {
                            _errors.push_back("Unsupported ref: " + ref);
                            resolve_fragment = false;
                        }
                        if (resolve_fragment) {
                            std::string pointer = ref.substr(ref.find('#') + 1);
                            std::vector<std::string> tokens = string_split(pointer, "/");
                            for (size_t i = 1; i < tokens.size(); ++i) {
                                const std::string& sel = tokens[i];
                                if (target.is_object() && target.contains(sel)) {
                                    target = target[sel];
                                } else if (target.is_array()) {
                                    size_t sel_index;
                                    try {
                                        sel_index = std::stoull(sel);
                                    } catch (const std::invalid_argument & e) {
                                        sel_index = target.size();
                                    }
                                    if (sel_index >= target.size()) {
                                        _errors.push_back("Error resolving ref " + ref + ": " + sel + " not in " + target.dump());
                                        resolve_fragment = false;
                                        break;
                                    }
                                    target = target[sel_index];
                                } else {
                                    _errors.push_back("Error resolving ref " + ref + ": " + sel + " not in " + target.dump());
                                    resolve_fragment = false;
                                    break;
                                }
                            }
                            if (resolve_fragment) {
                                _refs[ref] = target;
                            }
                        }
                    }
                }
                // A node with a $ref can still carry sibling definitions (e.g. the
                // embedded $llama_root of a sub-schema); always visit them too.
                // A string $ref value itself is a no-op for visit_refs(), while a
                // property literally named "$ref" may contain nested schemas.
                for (auto & kv : n.items()) {
                    visit_refs(kv.value());
                }
            }
        };

        visit_refs(schema);
    }

    static std::string _generate_constant_rule(const json & value) {
        return format_literal(value.dump());
    }

    // allOf children that describe an object without listing its properties
    static bool _is_plain_object(const std::vector<json> & schemas) {
        for (const auto & schema : schemas) {
            if (!schema.is_object() || (schema.contains("type") && schema["type"] != "object")) {
                return false;
            }
            for (const auto & kv : schema.items()) {
                if (kv.key() != "type" && kv.key() != "required" && kv.key() != "additionalProperties" &&
                    kv.key() != "title" && kv.key() != "description") {
                    return false;
                }
            }
        }
        return true;
    }

    // Checks an enum value against the type, const and numeric bounds of the schemas
    static bool _allowed_by_all(const std::vector<json> & schemas, const json & value) {
        for (const auto & schema : schemas) {
            if (!schema.is_object()) {
                continue;
            }
            if (schema.contains("const") && schema["const"] != value) {
                return false;
            }
            if (schema.contains("type")) {
                const json types = schema["type"].is_array() ? schema["type"] : json::array({schema["type"]});
                bool ok = false;
                for (const auto & t : types) {
                    ok = ok || (t == "string"  && value.is_string())  || (t == "boolean" && value.is_boolean()) ||
                               (t == "null"    && value.is_null())    || (t == "object"  && value.is_object())  ||
                               (t == "array"   && value.is_array())   || (t == "number"  && value.is_number())  ||
                               (t == "integer" && value.is_number() && std::floor(value.get<double>()) == value.get<double>());
                }
                if (!ok) {
                    return false;
                }
            }
            if (value.is_number()) {
                auto bound = [&](const char * key, auto cmp) {
                    return !schema.contains(key) || !schema[key].is_number() || cmp(value, schema[key]);
                };
                if (!bound("minimum",          [](const json & a, const json & b) { return a >= b; }) ||
                    !bound("maximum",          [](const json & a, const json & b) { return a <= b; }) ||
                    !bound("exclusiveMinimum", [](const json & a, const json & b) { return a >  b; }) ||
                    !bound("exclusiveMaximum", [](const json & a, const json & b) { return a <  b; })) {
                    return false;
                }
            }
        }
        return true;
    }

    static json _types_of(const json & schema) {
        return schema["type"].is_array() ? schema["type"] : json::array({schema["type"]});
    }

    // Merges allOf children without properties into one schema. Keywords that cannot be combined keep the first value.
    static json _merge_leaves(const std::vector<json> & leaves) {
        json merged = json::object();
        for (const auto & leaf : leaves) {
            for (const auto & kv : leaf.items()) {
                const auto & key = kv.key();
                if (!merged.contains(key)) {
                    merged[key] = kv.value();
                } else if (key == "type") {
                    json types = json::array();
                    for (const auto & a : _types_of(merged)) {
                        for (const auto & b : _types_of(leaf)) {
                            if (a == b || (a == "integer" && b == "number")) {
                                types.push_back(a);
                            } else if (a == "number" && b == "integer") {
                                types.push_back(b);
                            }
                        }
                    }
                    if (types.empty()) {
                        throw unsatisfiable("No type satisfies all of: " + json(leaves).dump());
                    }
                    merged["type"] = types.size() == 1 ? types[0] : types;
                } else if (key == "minimum" || key == "exclusiveMinimum" || key == "minLength" || key == "minItems") {
                    merged[key] = std::max(merged[key], kv.value());
                } else if (key == "maximum" || key == "exclusiveMaximum" || key == "maxLength" || key == "maxItems") {
                    merged[key] = std::min(merged[key], kv.value());
                }
            }
        }
        if (merged.contains("const") && !_allowed_by_all(leaves, merged["const"])) {
            throw unsatisfiable("The constant does not satisfy all of: " + json(leaves).dump());
        }
        return merged;
    }

    // A schema that requires all of the given ones. It is stored as a reference, because it can be recursive.
    std::map<std::string, std::string> _conjunctions;
    json _conjunction(const std::vector<json> & schemas) {
        json all = json::array();
        auto add = [&](const json & s) {
            if (std::find(all.begin(), all.end(), s) == all.end()) {
                all.push_back(s);
            }
        };
        for (const auto & s : schemas) {
            if (s.contains("$ref") && s["$ref"].is_string() && s["$ref"].get<std::string>().rfind("#/all-of-", 0) == 0) {
                for (const auto & child : _refs[s["$ref"]]["allOf"]) {
                    add(child);
                }
            } else {
                add(s);
            }
        }
        if (all.empty()) {
            return {{"description", "any value"}}; // {} would be converted to an object
        }
        if (all.size() == 1) {
            return all[0];
        }
        auto it = _conjunctions.emplace(all.dump(), "#/all-of-" + std::to_string(_conjunctions.size())).first;
        _refs[it->second] = {{"allOf", all}};
        return {{"$ref", it->second}};
    }

    std::string visit(const json & schema, const std::string & name) {
        struct depth_guard {
            int & depth;
            ~depth_guard() { depth--; }
        } guard { _visit_depth };
        _visit_depth++;
        if (_visit_depth > 1) {
            return _visit(schema, name);
        }
        try {
            return _visit(schema, name);
        } catch (const unsatisfiable & e) {
            _errors.push_back(e.what());
            return "";
        }
    }

    std::string _visit(const json & schema, const std::string & name) {
        json schema_type = schema.contains("type") ? schema["type"] : json();
        std::string schema_format = schema.contains("format") ? schema["format"].get<std::string>() : "";
        std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;

        if (schema.contains("$ref")) {
            return _add_rule(rule_name, _resolve_ref(schema["$ref"]));
        }
        if (schema.contains("oneOf") || schema.contains("anyOf")) {
            std::vector<json> alt_schemas = schema.contains("oneOf") ? schema["oneOf"].get<std::vector<json>>() : schema["anyOf"].get<std::vector<json>>();
            return _add_rule(rule_name, _generate_union_rule(name, alt_schemas));
        }
        if (schema_type.is_array()) {
            std::vector<json> schema_types;
            for (const auto & t : schema_type) {
                json schema_copy(schema);
                schema_copy["type"] = t;
                schema_types.push_back(schema_copy);
            }
            return _add_rule(rule_name, _generate_union_rule(name, schema_types));
        }
        if (schema.contains("const")) {
            return _add_rule(rule_name, _generate_constant_rule(schema["const"]) + " space");
        }
        if (schema.contains("enum")) {
            std::vector<std::string> enum_values;
            for (const auto & v : schema["enum"]) {
                enum_values.push_back(_generate_constant_rule(v));
            }
            return _add_rule(rule_name, "(" + string_join(enum_values, " | ") + ") space");
        }
        if ((schema_type.is_null() || schema_type == "object")
                && (schema.contains("properties") ||
                    (schema.contains("additionalProperties") && schema["additionalProperties"] != true))) {
            std::unordered_set<std::string> required;
            if (schema.contains("required") && schema["required"].is_array()) {
                for (const auto & item : schema["required"]) {
                    if (item.is_string()) {
                        required.insert(item.get<std::string>());
                    }
                }
            }
            std::vector<std::pair<std::string, json>> properties;
            if (schema.contains("properties")) {
                for (const auto & prop : schema["properties"].items()) {
                    properties.emplace_back(prop.key(), prop.value());
                }
            }
            return _add_rule(rule_name,
                _build_object_rule(
                    properties, required, name,
                    schema.contains("additionalProperties") ? schema["additionalProperties"] : json()));
        }
        if ((schema_type.is_null() || schema_type == "object" || schema_type == "string") && schema.contains("allOf")) {
            std::unordered_set<std::string> required;          // these and the properties of all direct children
            std::set<std::string>           explicit_required; // listed in "required"
            std::vector<std::pair<std::string, json>> properties;
            std::map<std::string, size_t> enum_values;
            std::map<std::string, json> enum_json;
            std::vector<json> leaves;  // direct children without properties and enum
            std::vector<json> objects; // direct children with properties or additionalProperties
            size_t n_children = schema["allOf"].size();
            bool has_properties = false;
            bool has_any_of     = false;
            const std::string& hybrid_name = name;
            std::function<void(const json &, bool)> add_component = [&](const json & comp_schema, bool is_required) {
                if (comp_schema.contains("$ref")) {
                    add_component(_refs[comp_schema["$ref"]], is_required);
                    return;
                }
                if (is_required) {
                    if (comp_schema == false) {
                        throw unsatisfiable("No value satisfies: " + schema.dump());
                    }
                    if (comp_schema.empty() || comp_schema.is_boolean()) {
                        n_children--;
                        return;
                    }
                    if (comp_schema.contains("required") && comp_schema["required"].is_array()) {
                        for (const auto & item : comp_schema["required"]) {
                            if (item.is_string()) {
                                required.insert(item.get<std::string>());
                                explicit_required.insert(item.get<std::string>());
                            }
                        }
                    }
                    if (comp_schema.contains("properties") || comp_schema.contains("additionalProperties")) {
                        objects.push_back(comp_schema);
                    }
                }
                if (comp_schema.contains("properties")) {
                    has_properties = true;
                    for (const auto & prop : comp_schema["properties"].items()) {
                        properties.emplace_back(prop.key(), prop.value());
                        if (is_required) {
                            required.insert(prop.key());
                        }
                    }
                } else if (comp_schema.contains("enum")) {
                    for (const auto & v : comp_schema["enum"]) {
                        const auto rule = _generate_constant_rule(v);
                        if (enum_values.find(rule) == enum_values.end()) {
                            enum_values[rule] = 0;
                        }
                        enum_values[rule] += 1;
                        enum_json[rule] = v;
                    }
                } else if (is_required) {
                    leaves.push_back(comp_schema);
                }
            };
            for (const auto & t : schema["allOf"]) {
                if (t.contains("anyOf")) {
                    has_any_of = true;
                    for (const auto & tt : t["anyOf"]) {
                        add_component(tt, false);
                    }
                } else {
                    add_component(t, true);
                }
            }
            if (!enum_values.empty()) {
                std::vector<std::string> enum_intersection;
                for (const auto & p : enum_values) {
                    if (p.second + leaves.size() == n_children && _allowed_by_all(leaves, enum_json[p.first])) {
                        enum_intersection.push_back(p.first);
                    }
                }
                if (!enum_intersection.empty()) {
                    return _add_rule(rule_name, "(" + string_join(enum_intersection, " | ") + ") space");
                }
                if (!has_properties && !has_any_of && !leaves.empty()) {
                    throw unsatisfiable("No enum value satisfies: " + schema.dump());
                }
            }

            const bool plain_object = !has_properties && schema_type != "string" && _is_plain_object(leaves) &&
                                      (!explicit_required.empty() || !objects.empty());
            if (!has_properties && !plain_object && !leaves.empty()) {
                if (!schema_type.is_null()) {
                    leaves.push_back({{"type", schema_type}});
                }
                return visit(_merge_leaves(leaves), name);
            }

            // A property has to satisfy all children that define it, and additionalProperties of the others.
            // Returns false if the property is not allowed.
            auto constraints = [&](const std::string & prop_name, std::vector<json> & out) {
                for (const auto & object : objects) {
                    if (object.contains("properties") && object["properties"].contains(prop_name)) {
                        out.push_back(object["properties"][prop_name]);
                    } else if (object.contains("additionalProperties") && !object.contains("patternProperties")) {
                        const auto & additional = object["additionalProperties"];
                        if (additional == false) {
                            return false;
                        }
                        if (additional.is_object() && !additional.empty()) {
                            out.push_back(additional);
                        }
                    }
                }
                return true;
            };
            for (const auto & prop_name : explicit_required) {
                if (std::none_of(properties.begin(), properties.end(), [&](const auto & kv) { return kv.first == prop_name; })) {
                    properties.emplace_back(prop_name, json());
                }
            }
            std::vector<std::pair<std::string, json>> merged;
            std::set<std::string> done;
            for (const auto & kv : properties) {
                const auto & prop_name = kv.first;
                if (done.count(prop_name)) {
                    continue;
                }
                std::vector<json> all;
                const bool allowed = constraints(prop_name, all);
                if (required.count(prop_name)) {
                    done.insert(prop_name);
                } else {
                    all.push_back(kv.second); // from anyOf
                }
                if (allowed) {
                    merged.emplace_back(prop_name, _conjunction(all));
                } else if (explicit_required.count(prop_name)) {
                    throw unsatisfiable("No object satisfies: " + schema.dump());
                }
            }
            properties = std::move(merged);

            if (plain_object) {
                std::vector<json> all;
                const bool open = constraints("", all);
                return _add_rule(rule_name, _build_object_rule(properties, required, hybrid_name,
                    !open ? json(false) : all.empty() ? json(true) : _conjunction(all), &explicit_required));
            }
            return _add_rule(rule_name, _build_object_rule(properties, required, hybrid_name, json(), &explicit_required));
        }
        if ((schema_type.is_null() || schema_type == "array") && (schema.contains("items") || schema.contains("prefixItems"))) {
            json items = schema.contains("items") ? schema["items"] : schema["prefixItems"];
            if (items.is_array()) {
                std::string rule = "\"[\" space ";
                for (size_t i = 0; i < items.size(); i++) {
                    if (i > 0) {
                        rule += " \",\" space ";
                    }
                    rule += visit(items[i], name + (name.empty() ? "" : "-") + "tuple-" + std::to_string(i));
                }
                rule += " \"]\" space";
                return _add_rule(rule_name, rule);
            }
            int min_items = schema.contains("minItems") ? schema["minItems"].get<int>() : 0;
            json max_items_json = schema.contains("maxItems") ? schema["maxItems"] : json();
            int max_items = max_items_json.is_number_integer() ? max_items_json.get<int>() : std::numeric_limits<int>::max();

            if (min_items > max_items) {
                throw unsatisfiable("No array satisfies: " + schema.dump());
            }
            const std::string item_name = name + (name.empty() ? "" : "-") + "item";
            std::string item_rule_name;
            if (min_items > 0) {
                item_rule_name = visit(items, item_name);
            } else if (!_try_visit(items, item_name, item_rule_name)) {
                return _add_rule(rule_name, "\"[\" space \"]\" space");
            }

            return _add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, min_items, max_items, "\",\" space") + " \"]\" space");
        }
        if ((schema_type.is_null() || schema_type == "string") && schema.contains("pattern")) {
            return _visit_pattern(schema["pattern"], rule_name);
        }
        if ((schema_type.is_null() || schema_type == "string") && std::regex_match(schema_format, std::regex("^uuid[1-5]?$"))) {
            return _add_primitive(rule_name == "root" ? "root" : schema_format, PRIMITIVE_RULES.at("uuid"));
        }
        if ((schema_type.is_null() || schema_type == "string") && STRING_FORMAT_RULES.find(schema_format + "-string") != STRING_FORMAT_RULES.end()) {
            auto prim_name = schema_format + "-string";
            return _add_rule(rule_name, _add_primitive(prim_name, STRING_FORMAT_RULES.at(prim_name)));
        }
        if (schema_type == "string" && (schema.contains("minLength") || schema.contains("maxLength"))) {
            std::string char_rule = _add_primitive("char", PRIMITIVE_RULES.at("char"));
            int min_len = schema.contains("minLength") ? schema["minLength"].get<int>() : 0;
            int max_len = schema.contains("maxLength") ? schema["maxLength"].get<int>() : std::numeric_limits<int>::max();
            if (min_len > max_len) {
                throw unsatisfiable("No string satisfies: " + schema.dump());
            }
            return _add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, min_len, max_len) + " \"\\\"\" space");
        }
        if (schema_type == "integer" && (schema.contains("minimum") || schema.contains("exclusiveMinimum") || schema.contains("maximum") || schema.contains("exclusiveMaximum"))) {
            int64_t min_value = std::numeric_limits<int64_t>::min();
            int64_t max_value = std::numeric_limits<int64_t>::max();
            if (!narrow_integer_range(schema, min_value, max_value)) {
                throw unsatisfiable("No integer satisfies: " + schema.dump());
            }
            if (min_value == std::numeric_limits<int64_t>::min() && max_value == std::numeric_limits<int64_t>::max()) {
                return _add_primitive(rule_name == "root" ? "root" : "integer", PRIMITIVE_RULES.at("integer"));
            }
            std::stringstream out;
            out << "(";
            build_min_max_int(min_value, max_value, out);
            out << ") space";
            return _add_rule(rule_name, out.str());
        }
        if (schema.empty() || schema_type == "object") {
            return _add_rule(rule_name, _add_primitive("object", PRIMITIVE_RULES.at("object")));
        }
        if (schema_type.is_null() && schema.is_object()) {
            // No type constraint and no recognized structural keywords (e.g. {"description": "..."}).
            // Per JSON Schema semantics this is equivalent to {} and accepts any value.
            return _add_rule(rule_name, _add_primitive("value", PRIMITIVE_RULES.at("value")));
        }
        if (!schema_type.is_string() || PRIMITIVE_RULES.find(schema_type.get<std::string>()) == PRIMITIVE_RULES.end()) {
            _errors.push_back("Unrecognized schema: " + schema.dump());
            return "";
        }
        // TODO: support minimum, maximum, exclusiveMinimum, exclusiveMaximum at least for zero
        return _add_primitive(rule_name == "root" ? "root" : schema_type.get<std::string>(), PRIMITIVE_RULES.at(schema_type.get<std::string>()));
    }

    void check_errors() {
        if (!_errors.empty()) {
            throw std::invalid_argument("JSON schema conversion failed:\n" + string_join(_errors, "\n"));
        }
        if (!_warnings.empty()) {
            fprintf(stderr, "WARNING: JSON schema conversion was incomplete: %s\n", string_join(_warnings, "; ").c_str());
        }
    }

    std::string format_grammar() {
        std::stringstream ss;
        for (const auto & kv : _rules) {
            ss << kv.first << " ::= " << kv.second << '\n';
        }
        return ss.str();
    }
};

// common_schema_info implementation (pimpl)

common_schema_info::common_schema_info()
    : impl_(std::make_unique<common_schema_converter>(
        [](const std::string &) { return json(); },
        false)) {}

common_schema_info::~common_schema_info() = default;

common_schema_info::common_schema_info(common_schema_info &&) noexcept = default;
common_schema_info & common_schema_info::operator=(common_schema_info &&) noexcept = default;

void common_schema_info::resolve_refs(nlohmann::ordered_json & schema) {
    impl_->resolve_refs(schema, "");
}

// Determines if a JSON schema can resolve to a string type through any path.
// Some models emit raw string values rather than JSON-encoded strings for string parameters.
// If any branch of the schema (via oneOf, anyOf, $ref, etc.) permits a string, this returns
// true, allowing callers to handle the value as a raw string for simplicity.
bool common_schema_info::resolves_to_string(const nlohmann::ordered_json & schema) {
    std::unordered_set<std::string> visited_refs;

    std::function<bool(const json &)> check = [&](const json & s) -> bool {
        if (!s.is_object()) {
            return false;
        }

        // Handle $ref
        if (s.contains("$ref")) {
            const std::string & ref = s["$ref"];
            if (visited_refs.find(ref) != visited_refs.end()) {
                // Circular reference, assume not a string to be safe
                return false;
            }
            visited_refs.insert(ref);
            auto it = impl_->_refs.find(ref);
            if (it != impl_->_refs.end()) {
                return check(it->second);
            }
            return false;
        }

        // Check type field
        if (s.contains("type")) {
            const json & schema_type = s["type"];
            if (schema_type.is_string()) {
                if (schema_type == "string") {
                    return true;
                }
            } else if (schema_type.is_array()) {
                // Type can be an array like ["string", "null"]
                for (const auto & t : schema_type) {
                    if (t == "string") {
                        return true;
                    }
                }
            }
        }

        // Check oneOf/anyOf - if any alternative can be a string
        if (s.contains("oneOf")) {
            for (const auto & alt : s["oneOf"]) {
                if (check(alt)) {
                    return true;
                }
            }
        }
        if (s.contains("anyOf")) {
            for (const auto & alt : s["anyOf"]) {
                if (check(alt)) {
                    return true;
                }
            }
        }

        // Check allOf - all components must be compatible with string type
        if (s.contains("allOf")) {
            bool all_string = true;
            for (const auto & component : s["allOf"]) {
                if (!check(component)) {
                    all_string = false;
                    break;
                }
            }
            if (all_string) {
                return true;
            }
        }

        // Check const - if the constant value is a string
        if (s.contains("const")) {
            if (s["const"].is_string()) {
                return true;
            }
        }

        // Check enum - if any enum value is a string
        if (s.contains("enum")) {
            for (const auto & val : s["enum"]) {
                if (val.is_string()) {
                    return true;
                }
            }
        }

        // String-specific keywords imply string type
        if (s.contains("pattern") || s.contains("minLength") || s.contains("maxLength")) {
            return true;
        }

        // Check format - many formats imply string
        if (s.contains("format")) {
            const std::string & fmt = s["format"];
            if (fmt == "date" || fmt == "time" || fmt == "date-time" ||
                fmt == "uri" || fmt == "email" || fmt == "hostname" ||
                fmt == "ipv4" || fmt == "ipv6" || fmt == "uuid" ||
                fmt.find("uuid") == 0) {
                return true;
            }
        }

        return false;
    };

    return check(schema);
}

static bool common_schema_has_local_ref(const json & node) {
    if (node.is_array()) {
        for (const auto & item : node) {
            if (common_schema_has_local_ref(item)) {
                return true;
            }
        }
    } else if (node.is_object()) {
        auto ref_it = node.find("$ref");
        if (ref_it != node.end() && ref_it->is_string()) {
            const std::string ref = ref_it->get<std::string>();
            if (ref.find("#/") == 0) {
                return true;
            }
        }
        for (const auto & kv : node.items()) {
            if (common_schema_has_local_ref(kv.value())) {
                return true;
            }
        }
    }
    return false;
}

static void common_schema_rewrite_local_refs(json & node, const std::string & prefix) {
    if (node.is_array()) {
        for (auto & item : node) {
            common_schema_rewrite_local_refs(item, prefix);
        }
    } else if (node.is_object()) {
        auto ref_it = node.find("$ref");
        if (ref_it != node.end() && ref_it->is_string()) {
            const std::string ref = ref_it->get<std::string>();
            if (ref.find("#/") == 0) {
                *ref_it = "#" + prefix + ref.substr(1);
            }
        }
        for (auto & kv : node.items()) {
            common_schema_rewrite_local_refs(kv.value(), prefix);
        }
    }
}

nlohmann::ordered_json common_schema_with_root(const nlohmann::ordered_json & schema,
                                               const nlohmann::ordered_json & root) {
    if (!schema.is_object() || !common_schema_has_local_ref(schema)) {
        return schema;
    }
    static const std::string root_key = "$llama_root";
    const std::string prefix = "/" + root_key;

    json result = schema;
    common_schema_rewrite_local_refs(result, prefix);

    json embedded_root = root;
    common_schema_rewrite_local_refs(embedded_root, prefix);
    result[root_key] = std::move(embedded_root);
    return result;
}

std::string json_schema_to_grammar(const json & schema, bool force_gbnf) {
#ifdef LLAMA_USE_LLGUIDANCE
    if (!force_gbnf) {
        return "%llguidance {}\nstart: %json " + schema.dump();
    }
#else
    (void)force_gbnf;
#endif // LLAMA_USE_LLGUIDANCE
    return build_grammar([&](const common_grammar_builder & callbacks) {
        auto copy = schema;
        callbacks.resolve_refs(copy);
        callbacks.add_schema("", copy);
    });
}

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options) {
    common_schema_converter converter([&](const std::string &) { return json(); }, options.dotall);
    std::map<std::string, int> schema_namespaces;
    common_grammar_builder builder {
        /* .add_rule = */ [&](const std::string & name, const std::string & rule) {
            return converter._add_rule(name, rule);
        },
        /* .add_schema = */ [&](const std::string & name, const nlohmann::ordered_json & schema) {
            // Resolve each schema separately with its own namespace so local $refs from
            // different schemas/tools cannot resolve to each other's definitions.
            std::string url;
            if (!name.empty() && name != "root") {
                const std::string ns_base = sanitize_ref_name(name);
                int & count = schema_namespaces[ns_base];
                url = ns_base + (count == 0 ? "" : "-" + std::to_string(count));
                ++count;
            }
            auto resolved = schema;
            converter.resolve_refs(resolved, url);
            return converter.visit(resolved, name == "root" ? "" : name);
        },
        /* .resolve_refs = */ [&](nlohmann::ordered_json & schema) {
            converter.resolve_refs(schema, "");
        }
    };
    cb(builder);
    converter.check_errors();
    return converter.format_grammar();
}
