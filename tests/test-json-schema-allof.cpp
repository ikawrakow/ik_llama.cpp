// allOf with plain (non-object) children must not collapse into an empty-object grammar.
// Based on the tests of ggml-org/llama.cpp#31834.
#undef NDEBUG
#include "json-schema-to-grammar.h"

#include "../src/llama-grammar.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static std::string grammar(const std::string & schema) {
    return json_schema_to_grammar(json::parse(schema), /* force_gbnf= */ true);
}

static bool fails(const std::string & schema) {
    try {
        grammar(schema);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

static bool accepts(const std::string & gbnf, const std::string & text) {
    llama_grammar * g = llama_grammar_init_impl(nullptr, gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0);
    assert(g != nullptr);
    llama_grammar_stacks & stacks = llama_grammar_get_stacks(g);
    for (size_t i = 0; i < text.size() && !stacks.empty(); i++) {
        llama_grammar_accept(g, (unsigned char) text[i]);
    }
    bool ok = false;
    for (const auto & stack : stacks) {
        ok = ok || stack.empty();
    }
    llama_grammar_free_impl(g);
    return ok;
}

static void check(const std::string & schema, const std::vector<std::string> & good, const std::vector<std::string> & bad) {
    const auto gbnf = grammar(schema);
    for (const auto & text : good) {
        if (!accepts(gbnf, text)) {
            fprintf(stderr, "%s must accept %s\n%s\n", schema.c_str(), text.c_str(), gbnf.c_str());
            assert(false);
        }
    }
    for (const auto & text : bad) {
        if (accepts(gbnf, text)) {
            fprintf(stderr, "%s must reject %s\n%s\n", schema.c_str(), text.c_str(), gbnf.c_str());
            assert(false);
        }
    }
}

int main() {
    // integers and numbers
    check(R"({"allOf": [{"type": "integer"}]})", {"0", "-12", "345"}, {"{}", "1.5", "\"1\""});
    check(R"({"allOf": [{"type": "integer"}, {"type": "number", "minimum": 0, "maximum": 100}]})", {"0", "42", "100"}, {"{}", "-1", "101"});
    check(R"({"allOf": [{"type": "integer"}, {"type": "number", "minimum": 7, "maximum": 7}]})", {"7"}, {"-300", "30", "6", "8"});
    check(R"({"allOf": [{"type": "integer", "minimum": 3}, {"type": "integer", "maximum": 7}]})", {"3", "7"}, {"2", "8"});
    check(R"({"allOf": [{"type": "integer"}, {"minimum": 3}]})", {"3", "40"}, {"2", "-5", "{}"});
    check(R"({"allOf": [{"type": "number"}, {"type": "number"}]})", {"1", "1.5"}, {"{}"});

    // fractional and exclusive bounds
    check(R"({"allOf": [{"type": "integer", "minimum": 0.5}, {"type": "number", "maximum": 2.5}]})", {"1", "2"}, {"0", "3"});
    check(R"({"allOf": [{"type": "integer", "minimum": -2.5}, {"type": "number", "maximum": -0.5}]})", {"-2", "-1"}, {"-3", "0"});
    check(R"({"allOf": [{"type": "integer", "exclusiveMinimum": 1.5}, {"type": "number", "exclusiveMaximum": 4.0}]})", {"2", "3"}, {"1", "4"});
    check(R"({"allOf": [{"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 4}]})", {"2", "3"}, {"1", "4"});
    check(R"({"type": "integer", "minimum": 0.5, "maximum": 2.5})", {"1", "2"}, {"0", "3"});

    // no integer left, including bounds outside of int64_t
    assert(fails(R"({"allOf": [{"type": "integer", "minimum": 9}, {"type": "integer", "maximum": 5}]})"));
    assert(fails(R"({"allOf": [{"type": "integer", "minimum": 0.2}, {"type": "number", "maximum": 0.8}]})"));
    assert(fails(R"({"allOf": [{"type": "integer", "exclusiveMinimum": 9223372036854775807}, {"type": "integer"}]})"));
    assert(fails(R"({"allOf": [{"type": "integer", "exclusiveMaximum": -9223372036854775808}, {"type": "integer"}]})"));
    check(R"({"allOf": [{"type": "integer", "minimum": 0}, {"type": "number", "maximum": 1e30}]})", {"0", "5"}, {"-1"});

    // objects
    check(R"({"type": "object", "allOf": [{"required": ["a"]}]})", {R"({"a":1})", R"({"a":1,"b":2})"}, {"1", "{}", R"({"b":1})"});
    check(R"({"allOf": [{"type": "object"}, {"required": ["a"]}]})", {R"({"a":"x"})"}, {"1", "{}"});
    check(R"({"allOf": [{"type": "object", "additionalProperties": {"type": "integer"}, "required": ["a"]}]})",
        {R"({"a":1})", R"({"a":1,"b":2})"}, {"{}", R"({"a":"x"})", R"({"a":1,"b":"x"})"});
    check(R"({"allOf": [{"type": "object", "properties": {}, "additionalProperties": false}, {"type": "object"}]})", {"{}"}, {R"({"a":1})"});
    check(R"({"allOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"properties": {"b": {"type": "integer"}}}]})",
        {R"({"a":"x","b":1})"}, {"{}", R"({"a":1,"b":1})"});
    check(R"({"allOf": [{"anyOf": [{"properties": {"a": {"type": "string"}}}]}, {"required": ["a"]}]})", {R"({"a":"x"})"}, {"{}"});

    check(R"({"allOf": [{"properties": {"a": {"type": "string"}}}, {"required": ["b"], "additionalProperties": {"type": "integer"}}]})",
        {R"({"a":"x","b":1})"}, {R"({"a":"x"})", R"({"a":"x","b":"x"})"});
    assert(fails(R"({"allOf": [{"type": "object", "required": ["a"], "additionalProperties": false}]})"));

    // a child without a type takes the type next to allOf
    check(R"({"type": "string", "allOf": [{"minLength": 3}]})", {R"("abc")"}, {R"("ab")", "1", "{}"});

    // enum with other children
    check(R"({"allOf": [{"enum": [1, 2, "x"]}, {"type": "integer", "minimum": 2}]})", {"2"}, {"1", "3", "\"x\""});
    assert(fails(R"({"allOf": [{"enum": [1, 2]}, {"type": "string"}]})"));

    return 0;
}
