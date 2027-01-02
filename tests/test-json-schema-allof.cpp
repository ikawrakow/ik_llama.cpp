// allOf with plain (non-object) children must not collapse into an empty-object grammar.
// Port of the tests of ggml-org/llama.cpp#31834.
#undef NDEBUG
#include "json-schema-to-grammar.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

using json = nlohmann::ordered_json;

static std::string grammar(const char * schema) {
    return json_schema_to_grammar(json::parse(schema));
}

static bool fails(const char * schema) {
    try {
        grammar(schema);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

static void expect(const char * name, const char * schema, const std::string & expected) {
    const auto actual = grammar(schema);
    if (actual != expected) {
        fprintf(stderr, "%s: expected\n%s\ngot\n%s\n", name, expected.c_str(), actual.c_str());
        assert(false);
    }
}

int main() {
    const std::string integer =
        "integral-part ::= [0] | [1-9] [0-9]{0,15}\n"
        "root ::= (\"-\"? integral-part) space\n"
        "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n";

    expect("allOf with a single integer schema",
        R"({"allOf": [{"type": "integer"}]})", integer);

    // number bounds are not enforced by the converter, so the merged rule is an unbounded integer
    expect("allOf with plain integer and number schemas",
        R"({"allOf": [{"type": "integer"}, {"type": "number", "minimum": 0, "maximum": 100}]})", integer);

    expect("allOf with bounded integer and number schemas",
        R"({"allOf": [{"type": "integer", "minimum": 0, "maximum": 100}, {"type": "number"}]})",
        "root ::= ([0-9] | ([1-8] [0-9] | [9] [0-9]) | \"100\") space\n"
        "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n");

    expect("allOf intersects integer ranges",
        R"({"allOf": [{"type": "integer", "minimum": 3}, {"type": "integer", "maximum": 7}]})",
        "root ::= ([3-7]) space\n"
        "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n");

    assert(fails(R"({"allOf": [{"type": "integer", "minimum": 9}, {"type": "integer", "maximum": 5}]})"));

    // a child without a type takes the type next to allOf
    expect("allOf with a string constraint next to a string type",
        R"({"type": "string", "allOf": [{"minLength": 3}]})",
        grammar(R"({"type": "string", "minLength": 3})"));
    expect("allOf with a typeless child next to an object type",
        R"({"type": "object", "allOf": [{"required": ["a"]}]})",
        grammar(R"({"type": "object"})"));

    // object children keep the existing merge
    const auto obj = grammar(R"({"allOf": [{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                                            {"properties": {"b": {"type": "integer"}}}]})");
    assert(obj.find("a-kv") != std::string::npos);
    assert(obj.find("b-kv") != std::string::npos);

    return 0;
}
