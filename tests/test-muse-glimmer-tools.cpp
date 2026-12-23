#undef NDEBUG
#include "chat.h"
#include <nlohmann/json.hpp>

#include <cassert>
#include <stdexcept>
#include <string>

using json = nlohmann::ordered_json;

int main() {
    const std::string tmpl_src = R"JINJA({%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- if tools -%}<|start|>system<|message|>Tools: {% for t in tools %}{{ t.function.name }} {% endfor %}<|eot|>{%- endif -%}
{%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' and response_format.get('json_schema') is mapping and response_format.json_schema.get('schema') is mapping -%}
<|start|>system<|message|>Schema: {{ response_format.json_schema.schema | tojson }}<|eot|>
{%- endif -%}
{%- for message in messages -%}
{%- if message['role'] == 'user' -%}
<|start|>user<|message|>{{ message['content'] }}<|eot|>
{%- elif message['role'] == 'assistant' -%}
{%- if message.get('reasoning_content') -%}<|start|>assistant to=self<|message|>{{ message['reasoning_content'] }}<|eom|>{%- endif -%}
{%- if message.get('tool_calls') -%}
{%- if message.get('content') -%}<|start|>assistant to=commentary<|message|>{{ message['content'] }}<|eom|>{%- endif -%}
{%- for tc in message['tool_calls'] -%}
{%- set args = tc.function.arguments -%}
{%- if args is not mapping -%}{{ raise_exception('arguments must be mapping') }}{%- endif -%}
<|start|>assistant to={{ tc.function.name }}<|message|><atem:function_calls>
<atem:invoke name="{{ tc.function.name }}">
{%- for k, v in args.items() -%}
<atem:parameter name="{{ k }}">{{ v }}</atem:parameter>
{%- endfor -%}
</atem:invoke>
</atem:function_calls>{% if loop.last %}<|eot|>{% else %}<|eom|>{% endif %}
{%- endfor -%}
{%- else -%}
<|start|>assistant to=user<|message|>{{ message['content'] }}<|eot|>
{%- endif -%}
{%- elif message['role'] == 'tool' -%}
<|start|>tool {{ message.get('name', 'tool') }}<|message|><tool_output name="{{ message.get('name', 'tool') }}">{{ message['content'] }}</tool_output><|eot|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%})JINJA";

    auto tmpls = common_chat_templates_init(nullptr, tmpl_src);

    common_chat_tool metrics_tool {
        "get_server_metrics",
        "Get metrics",
        R"({"type":"object","properties":{"hostname":{"type":"string"},"include_numa":{"type":"boolean"},"count":{"type":"integer"}},"required":["hostname"]})",
    };
    common_chat_tool ping_tool {
        "ping_host",
        "Ping host",
        R"({"type":"object","properties":{"host":{"type":"string"}},"required":["host"]})",
    };
    common_chat_tool write_tool {
        "write",
        "Write file",
        R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"empty":{"type":"string"},"space":{"type":"string"}},"required":["path","content"]})",
    };
    common_chat_tool search_tool {
        "search",
        "Search docs",
        R"({"type":"object","$defs":{"Filter":{"type":"object","properties":{"site":{"type":"string"}},"required":["site"]},"Label":{"type":"string"}},"properties":{"limit":{"anyOf":[{"type":"integer"},{"type":"null"}]},"filter":{"$ref":"#/$defs/Filter"},"label":{"$ref":"#/$defs/Label"},"note":{"description":"untyped"}}})",
    };

    // 1. Reasoning + commentary + single tool call (string, boolean, integer args)
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        common_chat_msg u;
        u.role = "user";
        u.content = "Check zenhost";
        inputs.messages = { u };
        inputs.tools = { metrics_tool, ping_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.parallel_tool_calls = true;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(params.format == COMMON_CHAT_FORMAT_PEG_MUSE_GLIMMER);
        assert(params.grammar_lazy);
        assert(!params.grammar.empty());
        assert(params.grammar_triggers.size() == 2);

        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=self<|message|>Need metrics on zenhost.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking zenhost now.<|eom|>"
            "<|start|>assistant to=get_server_metrics<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_server_metrics\">\n"
            "<atem:parameter name=\"hostname\">zenhost</atem:parameter>\n"
            "<atem:parameter name=\"include_numa\">true</atem:parameter>\n"
            "<atem:parameter name=\"count\">3</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.reasoning_content == "Need metrics on zenhost.");
        assert(parsed.content == "Checking zenhost now.");
        assert(parsed.tool_calls.size() == 1);
        assert(parsed.tool_calls[0].name == "get_server_metrics");
        auto args = json::parse(parsed.tool_calls[0].arguments);
        assert(args.at("hostname").get<std::string>() == "zenhost");
        assert(args.at("include_numa").get<bool>() == true);
        assert(args.at("count").get<int>() == 3);
    }

    // 2. Flush string argument values preserve leading/trailing whitespace and newlines
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        common_chat_msg u;
        u.role = "user";
        u.content = "Write snippet";
        inputs.messages = { u };
        inputs.tools = { write_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=write<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"write\">\n"
            "<atem:parameter name=\"path\">foo.py</atem:parameter>\n"
            "<atem:parameter name=\"content\">    return x\n</atem:parameter>\n"
            "<atem:parameter name=\"empty\"></atem:parameter>\n"
            "<atem:parameter name=\"space\"> </atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.tool_calls.size() == 1);
        auto args = json::parse(parsed.tool_calls[0].arguments);
        assert(args.at("path").get<std::string>() == "foo.py");
        assert(args.at("content").get<std::string>() == "    return x\n");
        assert(args.at("empty").get<std::string>() == "");
        assert(args.at("space").get<std::string>() == " ");
    }

    // 3. Schema resolution for anyOf [integer, null], $ref object, $ref string, and untyped params
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        common_chat_msg u;
        u.role = "user";
        u.content = "Search python docs";
        inputs.messages = { u };
        inputs.tools = { search_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=search<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"search\">\n"
            "<atem:parameter name=\"limit\">5</atem:parameter>\n"
            "<atem:parameter name=\"filter\">{\"site\": \"docs.python.org\"}</atem:parameter>\n"
            "<atem:parameter name=\"label\">  v1  </atem:parameter>\n"
            "<atem:parameter name=\"note\">bare string</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.tool_calls.size() == 1);
        auto args = json::parse(parsed.tool_calls[0].arguments);
        assert(args.at("limit").is_number_integer() && args.at("limit").get<int>() == 5);
        assert(args.at("filter").is_object() && args.at("filter").at("site").get<std::string>() == "docs.python.org");
        assert(args.at("label").get<std::string>() == "  v1  ");
        assert(args.at("note").get<std::string>() == "bare string");
    }

    // 4. Parallel tool calls + multi-turn stringified tool_calls arguments round-trip
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        common_chat_msg u;
        u.role = "user";
        u.content = "Check both";
        common_chat_msg prev_a;
        prev_a.role = "assistant";
        prev_a.reasoning_content = "Calling metrics";
        common_chat_tool_call prev_tc;
        prev_tc.name = "get_server_metrics";
        prev_tc.arguments = R"({"hostname":"zenhost","include_numa":true})";
        prev_tc.id = "call_1";
        prev_a.tool_calls = { prev_tc };
        common_chat_msg tool_res;
        tool_res.role = "tool";
        tool_res.tool_name = "get_server_metrics";
        tool_res.tool_call_id = "call_1";
        tool_res.content = "ok";
        inputs.messages = { u, prev_a, tool_res };
        inputs.tools = { metrics_tool, ping_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        inputs.parallel_tool_calls = true;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(!params.grammar_lazy);
        assert(!params.grammar.empty());
        assert(params.prompt.find("<atem:parameter name=\"hostname\">zenhost</atem:parameter>") != std::string::npos);

        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=get_server_metrics<|message|>"
            "<atem:function_calls><atem:invoke name=\"get_server_metrics\">"
            "<atem:parameter name=\"hostname\">llm</atem:parameter>"
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=ping_host<|message|>"
            "<atem:function_calls><atem:invoke name=\"ping_host\">"
            "<atem:parameter name=\"host\">zenhost</atem:parameter>"
            "</atem:invoke></atem:function_calls><|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.tool_calls.size() == 2);
        assert(parsed.tool_calls[0].name == "get_server_metrics");
        assert(parsed.tool_calls[1].name == "ping_host");
    }

    // 5. JSON schema response format: passes schema to template and disallows commentary before JSON
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        common_chat_msg u;
        u.role = "user";
        u.content = "Return json";
        inputs.messages = { u };
        inputs.json_schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(params.format == COMMON_CHAT_FORMAT_PEG_MUSE_GLIMMER);
        assert(!params.grammar_lazy);
        assert(!params.grammar.empty());
        assert(params.prompt.find("Schema: ") != std::string::npos);
        assert(params.prompt.find("\"required\"") != std::string::npos);

        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=self<|message|>Format JSON.<|eom|>"
            "<|start|>assistant to=user<|message|>{\"ok\": true}<|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.reasoning_content == "Format JSON.");
        assert(parsed.content == "{\"ok\": true}");

        const std::string bad_output =
            " to=commentary<|message|>Here you go.<|eom|>"
            "<|start|>assistant to=user<|message|>{\"ok\": true}<|eot|>";
        bool rejected = false;
        try {
            (void) common_chat_parse(bad_output, false, parser_params);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        assert(rejected);
    }

    // 6. Empty json_schema ({}) with tools takes the tool-calling branch (response_format: json_object + tools)
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        common_chat_msg u;
        u.role = "user";
        u.content = "Ping zenhost";
        inputs.messages = { u };
        inputs.tools = { ping_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.json_schema = "{}";

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(params.format == COMMON_CHAT_FORMAT_PEG_MUSE_GLIMMER);
        assert(params.grammar_lazy);
        assert(!params.grammar.empty());
        assert(params.prompt.find("Schema: ") == std::string::npos);

        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=ping_host<|message|>"
            "<atem:function_calls><atem:invoke name=\"ping_host\">"
            "<atem:parameter name=\"host\">zenhost</atem:parameter>"
            "</atem:invoke></atem:function_calls><|eot|>";
        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.tool_calls.size() == 1);
        assert(parsed.tool_calls[0].name == "ping_host");
    }

    // 7. tool_choice == none with reasoning_format == none preserves <|start|>assistant in raw content
    {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;
        common_chat_msg u;
        u.role = "user";
        u.content = "Say hello";
        inputs.messages = { u };
        inputs.tools = { metrics_tool };
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(params.format == COMMON_CHAT_FORMAT_PEG_MUSE_GLIMMER);
        assert(params.grammar.empty());

        common_chat_parser_params parser_params(params);
        parser_params.parser.load(params.parser);

        const std::string output =
            " to=self<|message|>Just greet.<|eom|>"
            "<|start|>assistant to=self<|message|>Second thought.<|eom|>"
            "<|start|>assistant to=user<|message|>Hello!<|eot|>";

        auto parsed = common_chat_parse(output, false, parser_params);
        assert(parsed.reasoning_content.empty());
        assert(parsed.content ==
            "<|start|>assistant to=self<|message|>Just greet.<|eom|>"
            "<|start|>assistant to=self<|message|>Second thought.<|eom|>"
            "Hello!");
        assert(parsed.tool_calls.empty());
    }

    return 0;
}
