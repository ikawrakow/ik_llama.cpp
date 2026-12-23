// Gemma 4 tool calls: a tool call may start before the thought channel is closed.
// Port of the parser part of ggml-org/llama.cpp#32232.
#undef NDEBUG
#include "chat.h"
#include "peg-parser.h"

#include <cassert>
#include <fstream>
#include <sstream>
#include <string>

static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    assert(f && "run from the repository root");
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string rtrim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

static common_chat_msg parse(const common_chat_params & params, common_reasoning_format reasoning_format,
                             const std::string & input, bool partial) {
    common_chat_parser_params parser_params(params);
    parser_params.reasoning_format = reasoning_format;
    parser_params.parser.load(params.parser);
    return common_chat_parse(input, partial, parser_params);
}

int main() {
    auto tmpls = common_chat_templates_init(nullptr, read_file("models/templates/google-gemma-4-31B-it.jinja"));

    common_chat_tool time_tool {
        "get_time",
        "Get the current time in a city",
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
    };

    common_chat_msg user;
    user.role    = "user";
    user.content = "Который час в Париже и в Берлине?";

    for (auto reasoning_format : { COMMON_REASONING_FORMAT_DEEPSEEK, COMMON_REASONING_FORMAT_NONE }) {
        common_chat_templates_inputs inputs;
        inputs.messages            = { user };
        inputs.tools               = { time_tool };
        inputs.reasoning_format    = reasoning_format;
        inputs.enable_thinking     = true;
        inputs.parallel_tool_calls = true;

        const auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4);
        const bool extract = reasoning_format != COMMON_REASONING_FORMAT_NONE;

        const std::string paris  = "<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>";
        const std::string berlin = "<|tool_call>call:get_time{city:<|\"|>Berlin<|\"|>}<tool_call|>";

        // unclosed thought followed directly by a tool call
        {
            auto msg = parse(params, reasoning_format, "<|channel>thought\nИщу данные о городе\n" + paris, false);
            assert(msg.tool_calls.size() == 1);
            assert(msg.tool_calls[0].name == "get_time");
            assert(msg.tool_calls[0].arguments == R"({"city":"Paris"})");
            if (extract) {
                assert(rtrim(msg.reasoning_content) == "Ищу данные о городе");
            }
            assert(msg.content.find("<|tool_call>") == std::string::npos);
            assert(msg.reasoning_content.find("<|tool_call>") == std::string::npos);
        }

        // unclosed thought followed by parallel tool calls
        {
            auto msg = parse(params, reasoning_format, "<|channel>thought\nNeed both cities" + paris + berlin, false);
            assert(msg.tool_calls.size() == 2);
            assert(msg.tool_calls[1].arguments == R"({"city":"Berlin"})");
            if (extract) {
                assert(msg.reasoning_content == "Need both cities");
            }
        }

        // closed thought keeps working
        {
            auto msg = parse(params, reasoning_format, "<|channel>thought\nThink<channel|>" + paris, false);
            assert(msg.tool_calls.size() == 1);
            if (extract) {
                assert(msg.reasoning_content == "Think");
            }
        }

        // plain answer without tool calls
        {
            auto msg = parse(params, reasoning_format, "<|channel>thought\nThink<channel|>Сейчас полдень.", false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == "Think");
                assert(msg.content == "Сейчас полдень.");
            }
        }

        // streaming: no prefix of an unclosed thought + tool call may leak the call marker into the reasoning
        {
            const std::string full = "<|channel>thought\nИщу данные" + paris;
            for (size_t len = 1; len <= full.size(); ++len) {
                // skip cuts inside a UTF-8 sequence
                if (len < full.size() && (static_cast<unsigned char>(full[len]) & 0xC0) == 0x80) {
                    continue;
                }
                auto msg = parse(params, reasoning_format, full.substr(0, len), len < full.size());
                assert(msg.reasoning_content.find("<|tool_call>") == std::string::npos);
            }
        }
    }

    return 0;
}
