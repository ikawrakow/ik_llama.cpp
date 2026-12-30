// Gemma 4 tool calls: a tool call may start before the thought channel is closed, but a call quoted in a
// thought that is closed later is reasoning.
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

static bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// every streaming prefix: the reasoning and the content only grow, no tool call is reported before the
// final parse unless it comes after a closed thought, and the final parse has n_calls calls
static void check_stream(const common_chat_params & params, common_reasoning_format reasoning_format,
                         const std::string & full, size_t n_calls) {
    std::string prev_reasoning;
    std::string prev_content;
    const bool call_after_close = full.find("<channel|><|tool_call>") != std::string::npos;
    for (size_t len = 1; len <= full.size(); ++len) {
        if (len < full.size() && (static_cast<unsigned char>(full[len]) & 0xC0) == 0x80) {
            continue;
        }
        const bool partial = len < full.size();
        auto msg = parse(params, reasoning_format, full.substr(0, len), partial);
        assert(msg.reasoning_content.compare(0, prev_reasoning.size(), prev_reasoning) == 0);
        assert(msg.content.compare(0, prev_content.size(), prev_content) == 0);
        if (partial && !call_after_close) {
            assert(msg.tool_calls.empty());
        }
        if (!partial) {
            assert(msg.tool_calls.size() == n_calls);
        }
        prev_reasoning = msg.reasoning_content;
        prev_content   = msg.content;
    }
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

        // a tool call quoted inside a thought that is closed later stays reasoning, also while streaming
        {
            const std::string text = "<|channel>thought\nThinking " + paris + "<channel|>Final";
            auto msg = parse(params, reasoning_format, text, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == "Thinking " + paris);
                assert(msg.content == "Final");
            } else {
                assert(ends_with(msg.content, "Final"));
            }
            check_stream(params, reasoning_format, text, 0);
        }

        // the bare marker mentioned in a closed thought
        {
            const std::string text = "<|channel>thought\nThinking about <|tool_call> syntax<channel|>Final";
            auto msg = parse(params, reasoning_format, text, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == "Thinking about <|tool_call> syntax");
                assert(msg.content == "Final");
            }
            check_stream(params, reasoning_format, text, 0);
        }

        // a quoted call, then a real call after the thought is closed
        {
            const std::string text = "<|channel>thought\nLike " + berlin + "<channel|>" + paris;
            auto msg = parse(params, reasoning_format, text, false);
            assert(msg.tool_calls.size() == 1);
            assert(msg.tool_calls[0].arguments == R"({"city":"Paris"})");
            if (extract) {
                assert(msg.reasoning_content == "Like " + berlin);
            }
            check_stream(params, reasoning_format, text, 1);
        }

        // a call cut off inside an unclosed thought (e.g. by the token limit) is not reported as a tool call
        {
            const std::string cut = "Thinking<|tool_call>call:get_time{city:";
            auto msg = parse(params, reasoning_format, "<|channel>thought\n" + cut, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == cut);
            }
        }

        // a call mentioned in an unclosed thought that goes on (or is cut off by the token limit)
        // stays reasoning: the thought ends at a call only if nothing but calls follows it
        for (const std::string & inner : { "I could call " + paris + " but first I should check the date",
                                           "Maybe " + paris + " or " + berlin + " then compare",
                                           "Option " + paris + "\nМожно ещё" }) {
            auto msg = parse(params, reasoning_format, "<|channel>thought\n" + inner, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == inner);
            }
        }

        // a malformed call (unquoted string argument) in an unclosed thought stays reasoning
        {
            const std::string bad = "Think<|tool_call>call:get_time{city:\"Paris\"}<tool_call|>";
            auto msg = parse(params, reasoning_format, "<|channel>thought\n" + bad, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == bad);
            }
        }

        // trailing whitespace after the last call is fine
        {
            auto msg = parse(params, reasoning_format, "<|channel>thought\nThink" + paris + "\n", false);
            assert(msg.tool_calls.size() == 1);
        }

        // a call of an unknown function in an unclosed thought stays reasoning
        {
            const std::string unknown = "Thinking<|tool_call>call:unknown_fn{a:1}<tool_call|>";
            auto msg = parse(params, reasoning_format, "<|channel>thought\n" + unknown, false);
            assert(msg.tool_calls.empty());
            if (extract) {
                assert(msg.reasoning_content == unknown);
            }
        }

        // streaming of an unclosed thought + tool call: the reasoning only grows, the call comes at the end
        check_stream(params, reasoning_format, "<|channel>thought\nИщу данные " + paris, 1);
        check_stream(params, reasoning_format, "<|channel>thought\nNeed both" + paris + berlin, 2);
    }

    // tool_choice required: a quoted marker in the thought, then the real call
    for (auto reasoning_format : { COMMON_REASONING_FORMAT_DEEPSEEK, COMMON_REASONING_FORMAT_NONE }) {
        common_chat_templates_inputs inputs;
        inputs.messages         = { user };
        inputs.tools            = { time_tool };
        inputs.tool_choice      = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        inputs.reasoning_format = reasoning_format;
        inputs.enable_thinking  = true;
        const auto params = common_chat_templates_apply(tmpls.get(), inputs);
        assert(!params.grammar_lazy && !params.grammar.empty());
        const std::string call = "<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>";
        auto msg = parse(params, reasoning_format, "<|channel>thought\nThinking about <|tool_call> syntax<channel|>" + call, false);
        assert(msg.tool_calls.size() == 1);
        if (reasoning_format != COMMON_REASONING_FORMAT_NONE) {
            assert(msg.reasoning_content == "Thinking about <|tool_call> syntax");
        }
    }

    // without tools, with tool_choice none and with a response format the thought ends only at <channel|>
    for (auto reasoning_format : { COMMON_REASONING_FORMAT_DEEPSEEK, COMMON_REASONING_FORMAT_NONE }) {
        const bool extract = reasoning_format != COMMON_REASONING_FORMAT_NONE;
        for (int mode = 0; mode < 3; ++mode) {
            common_chat_templates_inputs inputs;
            inputs.messages         = { user };
            inputs.reasoning_format = reasoning_format;
            inputs.enable_thinking  = true;
            if (mode == 1) {
                inputs.tools       = { time_tool };
                inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
            }
            if (mode == 2) {
                inputs.json_schema = R"({"type":"object","properties":{"a":{"type":"number"}}})";
            }
            const auto params = common_chat_templates_apply(tmpls.get(), inputs);
            assert(params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4);

            const std::string answer = mode == 2 ? "```json\n{\"a\":2}\n```" : "Final";
            for (const std::string & inner : { std::string("Thinking about <|tool_call> syntax"),
                                               std::string("Thinking <|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>") }) {
                auto msg = parse(params, reasoning_format, "<|channel>thought\n" + inner + "<channel|>" + answer, false);
                assert(msg.tool_calls.empty());
                if (extract) {
                    assert(msg.reasoning_content == inner);
                    assert(rtrim(msg.content) == (mode == 2 ? "{\"a\":2}" : "Final"));
                }
            }
        }
    }

    return 0;
}
