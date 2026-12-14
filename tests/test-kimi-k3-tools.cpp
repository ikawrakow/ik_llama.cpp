#undef NDEBUG
#include "chat.h"

#include <cassert>
#include <fstream>
#include <string>

int main() {
    std::ifstream f("models/templates/Kimi-K3.jinja");
    assert(f.good());
    std::string tmpl((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    auto tmpls = common_chat_templates_init(nullptr, tmpl);
    common_chat_tool tool{
        "get_weather", "Get weather",
        R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
    };
    common_chat_templates_inputs inputs;
    inputs.tools = { tool };
    inputs.add_generation_prompt = true;
    inputs.use_jinja = true;
    common_chat_msg user;
    user.role = "user";
    user.content = "weather in Tokyo?";
    inputs.messages = { user };

    auto params = common_chat_templates_apply(tmpls.get(), inputs);
    assert(params.format == COMMON_CHAT_FORMAT_PEG_NATIVE);
    assert(!params.parser.empty());

    const std::string out =
        "<|open|>message role=\"assistant\"<|sep|>"
        "<|open|>think<|sep|>check<|close|>think<|sep|>"
        "<|open|>response<|sep|>ok<|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        "<|open|>call tool=\"get_weather\"<|sep|>"
        "<|open|>argument key=\"city\"<|sep|>Tokyo<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        "<|open|>call tool=\"get_weather\"<|sep|>"
        "<|open|>argument key=\"city\"<|sep|>Paris<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        "<|open|>call tool=\"get_weather\"<|sep|>"
        "<|open|>json type=\"object\"<|sep|>{\"city\":\"Berlin\"}<|close|>json<|sep|>"
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|><|end_of_msg|>";

    common_chat_parser_params parser_params(params);
    parser_params.parser.load(params.parser);
    parser_params.generation_prompt.clear();
    auto msg = common_chat_parse(out, false, parser_params);
    assert(msg.tool_calls.size() == 3);
    assert(msg.tool_calls[0].name == "get_weather");
    assert(msg.tool_calls[0].arguments.find("Tokyo") != std::string::npos);
    assert(msg.tool_calls[1].arguments.find("Paris") != std::string::npos);
    assert(msg.tool_calls[2].arguments.find("Berlin") != std::string::npos);

    // The model sometimes forgets <|close|>think<|sep|><|open|>response<|sep|>.
    // The tool block must still be parsed instead of being swallowed as reasoning.
    const std::string out_missing_transition =
        "<|open|>message role=\"assistant\"<|sep|>"
        "<|open|>think<|sep|>thinkingParis<|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        "<|open|>call tool=\"get_weather\"<|sep|>"
        "<|open|>argument key=\"city\"<|sep|>Tokyo<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|><|end_of_msg|>";
    auto msg_missing = common_chat_parse(out_missing_transition, false, parser_params);
    assert(msg_missing.tool_calls.size() == 1);
    assert(msg_missing.tool_calls[0].arguments.find("Tokyo") != std::string::npos);

    // thinking=false: the prompt already opens the response channel.
    inputs.enable_thinking = false;
    auto params_no_think = common_chat_templates_apply(tmpls.get(), inputs);
    assert(params_no_think.format == COMMON_CHAT_FORMAT_PEG_NATIVE);

    common_chat_parser_params parser_no_think(params_no_think);
    parser_no_think.parser.load(params_no_think.parser);
    auto msg_no_think = common_chat_parse(
        "Paris<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>", false, parser_no_think);
    assert(msg_no_think.reasoning_content.empty());
    assert(msg_no_think.content == "Paris");
    assert(msg_no_think.tool_calls.empty());
    return 0;
}
