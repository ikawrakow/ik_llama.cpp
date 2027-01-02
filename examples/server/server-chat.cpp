#include "server-chat.h"
#include "server-common.h"

#include <cctype>
#include <sstream>
#include <string_view>

json server_chat_convert_responses_to_chatcmpl(const json& response_body) {
    if (!response_body.contains("input")) {
        throw std::runtime_error("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::runtime_error("ik_llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    std::vector<json> chatcmpl_messages;

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    }
    else if (input_value.is_array()) {
        static auto exists_and_is_array = [](const json& j, const char* key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json& j, const char* key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            if (exists_and_is_string(item, "content")) {
                item["content"] = json::array({
                    json{
                        {"text", item.at("content")},
                        {"type", "input_text"},
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" || item.at("role") == "system" || item.at("role") == "developer")
            ) {
                std::vector<json> chatcmpl_content;

                for (const json& input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::runtime_error("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    }
                    else if (type == "input_image") {
                        if (!input_item.contains("image_url")) {
                            throw std::runtime_error("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json{
                                {"url", input_item.at("image_url")},
                            }},
                            {"type", "image_url"},
                        });
                    }
                    else if (type == "input_file") {
                        throw std::runtime_error("'input_file' is not supported by ik_llama.cpp at this moment");
                    }
                    else {
                        throw std::runtime_error("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            }
            else if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                std::vector<json> chatcmpl_content;

                for (const auto& output_text : item.at("content")) {
                    const std::string type = json_value(output_text, "type", std::string());
                    if (type != "output_text") {
                        throw std::runtime_error("'type' must be 'output_text'");
                    }
                    if (!exists_and_is_string(output_text, "text")) {
                        throw std::runtime_error("'Output text' requires 'text'");
                    }
                    chatcmpl_content.push_back({
                        {"text", output_text.at("text")},
                        {"type", "text"},
                    });
                }

                item.erase("status");
                item.erase("type");
                item["content"] = chatcmpl_content;
                chatcmpl_messages.push_back(item);
            }
            else if (exists_and_is_string(item, "arguments") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call"
            ) {
                json msg = json{
                    {"role", "assistant"},
                    {"tool_calls", json::array({json{
                        {"function", json{
                            {"arguments", item.at("arguments")},
                            {"name",      item.at("name")},
                        }},
                        {"id",   item.at("call_id")},
                        {"type", "function"},
                    }})},
                };

                if (!chatcmpl_messages.empty() && chatcmpl_messages.back().contains("reasoning_content")) {
                    msg["reasoning_content"] = chatcmpl_messages.back().at("reasoning_content");
                    chatcmpl_messages.pop_back();
                }
                chatcmpl_messages.push_back(msg);
            }
            else if (exists_and_is_string(item, "call_id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call_output"
            ) {
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json{
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
                else {
                    json chatcmpl_outputs = item.at("output");
                    for (json& chatcmpl_output : chatcmpl_outputs) {
                        const std::string type = json_value(chatcmpl_output, "type", std::string());
                        if (type != "input_text" && type != "input_image") {
                            throw std::runtime_error("Output of tool call should be 'Input text' or 'Input image'");
                        }
                        if (type == "input_text") {
                            chatcmpl_output["type"] = "text";
                        }
                        else {
                            if (!chatcmpl_output.contains("image_url")) {
                                throw std::runtime_error("'image_url' is required");
                            }
                            chatcmpl_output = json{
                                {"image_url", json{{"url", chatcmpl_output.at("image_url")}}},
                                {"type",      "image_url"},
                            };
                        }
                    }
                    chatcmpl_messages.push_back(json{
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            }
            else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                if (!exists_and_is_array(item, "content")) {
                    throw std::runtime_error("item['content'] is not an array");
                }
                if (item.at("content").empty()) {
                    throw std::runtime_error("item['content'] is empty");
                }
                if (!exists_and_is_string(item.at("content")[0], "text")) {
                    throw std::runtime_error("item['content']['text'] is not a string");
                }

                chatcmpl_messages.push_back(json{
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"reasoning_content", item.at("content")[0].at("text")},
                });
            }
            else {
                throw std::runtime_error("Cannot determine type of 'item'");
            }
        }
    }
    else {
        throw std::runtime_error("'input' must be a string or array of objects");
    }

    chatcmpl_messages.erase(std::remove_if(
        chatcmpl_messages.begin(),
        chatcmpl_messages.end(),
        [](const json& x) {
            return x.contains("role") &&
                x.at("role") == "assistant" &&
                x.contains("content") &&
                x.at("content") == json::array() &&
                x.contains("reasoning_content");
        }),
        chatcmpl_messages.end());

    chatcmpl_body["messages"] = chatcmpl_messages;

    if (response_body.contains("tools")) {
        if (!response_body.at("tools").is_array()) {
            throw std::runtime_error("'tools' must be an array of objects");
        }
        std::vector<json> chatcmpl_tools;
        for (json resp_tool : response_body.at("tools")) {
            json chatcmpl_tool;

            const std::string tool_type = json_value(resp_tool, "type", std::string());

            // Chat Completions only supports function tools. Responses built-ins
            // such as web_search, image_generation, and namespace are ignored.
            if (tool_type != "function") {
                continue;
            }
            resp_tool.erase("type");
            chatcmpl_tool["type"] = "function";

            if (!resp_tool.contains("strict")) {
                resp_tool["strict"] = true;
            }
            chatcmpl_tool["function"] = resp_tool;
            chatcmpl_tools.push_back(chatcmpl_tool);
        }
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    chatcmpl_body.erase("reasoning");
    chatcmpl_body.erase("store");
    chatcmpl_body.erase("include");
    chatcmpl_body.erase("prompt_cache_key");
    chatcmpl_body.erase("client_metadata");
    chatcmpl_body.erase("background");
    chatcmpl_body.erase("max_tool_calls");
    chatcmpl_body.erase("metadata");

    return chatcmpl_body;
}

struct anthropic_local_command_scan {
    std::string text;
    int thinking = 0; // 1 = off, -1 = on, 0 = not mentioned
    bool stripped = false;
};

static std::string anthropic_trim_ws(std::string_view s) {
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    const size_t last = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(first, last - first + 1));
}

static int anthropic_parse_thinking_arg(std::string_view args) {
    int thinking = 0;
    size_t pos = 0;
    while (pos < args.size()) {
        while (pos < args.size() && std::isspace(static_cast<unsigned char>(args[pos]))) {
            ++pos;
        }
        if (pos >= args.size()) {
            break;
        }
        const size_t start = pos;
        while (pos < args.size() && !std::isspace(static_cast<unsigned char>(args[pos])) && args[pos] != '=') {
            ++pos;
        }
        const std::string_view key = args.substr(start, pos - start);
        while (pos < args.size() && std::isspace(static_cast<unsigned char>(args[pos]))) {
            ++pos;
        }
        if (pos < args.size() && args[pos] == '=') {
            ++pos;
            while (pos < args.size() && std::isspace(static_cast<unsigned char>(args[pos]))) {
                ++pos;
            }
            const size_t vstart = pos;
            while (pos < args.size() && !std::isspace(static_cast<unsigned char>(args[pos]))) {
                ++pos;
            }
            const std::string_view val = args.substr(vstart, pos - vstart);
            if (key == "thinking") {
                if (val == "false") thinking = 1;
                else if (val == "true") thinking = -1;
            }
        }
    }
    return thinking;
}

// Claude Code's /config thinking=false is conversation text, not an API field:
// <command-name>/config</command-name>, <command-args>thinking=false</command-args>,
// and <local-command-stdout>Set Thinking mode to false</local-command-stdout>.
// Strip those blocks and return the last recognised thinking setting.
static anthropic_local_command_scan scan_anthropic_local_commands(const std::string & text) {
    struct tag_desc { std::string_view open; std::string_view close; };
    static constexpr tag_desc tags[] = {
        { "<command-name>", "</command-name>" },
        { "<command-message>", "</command-message>" },
        { "<command-args>", "</command-args>" },
        { "<local-command-stdout>", "</local-command-stdout>" },
    };
    anthropic_local_command_scan res;
    res.text = text;

    std::string cleaned;
    cleaned.reserve(text.size());
    int thinking = 0;
    bool pending_config = false;
    bool stripped = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best = std::string::npos;
        int best_i = -1;
        for (int i = 0; i < 4; ++i) {
            const size_t p = text.find(tags[i].open, pos);
            if (p != std::string::npos && (best == std::string::npos || p < best)) {
                best = p;
                best_i = i;
            }
        }
        if (best == std::string::npos) {
            cleaned.append(text, pos, std::string::npos);
            break;
        }
        const size_t open_end = best + tags[best_i].open.size();
        const size_t close_start = text.find(tags[best_i].close, open_end);
        if (close_start == std::string::npos) {
            // Malformed/unclosed tag: leave the rest untouched.
            cleaned.append(text, pos, std::string::npos);
            break;
        }
        cleaned.append(text, pos, best - pos);
        const std::string_view inner = std::string_view(text).substr(open_end, close_start - open_end);

        if (best_i == 0) {
            pending_config = anthropic_trim_ws(inner) == "/config";
        } else if (best_i == 2) {
            if (pending_config) {
                const int t = anthropic_parse_thinking_arg(inner);
                if (t != 0) {
                    thinking = t;
                }
                pending_config = false;
            }
        } else if (best_i == 3) {
            const std::string stdout_text = anthropic_trim_ws(inner);
            const size_t p_false = stdout_text.rfind("Set Thinking mode to false");
            const size_t p_true  = stdout_text.rfind("Set Thinking mode to true");
            if (p_false != std::string::npos || p_true != std::string::npos) {
                thinking = (p_true != std::string::npos &&
                        (p_false == std::string::npos || p_true > p_false)) ? -1 : 1;
            }
        }
        stripped = true;
        pos = close_start + tags[best_i].close.size();
    }

    res.stripped = stripped;
    res.thinking = thinking;
    if (stripped) {
        res.text = anthropic_trim_ws(cleaned);
    }
    return res;
}

// Returns 1 = thinking off, -1 = thinking on, 0 = not mentioned.
static int clean_anthropic_local_commands(json & oai_messages) {
    int thinking = 0;
    std::vector<json> cleaned_messages;
    cleaned_messages.reserve(oai_messages.size());
    for (auto & m : oai_messages) {
        if (!m.is_object() || json_value(m, "role", std::string()) != "user") {
            cleaned_messages.push_back(std::move(m));
            continue;
        }
        bool message_changed = false;
        auto handle_text = [&](std::string & t) {
            const anthropic_local_command_scan scan = scan_anthropic_local_commands(t);
            if (scan.thinking != 0) {
                thinking = scan.thinking;
            }
            if (scan.stripped) {
                t = scan.text;
                message_changed = true;
            }
        };
        if (m.contains("content") && m.at("content").is_string()) {
            std::string t = m.at("content").get<std::string>();
            handle_text(t);
            if (message_changed) {
                m["content"] = std::move(t);
            }
        } else if (m.contains("content") && m.at("content").is_array()) {
            json content = json::array();
            for (auto & b : m.at("content")) {
                bool drop_block = false;
                if (b.is_object() && b.contains("text") && b.at("text").is_string()) {
                    std::string t = b.at("text").get<std::string>();
                    const anthropic_local_command_scan scan = scan_anthropic_local_commands(t);
                    if (scan.thinking != 0) {
                        thinking = scan.thinking;
                    }
                    if (scan.stripped) {
                        message_changed = true;
                        if (scan.text.empty()) {
                            drop_block = true;
                        } else {
                            b["text"] = scan.text;
                        }
                    }
                }
                if (!drop_block) {
                    content.push_back(std::move(b));
                }
            }
            m["content"] = std::move(content);
        }
        if (message_changed) {
            // Drop a user message that consisted only of local command blocks.
            if (m.at("content").is_string() && m.at("content").get<std::string>().empty()) {
                continue;
            }
            if (m.at("content").is_array() && m.at("content").empty()) {
                continue;
            }
        }
        cleaned_messages.push_back(std::move(m));
    }
    oai_messages = std::move(cleaned_messages);
    return thinking;
}

json server_chat_convert_anthropic_to_oai(const json & body) {
    json oai_body;

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    if (!system_param.is_null()) {
        std::string system_content;

        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    std::string content_block = json_value(block, "text", std::string());
                    if (!string_starts_with(content_block, "x-anthropic-")) {
                        system_content += content_block;
                    }
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
            });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back(block);
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                            });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                            });
                    }
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                        });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    std::string result_text;
                    if (result_content.is_string()) {
                        result_text = result_content.get<std::string>();
                    } else if (result_content.is_array()) {
                        for (const auto & c : result_content) {
                            if (json_value(c, "type", std::string()) == "text") {
                                result_text += json_value(c, "text", std::string());
                            }
                        }
                    }

                    tool_results.push_back({
                        {"role", "tool"},
                        {"tool_call_id", tool_use_id},
                        {"content", result_text}
                        });
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = { {"role", role} };
                if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    // Claude Code's /config thinking=false is conversation text, not an API
    // field, so the request itself still says thinking "adaptive".  Read the
    // latest such command and drop the command blocks from user messages so
    // the model does not see local noise.
    const int thinking_cmd = clean_anthropic_local_commands(oai_messages);
    oai_body["messages"] = oai_messages;

    // Convert tools
    if (body.contains("tools")) {
        const json & tools = body.at("tools");
        if (tools.is_array()) {
            json oai_tools = json::array();
            for (const auto & tool : tools) {
                oai_tools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", json_value(tool, "name", std::string())},
                        {"description", json_value(tool, "description", std::string())},
                        {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                    }}
                    });
            }
            oai_body["tools"] = oai_tools;
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "any" || type == "tool") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : { "temperature", "top_p", "top_k", "stream", "model", "lora" }) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Pass through reasoning controls from the Anthropic dialect.
    if (body.contains("chat_template_kwargs")) {
        const json & kwargs = body.at("chat_template_kwargs");
        if (kwargs.is_object()) {
            oai_body["chat_template_kwargs"] = kwargs;
        } else if (!kwargs.is_null()) {
            throw std::runtime_error("'chat_template_kwargs' must be an object");
        }
    }
    if (body.contains("reasoning_effort")) {
        oai_body["reasoning_effort"] = body.at("reasoning_effort");
    }

    // Handle Anthropic-specific thinking param
    if (body.contains("thinking")) {
        json thinking = json_value(body, "thinking", json::object());
        std::string thinking_type = json_value(thinking, "type", std::string());
        if (thinking_type == "enabled") {
            int budget_tokens = json_value(thinking, "budget_tokens", 10000);
            oai_body["thinking_budget_tokens"] = budget_tokens;
            oai_body["chat_template_kwargs"]["enable_thinking"] = true;
        } else if (thinking_type == "adaptive") {
            // Let the model decide its own thinking budget.
            oai_body["chat_template_kwargs"]["enable_thinking"] = true;
        } else if (thinking_type == "disabled") {
            oai_body["chat_template_kwargs"]["enable_thinking"] = false;
        }
    }

    // Handle Anthropic-specific output_config param
    if (body.contains("output_config")) {
        json output_config = json_value(body, "output_config", json::object());
        std::string effort = json_value(output_config, "effort", std::string());
        if (!effort.empty()) {
            oai_body["reasoning_effort"] = effort;
        }
    }

    // The slash command in the user message text wins over the API field:
    // Claude Code sends thinking "adaptive" even after /config thinking=false.
    if (thinking_cmd != 0) {
        oai_body["chat_template_kwargs"]["enable_thinking"] = thinking_cmd > 0 ? false : true;
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    return oai_body;
}
   

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const std::map<std::string, raw_buffer> & in_files,
        std::vector<raw_buffer> & out_files) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt = json_value(inp_body, "prompt", std::string());
    std::string language = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    if (prompt.empty()) {
        prompt = "Transcribe audio to text";
    }
    if (!language.empty()) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    prompt += get_media_marker();

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = json::array({
        {
            {"role", "user"},
            {"content", prompt},
        },
    });

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}
