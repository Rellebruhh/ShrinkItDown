#ifndef SHRINKITDOWN_BASELINE_PARSER_HPP
#define SHRINKITDOWN_BASELINE_PARSER_HPP

#include <string>
#include <string_view>

namespace sid::baseline {

enum class Tool {
    None,
    Temperature,
    Humidity,
    Light,
};

struct ToolCall {
    Tool tool = Tool::None;
    int room = 0;
    bool on = false;

    bool operator==(const ToolCall& other) const {
        return tool == other.tool && room == other.room && on == other.on;
    }
    bool operator!=(const ToolCall& other) const {
        return !(*this == other);
    }
};

// Parse one single-step English request into a room-tool call.
// Ambiguous, negated, incomplete, or unsupported inputs return Tool::None.
ToolCall parse_request(std::string_view input);

// Serialize a ToolCall as one strict JSON object matching evaluation/README.md.
std::string to_json(const ToolCall& call);

// Parse one request line and return its strict JSON line (without trailing newline).
std::string handle_line(std::string_view line);

}  // namespace sid::baseline

#endif  // SHRINKITDOWN_BASELINE_PARSER_HPP
