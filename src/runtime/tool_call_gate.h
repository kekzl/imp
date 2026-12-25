#pragma once

#include <string>

namespace imp {

// Tool-call opener the constraint preamble gate watches for (strict tools). tokens=true also
// matches the opener as a single vocab token; false = char prefix only (dynamic <function=NAME>).
// Default = ChatML. The server fills it from its tool-call dialect registry.
struct ToolCallGate {
    std::string open = "<tool_call>";
    bool tokens = true;
};

}  // namespace imp
