#pragma once

#include "data.hpp"

#include <string>
#include <vector>

namespace sid::data_v2 {

struct TaggedLine {
    std::string family;
    std::string text;
};

struct TaggedToolPair {
    std::string family;
    std::string category;  // "temperature", "humidity", "light", or "none"
    std::string request;
    std::string response;
};

inline constexpr const char* corpus_id = "builtin-synthetic-v2";

const std::vector<TaggedLine>& pretrain_tagged();
const std::vector<TaggedLine>& pretrain_dev_tagged();
const std::vector<TaggedToolPair>& tune_tagged();
const std::vector<TaggedToolPair>& tune_dev_tagged();

std::vector<std::string> pretrain();
std::vector<std::string> pretrain_dev();
std::vector<sid::data::ToolPair> tune();
std::vector<sid::data::ToolPair> tune_dev();

}  // namespace sid::data_v2
