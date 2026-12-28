#include "data.hpp"
#include "data_v2.hpp"
#include "model.hpp"
#include "sha256.hpp"

#include <cctype>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

constexpr std::size_t default_context = 96;
constexpr std::size_t default_max_new = 64;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::string normalize_text(std::string_view input) {
    std::string out;
    bool pending_space = false;
    for (unsigned char ch : input) {
        if (std::isalnum(ch)) {
            if (pending_space && !out.empty()) out.push_back(' ');
            pending_space = false;
            out.push_back(static_cast<char>(std::tolower(ch)));
        } else if (!out.empty()) {
            pending_space = true;
        }
    }
    return out;
}

void check_printable_ascii_line(std::string_view text, const std::string& label) {
    check(!text.empty(), "empty text in " + label);
    check(text.front() != ' ' && text.back() != ' ', "leading/trailing space in " + label + ": " + std::string(text));
    for (unsigned char ch : text) {
        check(ch >= 32 && ch <= 126, "non-printable ASCII in " + label);
    }
}

void check_response_schema(const sid::data_v2::TaggedToolPair& pair) {
    const auto& cat = pair.category;
    const auto& resp = pair.response;
    if (cat == "none") {
        check(resp == sid::data::none, "category/response mismatch for none: " + pair.request);
        return;
    }
    if (cat == "temperature" || cat == "humidity") {
        bool valid = false;
        for (int room : {1, 2, 3}) {
            if (resp == sid::data::sensor(cat, room)) valid = true;
        }
        check(valid, "invalid sensor response for " + cat + ": " + resp);
        return;
    }
    if (cat == "light") {
        bool valid = false;
        for (int room : {1, 2, 3}) {
            for (bool on : {true, false}) {
                if (resp == sid::data::light(room, on)) valid = true;
            }
        }
        check(valid, "invalid light response: " + resp);
        return;
    }
    throw std::runtime_error("unknown category: " + cat);
}

void test_sha256() {
    check(sid::sha256_hex("") ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty vector mismatch");
    check(sid::sha256_hex("abc") ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 abc vector mismatch");
    check(sid::sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256 two-block vector mismatch");
}

void test_pretrain_splits() {
    const auto& pt = sid::data_v2::pretrain_tagged();
    const auto& pt_dev = sid::data_v2::pretrain_dev_tagged();
    check(pt.size() >= 500, "expected >= 500 pretrain sentences, got " + std::to_string(pt.size()));
    check(pt_dev.size() >= 40, "expected >= 40 pretrain_dev sentences, got " + std::to_string(pt_dev.size()));

    std::set<std::string> train_families, dev_families;
    std::set<std::string> seen_exact, seen_norm;
    std::set<std::string> v1_lines;
    for (const auto& s : sid::data::pretrain) v1_lines.insert(normalize_text(s));
    for (const auto& s : sid::data::pretrain_dev) v1_lines.insert(normalize_text(s));

    auto inspect = [&](const std::vector<sid::data_v2::TaggedLine>& rows,
                       std::set<std::string>& families, const char* split) {
        for (const auto& row : rows) {
            check(!row.family.empty(), "empty family in " + std::string(split));
            families.insert(row.family);
            check_printable_ascii_line(row.text, split);
            check(row.text.rfind("Q: ", 0) != 0 && row.text.find("{\"tool\":") == std::string::npos,
                  "tool format leaked into " + std::string(split) + ": " + row.text);
            const auto ex = sid::language_example(row.text);
            check(ex.tokens.size() - 1 <= default_context,
                  "pretrain sentence exceeds context 96: " + row.text);
            check(seen_exact.insert(row.text).second,
                  "exact duplicate pretrain line: " + row.text);
            const std::string norm = normalize_text(row.text);
            check(seen_norm.insert(norm).second,
                  "normalized duplicate pretrain line: " + row.text);
            check(v1_lines.count(norm) == 0,
                  "v2 pretrain overlaps v1 pretrain/dev: " + row.text);
        }
    };
    inspect(pt, train_families, "pretrain");
    inspect(pt_dev, dev_families, "pretrain_dev");

    for (const auto& fam : dev_families) {
        check(train_families.count(fam) == 0,
              "pretrain template family leaked into dev: " + fam);
    }
    check(train_families.size() >= 10, "expected >= 10 pretrain families");
    check(dev_families.size() >= 4, "expected >= 4 pretrain_dev families");
}

void test_tool_splits() {
    const auto& tune = sid::data_v2::tune_tagged();
    const auto& tune_dev = sid::data_v2::tune_dev_tagged();
    check(tune.size() >= 250, "expected >= 250 tuning pairs, got " + std::to_string(tune.size()));
    check(tune_dev.size() >= 40, "expected >= 40 tune_dev pairs, got " + std::to_string(tune_dev.size()));

    std::set<std::string> train_families, dev_families;
    std::set<std::string> seen_exact, seen_norm;
    std::map<std::string, std::string> labels_by_norm;
    std::set<std::string> v1_requests;
    for (const auto& p : sid::data::tune()) v1_requests.insert(normalize_text(p.request));
    for (const auto& p : sid::data::tune_dev) v1_requests.insert(normalize_text(p.request));

    std::set<std::string> pretrain_norm;
    for (const auto& l : sid::data_v2::pretrain_tagged()) pretrain_norm.insert(normalize_text(l.text));
    for (const auto& l : sid::data_v2::pretrain_dev_tagged()) pretrain_norm.insert(normalize_text(l.text));

    auto inspect = [&](const std::vector<sid::data_v2::TaggedToolPair>& rows,
                       std::set<std::string>& families,
                       std::map<std::string, std::size_t>& cat_counts,
                       std::map<std::string, std::size_t>& resp_counts,
                       const char* split) {
        for (const auto& row : rows) {
            check(!row.family.empty(), "empty family in " + std::string(split));
            families.insert(row.family);
            check_printable_ascii_line(row.request, split);
            check_printable_ascii_line(row.response, split);
            check_response_schema(row);
            const auto ex = sid::tool_example(row.request, row.response);
            check(ex.tokens.size() - 1 <= default_context,
                  "tool pair exceeds context 96: " + row.request);
            check(row.response.size() + 1 <= default_max_new,
                  "tool response exceeds max_new: " + row.response);
            check(seen_exact.insert(row.request).second,
                  "exact duplicate tool request: " + row.request);
            const std::string norm = normalize_text(row.request);
            check(seen_norm.insert(norm).second,
                  "normalized duplicate tool request: " + row.request);
            auto [it, inserted] = labels_by_norm.emplace(norm, row.response);
            check(inserted || it->second == row.response,
                  "conflicting label for request: " + row.request);
            check(v1_requests.count(norm) == 0,
                  "v2 tool request overlaps v1 tune/tune_dev: " + row.request);
            check(pretrain_norm.count(norm) == 0,
                  "tool request leaked into pretrain/pretrain_dev: " + row.request);
            ++cat_counts[row.category];
            ++resp_counts[row.response];
        }
    };

    std::map<std::string, std::size_t> train_cats, train_resps, dev_cats, dev_resps;
    inspect(tune, train_families, train_cats, train_resps, "tune");
    inspect(tune_dev, dev_families, dev_cats, dev_resps, "tune_dev");

    for (const auto& fam : dev_families) {
        check(train_families.count(fam) == 0,
              "tool template family leaked into dev: " + fam);
    }

    // Exact 4-way balance across temperature, humidity, light, none.
    for (const char* cat : {"temperature", "humidity", "light", "none"}) {
        check(train_cats[cat] == train_cats["temperature"] && train_cats[cat] > 0,
              "unbalanced tune category: " + std::string(cat));
        check(dev_cats[cat] == dev_cats["temperature"] && dev_cats[cat] > 0,
              "unbalanced tune_dev category: " + std::string(cat));
    }

    // Exact balance across rooms 1..3 and light on/off.
    for (int room : {1, 2, 3}) {
        check(train_resps[sid::data::sensor("temperature", room)] ==
                  train_resps[sid::data::sensor("temperature", 1)],
              "unbalanced train temperature rooms");
        check(train_resps[sid::data::sensor("humidity", room)] ==
                  train_resps[sid::data::sensor("humidity", 1)],
              "unbalanced train humidity rooms");
        check(dev_resps[sid::data::sensor("temperature", room)] ==
                  dev_resps[sid::data::sensor("temperature", 1)],
              "unbalanced dev temperature rooms");
        check(dev_resps[sid::data::sensor("humidity", room)] ==
                  dev_resps[sid::data::sensor("humidity", 1)],
              "unbalanced dev humidity rooms");
        for (bool on : {true, false}) {
            check(train_resps[sid::data::light(room, on)] ==
                      train_resps[sid::data::light(1, true)],
                  "unbalanced train light room/state");
            check(dev_resps[sid::data::light(room, on)] ==
                      dev_resps[sid::data::light(1, true)],
                  "unbalanced dev light room/state");
        }
    }

    // Ensure all six negative families appear in both train and dev.
    for (const char* suffix : {"invalid_room", "other_location", "multi_or_unspecified",
                               "unsupported_device", "unsupported_param", "ambiguous_prose"}) {
        check(train_families.count(std::string("none_tr_") + suffix) == 1,
              "missing train negative family: " + std::string(suffix));
        check(dev_families.count(std::string("none_dev_") + suffix) == 1,
              "missing dev negative family: " + std::string(suffix));
    }

    std::cout << "synthetic-v2 verified: pretrain=" << sid::data_v2::pretrain_tagged().size()
              << " pretrain_dev=" << sid::data_v2::pretrain_dev_tagged().size()
              << " tune=" << tune.size() << " tune_dev=" << tune_dev.size()
              << " train_families=" << (train_families.size())
              << " dev_families=" << (dev_families.size()) << '\n';
}

}  // namespace

int main() {
    try {
        test_sha256();
        test_pretrain_splits();
        test_tool_splits();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
