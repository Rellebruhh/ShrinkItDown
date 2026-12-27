#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

void check(bool condition, const std::string& description) {
    if (!condition) throw std::runtime_error(description);
}

double token_loss(const float* row, int target) {
    const float peak = *std::max_element(row, row + sid::vocab);
    double normalizer = 0.0;
    for (int i = 0; i < sid::vocab; ++i) normalizer += std::exp(static_cast<double>(row[i]) - peak);
    return std::log(normalizer) + peak - row[target];
}

void test_causality_and_loss() {
    sid::Model model({8, 2, 2, 64}, 7);
    const auto base = sid::language_example("A cat");
    const auto other = sid::language_example("A dog");
    const auto base_logits = model.logits(base.tokens);
    const auto other_logits = model.logits(other.tokens);
    check(std::equal(base_logits.begin(), base_logits.begin() + 3 * sid::vocab, other_logits.begin()),
          "a changed suffix altered prefix logits");

    const auto example = sid::tool_example("Light?", "{\"tool\":\"none\"}");
    const auto scores = model.logits(example.tokens);
    double expected = 0.0;
    for (std::size_t t = example.first_target; t < example.tokens.size(); ++t) {
        expected += token_loss(scores.data() + (t - 1) * sid::vocab, example.tokens[t]);
    }
    expected /= example.tokens.size() - example.first_target;
    check(std::abs(model.loss(example) - expected) < 1e-10,
          "causal shift or response-only loss differs from reference");
    check(example.tokens[example.first_target] == sid::tokenize("{").front(),
          "the first supervised token is not the first response character");
    check(example.tokens.back() == sid::eos, "response has no end token");
}

void test_gradients() {
    sid::Model model({8, 2, 2, 32}, 15);
    auto example = sid::language_example("Room 2 is cool.");
    example.first_target = 5;
    const double baseline = model.loss(example, true);
    check(std::isfinite(baseline), "non-finite baseline loss");
    check(std::abs(baseline - model.loss(example)) < 1e-10, "training and inference loss differ");

    std::size_t tensor = 0;
    for (auto& p : model.parameters()) {
        std::vector<std::size_t> indices(p.grad.size());
        for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
        const auto count = std::min<std::size_t>(3, indices.size());
        std::partial_sort(indices.begin(), indices.begin() + count, indices.end(),
                          [&](std::size_t a, std::size_t b) {
                              return std::abs(p.grad[a]) > std::abs(p.grad[b]);
                          });
        for (std::size_t i = 0; i < count; ++i) {
            const auto index = indices[i];
            const float original = p.value[index];
            p.value[index] = original + 0.0005f;
            const float plus_value = p.value[index];
            const double plus = model.loss(example);
            p.value[index] = original - 0.0005f;
            const double minus = model.loss(example);
            const double numeric = (plus - minus) / (plus_value - p.value[index]);
            p.value[index] = original;
            const double analytic = p.grad[index];
            check(std::isfinite(analytic) &&
                  std::abs(numeric - analytic) < 0.001 + 0.025 * std::abs(analytic),
                  "finite-difference mismatch for parameter tensor " + std::to_string(tensor)
                  + ", offset " + std::to_string(index) + ", analytic " + std::to_string(analytic)
                  + ", numeric " + std::to_string(numeric));
        }
        ++tensor;
    }
}

void test_optimizer_and_checkpoint() {
    sid::Model model({8, 1, 2, 32}, 27);
    const auto example = sid::language_example("The lamp glows.");
    const double baseline = model.loss(example);
    for (int i = 0; i < 12; ++i) model.train(example, 0.003f);
    check(model.loss(example) < baseline - 0.3, "optimizer did not reduce training loss");

    std::stringstream snapshot(std::ios::in | std::ios::out | std::ios::binary);
    model.write(snapshot);
    auto restored = sid::Model::read(snapshot);
    check(restored.updates() == model.updates(), "optimizer update count was lost");
    check(restored.logits(example.tokens) == model.logits(example.tokens),
          "checkpoint round-trip changed logits");
    check(restored.train(example, 0.001f) == model.train(example, 0.001f),
          "checkpoint round-trip changed the next training loss");
    for (std::size_t i = 0; i < model.parameters().size(); ++i) {
        const auto& expected = model.parameters()[i];
        const auto& actual = restored.parameters()[i];
        check(actual.value == expected.value && actual.first == expected.first &&
              actual.second == expected.second, "resumed Adam update did not match");
    }

    std::string bytes = snapshot.str();
    bytes.pop_back();
    std::istringstream truncated(bytes, std::ios::binary);
    try {
        sid::Model::read(truncated);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("truncated model checkpoint was accepted");
}

}  // namespace

int main() {
    try {
        test_causality_and_loss();
        test_gradients();
        test_optimizer_and_checkpoint();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
