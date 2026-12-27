#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <list>
#include <limits>
#include <stdexcept>

namespace sid {
namespace {

struct Tensor {
    Tensor(int rows, int cols, bool track) : rows(rows), cols(cols),
        value(static_cast<std::size_t>(rows) * cols),
        grad(track ? value.size() : 0) {}
    int rows, cols;
    std::vector<float> value, grad;
};

class Graph {
public:
    explicit Graph(bool backward) : backward_(backward) {}

    Tensor& embed(Parameter& token, Parameter& position, const std::vector<int>& ids) {
        auto& y = make(static_cast<int>(ids.size()), token.cols);
        for (int t = 0; t < y.rows; ++t) {
            for (int j = 0; j < y.cols; ++j) {
                y.value[t * y.cols + j] = token.value[ids[t] * y.cols + j]
                    + position.value[t * y.cols + j];
            }
        }
        record([&y, &token, &position, &ids] {
            for (int t = 0; t < y.rows; ++t) {
                for (int j = 0; j < y.cols; ++j) {
                    const float g = y.grad[t * y.cols + j];
                    token.grad[ids[t] * y.cols + j] += g;
                    position.grad[t * y.cols + j] += g;
                }
            }
        });
        return y;
    }

    Tensor& linear(Tensor& x, Parameter& w) {
        auto& y = make(x.rows, w.cols);
        for (int t = 0; t < x.rows; ++t) {
            float* output = y.value.data() + t * y.cols;
            for (int i = 0; i < x.cols; ++i) {
                const float input = x.value[t * x.cols + i];
                const float* weights = w.value.data() + i * w.cols;
                for (int j = 0; j < w.cols; ++j) {
                    output[j] += input * weights[j];
                }
            }
        }
        record([&x, &w, &y] {
            for (int t = 0; t < x.rows; ++t) {
                const float* output_grad = y.grad.data() + t * y.cols;
                for (int i = 0; i < x.cols; ++i) {
                    const float input = x.value[t * x.cols + i];
                    const float* weights = w.value.data() + i * w.cols;
                    float* weight_grad = w.grad.data() + i * w.cols;
                    float input_grad = 0.0f;
                    for (int j = 0; j < w.cols; ++j) {
                        input_grad += weights[j] * output_grad[j];
                        weight_grad[j] += input * output_grad[j];
                    }
                    x.grad[t * x.cols + i] += input_grad;
                }
            }
        });
        return y;
    }

    Tensor& add(Tensor& a, Tensor& b) {
        auto& y = make(a.rows, a.cols);
        for (std::size_t i = 0; i < y.value.size(); ++i) {
            y.value[i] = a.value[i] + b.value[i];
        }
        record([&a, &b, &y] {
            for (std::size_t i = 0; i < y.grad.size(); ++i) {
                a.grad[i] += y.grad[i];
                b.grad[i] += y.grad[i];
            }
        });
        return y;
    }

    Tensor& relu(Tensor& x) {
        auto& y = make(x.rows, x.cols);
        for (std::size_t i = 0; i < y.value.size(); ++i) {
            y.value[i] = std::max(x.value[i], 0.0f);
        }
        record([&x, &y] {
            for (std::size_t i = 0; i < y.grad.size(); ++i) {
                if (x.value[i] > 0.0f) x.grad[i] += y.grad[i];
            }
        });
        return y;
    }

    Tensor& norm(Tensor& x, Parameter& gain, Parameter& bias) {
        auto& y = make(x.rows, x.cols);
        auto& unit = make(x.rows, x.cols);
        auto& inverse = make(x.rows, 1);
        for (int t = 0; t < x.rows; ++t) {
            const int offset = t * x.cols;
            float mean = 0.0f;
            for (int j = 0; j < x.cols; ++j) mean += x.value[offset + j];
            mean /= x.cols;
            float variance = 0.0f;
            for (int j = 0; j < x.cols; ++j) {
                const float centered = x.value[offset + j] - mean;
                variance += centered * centered;
            }
            inverse.value[t] = 1.0f / std::sqrt(variance / x.cols + 1e-5f);
            for (int j = 0; j < x.cols; ++j) {
                unit.value[offset + j] = (x.value[offset + j] - mean) * inverse.value[t];
                y.value[offset + j] = unit.value[offset + j] * gain.value[j] + bias.value[j];
            }
        }
        record([&x, &y, &unit, &inverse, &gain, &bias] {
            for (int t = 0; t < x.rows; ++t) {
                const int offset = t * x.cols;
                float mean = 0.0f, projection = 0.0f;
                for (int j = 0; j < x.cols; ++j) {
                    const float grad = y.grad[offset + j];
                    const float normalized = unit.value[offset + j];
                    gain.grad[j] += grad * normalized;
                    bias.grad[j] += grad;
                    mean += grad * gain.value[j];
                    projection += grad * gain.value[j] * normalized;
                }
                mean /= x.cols;
                projection /= x.cols;
                for (int j = 0; j < x.cols; ++j) {
                    x.grad[offset + j] += inverse.value[t] *
                        (y.grad[offset + j] * gain.value[j] - mean -
                         unit.value[offset + j] * projection);
                }
            }
        });
        return y;
    }

    Tensor& attend(Tensor& qkv, int heads) {
        const int width = qkv.cols / 3;
        const int depth = width / heads;
        const int length = qkv.rows;
        const float scale = 1.0f / std::sqrt(static_cast<float>(depth));
        auto& y = make(length, width);
        auto& p = make(heads * length, length);
        for (int h = 0; h < heads; ++h) {
            const int start = h * depth;
            for (int t = 0; t < length; ++t) {
                const float* query = qkv.value.data() + t * qkv.cols + start;
                float* probs = p.value.data() + (h * length + t) * length;
                float largest = -std::numeric_limits<float>::infinity();
                for (int s = 0; s <= t; ++s) {
                    const float* key = qkv.value.data() + s * qkv.cols + width + start;
                    float score = 0.0f;
                    for (int j = 0; j < depth; ++j) score += query[j] * key[j];
                    probs[s] = score * scale;
                    largest = std::max(largest, probs[s]);
                }
                float sum = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    probs[s] = std::exp(probs[s] - largest);
                    sum += probs[s];
                }
                float* output = y.value.data() + t * width + start;
                for (int s = 0; s <= t; ++s) {
                    probs[s] /= sum;
                    const float* value = qkv.value.data() + s * qkv.cols + 2 * width + start;
                    for (int j = 0; j < depth; ++j) output[j] += probs[s] * value[j];
                }
            }
        }
        record([&qkv, &y, &p, heads, width, depth, length, scale] {
            std::vector<float> prob_grad(length);
            for (int h = 0; h < heads; ++h) {
                const int start = h * depth;
                for (int t = 0; t < length; ++t) {
                    const int query_offset = t * qkv.cols + start;
                    const float* probs = p.value.data() + (h * length + t) * length;
                    const float* output_grad = y.grad.data() + t * width + start;
                    float projection = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        const int value_offset = s * qkv.cols + 2 * width + start;
                        float grad = 0.0f;
                        for (int j = 0; j < depth; ++j) {
                            grad += output_grad[j] * qkv.value[value_offset + j];
                            qkv.grad[value_offset + j] += probs[s] * output_grad[j];
                        }
                        prob_grad[s] = grad;
                        projection += probs[s] * grad;
                    }
                    for (int s = 0; s <= t; ++s) {
                        const int key_offset = s * qkv.cols + width + start;
                        const float grad = scale * probs[s] * (prob_grad[s] - projection);
                        for (int j = 0; j < depth; ++j) {
                            qkv.grad[query_offset + j] += grad * qkv.value[key_offset + j];
                            qkv.grad[key_offset + j] += grad * qkv.value[query_offset + j];
                        }
                    }
                }
            }
        });
        return y;
    }

    void backward() {
        for (auto it = tape_.rbegin(); it != tape_.rend(); ++it) (*it)();
    }

private:
    Tensor& make(int rows, int cols) {
        return tensors_.emplace_back(rows, cols, backward_);
    }
    template <class Operation>
    void record(Operation operation) {
        if (backward_) tape_.emplace_back(operation);
    }

    bool backward_;
    std::list<Tensor> tensors_;
    std::vector<std::function<void()>> tape_;
};

Tensor& forward(Graph& graph, std::vector<Parameter>& p, Shape shape,
                const std::vector<int>& tokens) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(shape.context) ||
        std::any_of(tokens.begin(), tokens.end(), [](int token) { return token < 0 || token >= vocab; })) {
        throw std::invalid_argument("invalid input tokens or context length");
    }
    auto* x = &graph.embed(p[0], p[1], tokens);
    std::size_t index = 2;
    for (int layer = 0; layer < shape.layers; ++layer, index += 8) {
        auto& a = graph.norm(*x, p[index], p[index + 1]);
        auto& qkv = graph.linear(a, p[index + 2]);
        auto& attention = graph.attend(qkv, shape.heads);
        auto& projected = graph.linear(attention, p[index + 3]);
        auto& residual = graph.add(*x, projected);
        auto& b = graph.norm(residual, p[index + 4], p[index + 5]);
        auto& hidden = graph.relu(graph.linear(b, p[index + 6]));
        x = &graph.add(residual, graph.linear(hidden, p[index + 7]));
    }
    return graph.linear(graph.norm(*x, p[index], p[index + 1]), p[index + 2]);
}

}  // namespace

Parameter::Parameter(int rows, int cols) : rows(rows), cols(cols),
    value(static_cast<std::size_t>(rows) * cols), grad(value.size()),
    first(value.size()), second(value.size()) {}

std::vector<int> tokenize(const std::string& text) {
    std::vector<int> tokens;
    tokens.reserve(text.size());
    for (unsigned char c : text) {
        if (c < 32 || c > 126) throw std::invalid_argument("input must be printable ASCII");
        tokens.push_back(c - 32 + 2);
    }
    return tokens;
}

Example language_example(const std::string& text) {
    auto tokens = tokenize(text);
    tokens.insert(tokens.begin(), bos);
    tokens.push_back(eos);
    return {std::move(tokens), 1};
}

std::string prompt(const std::string& request) {
    return "Q: " + request + " A: ";
}

Example tool_example(const std::string& request, const std::string& response) {
    auto example = language_example(prompt(request) + response);
    example.first_target = 1 + prompt(request).size();
    return example;
}

Model::Model(Shape shape, std::uint32_t seed) : shape_(shape) {
    const int width = shape.width, layers = shape.layers;
    const int heads = shape.heads, context = shape.context;
    if (width < 4 || width > 512 || layers < 1 || layers > 8 ||
        heads < 1 || heads > 16 || width % heads != 0 || context < 2 || context > 512) {
        throw std::invalid_argument("unsupported Transformer shape");
    }
    std::mt19937 rng(seed);
    auto matrix = [&](int rows, int cols, float limit) {
        auto& param = parameters_.emplace_back(rows, cols);
        std::uniform_real_distribution<float> distribution(-limit, limit);
        for (float& value : param.value) value = distribution(rng);
    };
    auto norm = [&] {
        auto& gain = parameters_.emplace_back(1, width);
        std::fill(gain.value.begin(), gain.value.end(), 1.0f);
        parameters_.emplace_back(1, width);
    };
    auto weight = [&](int rows, int cols) {
        matrix(rows, cols, std::sqrt(6.0f / (rows + cols)));
    };

    matrix(vocab, width, 0.1f);
    matrix(context, width, 0.1f);
    for (int layer = 0; layer < layers; ++layer) {
        norm();
        weight(width, 3 * width);
        weight(width, width);
        norm();
        weight(width, 4 * width);
        weight(4 * width, width);
    }
    norm();
    weight(width, vocab);
}

std::size_t Model::parameter_count() const {
    std::size_t count = 0;
    for (const auto& param : parameters_) count += param.value.size();
    return count;
}

std::vector<float> Model::logits(const std::vector<int>& tokens) {
    Graph graph(false);
    return std::move(forward(graph, parameters_, shape_, tokens).value);
}

double Model::loss(const Example& example, bool backward) {
    const auto& tokens = example.tokens;
    if (tokens.size() < 2 || example.first_target == 0 || example.first_target >= tokens.size() ||
        tokens.back() < 0 || tokens.back() >= vocab) {
        throw std::invalid_argument("invalid next-token example");
    }
    if (backward) {
        for (auto& p : parameters_) std::fill(p.grad.begin(), p.grad.end(), 0.0f);
    }
    const std::vector<int> inputs(tokens.begin(), tokens.end() - 1);
    Graph graph(backward);
    auto& output = forward(graph, parameters_, shape_, inputs);
    const auto count = tokens.size() - example.first_target;
    double total = 0.0;
    for (std::size_t t = example.first_target; t < tokens.size(); ++t) {
        const auto offset = (t - 1) * vocab;
        const float* row = output.value.data() + offset;
        const float largest = *std::max_element(row, row + vocab);
        double sum = 0.0;
        for (int j = 0; j < vocab; ++j) sum += std::exp(static_cast<double>(row[j]) - largest);
        total += std::log(sum) + largest - row[tokens[t]];
        if (backward) {
            for (int j = 0; j < vocab; ++j) {
                const double target = j == tokens[t] ? 1.0 : 0.0;
                output.grad[offset + j] = static_cast<float>(
                    (std::exp(static_cast<double>(row[j]) - largest) / sum - target) / count);
            }
        }
    }
    if (backward) graph.backward();
    return total / count;
}

double Model::train(const Example& example, float rate) {
    const double result = loss(example, true);
    double squares = 0.0;
    for (const auto& p : parameters_) {
        for (float grad : p.grad) squares += static_cast<double>(grad) * grad;
    }
    if (!std::isfinite(result) || !std::isfinite(squares)) {
        throw std::runtime_error("non-finite loss or gradient");
    }
    const float clip = static_cast<float>(1.0 / std::max(1.0, std::sqrt(squares)));
    constexpr float beta1 = 0.9f, beta2 = 0.999f;
    ++updates_;
    const float correct1 = static_cast<float>(1.0 - std::pow(beta1, updates_));
    const float correct2 = static_cast<float>(1.0 - std::pow(beta2, updates_));
    for (auto& p : parameters_) {
        for (std::size_t i = 0; i < p.value.size(); ++i) {
            const float g = p.grad[i] * clip;
            p.first[i] = beta1 * p.first[i] + (1.0f - beta1) * g;
            p.second[i] = beta2 * p.second[i] + (1.0f - beta2) * g * g;
            p.value[i] -= rate * (p.first[i] / correct1) /
                (std::sqrt(p.second[i] / correct2) + 1e-8f);
        }
    }
    return result;
}

std::string Model::generate(const std::string& request, int max_new) {
    auto input = tokenize(prompt(request));
    input.insert(input.begin(), bos);
    if (input.size() > static_cast<std::size_t>(shape_.context)) {
        throw std::invalid_argument("request exceeds checkpoint context");
    }
    std::string response;
    for (int i = 0; i < max_new && input.size() <= static_cast<std::size_t>(shape_.context); ++i) {
        const auto output = logits(input);
        const auto row = output.end() - vocab;
        const auto best = std::max_element(row + eos, output.end());
        const int token = static_cast<int>(best - row);
        if (token == eos) break;
        response.push_back(static_cast<char>(token - 2 + 32));
        input.push_back(token);
    }
    return response;
}

void write_bytes(std::ostream& out, const char* bytes, std::size_t count) {
    if (!out.write(bytes, static_cast<std::streamsize>(count))) {
        throw std::runtime_error("checkpoint write failed");
    }
}

void read_bytes(std::istream& in, char* bytes, std::size_t count) {
    if (!in.read(bytes, static_cast<std::streamsize>(count))) {
        throw std::runtime_error("truncated checkpoint");
    }
}

void Model::write(std::ostream& out) const {
    write_bytes(out, "SIDM0001", 8);
    for (int field : {shape_.width, shape_.layers, shape_.heads, shape_.context, updates_}) {
        write_scalar(out, static_cast<std::int32_t>(field));
    }
    for (const auto& p : parameters_) {
        for (const auto* array : {&p.value, &p.first, &p.second}) {
            write_bytes(out, reinterpret_cast<const char*>(array->data()), array->size() * sizeof(float));
        }
    }
}

Model Model::read(std::istream& in) {
    char magic[8];
    read_bytes(in, magic, sizeof(magic));
    if (std::string(magic, sizeof(magic)) != "SIDM0001") {
        throw std::runtime_error("unrecognized model checkpoint");
    }
    const Shape shape{
        read_scalar<std::int32_t>(in), read_scalar<std::int32_t>(in),
        read_scalar<std::int32_t>(in), read_scalar<std::int32_t>(in)
    };
    Model model(shape, 0);
    model.updates_ = read_scalar<std::int32_t>(in);
    if (model.updates_ < 0 || model.updates_ > 20000000) {
        throw std::runtime_error("invalid optimizer update count");
    }
    for (auto& p : model.parameters_) {
        for (auto* array : {&p.value, &p.first, &p.second}) {
            read_bytes(in, reinterpret_cast<char*>(array->data()), array->size() * sizeof(float));
            if (!std::all_of(array->begin(), array->end(), [](float value) { return std::isfinite(value); })) {
                throw std::runtime_error("non-finite checkpoint parameter or optimizer state");
            }
        }
        if (std::any_of(p.second.begin(), p.second.end(), [](float value) { return value < 0.0f; })) {
            throw std::runtime_error("invalid optimizer second moment");
        }
    }
    return model;
}

}  // namespace sid
