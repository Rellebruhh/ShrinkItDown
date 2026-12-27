#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <random>
#include <string>
#include <vector>

namespace sid {

constexpr int bos = 0;
constexpr int eos = 1;
constexpr int vocab = 97;  // BOS, EOS, then the 95 printable ASCII characters

struct Shape {
    int width = 32;
    int layers = 2;
    int heads = 4;
    int context = 96;
};

struct Example {
    std::vector<int> tokens;
    std::size_t first_target;
};

std::vector<int> tokenize(const std::string& text);
Example language_example(const std::string& text);
Example tool_example(const std::string& request, const std::string& response);
std::string prompt(const std::string& request);

struct Parameter {
    Parameter(int rows, int cols);
    int rows, cols;
    std::vector<float> value, grad, first, second;
};

class Model {
public:
    Model(Shape shape, std::uint32_t seed);
    Shape shape() const { return shape_; }
    std::vector<Parameter>& parameters() { return parameters_; }
    const std::vector<Parameter>& parameters() const { return parameters_; }
    int updates() const { return updates_; }
    std::size_t parameter_count() const;

    std::vector<float> logits(const std::vector<int>& tokens);
    double loss(const Example& example, bool backward = false);
    double train(const Example& example, float learning_rate);
    std::string generate(const std::string& request, int max_new = 64);

    void write(std::ostream& out) const;
    static Model read(std::istream& in);

private:
    Shape shape_;
    std::vector<Parameter> parameters_;
    int updates_ = 0;
};

template <class T>
void write_scalar(std::ostream& out, T value);
template <class T>
T read_scalar(std::istream& in);
void write_bytes(std::ostream& out, const char* bytes, std::size_t count);
void read_bytes(std::istream& in, char* bytes, std::size_t count);

}  // namespace sid

#include <istream>
#include <ostream>

template <class T>
void sid::write_scalar(std::ostream& out, T value) {
    write_bytes(out, reinterpret_cast<const char*>(&value), sizeof(value));
}

template <class T>
T sid::read_scalar(std::istream& in) {
    T value{};
    read_bytes(in, reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}
