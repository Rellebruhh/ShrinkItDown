#include "data.hpp"
#include "model.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

namespace fs = std::filesystem;
using sid::read_bytes;
using sid::read_scalar;
using sid::write_bytes;
using sid::write_scalar;

constexpr int interval = 10;
constexpr int max_steps = 10000000;
constexpr float pretrain_rate = 0.002f;
constexpr float tune_rate = 0.0015f;

struct Config {
    int pretrain_steps;
    int tune_steps;
    std::uint32_t seed;
    sid::Shape shape;
};

struct Metric {
    bool tune;
    int step;
    double train_loss, dev_loss;
};

struct Run {
    explicit Run(Config settings)
        : config(settings), model(settings.shape, settings.seed), sampler(settings.seed ^ 0x51d123abU) {}

    Config config;
    sid::Model model;
    std::mt19937 sampler;
    int pretrained = 0, tuned = 0;
    double train_sum = 0.0;
    int samples_since_log = 0;
    std::vector<Metric> metrics;
};

template <class Writer>
void atomic_write(const fs::path& path, Writer writer) {
    fs::path temporary = path;
    temporary += ".tmp";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("could not open " + temporary.string());
    writer(output);
    output.close();
    if (!output) throw std::runtime_error("could not write " + temporary.string());
    fs::rename(temporary, path);
}

std::ifstream input_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("could not open " + path.string());
    return input;
}

void require_end(std::istream& input) {
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected trailing checkpoint data");
    }
}

void save_model(const fs::path& path, const sid::Model& model) {
    atomic_write(path, [&](std::ostream& out) { model.write(out); });
}

sid::Model load_model(const fs::path& path) {
    auto input = input_file(path);
    auto model = sid::Model::read(input);
    require_end(input);
    return model;
}

void save_progress(const fs::path& path, const Run& run) {
    atomic_write(path, [&](std::ostream& out) {
        write_bytes(out, "SIDR0001", 8);
        const auto& c = run.config;
        for (int field : {c.pretrain_steps, c.tune_steps, run.pretrained, run.tuned,
                          run.samples_since_log}) {
            write_scalar(out, static_cast<std::int32_t>(field));
        }
        write_scalar(out, c.seed);
        write_scalar(out, run.train_sum);
        std::ostringstream state;
        state << run.sampler;
        const std::string state_text = state.str();
        write_scalar(out, static_cast<std::uint32_t>(state_text.size()));
        write_bytes(out, state_text.data(), state_text.size());
        write_scalar(out, static_cast<std::uint32_t>(run.metrics.size()));
        for (const auto& row : run.metrics) {
            write_scalar(out, static_cast<std::uint8_t>(row.tune));
            write_scalar(out, static_cast<std::int32_t>(row.step));
            write_scalar(out, row.train_loss);
            write_scalar(out, row.dev_loss);
        }
        run.model.write(out);
    });
}

Run load_progress(const fs::path& path) {
    auto in = input_file(path);
    char magic[8];
    read_bytes(in, magic, sizeof(magic));
    if (std::string_view(magic, sizeof(magic)) != "SIDR0001") {
        throw std::runtime_error("unrecognized run checkpoint");
    }
    const int pretrain_steps = read_scalar<std::int32_t>(in);
    const int tune_steps = read_scalar<std::int32_t>(in);
    const int pretrained = read_scalar<std::int32_t>(in);
    const int tuned = read_scalar<std::int32_t>(in);
    const int samples = read_scalar<std::int32_t>(in);
    const auto seed = read_scalar<std::uint32_t>(in);
    const double sum = read_scalar<double>(in);
    if (pretrain_steps < 1 || pretrain_steps > max_steps || tune_steps < 1 ||
        tune_steps > max_steps || pretrained < 0 || pretrained > pretrain_steps ||
        tuned < 0 || tuned > tune_steps || (tuned > 0 && pretrained != pretrain_steps) ||
        samples < 0 || samples >= interval || !std::isfinite(sum) || sum < 0.0) {
        throw std::runtime_error("invalid run checkpoint progress");
    }

    const auto state_length = read_scalar<std::uint32_t>(in);
    if (state_length == 0 || state_length > 10000) throw std::runtime_error("invalid sampler length");
    std::string state_text(state_length, '\0');
    read_bytes(in, state_text.data(), state_text.size());
    std::istringstream sampler_stream(state_text);
    std::mt19937 sampler;
    if (!(sampler_stream >> sampler)) throw std::runtime_error("invalid sampler state");
    const auto rows = read_scalar<std::uint32_t>(in);
    const int max_rows = (pretrained + interval - 1) / interval +
                         (tuned + interval - 1) / interval + 2;
    if (rows > static_cast<std::uint32_t>(max_rows)) throw std::runtime_error("invalid metric count");
    std::vector<Metric> metrics;
    for (std::uint32_t i = 0; i < rows; ++i) {
        const auto tune = read_scalar<std::uint8_t>(in);
        const auto step = read_scalar<std::int32_t>(in);
        const auto train_loss = read_scalar<double>(in);
        const auto dev_loss = read_scalar<double>(in);
        if (tune > 1 || step < 0 || step > (tune ? tuned : pretrained) ||
            !std::isfinite(train_loss) || !std::isfinite(dev_loss) || train_loss < 0.0 || dev_loss < 0.0) {
            throw std::runtime_error("invalid metric row");
        }
        metrics.push_back({tune != 0, step, train_loss, dev_loss});
    }

    auto model = sid::Model::read(in);
    require_end(in);
    if (model.updates() != pretrained + tuned) throw std::runtime_error("optimizer step mismatch");
    Run run({pretrain_steps, tune_steps, seed, model.shape()});
    run.model = std::move(model);
    run.sampler = sampler;
    run.pretrained = pretrained;
    run.tuned = tuned;
    run.train_sum = sum;
    run.samples_since_log = samples;
    run.metrics = std::move(metrics);
    return run;
}

std::string json_string(std::string_view text) {
    std::string quoted = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\') quoted.push_back('\\');
        quoted.push_back(character);
    }
    quoted.push_back('"');
    return quoted;
}

std::vector<sid::Example> language_examples(const std::vector<std::string>& lines) {
    std::vector<sid::Example> result;
    for (const auto& line : lines) result.push_back(sid::language_example(line));
    return result;
}

std::vector<sid::Example> tool_examples(const std::vector<sid::data::ToolPair>& pairs) {
    std::vector<sid::Example> result;
    for (const auto& pair : pairs) result.push_back(sid::tool_example(pair.request, pair.response));
    return result;
}

double mean_loss(sid::Model& model, const std::vector<sid::Example>& examples) {
    double sum = 0.0;
    std::size_t count = 0;
    for (const auto& example : examples) {
        const auto targets = example.tokens.size() - example.first_target;
        sum += model.loss(example) * targets;
        count += targets;
    }
    return sum / count;
}

void write_metadata(const fs::path& dir, const Run& run) {
    const auto& c = run.config;
    atomic_write(dir / "config.json", [&](std::ostream& out) {
        out << "{\n"
            << "  \"format\": 1,\n  \"corpus\": \"builtin-synthetic-v1\",\n"
            << "  \"seed\": " << c.seed << ",\n  \"width\": " << c.shape.width
            << ",\n  \"layers\": " << c.shape.layers << ",\n  \"heads\": " << c.shape.heads
            << ",\n  \"context\": " << c.shape.context << ",\n  \"vocabulary\": " << sid::vocab
            << ",\n  \"parameters\": " << run.model.parameter_count()
            << ",\n  \"optimizer\": \"adam\",\n  \"gradient_clip_norm\": 1,"
            << "\n  \"pretrain_steps\": " << c.pretrain_steps
            << ",\n  \"tune_steps\": " << c.tune_steps
            << ",\n  \"pretrain_learning_rate\": " << pretrain_rate
            << ",\n  \"tune_learning_rate\": " << tune_rate
            << ",\n  \"log_interval\": " << interval << "\n}\n";
    });
    atomic_write(dir / "pretrain-dev.txt", [](std::ostream& out) {
        for (const auto& line : sid::data::pretrain_dev) out << line << '\n';
    });
    atomic_write(dir / "tune-dev.jsonl", [](std::ostream& out) {
        for (const auto& pair : sid::data::tune_dev) {
            out << "{\"request\":" << json_string(pair.request)
                << ",\"expected\":" << pair.response << "}\n";
        }
    });
}

void write_metrics(const fs::path& dir, const Run& run) {
    atomic_write(dir / "learning.csv", [&](std::ostream& out) {
        out << "phase,step,train_loss,dev_loss\n" << std::setprecision(12);
        for (const auto& row : run.metrics) {
            out << (row.tune ? "tune" : "pretrain") << ',' << row.step
                << ',' << row.train_loss << ',' << row.dev_loss << '\n';
        }
    });
}

void write_predictions(const fs::path& dir, Run& run,
                       const std::vector<sid::Example>& pretrain_dev,
                       const std::vector<sid::Example>& tune_dev) {
    sid::Model initial(run.config.shape, run.config.seed);
    auto pretrained = load_model(dir / "pretrain.sid");
    atomic_write(dir / "predictions.jsonl", [&](std::ostream& out) {
        out << std::setprecision(12);
        auto predict = [&](const char* phase, sid::Model& model) {
            for (const auto& pair : sid::data::tune_dev) {
                out << "{\"phase\":\"" << phase
                    << "\",\"request\":" << json_string(pair.request)
                    << ",\"expected\":" << pair.response
                    << ",\"raw\":" << json_string(model.generate(pair.request)) << "}\n";
            }
        };
        predict("initial", initial);
        predict("pretrain", pretrained);
        predict("tune", run.model);
    });
    atomic_write(dir / "validation.csv", [&](std::ostream& out) {
        out << "phase,pretrain_dev_loss,tune_dev_loss\n" << std::setprecision(12);
        auto validate = [&](const char* phase, sid::Model& model) {
            out << phase << ',' << mean_loss(model, pretrain_dev) << ',' << mean_loss(model, tune_dev) << '\n';
        };
        validate("initial", initial);
        validate("pretrain", pretrained);
        validate("tune", run.model);
    });
}

void run_pilot(const fs::path& dir, Run& run, int update_budget) {
    const auto pretrain = language_examples(sid::data::pretrain);
    const auto pretrain_dev = language_examples(sid::data::pretrain_dev);
    const auto tune = tool_examples(sid::data::tune());
    const auto tune_dev = tool_examples(sid::data::tune_dev);
    for (const auto* split : {&pretrain, &pretrain_dev, &tune, &tune_dev}) {
        for (const auto& example : *split) {
            if (example.tokens.size() - 1 > static_cast<std::size_t>(run.config.shape.context)) {
                throw std::invalid_argument("context is too small for the built-in pilot corpus");
            }
        }
    }
    write_metadata(dir, run);

    auto save = [&] {
        save_progress(dir / "progress.sid", run);
        write_metrics(dir, run);
    };
    auto phase = [&](bool tuning, int& step, int target, float rate,
                     const std::vector<sid::Example>& training,
                     const std::vector<sid::Example>& dev) {
        if (step == target || update_budget == 0) return;
        if (run.metrics.empty() || run.metrics.back().tune != tuning) {
            run.metrics.push_back({tuning, 0, mean_loss(run.model, training), mean_loss(run.model, dev)});
            save();
        }
        std::uniform_int_distribution<std::size_t> sample(0, training.size() - 1);
        while (step < target && update_budget > 0) {
            run.train_sum += run.model.train(training[sample(run.sampler)], rate);
            ++step;
            --update_budget;
            ++run.samples_since_log;
            if (step % interval == 0 || step == target) {
                const double average = run.train_sum / run.samples_since_log;
                const double validation = mean_loss(run.model, dev);
                if (!std::isfinite(validation)) throw std::runtime_error("non-finite validation loss");
                run.metrics.push_back({tuning, step, average, validation});
                run.train_sum = 0.0;
                run.samples_since_log = 0;
                if (step == target) save_model(dir / (tuning ? "tuned.sid" : "pretrain.sid"), run.model);
                save();
            }
        }
    };

    phase(false, run.pretrained, run.config.pretrain_steps, pretrain_rate, pretrain, pretrain_dev);
    phase(true, run.tuned, run.config.tune_steps, tune_rate, tune, tune_dev);
    save();
    if (run.tuned == run.config.tune_steps) {
        write_predictions(dir, run, pretrain_dev, tune_dev);
        std::cout << "Completed pilot with " << run.model.parameter_count() << " parameters\n";
    } else {
        std::cout << "Saved pilot at " << run.pretrained << " pretrain and "
                  << run.tuned << " tuning updates\n";
    }
}

template <class T>
T number(std::string_view text, T minimum, T maximum) {
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value < minimum || value > maximum) {
        throw std::invalid_argument("invalid numeric argument: " + std::string(text));
    }
    return value;
}

void usage() {
    std::cerr << "Usage:\n"
              << "  sid-train pilot OUTPUT_DIR PRETRAIN_STEPS TUNE_STEPS WIDTH SEED"
                 " [LAYERS HEADS CONTEXT] [--max-updates N]\n"
              << "  sid-train resume OUTPUT_DIR [--max-updates N]\n"
              << "  sid-train generate MODEL.sid 'REQUEST'\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage();
            return 2;
        }
        const std::string_view command(argv[1]);
        if (command == "generate" && argc == 4) {
            auto model = load_model(argv[2]);
            std::cout << model.generate(argv[3]) << '\n';
            return 0;
        }
        int budget = std::numeric_limits<int>::max();
        if (argc >= 4 && std::string_view(argv[argc - 2]) == "--max-updates") {
            budget = number(argv[argc - 1], 1, 2 * max_steps);
            argc -= 2;
        }
        if (command == "pilot" && (argc == 7 || argc == 10)) {
            sid::Shape shape;
            shape.width = number(argv[5], 4, 512);
            if (argc == 10) {
                shape.layers = number(argv[7], 1, 8);
                shape.heads = number(argv[8], 1, 16);
                shape.context = number(argv[9], 2, 512);
            }
            const fs::path dir(argv[2]);
            if (fs::exists(dir) && !fs::is_empty(dir)) {
                throw std::runtime_error("pilot needs an empty output directory; use resume for an existing run");
            }
            Run run({number(argv[3], 1, max_steps), number(argv[4], 1, max_steps),
                     number<std::uint32_t>(argv[6], 0, std::numeric_limits<std::uint32_t>::max()), shape});
            fs::create_directories(dir);
            run_pilot(dir, run, budget);
            return 0;
        }
        if (command == "resume" && argc == 3) {
            const fs::path dir(argv[2]);
            auto run = load_progress(dir / "progress.sid");
            run_pilot(dir, run, budget);
            return 0;
        }
        usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "sid-train: " << error.what() << '\n';
        return 1;
    }
}
