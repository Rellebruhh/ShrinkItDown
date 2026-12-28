#include "data.hpp"
#include "data_v2.hpp"
#include "model.hpp"
#include "sha256.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

namespace fs = std::filesystem;
using sid::read_bytes;
using sid::read_scalar;
using sid::write_bytes;
using sid::write_scalar;

constexpr int max_steps = 10000000;
constexpr float pretrain_rate = 0.002f;
constexpr float tune_rate = 0.0015f;
constexpr std::uint32_t pretrain_sampler_salt = 0x51d123abU;
constexpr std::uint32_t v2_tune_sampler_salt = 0x74756e65U;  // "tune"

enum class CorpusKind { v1, v2 };

// V2 evaluates 72 to 86 examples per validation pass.
constexpr int log_interval(CorpusKind corpus) {
    return corpus == CorpusKind::v2 ? 50 : 10;
}

struct Corpus {
    CorpusKind kind;
    std::string id;
    std::vector<std::string> pretrain;
    std::vector<std::string> pretrain_dev;
    std::vector<sid::data::ToolPair> tune;
    std::vector<sid::data::ToolPair> tune_dev;
    std::string pretrain_text, pretrain_dev_text, tune_text, tune_dev_text;
    std::string pretrain_sha, pretrain_dev_sha, tune_sha, tune_dev_sha;
    std::string manifest_sha;
};

struct Config {
    int pretrain_steps;
    int tune_steps;
    std::uint32_t seed;
    sid::Shape shape;
    CorpusKind corpus = CorpusKind::v1;
};

struct Metric {
    bool tune;
    int step;
    double train_loss, dev_loss;
};

struct Run {
    explicit Run(Config settings)
        : config(settings), model(settings.shape, settings.seed),
          sampler(settings.seed ^ pretrain_sampler_salt) {}

    Config config;
    sid::Model model;
    std::mt19937 sampler;
    int pretrained = 0, tuned = 0;
    double train_sum = 0.0;
    int samples_since_log = 0;
    bool tune_prepared = false;  // Used by SIDR0002 (v2) to track Adam/RNG reset at phase boundary.
    std::vector<Metric> metrics;
};

std::string json_string(std::string_view text) {
    std::string quoted = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\') quoted.push_back('\\');
        quoted.push_back(character);
    }
    quoted.push_back('"');
    return quoted;
}

std::string serialize_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& line : lines) {
        out += line;
        out.push_back('\n');
    }
    return out;
}

std::string serialize_pairs(const std::vector<sid::data::ToolPair>& pairs) {
    std::string out;
    for (const auto& pair : pairs) {
        out += "{\"request\":";
        out += json_string(pair.request);
        out += ",\"expected\":";
        out += pair.response;
        out += "}\n";
    }
    return out;
}

CorpusKind parse_corpus(std::string_view name) {
    if (name == "synthetic-v1" || name == "builtin-synthetic-v1") return CorpusKind::v1;
    if (name == "synthetic-v2" || name == "builtin-synthetic-v2") return CorpusKind::v2;
    throw std::invalid_argument("unknown corpus: " + std::string(name) +
                                " (expected synthetic-v1 or synthetic-v2)");
}

Corpus load_corpus(CorpusKind kind) {
    Corpus c;
    c.kind = kind;
    if (kind == CorpusKind::v1) {
        c.id = "builtin-synthetic-v1";
        c.pretrain = sid::data::pretrain;
        c.pretrain_dev = sid::data::pretrain_dev;
        c.tune = sid::data::tune();
        c.tune_dev = sid::data::tune_dev;
    } else {
        c.id = sid::data_v2::corpus_id;
        c.pretrain = sid::data_v2::pretrain();
        c.pretrain_dev = sid::data_v2::pretrain_dev();
        c.tune = sid::data_v2::tune();
        c.tune_dev = sid::data_v2::tune_dev();
    }
    c.pretrain_text = serialize_lines(c.pretrain);
    c.pretrain_dev_text = serialize_lines(c.pretrain_dev);
    c.tune_text = serialize_pairs(c.tune);
    c.tune_dev_text = serialize_pairs(c.tune_dev);
    c.pretrain_sha = sid::sha256_hex(c.pretrain_text);
    c.pretrain_dev_sha = sid::sha256_hex(c.pretrain_dev_text);
    c.tune_sha = sid::sha256_hex(c.tune_text);
    c.tune_dev_sha = sid::sha256_hex(c.tune_dev_text);
    const std::string manifest_input =
        c.id + "\n"
        "pretrain:" + std::to_string(c.pretrain.size()) + ":" + c.pretrain_sha + "\n"
        "pretrain_dev:" + std::to_string(c.pretrain_dev.size()) + ":" + c.pretrain_dev_sha + "\n"
        "tune:" + std::to_string(c.tune.size()) + ":" + c.tune_sha + "\n"
        "tune_dev:" + std::to_string(c.tune_dev.size()) + ":" + c.tune_dev_sha + "\n";
    c.manifest_sha = sid::sha256_hex(manifest_input);
    return c;
}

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

void write_corpus_manifest(const fs::path& path, const Corpus& corpus) {
    atomic_write(path, [&](std::ostream& out) {
        out << "{\n"
            << "  \"corpus\": " << json_string(corpus.id) << ",\n"
            << "  \"corpus_sha256\": " << json_string(corpus.manifest_sha) << ",\n"
            << "  \"splits\": {\n"
            << "    \"pretrain\": {\"count\": " << corpus.pretrain.size()
            << ", \"sha256\": " << json_string(corpus.pretrain_sha) << "},\n"
            << "    \"pretrain_dev\": {\"count\": " << corpus.pretrain_dev.size()
            << ", \"sha256\": " << json_string(corpus.pretrain_dev_sha) << "},\n"
            << "    \"tune\": {\"count\": " << corpus.tune.size()
            << ", \"sha256\": " << json_string(corpus.tune_sha) << "},\n"
            << "    \"tune_dev\": {\"count\": " << corpus.tune_dev.size()
            << ", \"sha256\": " << json_string(corpus.tune_dev_sha) << "}\n"
            << "  }";
        if (corpus.kind == CorpusKind::v2) {
            auto count_categories = [](const std::vector<sid::data_v2::TaggedToolPair>& pairs) {
                std::map<std::string, std::size_t> counts;
                for (const auto& pair : pairs) ++counts[pair.category];
                return counts;
            };
            auto collect_line_families = [](const std::vector<sid::data_v2::TaggedLine>& lines) {
                std::set<std::string> families;
                for (const auto& line : lines) families.insert(line.family);
                return families;
            };
            auto collect_tool_families = [](const std::vector<sid::data_v2::TaggedToolPair>& pairs) {
                std::set<std::string> families;
                for (const auto& pair : pairs) families.insert(pair.family);
                return families;
            };
            auto write_string_set = [&](const std::set<std::string>& values) {
                out << '[';
                bool first = true;
                for (const auto& v : values) {
                    if (!first) out << ", ";
                    first = false;
                    out << json_string(v);
                }
                out << ']';
            };
            auto write_counts = [&](const std::map<std::string, std::size_t>& counts) {
                out << '{';
                bool first = true;
                for (const auto& [k, v] : counts) {
                    if (!first) out << ", ";
                    first = false;
                    out << json_string(k) << ": " << v;
                }
                out << '}';
            };
            out << ",\n  \"tune_categories\": ";
            write_counts(count_categories(sid::data_v2::tune_tagged()));
            out << ",\n  \"tune_dev_categories\": ";
            write_counts(count_categories(sid::data_v2::tune_dev_tagged()));
            out << ",\n  \"families\": {\n"
                << "    \"pretrain\": ";
            write_string_set(collect_line_families(sid::data_v2::pretrain_tagged()));
            out << ",\n    \"pretrain_dev\": ";
            write_string_set(collect_line_families(sid::data_v2::pretrain_dev_tagged()));
            out << ",\n    \"tune\": ";
            write_string_set(collect_tool_families(sid::data_v2::tune_tagged()));
            out << ",\n    \"tune_dev\": ";
            write_string_set(collect_tool_families(sid::data_v2::tune_dev_tagged()));
            out << "\n  }";
        }
        out << "\n}\n";
    });
}

void export_corpus_files(const fs::path& dir, const Corpus& corpus, bool include_families) {
    atomic_write(dir / "pretrain-train.txt", [&](std::ostream& out) {
        out.write(corpus.pretrain_text.data(), static_cast<std::streamsize>(corpus.pretrain_text.size()));
    });
    atomic_write(dir / "pretrain-dev.txt", [&](std::ostream& out) {
        out.write(corpus.pretrain_dev_text.data(), static_cast<std::streamsize>(corpus.pretrain_dev_text.size()));
    });
    atomic_write(dir / "tune-train.jsonl", [&](std::ostream& out) {
        out.write(corpus.tune_text.data(), static_cast<std::streamsize>(corpus.tune_text.size()));
    });
    atomic_write(dir / "tune-dev.jsonl", [&](std::ostream& out) {
        out.write(corpus.tune_dev_text.data(), static_cast<std::streamsize>(corpus.tune_dev_text.size()));
    });
    write_corpus_manifest(dir / "corpus-manifest.json", corpus);
    if (include_families && corpus.kind == CorpusKind::v2) {
        atomic_write(dir / "corpus-families.jsonl", [](std::ostream& out) {
            for (const auto& item : sid::data_v2::pretrain_tagged()) {
                out << "{\"split\":\"pretrain\",\"family\":" << json_string(item.family)
                    << ",\"text\":" << json_string(item.text) << "}\n";
            }
            for (const auto& item : sid::data_v2::pretrain_dev_tagged()) {
                out << "{\"split\":\"pretrain_dev\",\"family\":" << json_string(item.family)
                    << ",\"text\":" << json_string(item.text) << "}\n";
            }
            for (const auto& item : sid::data_v2::tune_tagged()) {
                out << "{\"split\":\"tune\",\"family\":" << json_string(item.family)
                    << ",\"category\":" << json_string(item.category)
                    << ",\"request\":" << json_string(item.request)
                    << ",\"expected\":" << item.response << "}\n";
            }
            for (const auto& item : sid::data_v2::tune_dev_tagged()) {
                out << "{\"split\":\"tune_dev\",\"family\":" << json_string(item.family)
                    << ",\"category\":" << json_string(item.category)
                    << ",\"request\":" << json_string(item.request)
                    << ",\"expected\":" << item.response << "}\n";
            }
        });
    }
}

void write_sha256_field(std::ostream& out, const std::string& digest) {
    if (digest.size() != 64) throw std::runtime_error("internal SHA-256 digest length error");
    write_bytes(out, digest.data(), 64);
}

std::string read_sha256_field(std::istream& in) {
    std::string digest(64, '\0');
    read_bytes(in, digest.data(), 64);
    for (char ch : digest) {
        const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
        if (!ok) throw std::runtime_error("corrupt SHA-256 digest in checkpoint");
    }
    return digest;
}

void save_progress(const fs::path& path, const Run& run, const Corpus& corpus) {
    atomic_write(path, [&](std::ostream& out) {
        const auto& c = run.config;
        if (corpus.kind == CorpusKind::v1) {
            write_bytes(out, "SIDR0001", 8);
        } else {
            write_bytes(out, "SIDR0002", 8);
            write_scalar(out, static_cast<std::uint32_t>(corpus.id.size()));
            write_bytes(out, corpus.id.data(), corpus.id.size());
            write_sha256_field(out, corpus.manifest_sha);
            write_sha256_field(out, corpus.pretrain_sha);
            write_sha256_field(out, corpus.pretrain_dev_sha);
            write_sha256_field(out, corpus.tune_sha);
            write_sha256_field(out, corpus.tune_dev_sha);
        }
        for (int field : {c.pretrain_steps, c.tune_steps, run.pretrained, run.tuned,
                          run.samples_since_log}) {
            write_scalar(out, static_cast<std::int32_t>(field));
        }
        if (corpus.kind == CorpusKind::v2) {
            write_scalar(out, static_cast<std::uint8_t>(run.tune_prepared ? 1 : 0));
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

Run load_progress(const fs::path& path, std::optional<CorpusKind> requested_corpus) {
    auto in = input_file(path);
    char magic[8];
    read_bytes(in, magic, sizeof(magic));
    const std::string_view tag(magic, sizeof(magic));

    CorpusKind corpus_kind = CorpusKind::v1;
    if (tag == "SIDR0001") {
        corpus_kind = CorpusKind::v1;
        if (requested_corpus && *requested_corpus != CorpusKind::v1) {
            throw std::runtime_error(
                "checkpoint uses builtin-synthetic-v1; cannot resume with a different corpus");
        }
    } else if (tag == "SIDR0002") {
        const auto id_len = read_scalar<std::uint32_t>(in);
        if (id_len == 0 || id_len > 128) throw std::runtime_error("invalid checkpoint corpus id length");
        std::string corpus_id(id_len, '\0');
        read_bytes(in, corpus_id.data(), corpus_id.size());
        corpus_kind = parse_corpus(corpus_id);
        const std::string saved_manifest = read_sha256_field(in);
        const std::string saved_pretrain = read_sha256_field(in);
        const std::string saved_pretrain_dev = read_sha256_field(in);
        const std::string saved_tune = read_sha256_field(in);
        const std::string saved_tune_dev = read_sha256_field(in);
        if (requested_corpus && *requested_corpus != corpus_kind) {
            throw std::runtime_error(
                "checkpoint uses " + corpus_id + "; cannot resume with a different corpus");
        }
        const Corpus live = load_corpus(corpus_kind);
        if (live.id != corpus_id ||
            live.manifest_sha != saved_manifest ||
            live.pretrain_sha != saved_pretrain ||
            live.pretrain_dev_sha != saved_pretrain_dev ||
            live.tune_sha != saved_tune ||
            live.tune_dev_sha != saved_tune_dev) {
            throw std::runtime_error(
                "corpus digest mismatch on resume for " + corpus_id + "; refusing to drift");
        }
    } else {
        throw std::runtime_error("unrecognized run checkpoint");
    }

    const int pretrain_steps = read_scalar<std::int32_t>(in);
    const int tune_steps = read_scalar<std::int32_t>(in);
    const int pretrained = read_scalar<std::int32_t>(in);
    const int tuned = read_scalar<std::int32_t>(in);
    const int samples = read_scalar<std::int32_t>(in);
    std::uint8_t tune_prepared_raw = 0;
    if (tag == "SIDR0002") {
        tune_prepared_raw = read_scalar<std::uint8_t>(in);
        if (tune_prepared_raw > 1) throw std::runtime_error("invalid tune transition flag");
    }
    const bool tune_prepared = tune_prepared_raw != 0;
    const auto seed = read_scalar<std::uint32_t>(in);
    const double sum = read_scalar<double>(in);
    const int interval = log_interval(corpus_kind);
    const int min_pretrain = (corpus_kind == CorpusKind::v2) ? 0 : 1;
    if (pretrain_steps < min_pretrain || pretrain_steps > max_steps || tune_steps < 1 ||
        tune_steps > max_steps || pretrained < 0 || pretrained > pretrain_steps ||
        tuned < 0 || tuned > tune_steps || (tuned > 0 && pretrained != pretrain_steps) ||
        samples < 0 || samples >= interval || !std::isfinite(sum) || sum < 0.0) {
        throw std::runtime_error("invalid run checkpoint progress");
    }
    if (corpus_kind == CorpusKind::v2) {
        if (tune_prepared && pretrained != pretrain_steps) {
            throw std::runtime_error("invalid tune transition state before pretraining completed");
        }
        if (!tune_prepared && tuned != 0) {
            throw std::runtime_error("tuning progress recorded without phase reset");
        }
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
            (corpus_kind == CorpusKind::v2 && tune && !tune_prepared) ||
            !std::isfinite(train_loss) || !std::isfinite(dev_loss) || train_loss < 0.0 || dev_loss < 0.0) {
            throw std::runtime_error("invalid metric row");
        }
        metrics.push_back({tune != 0, step, train_loss, dev_loss});
    }

    auto model = sid::Model::read(in);
    require_end(in);
    const int expected_updates = (corpus_kind == CorpusKind::v2 && tune_prepared)
        ? tuned
        : (pretrained + tuned);
    if (model.updates() != expected_updates) {
        throw std::runtime_error("optimizer step mismatch");
    }
    Run run({pretrain_steps, tune_steps, seed, model.shape(), corpus_kind});
    run.model = std::move(model);
    run.sampler = sampler;
    run.pretrained = pretrained;
    run.tuned = tuned;
    run.train_sum = sum;
    run.samples_since_log = samples;
    run.tune_prepared = tune_prepared;
    run.metrics = std::move(metrics);
    return run;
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

void write_metadata(const fs::path& dir, const Run& run, const Corpus& corpus) {
    const auto& c = run.config;
    if (corpus.kind == CorpusKind::v1) {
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
                << ",\n  \"log_interval\": " << log_interval(corpus.kind) << "\n}\n";
        });
        atomic_write(dir / "pretrain-dev.txt", [&](std::ostream& out) {
            out.write(corpus.pretrain_dev_text.data(), static_cast<std::streamsize>(corpus.pretrain_dev_text.size()));
        });
        atomic_write(dir / "tune-dev.jsonl", [&](std::ostream& out) {
            out.write(corpus.tune_dev_text.data(), static_cast<std::streamsize>(corpus.tune_dev_text.size()));
        });
        return;
    }

    atomic_write(dir / "config.json", [&](std::ostream& out) {
        out << "{\n"
            << "  \"format\": 2,\n"
            << "  \"corpus\": " << json_string(corpus.id) << ",\n"
            << "  \"corpus_sha256\": " << json_string(corpus.manifest_sha) << ",\n"
            << "  \"splits\": {\n"
            << "    \"pretrain\": {\"count\": " << corpus.pretrain.size()
            << ", \"sha256\": " << json_string(corpus.pretrain_sha) << "},\n"
            << "    \"pretrain_dev\": {\"count\": " << corpus.pretrain_dev.size()
            << ", \"sha256\": " << json_string(corpus.pretrain_dev_sha) << "},\n"
            << "    \"tune\": {\"count\": " << corpus.tune.size()
            << ", \"sha256\": " << json_string(corpus.tune_sha) << "},\n"
            << "    \"tune_dev\": {\"count\": " << corpus.tune_dev.size()
            << ", \"sha256\": " << json_string(corpus.tune_dev_sha) << "}\n"
            << "  },\n"
            << "  \"seed\": " << c.seed << ",\n  \"width\": " << c.shape.width
            << ",\n  \"layers\": " << c.shape.layers << ",\n  \"heads\": " << c.shape.heads
            << ",\n  \"context\": " << c.shape.context << ",\n  \"vocabulary\": " << sid::vocab
            << ",\n  \"parameters\": " << run.model.parameter_count()
            << ",\n  \"optimizer\": \"adam\",\n  \"gradient_clip_norm\": 1,"
            << "\n  \"pretrain_steps\": " << c.pretrain_steps
            << ",\n  \"tune_steps\": " << c.tune_steps
            << ",\n  \"pretrain_learning_rate\": " << pretrain_rate
            << ",\n  \"tune_learning_rate\": " << tune_rate
            << ",\n  \"tune_reset_optimizer\": true"
            << ",\n  \"tune_sampler_seed\": " << (c.seed ^ v2_tune_sampler_salt)
            << ",\n  \"log_interval\": " << log_interval(corpus.kind) << "\n}\n";
    });
    export_corpus_files(dir, corpus, true);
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

void write_predictions(const fs::path& dir, Run& run, const Corpus& corpus,
                       const std::vector<sid::Example>& pretrain_dev,
                       const std::vector<sid::Example>& tune_dev) {
    sid::Model initial(run.config.shape, run.config.seed);
    auto pretrained = load_model(dir / "pretrain.sid");
    atomic_write(dir / "predictions.jsonl", [&](std::ostream& out) {
        out << std::setprecision(12);
        auto predict = [&](const char* phase, sid::Model& model) {
            for (const auto& pair : corpus.tune_dev) {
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

void reset_for_v2_tuning(Run& run) {
    sid::Model fresh(run.config.shape, run.config.seed);
    const auto& source = run.model.parameters();
    auto& target = fresh.parameters();
    if (source.size() != target.size()) {
        throw std::runtime_error("parameter count mismatch during v2 tuning reset");
    }
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (source[i].value.size() != target[i].value.size()) {
            throw std::runtime_error("parameter shape mismatch during v2 tuning reset");
        }
        target[i].value = source[i].value;
    }
    run.model = std::move(fresh);
    run.sampler = std::mt19937(run.config.seed ^ v2_tune_sampler_salt);
    run.train_sum = 0.0;
    run.samples_since_log = 0;
    run.tune_prepared = true;
}

void run_pilot(const fs::path& dir, Run& run, int update_budget) {
    const Corpus corpus = load_corpus(run.config.corpus);
    const auto pretrain = language_examples(corpus.pretrain);
    const auto pretrain_dev = language_examples(corpus.pretrain_dev);
    const auto tune = tool_examples(corpus.tune);
    const auto tune_dev = tool_examples(corpus.tune_dev);
    for (const auto* split : {&pretrain, &pretrain_dev, &tune, &tune_dev}) {
        for (const auto& example : *split) {
            if (example.tokens.size() - 1 > static_cast<std::size_t>(run.config.shape.context)) {
                throw std::invalid_argument("context is too small for corpus " + corpus.id);
            }
        }
    }
    write_metadata(dir, run, corpus);

    auto save = [&] {
        save_progress(dir / "progress.sid", run, corpus);
        write_metrics(dir, run);
    };
    auto phase = [&](bool tuning, int& step, int target, float rate,
                     const std::vector<sid::Example>& training,
                     const std::vector<sid::Example>& dev) {
        if (step == target || update_budget == 0) return;
        if (tuning && run.config.corpus == CorpusKind::v2 && !run.tune_prepared) {
            reset_for_v2_tuning(run);
        }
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
            if (step % log_interval(corpus.kind) == 0 || step == target) {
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

    if (run.config.corpus == CorpusKind::v2 && run.config.pretrain_steps == 0) {
        if (run.metrics.empty()) {
            save_model(dir / "pretrain.sid", run.model);
            run.metrics.push_back({false, 0, mean_loss(run.model, pretrain), mean_loss(run.model, pretrain_dev)});
            save();
        }
    } else {
        phase(false, run.pretrained, run.config.pretrain_steps, pretrain_rate, pretrain, pretrain_dev);
    }
    phase(true, run.tuned, run.config.tune_steps, tune_rate, tune, tune_dev);
    save();
    if (run.tuned == run.config.tune_steps) {
        write_predictions(dir, run, corpus, pretrain_dev, tune_dev);
        std::cout << "Completed pilot (" << corpus.id << ") with " << run.model.parameter_count() << " parameters\n";
    } else {
        std::cout << "Saved pilot (" << corpus.id << ") at " << run.pretrained << " pretrain and "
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

std::optional<CorpusKind> env_corpus() {
    const char* value = std::getenv("SID_CORPUS");
    if (value == nullptr || value[0] == '\0') return std::nullopt;
    return parse_corpus(value);
}

struct Options {
    std::vector<std::string_view> positional;
    int budget = std::numeric_limits<int>::max();
    std::optional<CorpusKind> corpus;
};

Options parse_options(int argc, char** argv) {
    Options opts;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--max-updates") {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --max-updates");
            opts.budget = number(argv[++i], 1, 2 * max_steps);
        } else if (arg == "--corpus") {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --corpus");
            const auto parsed = parse_corpus(argv[++i]);
            if (opts.corpus && *opts.corpus != parsed) {
                throw std::invalid_argument("conflicting --corpus flags");
            }
            opts.corpus = parsed;
        } else if (arg.substr(0, 9) == "--corpus=") {
            const auto parsed = parse_corpus(arg.substr(9));
            if (opts.corpus && *opts.corpus != parsed) {
                throw std::invalid_argument("conflicting --corpus flags");
            }
            opts.corpus = parsed;
        } else {
            opts.positional.push_back(arg);
        }
    }
    const auto from_env = env_corpus();
    if (from_env) {
        if (opts.corpus && *opts.corpus != *from_env) {
            throw std::invalid_argument(
                "conflicting SID_CORPUS environment variable and --corpus flag");
        }
        opts.corpus = from_env;
    }
    return opts;
}

void usage() {
    std::cerr << "Usage:\n"
              << "  sid-train pilot OUTPUT_DIR PRETRAIN_STEPS TUNE_STEPS WIDTH SEED"
                 " [LAYERS HEADS CONTEXT] [--corpus synthetic-v1|synthetic-v2] [--max-updates N]\n"
              << "  sid-train resume OUTPUT_DIR [--corpus synthetic-v1|synthetic-v2] [--max-updates N]\n"
              << "  sid-train export-corpus OUTPUT_DIR [--corpus synthetic-v1|synthetic-v2]\n"
              << "  sid-train generate MODEL.sid 'REQUEST'\n"
              << "Notes:\n"
              << "  synthetic-v2 allows PRETRAIN_STEPS=0 (ablation) and resets Adam/RNG at tuning start.\n"
              << "Environment:\n"
              << "  SID_CORPUS=synthetic-v1|synthetic-v2 (optional; must match checkpoint on resume)\n";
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
        const Options opts = parse_options(argc, argv);
        const auto& pos = opts.positional;
        if (command == "export-corpus" && pos.size() == 1) {
            const fs::path dir(pos[0]);
            if (fs::exists(dir) && !fs::is_empty(dir)) {
                throw std::runtime_error("export-corpus needs an empty output directory");
            }
            const Corpus corpus = load_corpus(opts.corpus.value_or(CorpusKind::v1));
            fs::create_directories(dir);
            export_corpus_files(dir, corpus, true);
            std::cout << "Exported " << corpus.id
                      << " pretrain=" << corpus.pretrain.size()
                      << " pretrain_dev=" << corpus.pretrain_dev.size()
                      << " tune=" << corpus.tune.size()
                      << " tune_dev=" << corpus.tune_dev.size()
                      << " sha256=" << corpus.manifest_sha << '\n';
            return 0;
        }
        if (command == "pilot" && (pos.size() == 5 || pos.size() == 8)) {
            sid::Shape shape;
            shape.width = number(pos[3], 4, 512);
            if (pos.size() == 8) {
                shape.layers = number(pos[5], 1, 8);
                shape.heads = number(pos[6], 1, 16);
                shape.context = number(pos[7], 2, 512);
            }
            const fs::path dir(pos[0]);
            if (fs::exists(dir) && !fs::is_empty(dir)) {
                throw std::runtime_error("pilot needs an empty output directory; use resume for an existing run");
            }
            const CorpusKind corpus_kind = opts.corpus.value_or(CorpusKind::v1);
            const int min_pretrain = (corpus_kind == CorpusKind::v2) ? 0 : 1;
            Run run({number(pos[1], min_pretrain, max_steps), number(pos[2], 1, max_steps),
                     number<std::uint32_t>(pos[4], 0, std::numeric_limits<std::uint32_t>::max()),
                     shape, corpus_kind});
            fs::create_directories(dir);
            run_pilot(dir, run, opts.budget);
            return 0;
        }
        if (command == "resume" && pos.size() == 1) {
            const fs::path dir(pos[0]);
            auto run = load_progress(dir / "progress.sid", opts.corpus);
            run_pilot(dir, run, opts.budget);
            return 0;
        }
        usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "sid-train: " << error.what() << '\n';
        return 1;
    }
}
