#include "parser.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace sid::baseline {
namespace {

bool is_ascii_digit(char ch) {
    return ch >= '0' && ch <= '9';
}

bool is_ascii_alpha(char ch) {
    const unsigned char u = static_cast<unsigned char>(ch);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z');
}

char to_lower_ascii(char ch) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
}

bool contains_word(const std::unordered_set<std::string_view>& words, std::string_view token) {
    return words.find(token) != words.end();
}

// Replace UTF-8 curly apostrophe (U+2019: E2 80 99) with ASCII '\'' and reject
// control characters or disallowed structural symbols.
bool normalize_input(std::string_view input, std::string& out) {
    // Allow trailing '\r' (CRLF line endings) and trim outer ASCII whitespace.
    while (!input.empty() && (input.back() == '\r')) {
        input.remove_suffix(1);
    }

    out.clear();
    out.reserve(input.size());

    for (std::size_t i = 0; i < input.size(); ++i) {
        const unsigned char u = static_cast<unsigned char>(input[i]);

        // Reject embedded newlines, NUL, and other control chars (except tab).
        if (u < 0x20) {
            if (u == '\t') {
                out.push_back(' ');
                continue;
            }
            return false;
        }
        if (u == 0x7F) {
            return false;
        }

        // Normalize UTF-8 right single quotation mark (’) to ASCII apostrophe.
        if (u == 0xE2 && i + 2 < input.size() &&
            static_cast<unsigned char>(input[i + 1]) == 0x80 &&
            static_cast<unsigned char>(input[i + 2]) == 0x99) {
            out.push_back('\'');
            i += 2;
            continue;
        }

        // Reject other non-ASCII bytes conservatively.
        if (u >= 0x80) {
            return false;
        }

        const char ch = static_cast<char>(u);
        // Reject raw JSON/code delimiters, percent sign, and multi-clause semicolons.
        if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == '"' ||
            ch == ';' || ch == '%' || ch == '`' || ch == '\\') {
            return false;
        }

        out.push_back(to_lower_ascii(ch));
    }
    return true;
}

// Split normalized lowercase ASCII text into word/number tokens.
// Preserves apostrophes inside contractions (don't), decimal dots between
// digits (1.5), and leading '-' immediately before a digit (-1).
std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;

    auto flush = [&]() {
        if (!current.empty()) {
            tokens.push_back(current);
            current.clear();
        }
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        const bool prev_is_space_or_delim =
            (i == 0) || std::isspace(static_cast<unsigned char>(text[i - 1])) ||
            text[i - 1] == '(' || text[i - 1] == ',' || text[i - 1] == ':' ||
            text[i - 1] == '=';
        const bool next_is_digit = (i + 1 < text.size()) && is_ascii_digit(text[i + 1]);
        const bool prev_is_digit = (i > 0) && is_ascii_digit(text[i - 1]);
        const bool next_is_alpha = (i + 1 < text.size()) && is_ascii_alpha(text[i + 1]);
        const bool prev_is_alpha = (i > 0) && is_ascii_alpha(text[i - 1]);

        if (is_ascii_alpha(ch) || is_ascii_digit(ch)) {
            current.push_back(ch);
        } else if (ch == '\'' && prev_is_alpha && next_is_alpha) {
            current.push_back(ch);
        } else if (ch == '.' && prev_is_digit && next_is_digit) {
            current.push_back(ch);
        } else if (ch == '-' && prev_is_space_or_delim && next_is_digit) {
            flush();
            current.push_back(ch);
        } else {
            flush();
        }
    }
    flush();
    return tokens;
}

bool is_numeric_literal(std::string_view token) {
    if (token.empty()) {
        return false;
    }
    std::size_t start = 0;
    if (token[0] == '-') {
        if (token.size() == 1) {
            return false;
        }
        start = 1;
    }
    bool saw_digit = false;
    bool saw_dot = false;
    for (std::size_t i = start; i < token.size(); ++i) {
        const char ch = token[i];
        if (is_ascii_digit(ch)) {
            saw_digit = true;
        } else if (ch == '.' && !saw_dot) {
            saw_dot = true;
        } else {
            return false;
        }
    }
    return saw_digit;
}

bool is_ordinal_literal(std::string_view token) {
    // Matches digit ordinals like 1st, 2nd, 3rd, 4th, 10th, etc.
    if (token.size() < 3) {
        return false;
    }
    const std::string_view suffix = token.substr(token.size() - 2);
    if (suffix != "st" && suffix != "nd" && suffix != "rd" && suffix != "th") {
        return false;
    }
    const std::string_view digits = token.substr(0, token.size() - 2);
    return !digits.empty() && std::all_of(digits.begin(), digits.end(), is_ascii_digit);
}

// Returns 1..3 for valid room tokens, 0 for invalid/out-of-range numeric tokens,
// and -1 if token is not a number word or literal.
int classify_number_token(std::string_view token) {
    if (token == "1" || token == "one" || token == "first" || token == "1st") {
        return 1;
    }
    if (token == "2" || token == "two" || token == "second" || token == "2nd") {
        return 2;
    }
    if (token == "3" || token == "three" || token == "third" || token == "3rd") {
        return 3;
    }

    static const std::unordered_set<std::string_view> other_number_words = {
        "zero", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
        "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
        "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
        "half", "quarter", "dozen", "couple", "both", "pair", "twice", "once",
    };

    if (is_numeric_literal(token) || is_ordinal_literal(token) ||
        contains_word(other_number_words, token)) {
        return 0;  // Number-like, but not a valid room integer in 1..3.
    }
    return -1;
}

bool is_on_cue(const std::vector<std::string>& tokens, std::size_t idx) {
    if (tokens[idx] != "on") {
        return false;
    }
    const bool at_end = (idx + 1 == tokens.size());
    if (at_end) {
        return true;
    }

    const std::string_view next = tokens[idx + 1];
    // Reject prepositional location phrases like "light on the desk" or
    // "lamp on a table" unless the noun phrase is the light itself.
    if (next == "the" || next == "a" || next == "an" || next == "my" ||
        next == "this" || next == "that" || next == "its") {
        if (idx + 2 < tokens.size()) {
            const std::string_view after_det = tokens[idx + 2];
            if (after_det == "light" || after_det == "lights" ||
                after_det == "lamp" || after_det == "lamps") {
                return true;
            }
        }
        return false;
    }

    if (idx > 0) {
        const std::string_view prev = tokens[idx - 1];
        if (prev == "turn" || prev == "switch" || prev == "power" || prev == "put" ||
            prev == "set" || prev == "to" || prev == "light" || prev == "lights" ||
            prev == "lamp" || prev == "lamps" || prev == "it" || prev == "them") {
            return true;
        }
    }

    // Trailing prepositional/polite continuations after "on" (e.g. "light on in room 2").
    if (next == "in" || next == "for" || next == "at" || next == "room" ||
        next == "please" || next == "now" || next == "right") {
        return true;
    }

    return false;
}

}  // namespace

ToolCall parse_request(std::string_view input) {
    std::string normalized;
    if (!normalize_input(input, normalized)) {
        return {};
    }

    const std::vector<std::string> tokens = tokenize(normalized);
    if (tokens.empty()) {
        return {};
    }

    // Negation, cancellation, uncertainty, conjunctions, and multi-clause markers.
    static const std::unordered_set<std::string_view> reject_words = {
        // Negation and cancellation
        "not", "never", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
        "can't", "cant", "cannot", "won't", "wont", "wouldn't", "wouldnt",
        "shouldn't", "shouldnt", "couldn't", "couldnt", "isn't", "isnt",
        "aren't", "arent", "wasn't", "wasnt", "weren't", "werent", "ain't", "aint",
        "neither", "nor", "without", "avoid", "cancel", "stop", "skip", "ignore",
        "instead", "except", "unless", "hold", "wait", "none", "nothing", "nobody",
        "forget", "refuse", "deny",
        // Conditionals, uncertainty, multi-clause conjunctions
        "if", "when", "whenever", "while", "until", "after", "before", "unless",
        "whether", "either", "maybe", "perhaps", "might", "possibly",
        "and", "or", "but", "then", "also", "plus", "besides", "afterwards",
        // Plural/quantified or unnamed locations
        "rooms", "all", "every", "each", "any", "several", "multiple", "some",
        "other", "another", "remaining", "rest", "everyone", "everything",
        "kitchen", "bedroom", "bathroom", "living", "dining", "office", "hall",
        "hallway", "garage", "basement", "attic", "balcony", "patio", "porch",
        "lobby", "studio", "nursery", "closet", "pantry", "upstairs", "downstairs",
        "outside", "inside", "indoor", "outdoor", "house", "home", "building",
        "floor", "zone", "area",
        // Unsupported devices and appliances
        "fan", "fans", "heater", "heaters", "heating", "heat", "cooler", "cool",
        "cooling", "warm", "warmer", "ac", "hvac", "thermostat", "conditioner",
        "conditioning", "aircon", "boiler", "furnace", "chiller", "vent",
        "ventilation", "purifier", "humidifier", "dehumidifier", "diffuser",
        "filter", "window", "windows", "door", "doors", "lock", "locks", "unlock",
        "alarm", "alarms", "siren", "music", "audio", "radio", "tv", "television",
        "speaker", "speakers", "volume", "blind", "blinds", "curtain", "curtains",
        "shade", "shades", "shutter", "shutters", "gate", "oven", "stove", "fridge",
        "refrigerator", "coffee", "kettle", "sprinkler", "camera", "cameras",
        "plug", "plugs", "outlet", "outlets", "socket", "vacuum", "washer", "dryer",
        "dishwasher", "microwave", "water", "gas", "smoke", "co2", "motion",
        "pressure", "quality", "weather", "forecast", "clock", "timer", "timers",
        "schedule", "scheduled", "reminder", "email", "message", "call",
        "notification", "battery", "energy", "usage", "consumption", "meter",
        "voltage", "watt", "watts", "kwh", "amp", "amps", "bill", "cost",
        "sound", "noise", "dust", "pm25", "voc", "radar",
        // Unsupported light/sensor actions and adjustments
        "dim", "dimmer", "bright", "brighten", "brighter", "brightness", "darken",
        "darker", "color", "colour", "hue", "rgb", "warmth", "flash", "blink",
        "strobe", "fade", "pulse", "toggle", "flip", "cycle", "reset", "calibrate",
        "increase", "decrease", "raise", "lower", "adjust", "change", "modify",
        "update", "keep", "maintain", "target", "reboot", "restart",
        // Temporal, historical, aggregation, and unit modifiers
        "yesterday", "tomorrow", "last", "next", "ago", "later", "history",
        "historical", "log", "logs", "trend", "graph", "chart", "average", "avg",
        "mean", "max", "maximum", "min", "minimum", "compare", "difference",
        "every", "daily", "weekly", "hourly", "second", "seconds", "minute",
        "minutes", "hour", "hours", "day", "days", "week", "weeks",
        "celsius", "fahrenheit", "kelvin", "degree", "degrees", "deg", "percent",
        "percentage", "lux", "lumen", "lumens", "rh",
        // Plural sensor nouns suggesting multiple readings
        "temperatures", "humidities",
    };

    // Additional rejections that apply only when intent is Light (no read-light tool).
    static const std::unordered_set<std::string_view> light_query_reject_words = {
        "status", "state", "check", "read", "get", "show", "tell", "report",
        "measure", "what", "what's", "whats", "how", "is", "are", "was", "were",
        "has", "have", "do", "does", "did", "level", "lux", "sensor", "sensors",
        "intensity", "reading", "value",
    };

    // Additional rejections that apply only when intent is a read-only sensor.
    static const std::unordered_set<std::string_view> sensor_action_reject_words = {
        "set", "make", "put", "turn", "switch", "power", "enable", "disable",
        "activate", "deactivate", "shut", "open", "close", "start",
    };

    // Detect "a/c" if written with slash, which tokenizes to adjacent "a", "c".
    const bool has_slash_ac = normalized.find("a/c") != std::string::npos;
    if (has_slash_ac) {
        return {};
    }

    bool has_temp = false;
    bool has_humidity = false;
    bool has_light = false;
    bool has_on = false;
    bool has_off = false;

    std::vector<std::size_t> room_word_indices;
    std::vector<std::pair<std::size_t, int>> number_tokens;  // (index, 1..3 or 0 invalid)

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string_view tok = tokens[i];

        // Allow "no" solely as abbreviation in "room no. 2" / "room no 2".
        if (tok == "no") {
            const bool prev_is_room = (i > 0 && tokens[i - 1] == "room");
            const bool next_is_num = (i + 1 < tokens.size() && classify_number_token(tokens[i + 1]) != -1);
            if (!(prev_is_room && next_is_num)) {
                return {};
            }
            continue;
        }

        // Distinguish ordinal "second" (2nd room) from time unit "second".
        if (tok == "second") {
            const bool adjacent_to_room =
                (i + 1 < tokens.size() && tokens[i + 1] == "room") ||
                (i > 0 && tokens[i - 1] == "room");
            if (!adjacent_to_room) {
                return {};
            }
        } else if (contains_word(reject_words, tok)) {
            return {};
        }

        if (tok == "temperature" || tok == "temp") {
            has_temp = true;
        } else if (tok == "humidity" || tok == "humid") {
            has_humidity = true;
        } else if (tok == "light" || tok == "lights" || tok == "lamp" || tok == "lamps") {
            has_light = true;
        } else if (tok == "room") {
            room_word_indices.push_back(i);
        } else if (tok == "off") {
            has_off = true;
        } else if (is_on_cue(tokens, i)) {
            has_on = true;
        }

        const int num = classify_number_token(tok);
        if (num != -1) {
            number_tokens.emplace_back(i, num);
        }
    }

    // Require exactly one intent.
    const int intent_count = (has_temp ? 1 : 0) + (has_humidity ? 1 : 0) + (has_light ? 1 : 0);
    if (intent_count != 1) {
        return {};
    }

    // Require exactly one "room" reference and exactly one numeric token overall.
    if (room_word_indices.size() != 1 || number_tokens.size() != 1) {
        return {};
    }

    const std::size_t room_idx = room_word_indices[0];
    const std::size_t num_idx = number_tokens[0].first;
    const int room_value = number_tokens[0].second;
    if (room_value < 1 || room_value > 3) {
        return {};
    }

    // Verify the numeric token is directly attached to "room":
    //   "room 2", "room no 2", "room num 2", "room number 2", or "2nd room" / "second room".
    bool room_attached = false;
    if (num_idx == room_idx + 1 || num_idx + 1 == room_idx) {
        room_attached = true;
    } else if (num_idx == room_idx + 2) {
        const std::string_view between = tokens[room_idx + 1];
        if (between == "no" || between == "num" || between == "number") {
            room_attached = true;
        }
    }
    if (!room_attached) {
        return {};
    }

    if (has_temp) {
        for (const auto& tok : tokens) {
            if (contains_word(sensor_action_reject_words, tok)) {
                return {};
            }
        }
        return ToolCall{Tool::Temperature, room_value, false};
    }

    if (has_humidity) {
        for (const auto& tok : tokens) {
            if (contains_word(sensor_action_reject_words, tok)) {
                return {};
            }
        }
        return ToolCall{Tool::Humidity, room_value, false};
    }

    // Light actuation: reject status queries, conflicting polarity, or missing on/off.
    for (const auto& tok : tokens) {
        if (contains_word(light_query_reject_words, tok)) {
            return {};
        }
    }
    if (has_on == has_off) {
        return {};
    }
    return ToolCall{Tool::Light, room_value, has_on};
}

std::string to_json(const ToolCall& call) {
    if (call.room >= 1 && call.room <= 3) {
        switch (call.tool) {
            case Tool::Temperature:
                return "{\"tool\":\"temperature\",\"room\":" + std::to_string(call.room) + "}";
            case Tool::Humidity:
                return "{\"tool\":\"humidity\",\"room\":" + std::to_string(call.room) + "}";
            case Tool::Light:
                return "{\"tool\":\"light\",\"room\":" + std::to_string(call.room) +
                       ",\"on\":" + (call.on ? "true" : "false") + "}";
            case Tool::None:
                break;
        }
    }
    return "{\"tool\":\"none\"}";
}

std::string handle_line(std::string_view line) {
    return to_json(parse_request(line));
}

}  // namespace sid::baseline
