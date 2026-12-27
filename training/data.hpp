#pragma once

#include "model.hpp"

namespace sid::data {

struct ToolPair {
    std::string request, response;
};

inline const std::vector<std::string> pretrain{
    "A blue lamp glows beside the door.",
    "Rain gathers in a cup by the window.",
    "The small room feels cool at dawn.",
    "Mira leaves a note on the wooden bench.",
    "The garden stays damp after the rain.",
    "A sparrow calls from the low wall.",
    "The upstairs room is warm today.",
    "The reading lamp is off before sunrise.",
    "Humidity rises near the open window.",
    "A warm light spills across the floor.",
    "The air in room 1 feels dry.",
    "The light in room 3 is bright.",
    "Room 2 has a narrow shelf by the sink.",
    "I check the temperature before opening the door.",
    "We turn on a lamp to read the map.",
    "Please close the door to the quiet room.",
    "Room 1 feels cooler when the fan is on.",
    "I read the gauge beside the lamp.",
    "Soft light fills the hall after dusk.",
    "The porch feels warm under the evening sky.",
    "We leave the light off while the sun is up.",
    "A paper boat drifts past the steps.",
    "The temperature falls as evening comes.",
    "Sam places the dry towel near the fan.",
};

inline const std::vector<std::string> pretrain_dev{
    "A yellow lamp shines over the desk.",
    "Cold air slips beneath the door.",
    "We read the gauge before lunch.",
    "A wet coat hangs on the quiet porch.",
};

inline std::string sensor(const std::string& name, int room) {
    return "{\"tool\":\"" + name + "\",\"room\":" + std::to_string(room) + "}";
}

inline std::string light(int room, bool on) {
    return "{\"tool\":\"light\",\"room\":" + std::to_string(room) +
        ",\"on\":" + (on ? "true" : "false") + "}";
}

inline const std::string none = "{\"tool\":\"none\"}";

inline std::vector<ToolPair> tune() {
    std::vector<ToolPair> pairs;
    for (int room : {1, 2, 3}) {
        const std::string place = "room " + std::to_string(room);
        const auto temperature = sensor("temperature", room);
        pairs.push_back({"Check the temperature in " + place + ".", temperature});
        pairs.push_back({"What is the " + place + " temperature?", temperature});
        pairs.push_back({"Get the temperature for " + place + ".", temperature});
        if (room != 3) {
            const auto humidity = sensor("humidity", room);
            pairs.push_back({"Check the humidity in " + place + ".", humidity});
            pairs.push_back({"What is the " + place + " humidity?", humidity});
            pairs.push_back({"Get the humidity for " + place + ".", humidity});
        }
        if (room != 3) {
            pairs.push_back({"Turn on the light in " + place + ".", light(room, true)});
            pairs.push_back({"Switch the " + place + " light on.", light(room, true)});
            pairs.push_back({"Set the light in " + place + " to on.", light(room, true)});
        }
        if (room != 1) {
            pairs.push_back({"Turn off the light in " + place + ".", light(room, false)});
            pairs.push_back({"Switch the " + place + " light off.", light(room, false)});
            pairs.push_back({"Set the light in " + place + " to off.", light(room, false)});
        }
    }
    for (const auto* request : {"Open the curtains.", "Tell me a joke.", "Turn on the oven.",
                                "Set my alarm for nine.", "How old is the house?",
                                "Water the plants in room 2.", "Read the temperature in room 4."}) {
        pairs.push_back({request, none});
    }
    return pairs;
}

inline const std::vector<ToolPair> tune_dev{
    {"Read the temperature in room 2.", sensor("temperature", 2)},
    {"Tell me the humidity for room 1.", sensor("humidity", 1)},
    {"Show the humidity reading for room 3.", sensor("humidity", 3)},
    {"Please switch off the room 1 light.", light(1, false)},
    {"Make the light in room 3 come on.", light(3, true)},
    {"Could you darken room 2?", light(2, false)},
    {"Play a song in room 1.", none},
};

}  // namespace sid::data
