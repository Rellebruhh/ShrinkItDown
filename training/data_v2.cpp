#include "data_v2.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace sid::data_v2 {
namespace {

std::string replace_all(std::string text, const std::string& from, const std::string& to) {
    std::size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
    return text;
}

void add_lines_1(std::vector<TaggedLine>& out, const char* family,
                 std::initializer_list<const char*> templates,
                 std::initializer_list<const char*> slot_a) {
    for (const char* tpl : templates) {
        for (const char* a : slot_a) {
            out.push_back({family, replace_all(tpl, "{a}", a)});
        }
    }
}

void add_lines_2(std::vector<TaggedLine>& out, const char* family,
                 std::initializer_list<const char*> templates,
                 std::initializer_list<const char*> slot_a,
                 std::initializer_list<const char*> slot_b) {
    for (const char* tpl : templates) {
        for (const char* a : slot_a) {
            for (const char* b : slot_b) {
                std::string s = replace_all(tpl, "{a}", a);
                s = replace_all(s, "{b}", b);
                out.push_back({family, std::move(s)});
            }
        }
    }
}

void add_lines_pairs(std::vector<TaggedLine>& out, const char* family,
                     std::initializer_list<const char*> templates,
                     std::initializer_list<const char*> rooms) {
    for (const char* tpl : templates) {
        for (const char* a : rooms) {
            for (const char* b : rooms) {
                if (std::string(a) == b) continue;
                std::string s = replace_all(tpl, "{a}", a);
                s = replace_all(s, "{b}", b);
                out.push_back({family, std::move(s)});
            }
        }
    }
}

void add_room_tools(std::vector<TaggedToolPair>& out, const char* family,
                    const char* category, const char* tool,
                    std::initializer_list<const char*> templates) {
    for (int room : {1, 2, 3}) {
        const std::string r = std::to_string(room);
        const std::string resp = sid::data::sensor(tool, room);
        for (const char* tpl : templates) {
            out.push_back({family, category, replace_all(tpl, "{r}", r), resp});
        }
    }
}

void add_light_tools(std::vector<TaggedToolPair>& out, const char* family,
                     bool on, std::initializer_list<const char*> templates) {
    for (int room : {1, 2, 3}) {
        const std::string r = std::to_string(room);
        const std::string resp = sid::data::light(room, on);
        for (const char* tpl : templates) {
            out.push_back({family, "light", replace_all(tpl, "{r}", r), resp});
        }
    }
}

void add_none_tools(std::vector<TaggedToolPair>& out, const char* family,
                    std::initializer_list<const char*> requests) {
    for (const char* req : requests) {
        out.push_back({family, "none", req, sid::data::none});
    }
}

std::vector<TaggedLine> build_pretrain() {
    std::vector<TaggedLine> out;

    // Family 1: pt_sensor_reading - direct observations from household instruments.
    add_lines_2(out, "pt_sensor_reading",
        {
            "The {a} in room 1 reads {b} this morning.",
            "On the wall of room 2, the {a} shows {b}.",
            "Our spare {a} in room 3 stays {b} after sunset.",
        },
        {"wall thermometer", "digital hygrometer", "brass gauge", "desk sensor", "dial meter"},
        {"steady", "lower", "higher", "unchanged"}
    );  // 60

    // Family 2: pt_sensor_trend - temporal changes in indoor air and lighting.
    add_lines_2(out, "pt_sensor_trend",
        {
            "Indoor {a} drops slowly when {b}.",
            "Most evenings, {a} settles down once {b}.",
        },
        {"temperature", "humidity", "room warmth", "moisture"},
        {"the north window opens", "cool rain begins", "the fan runs quietly", "the sun goes down", "the radiator clicks off"}
    );  // 40
    add_lines_2(out, "pt_sensor_trend",
        {
            "Before dawn, {a} drifts lower while {b}.",
        },
        {"temperature", "humidity", "room warmth", "moisture"},
        {"the house stays quiet", "cool air blows past", "the hallway stays open", "clouds block the sun", "the heater rests"}
    );  // 20 -> total 60

    // Family 3: pt_sensor_numbers - numeric readings and units in natural prose.
    add_lines_2(out, "pt_sensor_numbers",
        {
            "At noon, room {a} stood at {b} degrees Celsius.",
            "Yesterday evening, room {a} held {b} percent humidity.",
            "The notebook lists room {a} near {b} degrees before lunch.",
        },
        {"1", "2", "3"},
        {"18", "19", "20", "21", "22"}
    );  // 45 (note: humidity 18-22 is dry winter air, plausible; let's split humidity realistic values below!)

    // Wait: fix realism! Let's pop those 15 humidity rows with 18-22 and write realistic 38-58% humidity.
    {
        std::vector<TaggedLine> fixed;
        fixed.reserve(out.size());
        for (auto& line : out) {
            if (line.text.find("percent humidity") == std::string::npos) {
                fixed.push_back(std::move(line));
            }
        }
        out = std::move(fixed);
    }
    add_lines_2(out, "pt_sensor_numbers",
        {
            "Yesterday evening, room {a} held {b} percent humidity.",
            "A quick note shows room {a} near {b} percent moisture.",
        },
        {"1", "2", "3"},
        {"38", "42", "45", "51", "56"}
    );  // 30 -> total pt_sensor_numbers = 60

    // Family 4: pt_room_atmosphere - sensory descriptions of rooms.
    add_lines_2(out, "pt_room_atmosphere",
        {
            "Room {a} feels {b} beside the window frame.",
            "After sweeping, room {a} looks {b} in the afternoon.",
            "Early visitors notice that room {a} stays {b}.",
        },
        {"1", "2", "3"},
        {"calm and bright", "cool and quiet", "warm and tidy", "dry and breezy", "dim and restful"}
    );  // 45

    // Family 5: pt_room_compare - pairwise room comparisons (a != b).
    add_lines_pairs(out, "pt_room_compare",
        {
            "Room {a} stays warmer than room {b} during winter.",
            "The ceiling lamp in room {a} looks brighter than room {b}.",
            "Air moves faster between room {a} and room {b}.",
            "Humidity lingers longer in room {a} than in room {b}.",
            "We keep extra blankets in room {a} rather than room {b}.",
            "Sunlight reaches room {a} before it warms room {b}.",
            "The floorboard near room {a} creaks more than room {b}.",
            "Footsteps echo less in room {a} than in room {b}.",
        },
        {"1", "2", "3"}
    );  // 48

    // Family 6: pt_device_state - household fixtures, switches, and closures.
    add_lines_2(out, "pt_device_state",
        {
            "The {a} remains {b} until someone checks the hallway.",
            "I noticed the {a} was {b} when I carried the mail inside.",
            "Please verify that the {a} stays {b} overnight.",
        },
        {"reading lamp", "ceiling fan", "hall sconce", "desk light", "porch bulb"},
        {"switched off", "turned on", "wiped clean"}
    );  // 45
    add_lines_2(out, "pt_device_state",
        {
            "The {a} stays {b} whenever we leave for errands.",
            "Dad left the {a} {b} to keep the hallway steady.",
            "Check that the {a} is {b} before going upstairs.",
        },
        {"vent flap", "side window", "back shutter"},
        {"firmly latched", "propped open", "tightly shut"}
    );  // 27 -> total 72

    // Family 7: pt_device_care - maintenance and practical routines.
    add_lines_2(out, "pt_device_care",
        {
            "{a} dusted the {b} with a soft cotton cloth.",
            "{a} cleaned the front of the {b} on Sunday.",
            "{a} wrote a reminder about the {b} on the fridge.",
        },
        {"Nora", "David", "Tessa", "Owen"},
        {"wall thermometer", "ceiling light", "air vent", "hygrometer", "timer clock"}
    );  // 60

    // Family 8: pt_grammar_questions - varied interrogative syntax.
    add_lines_2(out, "pt_grammar_questions",
        {
            "Did {a} remember to bring the {b} before leaving?",
            "Why did {a} leave the {b} out late at night?",
            "Has {a} seen where the spare {b} went?",
            "Should {a} move the {b} closer to the desk?",
        },
        {"Mira", "Ben", "Hana", "Leo"},
        {"folder", "notebook", "kettle", "lantern"}
    );  // 64

    // Family 9: pt_grammar_conditionals - complex clauses, commas, semicolons.
    add_lines_2(out, "pt_grammar_conditionals",
        {
            "If {a}, we usually {b}.",
            "Whenever {a}; it helps to {b}.",
        },
        {
            "the wind picks up",
            "fog settles over the yard",
            "guests arrive early",
            "the soup finishes simmering",
            "a storm rolls past",
        },
        {
            "latch the tall side window",
            "set the extra chairs out",
            "boil water for black tea",
            "check the front porch step",
        }
    );  // 40 (note: fix semicolon grammar -> comma! Let's rewrite the second template cleanly below.)
    {
        for (auto& line : out) {
            if (line.family == "pt_grammar_conditionals" && line.text.find("Whenever ") == 0) {
                line.text = replace_all(line.text, "; it helps to ", ", it helps to ");
            }
        }
    }

    // Family 10: pt_grammar_imperatives - short directives, contractions, exclamations.
    add_lines_1(out, "pt_grammar_imperatives",
        {
            "Don't forget to label the {a}!",
            "Leave the {a} beside the front bench.",
            "Bring back the {a}; we'll need it tonight.",
            "Keep your eyes on the {a} while it dries.",
            "Hold on! Someone moved the {a} again.",
        },
        {"red folder", "toolbox", "glass jar", "wool scarf", "wooden tray", "canvas bag"}
    );  // 30

    // Family 11: pt_everyday_kitchen - unrelated cooking and meal preparation prose.
    add_lines_2(out, "pt_everyday_kitchen",
        {
            "For lunch, we made {a} with {b}.",
            "The recipe pairs {a} with a pinch of {b}.",
            "She packed {a} and a small jar of {b}.",
        },
        {"warm toast", "tomato soup", "green salad"},
        {"fresh herbs", "roasted garlic", "black pepper", "olive oil"}
    );  // 36
    add_lines_2(out, "pt_everyday_kitchen",
        {
            "For breakfast, we served {a} topped with {b}.",
            "Kids enjoyed {a} beside a bowl of {b}.",
        },
        {"oatmeal", "baked apples", "plain yogurt"},
        {"cinnamon", "sliced pears", "toasted nuts", "maple syrup"}
    );  // 24 -> total 60

    // Family 12: pt_everyday_outdoor - weather, garden, and neighborhood prose.
    add_lines_2(out, "pt_everyday_outdoor",
        {
            "{a} settled across the {b} just after six.",
            "Two crows hopped along the {b} beneath the {a}.",
            "Children walked past the {b} despite the {a}.",
        },
        {"light mist", "bright sun", "cool breeze", "early frost"},
        {"stone path", "back fence", "cedar hedge", "brick wall", "garden gate"}
    );  // 60

    // Family 13: pt_everyday_work_study - books, hobbies, errands, travel.
    add_lines_2(out, "pt_everyday_work_study",
        {
            "I spent an hour {a} before walking past the {b}.",
            "He enjoys {a}, even on busy days near the {b}.",
        },
        {"sketching birds", "mending socks", "sorting stamps", "reading essays", "tuning a guitar"},
        {"river bridge", "city library", "bus stop", "train station", "corner shop"}
    );  // 50

    // Family 14: pt_everyday_curated - hand-crafted varied prose & punctuation.
    add_lines_1(out, "pt_everyday_curated",
        {"{a}"},
        {
            "A thin bookmark slipped between pages forty and forty-one.",
            "Neither bus arrived on time, so we took the shaded lane.",
            "Every drawer holds string, tape, pencils, and old receipts.",
            "The violin case smells faintly of cedar and dry rosin.",
            "Bread cools faster on a wire rack than on a flat plate.",
            "Clouds parted briefly: three silver gulls wheeled overhead.",
            "Our neighbor borrowed a ladder to trim the lower branches.",
            "Postcards from coastal towns line the narrow kitchen shelf.",
            "He typed the outline quickly, then revised every verb.",
            "Rain tapped a steady rhythm against the tin shed roof.",
            "The kitten chased a shadow from the rug to the stairs.",
            "Two cyclists paused at the crosswalk under yellow leaves.",
            "Her handwriting slants gently across the blue-lined paper.",
            "Gravel crunched beneath our boots along the canal towpath.",
            "An old radio murmured softly during the evening broadcast.",
            "We folded clean laundry while the kettle hissed awake.",
            "Small ferns thrive in the cool corner behind the bricks.",
            "The grocer weighed three pears, two plums, and a squash.",
            "A brass key hung on the second peg beside the coat rack.",
            "Wait until the paint dries before closing the hall door.",
            "Why are the sparrows louder right before a sudden shower?",
            "Yes, I packed the spare umbrella and the train timetable.",
            "No one answered the bell, so I left the parcel inside.",
            "Three wooden chairs face the long table by the archway.",
            "Salt and pepper sat neatly beside a chipped blue bowl.",
            "Fresh basil brightened the broth without overpowering it.",
            "The library closes at eight on Fridays and five on Sundays.",
            "She fixed the loose hinge with two turns of a driver.",
            "Dry leaves gathered in tight spirals around the lamppost.",
            "Tomorrow's forecast promises mild air and scattered clouds.",
            "He hummed a slow tune while peeling oranges for dessert.",
            "A ferry horn echoed weakly across the misty harbor.",
            "Loose pages were clipped together with a copper binder.",
            "Mint tea tastes sharper when steeped for four full minutes.",
            "The bakery window fogged up on the coldest Tuesday yet.",
            "Someone chalked hopscotch squares across the quiet alley.",
            "Watch the bottom step: the evening dew makes it slick.",
            "My brother teaches fractions using sliced apples and tape.",
            "A stubborn zipper kept jamming near the collar seam.",
            "Evening shadows stretched cleanly across the empty field.",
        }
    );  // 40 -> total = 60+60+60+45+48+72+60+64+40+30+60+60+50+40 = 749!

    return out;
}

std::vector<TaggedLine> build_pretrain_dev() {
    std::vector<TaggedLine> out;

    // Completely separate dev template families (zero overlap with train families).
    // Dev family 1: pt_dev_sensor_log
    add_lines_2(out, "pt_dev_sensor_log",
        {
            "Morning logs from {a} listed {b} readings all week.",
            "Careful inspection showed {a} had {b} sensor output.",
        },
        {"room 1", "room 2", "room 3"},
        {"stable", "drifting", "lower"}
    );  // 18

    // Dev family 2: pt_dev_room_view
    add_lines_2(out, "pt_dev_room_view",
        {
            "Pale {a} drifted across the {b} in quiet lines.",
            "Through the glass, {a} highlighted the {b} clearly.",
        },
        {"daylight", "amber glow", "winter sun"},
        {"oak desk", "plaster wall", "woven rug"}
    );  // 18

    // Dev family 3: pt_dev_device_note
    add_lines_2(out, "pt_dev_device_note",
        {
            "Earlier today, {a} replaced the worn {b} upstairs.",
            "After dinner, {a} tested each spare {b} twice.",
        },
        {"Clara", "Samir", "June"},
        {"switch plate", "gauge clip", "lamp cord"}
    );  // 18

    // Dev family 4: pt_dev_everyday_short
    add_lines_1(out, "pt_dev_everyday_short",
        {"{a}"},
        {
            "Cold drizzle blurred the distant hills all afternoon.",
            "Marcus shelved the dictionaries by size rather than color.",
            "A small wren perched atop the rusty mailbox lid.",
            "Cinnamon scented the hallway long after the scones baked.",
            "Their canoe slid silently past reeds and floating bark.",
            "Can you spare a postage stamp for this heavy letter?",
            "Before turning in, lock the back latch and wind the clock.",
            "Purple asters lined the curb beside the elementary school.",
            "The pianist slowed slightly entering the final quiet bars.",
            "Two loaves rose unevenly, yet both tasted wonderfully crisp.",
            "Check your pockets: I spotted a silver coin near the mat.",
            "Paper lanterns swayed lightly above the narrow courtyard.",
            "She sketched a rough map using pencil stubs and ruler.",
            "Traffic thinned sharply once the late movie ended.",
            "Green moss softened the seam between concrete slabs.",
            "Whenever winter nears, geese pass south over the pond.",
            "That cracked saucer still holds paper clips and tacks.",
            "A gentle breeze flipped three pages of the open atlas.",
            "Please rinse the thermos before packing tomorrow's cocoa.",
            "Freshly sharpened pencils rolled gently toward the edge.",
        }
    );  // 20

    // Dev family 5: pt_dev_grammar_pair
    add_lines_2(out, "pt_dev_grammar_pair",
        {
            "Although {a}, the {b} stayed remarkably calm.",
        },
        {"thunder rolled nearby", "traffic grew noisy", "night arrived early"},
        {"small dog", "old porch", "side yard", "back parlor"}
    );  // 12 -> total dev = 86!

    return out;
}

std::vector<TaggedToolPair> build_tune() {
    std::vector<TaggedToolPair> out;

    // --- TEMPERATURE (96 = 32 per room) ---
    add_room_tools(out, "temp_tr_imperative", "temperature", "temperature", {
        "Measure the temperature in room {r}.",
        "Fetch the room {r} temperature reading.",
        "Display temperature for room {r}.",
        "Inspect the temperature gauge in room {r}.",
        "Pull the current temperature of room {r}.",
        "Report the temperature inside room {r}.",
        "Query the room {r} temperature sensor.",
        "Grab the temperature in room {r}.",
        "Retrieve temperature data for room {r}.",
        "Find the current temperature in room {r}.",
    });  // 30

    add_room_tools(out, "temp_tr_question", "temperature", "temperature", {
        "What temperature does room {r} show?",
        "How cold is it in room {r}?",
        "What's the temperature inside room {r}?",
        "Can you read room {r}'s temperature?",
        "Would you check the room {r} temperature?",
        "What is the heat reading in room {r}?",
        "Could you fetch the room {r} temperature?",
        "Do you have the temperature for room {r}?",
        "How many degrees is room {r} right now?",
        "What does the thermometer say in room {r}?",
    });  // 30

    add_room_tools(out, "temp_tr_polite_short", "temperature", "temperature", {
        "Room {r} temperature, please.",
        "I need the temperature in room {r}.",
        "Give me the temperature of room {r}.",
        "Please report room {r}'s temperature.",
        "Show me the current room {r} temperature.",
        "Let me see the temperature in room {r}.",
        "Read the thermometer in room {r}.",
        "Check how warm room {r} is.",
        "Get the thermometer reading for room {r}.",
        "Please look up room {r} temperature.",
        "Need a temperature reading from room {r}.",
        "Temperature check for room {r}.",
    });  // 36 -> temp total = 96

    // --- HUMIDITY (96 = 32 per room) ---
    add_room_tools(out, "hum_tr_imperative", "humidity", "humidity", {
        "Measure the humidity in room {r}.",
        "Fetch the room {r} humidity reading.",
        "Display humidity for room {r}.",
        "Inspect the humidity gauge in room {r}.",
        "Pull the current humidity of room {r}.",
        "Report the humidity inside room {r}.",
        "Query the room {r} humidity sensor.",
        "Grab the humidity in room {r}.",
        "Retrieve humidity data for room {r}.",
        "Find the current humidity in room {r}.",
    });  // 30

    add_room_tools(out, "hum_tr_question", "humidity", "humidity", {
        "How humid is room {r}?",
        "How damp is it in room {r}?",
        "What's the humidity inside room {r}?",
        "Can you read room {r}'s humidity?",
        "Would you check the room {r} humidity?",
        "What is the moisture level in room {r}?",
        "Could you fetch the room {r} humidity?",
        "Do you have the humidity for room {r}?",
        "What percent humidity is room {r} now?",
        "What does the hygrometer say in room {r}?",
    });  // 30

    add_room_tools(out, "hum_tr_polite_short", "humidity", "humidity", {
        "Room {r} humidity, please.",
        "I need the humidity in room {r}.",
        "Give me the humidity of room {r}.",
        "Please report room {r}'s humidity.",
        "Show me the current room {r} humidity.",
        "Let me see the humidity in room {r}.",
        "Read the hygrometer in room {r}.",
        "Check how humid room {r} is.",
        "Get the hygrometer reading for room {r}.",
        "Please look up room {r} humidity.",
        "Need a humidity reading from room {r}.",
        "Humidity check for room {r}.",
    });  // 36 -> hum total = 96

    // --- LIGHT (96 = 16 per (room, on)) ---
    add_light_tools(out, "light_on_tr_direct", true, {
        "Switch the room {r} lamp to on.",
        "Power on room {r}'s light.",
        "Flip on the light in room {r}.",
        "Activate the room {r} light.",
        "Turn the lamp on in room {r}.",
        "Put the light on in room {r}.",
    });  // 18

    add_light_tools(out, "light_on_tr_polite", true, {
        "Please turn on the room {r} light.",
        "Can you switch room {r}'s light on?",
        "Could you turn on the lamp in room {r}?",
        "I need the light on in room {r}.",
        "Room {r} light on, please.",
    });  // 15

    add_light_tools(out, "light_on_tr_state", true, {
        "Enable the light inside room {r}.",
        "Illuminate room {r} by switching its light on.",
        "Switch the lamp in room {r} on.",
        "Please power on room {r}'s lamp.",
        "Set the lamp in room {r} to on.",
    });  // 15 -> light on = 48

    add_light_tools(out, "light_off_tr_direct", false, {
        "Switch off the light in room {r}.",
        "Power off room {r}'s light.",
        "Flip off the light in room {r}.",
        "Deactivate the room {r} light.",
        "Turn the lamp off in room {r}.",
        "Put the light off in room {r}.",
    });  // 18

    add_light_tools(out, "light_off_tr_polite", false, {
        "Please turn off the room {r} light.",
        "Can you switch room {r}'s light off?",
        "Could you shut off the light in room {r}?",
        "I need the light off in room {r}.",
        "Room {r} light off, please.",
    });  // 15

    add_light_tools(out, "light_off_tr_state", false, {
        "Disable the light inside room {r}.",
        "Cut the light in room {r}.",
        "Switch the lamp in room {r} off.",
        "Please power off room {r}'s lamp.",
        "Set the lamp in room {r} to off.",
    });  // 15 -> light off = 48, light total = 96

    // --- NONE / HARD & AMBIGUOUS NEGATIVES (96 = 16 per family) ---
    add_none_tools(out, "none_tr_invalid_room", {
        "Check the temperature in room 0.",
        "What is the humidity in room 4?",
        "Turn on the light in room 5.",
        "Read the temperature for room 6.",
        "Switch off the lamp in room 7.",
        "Get the humidity reading in room 8.",
        "Turn off the light in room 9.",
        "Measure the temperature in room 10.",
        "Check room 12 humidity, please.",
        "Put the light on in room 14.",
        "Read the thermometer in room 5.",
        "Power off room 4's light.",
        "How humid is room 0?",
        "How warm is room 6?",
        "Switch room 9's lamp on.",
        "Report humidity inside room 11.",
    });  // 16

    add_none_tools(out, "none_tr_other_location", {
        "Check the temperature in the kitchen.",
        "Read the humidity in the garage.",
        "Turn on the light in the attic.",
        "Switch off the basement light.",
        "What is the porch temperature?",
        "Measure humidity on the patio.",
        "Turn off the hallway lamp.",
        "Get the temperature for the pantry.",
        "Switch on the balcony light.",
        "How humid is the bathroom?",
        "Turn on the garden lights.",
        "Check the shed temperature.",
        "Switch off the lobby light.",
        "Read humidity inside the cellar.",
        "Put the stairwell light on.",
        "How warm is the living room?",
    });  // 16

    add_none_tools(out, "none_tr_multi_or_unspecified", {
        "Check the temperature in every room.",
        "Turn off all the lights.",
        "Read the humidity across the house.",
        "Which room is warmer right now?",
        "Switch on the lights in rooms 1 and 2.",
        "Turn off both lights in rooms 2 and 3.",
        "Get the temperature for all three rooms.",
        "How humid is it upstairs?",
        "Turn on the lamp downstairs.",
        "Check the humidity somewhere in the house.",
        "Compare temperature in room 1 and room 3.",
        "Turn on the light in room 1 or room 2.",
        "Which room has the highest humidity?",
        "Switch on every lamp right now.",
        "Read the temperature of each room.",
        "Show me the average house humidity.",
    });  // 16

    add_none_tools(out, "none_tr_unsupported_device", {
        "Turn on the fan in room 2.",
        "Close the blinds in room 1.",
        "Lock the door to room 3.",
        "Open the window in room 2.",
        "Start the heater in room 1.",
        "Turn on the dehumidifier in room 3.",
        "Play soft music in room 2.",
        "Mute the speaker in room 1.",
        "Switch off the television in room 3.",
        "Run the air purifier in room 2.",
        "Turn off the radiator in room 1.",
        "Start the kettle in room 3.",
        "Stop the vacuum in room 2.",
        "Turn on the projector in room 1.",
        "Switch off the humidifier in room 3.",
        "Open the curtains in room 2.",
    });  // 16

    add_none_tools(out, "none_tr_unsupported_param", {
        "Set the temperature in room 2 to 21 degrees.",
        "Dim the light in room 1 to half.",
        "Brighten the lamp in room 3 by twenty percent.",
        "Change the bulb color in room 2 to blue.",
        "Make the light in room 1 blink twice.",
        "Raise the humidity target in room 3 to 50.",
        "Cool room 2 down to 18 degrees.",
        "Heat room 1 up by three degrees.",
        "Schedule room 3's light for eight pm.",
        "Calibrate the thermometer in room 2.",
        "Reset the humidity sensor in room 1.",
        "Set a warm glow on the room 3 lamp.",
        "Flash the light in room 2 as an alert.",
        "Lower the thermostat setpoint in room 1.",
        "Replace the battery in room 3's sensor.",
        "Pause temperature logging in room 2.",
    });  // 16

    add_none_tools(out, "none_tr_ambiguous_prose", {
        "Why does humidity rise after rain?",
        "What does a temperature sensor measure?",
        "How long do LED lights usually last?",
        "Should I buy a lamp for room 2?",
        "Remind me to check room 1 tomorrow.",
        "Write a note about humidity in room 3.",
        "I wrote down room 2's temperature yesterday.",
        "Make room 1 feel lighter with a joke.",
        "Should I leave the light on in room 2?",
        "Tell me why room 3 feels so warm.",
        "Send an email about the broken lamp.",
        "Set a morning timer for fifteen minutes.",
        "What is the weather forecast outside?",
        "Add spare light bulbs to my shopping list.",
        "Translate warm lamp into French.",
        "Spell the word thermometer for me.",
    });  // 16 -> none total = 96, tune total = 384!

    return out;
}

std::vector<TaggedToolPair> build_tune_dev() {
    std::vector<TaggedToolPair> out;

    // Held-out template families for true dev evaluation (zero overlap with train families).
    // --- TEMPERATURE (18 = 6 per room) ---
    add_room_tools(out, "temp_dev_probe", "temperature", "temperature", {
        "Obtain the temperature readout in room {r}.",
        "Give the degree reading from room {r}.",
        "Check the thermal reading for room {r}.",
    });  // 9

    add_room_tools(out, "temp_dev_ask", "temperature", "temperature", {
        "May I know the temperature of room {r}?",
        "Mind checking room {r}'s temperature?",
        "Any update on the temperature in room {r}?",
    });  // 9 -> 18

    // --- HUMIDITY (18 = 6 per room) ---
    add_room_tools(out, "hum_dev_probe", "humidity", "humidity", {
        "Obtain the humidity readout in room {r}.",
        "Give the moisture reading from room {r}.",
        "Check the air-dampness gauge for room {r}.",
    });  // 9

    add_room_tools(out, "hum_dev_ask", "humidity", "humidity", {
        "May I know the humidity of room {r}?",
        "Mind checking room {r}'s humidity?",
        "Any update on the humidity in room {r}?",
    });  // 9 -> 18

    // --- LIGHT (18 = 3 per (room, on)) ---
    add_light_tools(out, "light_on_dev_alt", true, {
        "Switch room {r}'s lighting on.",
        "Please engage the light for room {r}.",
        "I'd like room {r}'s lamp turned on.",
    });  // 9

    add_light_tools(out, "light_off_dev_alt", false, {
        "Switch room {r}'s lighting off.",
        "Please shut down the light for room {r}.",
        "I'd like room {r}'s lamp turned off.",
    });  // 9 -> 18

    // --- NONE (18 = 3 per held-out negative family) ---
    add_none_tools(out, "none_dev_invalid_room", {
        "Obtain the temperature readout in room 4.",
        "Please engage the light for room 0.",
        "May I know the humidity of room 7?",
    });  // 3

    add_none_tools(out, "none_dev_other_location", {
        "Obtain the humidity readout in the loft.",
        "Switch the conservatory lighting off.",
        "May I know the temperature of the foyer?",
    });  // 3

    add_none_tools(out, "none_dev_multi_or_unspecified", {
        "Tell me the temperature across rooms 1 to 3.",
        "Shut down the lighting in both rooms.",
        "Report the humidity for any damp room.",
    });  // 3

    add_none_tools(out, "none_dev_unsupported_device", {
        "Please turn on the ceiling fan in room 1.",
        "Unlock the balcony door inside room 2.",
        "Mute the chime alert in room 3.",
    });  // 3

    add_none_tools(out, "none_dev_unsupported_param", {
        "Hold the room 2 temperature at 20 degrees.",
        "Fade the lamp in room 1 to thirty percent.",
        "Switch room 3's bulb to a green tint.",
    });  // 3

    add_none_tools(out, "none_dev_ambiguous_prose", {
        "Do houseplants enjoy high room humidity?",
        "Draft a checklist for checking room 2.",
        "What time does the grocery store close?",
    });  // 3 -> none total = 18, tune_dev total = 72!

    return out;
}

}  // namespace

const std::vector<TaggedLine>& pretrain_tagged() {
    static const std::vector<TaggedLine> data = build_pretrain();
    return data;
}

const std::vector<TaggedLine>& pretrain_dev_tagged() {
    static const std::vector<TaggedLine> data = build_pretrain_dev();
    return data;
}

const std::vector<TaggedToolPair>& tune_tagged() {
    static const std::vector<TaggedToolPair> data = build_tune();
    return data;
}

const std::vector<TaggedToolPair>& tune_dev_tagged() {
    static const std::vector<TaggedToolPair> data = build_tune_dev();
    return data;
}

std::vector<std::string> pretrain() {
    std::vector<std::string> out;
    out.reserve(pretrain_tagged().size());
    for (const auto& item : pretrain_tagged()) out.push_back(item.text);
    return out;
}

std::vector<std::string> pretrain_dev() {
    std::vector<std::string> out;
    out.reserve(pretrain_dev_tagged().size());
    for (const auto& item : pretrain_dev_tagged()) out.push_back(item.text);
    return out;
}

std::vector<sid::data::ToolPair> tune() {
    std::vector<sid::data::ToolPair> out;
    out.reserve(tune_tagged().size());
    for (const auto& item : tune_tagged()) out.push_back({item.request, item.response});
    return out;
}

std::vector<sid::data::ToolPair> tune_dev() {
    std::vector<sid::data::ToolPair> out;
    out.reserve(tune_dev_tagged().size());
    for (const auto& item : tune_dev_tagged()) out.push_back({item.request, item.response});
    return out;
}

}  // namespace sid::data_v2
