#include "parser.hpp"

#include <iostream>
#include <string>
#include <string_view>

namespace {

int g_failures = 0;
int g_total = 0;

void expect_json(std::string_view input, std::string_view expected) {
    ++g_total;
    const std::string actual = sid::baseline::handle_line(input);
    if (actual != expected) {
        ++g_failures;
        std::cerr << "FAIL: input=\"" << input << "\" expected=" << expected
                  << " actual=" << actual << '\n';
    }
}

void test_supported_requests() {
    // Temperature
    expect_json("What is the temperature in room 1?", R"({"tool":"temperature","room":1})");
    expect_json("Check room 2 temperature.", R"({"tool":"temperature","room":2})");
    expect_json("Read the temp for room three", R"({"tool":"temperature","room":3})");
    expect_json("Room no. 2 temperature please", R"({"tool":"temperature","room":2})");
    expect_json("Get the current air temperature in room #1", R"({"tool":"temperature","room":1})");
    expect_json("second room temperature", R"({"tool":"temperature","room":2})");
    expect_json("1st room temp", R"({"tool":"temperature","room":1})");
    expect_json("temperature in room-3\r", R"({"tool":"temperature","room":3})");

    // Humidity
    expect_json("How humid is room 1?", R"({"tool":"humidity","room":1})");
    expect_json("Tell me the humidity in room 2.", R"({"tool":"humidity","room":2})");
    expect_json("Room 3 humidity", R"({"tool":"humidity","room":3})");
    expect_json("Please read the humidity sensor in room #2", R"({"tool":"humidity","room":2})");
    expect_json("3rd room humidity", R"({"tool":"humidity","room":3})");
    expect_json("Check humidity for room one", R"({"tool":"humidity","room":1})");

    // Light actuation
    expect_json("Please turn on the light in room 1.", R"({"tool":"light","room":1,"on":true})");
    expect_json("Switch off room 2 lights", R"({"tool":"light","room":2,"on":false})");
    expect_json("Turn the lamp in the third room on", R"({"tool":"light","room":3,"on":true})");
    expect_json("Could you turn off the light in room 1?", R"({"tool":"light","room":1,"on":false})");
    expect_json("Set room 2 light to on", R"({"tool":"light","room":2,"on":true})");
    expect_json("Power on the light in room 3", R"({"tool":"light","room":3,"on":true})");
    expect_json("Room 1 light off", R"({"tool":"light","room":1,"on":false})");
    expect_json("Shut off the light in room 2", R"({"tool":"light","room":2,"on":false})");
    expect_json("Turn-on room 3 lamp", R"({"tool":"light","room":3,"on":true})");
    expect_json("Turn off the light on the desk in room 2", R"({"tool":"light","room":2,"on":false})");
    expect_json("Turn on the light on the wall in room 1", R"({"tool":"light","room":1,"on":true})");
    expect_json("Current humidity in room 3", R"({"tool":"humidity","room":3})");
}

void test_missing_and_invalid_arguments() {
    expect_json("", R"({"tool":"none"})");
    expect_json("   \t  \r", R"({"tool":"none"})");
    expect_json("Hello, how are you?", R"({"tool":"none"})");
    expect_json("What is the temperature?", R"({"tool":"none"})");
    expect_json("Humidity please", R"({"tool":"none"})");
    expect_json("Turn on the light", R"({"tool":"none"})");
    expect_json("Light in room 2", R"({"tool":"none"})");
    expect_json("Turn on room 2", R"({"tool":"none"})");
    expect_json("Turn on light 2", R"({"tool":"none"})");

    // Invalid rooms
    expect_json("Temperature in room 0", R"({"tool":"none"})");
    expect_json("Temperature in room 4", R"({"tool":"none"})");
    expect_json("Temperature in room -1", R"({"tool":"none"})");
    expect_json("Temperature in room 1.5", R"({"tool":"none"})");
    expect_json("Temperature in room 2.0", R"({"tool":"none"})");
    expect_json("Temperature in room 01", R"({"tool":"none"})");
    expect_json("Temperature in room 10", R"({"tool":"none"})");
    expect_json("Humidity in room four", R"({"tool":"none"})");
    expect_json("Humidity in fourth room", R"({"tool":"none"})");
    expect_json("Humidity in the kitchen", R"({"tool":"none"})");
    expect_json("Turn off the light in the bedroom", R"({"tool":"none"})");
    expect_json("Turn off the light in the living room", R"({"tool":"none"})");
    expect_json("Turn off the light in room 2 for 3 minutes", R"({"tool":"none"})");
}

void test_ambiguity_and_multiple_intents() {
    expect_json("Temperature in room 1 and room 2", R"({"tool":"none"})");
    expect_json("Temperature in room 1, 2", R"({"tool":"none"})");
    expect_json("Temperature in room 1 or room 2", R"({"tool":"none"})");
    expect_json("Humidity in rooms 1-3", R"({"tool":"none"})");
    expect_json("Turn off all lights", R"({"tool":"none"})");
    expect_json("Turn on the light in every room", R"({"tool":"none"})");
    expect_json("Temperature and humidity in room 1", R"({"tool":"none"})");
    expect_json("Turn on the light and check temperature in room 2", R"({"tool":"none"})");
    expect_json("Turn on and off the light in room 1", R"({"tool":"none"})");
    expect_json("Turn the light on/off in room 1", R"({"tool":"none"})");
    expect_json("Temperature in room 1; turn off light in room 1", R"({"tool":"none"})");
    expect_json("Room 1 temperature in room 1", R"({"tool":"none"})");
    expect_json("Check temperature in room 1 or humidity", R"({"tool":"none"})");
    expect_json("Turn on the light in room 2 maybe", R"({"tool":"none"})");
}

void test_negations_and_unsupported_actions() {
    expect_json("Do not turn on the light in room 1", R"({"tool":"none"})");
    expect_json("Don't turn off the light in room 2", R"({"tool":"none"})");
    expect_json("Don\xE2\x80\x99t check room 3 temperature", R"({"tool":"none"})");
    expect_json("Never turn off the light in room 1", R"({"tool":"none"})");
    expect_json("No light in room 2", R"({"tool":"none"})");
    expect_json("Stop the light in room 1", R"({"tool":"none"})");
    expect_json("Cancel turning on the light in room 1", R"({"tool":"none"})");

    // Light state queries (no read-light tool in protocol)
    expect_json("Is the light on in room 1?", R"({"tool":"none"})");
    expect_json("Check if the light in room 2 is off", R"({"tool":"none"})");
    expect_json("What is the light status in room 3?", R"({"tool":"none"})");
    expect_json("Read the light sensor in room 1", R"({"tool":"none"})");

    // Unsupported actions and devices
    expect_json("Toggle the light in room 1", R"({"tool":"none"})");
    expect_json("Dim the light in room 2", R"({"tool":"none"})");
    expect_json("Set light in room 3 to 50%", R"({"tool":"none"})");
    expect_json("Change room 1 light color to blue", R"({"tool":"none"})");
    expect_json("Set temperature in room 1 to 22", R"({"tool":"none"})");
    expect_json("Increase humidity in room 2", R"({"tool":"none"})");
    expect_json("Turn on the temperature in room 1", R"({"tool":"none"})");
    expect_json("Turn on the fan in room 3", R"({"tool":"none"})");
    expect_json("Turn on the a/c in room 2", R"({"tool":"none"})");
    expect_json("Lock the door in room 1", R"({"tool":"none"})");
    expect_json("What was the temperature in room 1 yesterday?", R"({"tool":"none"})");
    expect_json("Schedule room 2 light on tomorrow", R"({"tool":"none"})");
    expect_json("Temperature in room 1 in Fahrenheit", R"({"tool":"none"})");
    expect_json("Average humidity in room 2", R"({"tool":"none"})");
    expect_json("Turn on the humidifier in room 1", R"({"tool":"none"})");
    expect_json("If it is humid in room 1, turn on the light", R"({"tool":"none"})");
    expect_json("temperature in room 1\ntemperature in room 2", R"({"tool":"none"})");
    expect_json(R"({"tool":"temperature","room":1})", R"({"tool":"none"})");
}

void test_serializer_guards() {
    using sid::baseline::Tool;
    using sid::baseline::ToolCall;
    ++g_total;
    if (sid::baseline::to_json(ToolCall{Tool::Temperature, 0, false}) != R"({"tool":"none"})" ||
        sid::baseline::to_json(ToolCall{Tool::Humidity, 4, false}) != R"({"tool":"none"})" ||
        sid::baseline::to_json(ToolCall{Tool::Light, -1, true}) != R"({"tool":"none"})") {
        ++g_failures;
        std::cerr << "FAIL: to_json did not reject out-of-range room\n";
    }
}

}  // namespace

int main() {
    test_supported_requests();
    test_missing_and_invalid_arguments();
    test_ambiguity_and_multiple_intents();
    test_negations_and_unsupported_actions();
    test_serializer_guards();

    if (g_failures != 0) {
        std::cerr << g_failures << " / " << g_total << " checks failed\n";
        return 1;
    }
    std::cout << "All " << g_total << " baseline parser checks passed.\n";
    return 0;
}
