#include "parser.hpp"

#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    if (argc > 1) {
        const std::string_view arg = argv[1];
        if (argc == 2 && (arg == "-h" || arg == "--help")) {
            std::cout << "Usage: sid-baseline\n"
                      << "Reads one English request per line from stdin and prints one strict JSON\n"
                      << "tool-call line per request to stdout.\n";
            return 0;
        }
        std::cerr << "sid-baseline: unexpected arguments (expected none)\n";
        return 2;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        std::cout << sid::baseline::handle_line(line) << '\n';
        if (!std::cout) {
            std::cerr << "sid-baseline: write error\n";
            return 1;
        }
    }
    if (std::cin.bad()) {
        std::cerr << "sid-baseline: read error\n";
        return 1;
    }
    return 0;
}
