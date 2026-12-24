#pragma once
#include <iostream>

#include "absl/flags/flag.h"

namespace absl {
inline void ParseCommandLine(int argc, char* argv[]) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t equals = arg.find('=');
    if (arg.rfind("--", 0) != 0 || equals == std::string::npos ||
        !FlagSetters().count(arg.substr(2, equals - 2))) {
      std::cerr << "unknown argument " << arg << "\n";
      std::exit(2);
    }
    FlagSetters()[arg.substr(2, equals - 2)](arg.substr(equals + 1));
  }
}
}  // namespace absl
