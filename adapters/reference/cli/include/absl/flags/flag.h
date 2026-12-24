// Stand-in for Abseil flags, so that Google's compare.cc builds unchanged.
// It reads --name=value and splits list values at commas. No scoring happens here.
#pragma once
#include <cstdlib>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace absl {
inline std::map<std::string, std::function<void(const std::string&)>>& FlagSetters() {
  static std::map<std::string, std::function<void(const std::string&)>> setters;
  return setters;
}
inline void Set(std::string* out, const std::string& text) { *out = text; }
inline void Set(float* out, const std::string& text) { *out = std::strtof(text.c_str(), nullptr); }
inline void Set(bool* out, const std::string& text) { *out = text == "true"; }
inline void Set(std::vector<std::string>* out, const std::string& text) {
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, ',');) out->push_back(item);
}
template <typename T>
struct Flag {
  Flag(const char* name, T initial) : value(initial) {
    FlagSetters()[name] = [this](const std::string& text) { Set(&value, text); };
  }
  T value;
};
template <typename T>
const T& GetFlag(const Flag<T>& flag) {
  return flag.value;
}
}  // namespace absl

#define ABSL_FLAG(type, name, initial, ...) absl::Flag<type> FLAGS_##name(#name, initial)
