#pragma once
#include <string>

namespace absl {
class Status {
 public:
  explicit Status(std::string message) : message_(std::move(message)) {}
  const std::string& message() const { return message_; }

 private:
  std::string message_;
};
}  // namespace absl
