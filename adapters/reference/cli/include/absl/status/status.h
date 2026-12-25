#pragma once
#include <string>

namespace absl {
class Status {
 public:
  explicit Status(std::string message) : message_(std::move(message)) {}
  const std::string& message() const { return message_; }
  int code() const { return message_.empty() ? 0 : 13; }  // absl::StatusCode::kInternal

 private:
  std::string message_;
};
}  // namespace absl
