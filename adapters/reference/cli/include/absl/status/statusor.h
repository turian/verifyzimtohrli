#pragma once
#include <cstdlib>
#include <optional>

#include "absl/status/status.h"

#define CHECK_EQ(a, b) \
  do {                 \
    if ((a) != (b)) std::abort(); \
  } while (0)

namespace absl {
template <typename T>
class StatusOr {
 public:
  StatusOr(T value) : value_(std::move(value)) {}
  StatusOr(Status status) : status_(std::move(status)) {}
  bool ok() const { return value_.has_value(); }
  const Status& status() const { return status_; }
  const T& value() const { return *value_; }
  T& operator*() & { return *value_; }
  T&& operator*() && { return std::move(*value_); }
  T* operator->() { return &*value_; }

 private:
  Status status_{""};
  std::optional<T> value_;
};
}  // namespace absl
