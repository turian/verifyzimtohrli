// Stand-in for Google's ViSQOL wrapper, which the Zimtohrli score never calls.
// The Go command constructs it only with --visqol, so any call here aborts.
#pragma once
#include <cstdlib>

#include "absl/status/statusor.h"
#include "zimt/zimtohrli.h"

namespace zimtohrli {
class ViSQOL {
 public:
  ViSQOL() { std::abort(); }
  absl::StatusOr<float> MOS(Span<const float>, Span<const float>, float) const { std::abort(); }
};
}  // namespace zimtohrli
