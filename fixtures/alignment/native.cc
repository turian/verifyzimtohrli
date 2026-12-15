// Independent public-API probe. Compile against the unmodified pinned library.
#include "zimt/zimtohrli.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

using zimtohrli::DTW;
using zimtohrli::NSIM;
using zimtohrli::Spectrogram;
using zimtohrli::Zimtohrli;
using Path = std::vector<std::pair<size_t, size_t>>;

void PrintPath(const Path& path) {
  std::cout << "[";
  for (size_t i = 0; i < path.size(); ++i) {
    const auto [a, b] = path[i];
    std::cout << (i ? ",[" : "[") << a << "," << b << "]";
  }
  std::cout << "]";
}

int main() {
  const Zimtohrli model;
  const Path diagonal{{0, 0}, {1, 1}, {2, 2}};
  const Path expected{{0, 0}, {1, 1}, {1, 2}};
  Spectrogram a(3, 1, std::vector<float>{0, 0, 8});
  Spectrogram b(3, 1, std::vector<float>{0, 0, 0});
  Spectrogram empty(0, 1);
  // Distance short-circuits empty inputs before any DTW call.
  if (model.Distance(empty, b) != 1 || model.Distance(b, empty) != 1 ||
      DTW(b, b) != diagonal) {
    std::cerr << "empty-distance guard or zero-cost tie order changed\n";
    return 1;
  }
  const auto path = DTW(a, b);
  const float observed = NSIM(a, b, path, 8, 5);
  const float alternative = NSIM(a, b, diagonal, 8, 5);
  const float distance = model.Distance(a, b);
  if (path != expected || !std::isfinite(observed) ||
      !std::isfinite(alternative) || observed <= alternative ||
      distance != 1.0f - observed) {
    std::cerr << "supplied spectrogram path or NSIM mismatch\n";
    return 1;
  }
  std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
            << R"({"supplied_path":)";
  PrintPath(path);
  std::cout << R"(,"similarity":)" << observed
            << R"(,"reverse_similarity":)" << alternative
            << R"(,"distance":)" << distance;
  // All pairs have three allocated frames. The discounted diagonal into
  // (2,2) is always a cheapest predecessor for nonnegative 3x3 local costs.
  std::vector<float> silence(1500, 0);
  size_t attempts = 0;
  for (size_t index : {0, 31, 563, 564, 1128, 1200, 1300, 1499}) {
    auto impulse = silence;
    impulse[index] = 1;
    auto ref = model.Analyze(impulse);
    auto est = model.Analyze(silence);
    if (ref.num_steps != 3 || est.num_steps != 3) {
      std::cerr << "waveform probe allocation changed\n";
      return 1;
    }
    model.RescaleToMatchEnergy(ref, est);
    const auto route = DTW(ref, est);
    ++attempts;
    if (route != diagonal) {
      const float actual = NSIM(ref, est, route, 8, 5);
      const float reverse = NSIM(ref, est, diagonal, 8, 5);
      if (!std::isfinite(actual) || !std::isfinite(reverse)) {
        std::cerr << "nonfinite waveform NSIM\n";
        return 1;
      }
      std::cout << R"(,"waveform":{"impulse_index":)" << index
                << R"(,"path":)";
      PrintPath(route);
      std::cout << R"(,"similarity":)" << actual
                << R"(,"reverse_similarity":)" << reverse << "}";
      break;
    }
  }
  std::cout << R"(,"waveform_attempts":)" << attempts << "}\n";
}
