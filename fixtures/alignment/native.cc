// Independent public-API probe. Compile against the unmodified pinned library.
#include "zimt/zimtohrli.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

// Only the separately instrumented translation unit reads these switches.
namespace zimtohrli {
bool v09_axial = false;
bool v09_zip_a = false;
}  // namespace zimtohrli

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

void PrintPeakPairs() {
  // Each side is one frame with two bands. Recreate both arrays before
  // every call, since the public Google helper scales them in place.
  constexpr float pairs[][4] = {
      {1, 12, 2, 1}, {2, 1, 1, 12}, {5, 1, 1, 5}, {10, 1, 0, 0},
      {0, 0, 10, 1}, {0, 0, 0, 0}, {10, 1, 5, 1}, {100, 1, 1, 1},
      {1, 1, 10, 1}};
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << "[";
  const char* sep = "";
  for (const auto& [a0, a1, b0, b1] : pairs) {
    Spectrogram a(1, 2, std::vector<float>{a0, a1});
    Spectrogram b(1, 2, std::vector<float>{b0, b1});
    auto snapshot = [&]() {
      std::cout << "[" << a.max() << "," << b.max() << "," << a[0][0] << ","
                << a[0][1] << "," << b[0][0] << "," << b[0][1] << "]";
    };
    std::cout << sep << "[";
    snapshot();
    Zimtohrli::RescaleToMatchEnergy(a, b);
    std::cout << ",";
    snapshot();
    std::cout << "]";
    sep = ",";
  }
  std::cout << "]";
}

bool CheckAxialTie(const Spectrogram& a, const Spectrogram& b, const char* order) {
  const Path expected{{0, 0}, {1, 1}, {2, 1}};
  const auto actual = DTW(a, b);
  if (actual == expected) return true;
  const auto [want, got] =
      std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end());
  std::cerr << "axial tie " << order << " at path index "
            << (want - expected.begin());
  if (want != expected.end()) {
    std::cerr << " expected (" << want->first << "," << want->second << ")";
  }
  if (got != actual.end()) {
    std::cerr << " got (" << got->first << "," << got->second << ")";
  }
  std::cerr << "\n";
  return false;
}

int main(int argc, char** argv) {
  const Zimtohrli model;
  const Path diagonal{{0, 0}, {1, 1}, {2, 2}};
  const Path expected{{0, 0}, {1, 1}, {1, 2}};
  Spectrogram a(3, 1, std::vector<float>{0, 0, 8});
  Spectrogram b(3, 1, std::vector<float>{0, 0, 0});
  if (argc == 2 && std::string_view(argv[1]) == "--zero-tie") {
    const auto route = DTW(b, b);
    const float similarity = NSIM(b, b, route, 8, 5);
    if (!std::isfinite(similarity)) return 1;
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << R"({"path":)";
    PrintPath(route);
    std::cout << R"(,"similarity":)" << similarity << "}\n";
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--near-tie") {
    Spectrogram ref(3, 1, std::vector<float>{0, 1, 0x1p-56f});
    Spectrogram est(3, 1, std::vector<float>{0, 0, 1});
    const auto route = DTW(ref, est);
    const float similarity = NSIM(ref, est, route, 1, 1);
    if (!std::isfinite(similarity)) return 1;
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << R"({"path":)";
    PrintPath(route);
    std::cout << R"(,"similarity":)" << similarity << "}\n";
    return 0;
  }
  if (argc == 2 && (std::string_view(argv[1]) == "--axial" ||
                    std::string_view(argv[1]) == "--zip-a")) {
    zimtohrli::v09_axial = true;
    zimtohrli::v09_zip_a = std::string_view(argv[1]) == "--zip-a";
    Spectrogram ref(3, 128, std::vector<float>(3 * 128, 0));
    Spectrogram est(3, 128, std::vector<float>(3 * 128, 0));
    ref[2][0] = 1;
    const auto route = DTW(ref, est);
    const float similarity = NSIM(ref, est, route, 8, 5);
    const float distance = model.Distance(ref, est);
    if (route != expected || !std::isfinite(similarity) ||
        distance != 1.0f - similarity) return 1;
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << R"({"path":)";
    PrintPath(route);
    std::cout << R"(,"similarity":)" << similarity
              << R"(,"distance":)" << distance << "}\n";
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--structure-floor") {
    // Half-amplitude pulses keep the fractional power finite without a floor.
    const Spectrogram left(3, 1, std::vector<float>{2, 0, 0});
    const Spectrogram right(3, 1, std::vector<float>{0, 2, 0});
    const float similarity = NSIM(left, right, diagonal, 2, 5);
    if (!std::isfinite(similarity)) return 1;
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << similarity << "\n";
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--peaks") {
    PrintPeakPairs();
    return 0;
  }
  if (argc != 1) return 2;

  // Distance guards empty inputs before DTW. A frame of zeros has data.
  Spectrogram empty(0, 1);
  Spectrogram other_empty(0, 1);
  Spectrogram silent_a(1);
  Spectrogram silent_b(1);
  if (model.Distance(empty, other_empty) != 1 ||
      model.Distance(empty, b) != 1 || model.Distance(b, empty) != 1 ||
      model.Distance(silent_a, silent_b) != 0) {
    std::cerr << "empty or silent spectrogram distance changed\n";
    return 1;
  }
  if (DTW(b, b) != diagonal) {
    std::cerr << "zero-cost tie order changed\n";
    return 1;
  }
  // The origin already touches an edge for either singleton. A 2x3
  // zero grid reaches its first edge with one diagonal move.
  const Spectrogram one(1, 1, std::vector<float>{0});
  const Spectrogram two(2, 1, std::vector<float>{0, 0});
  const Path origin{{0, 0}};
  const Path first_edge{{0, 0}, {1, 1}};
  if (DTW(one, b) != origin || DTW(b, one) != origin ||
      DTW(two, b) != first_edge || DTW(b, two) != first_edge) {
    std::cerr << "rectangular DTW did not stop at the first edge\n";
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
  // At (1,1) the two axial costs tie strictly below the diagonal. The
  // first argument advances even when the supplied frames are exchanged.
  const Spectrogram early(3, 1, std::vector<float>{0, 1, 0});
  const Spectrogram late(3, 1, std::vector<float>{0, 0, 1});
  if (!CheckAxialTie(early, late, "early/late") ||
      !CheckAxialTie(late, early, "late/early")) {
    return 1;
  }
  // Hold the aligned samples fixed. Shorten only the time window, then
  // repeat the original call to expose any dependence on earlier calls.
  const Spectrogram left(3, 1, std::vector<float>{4, 0, 0});
  const Spectrogram right(3, 1, std::vector<float>{0, 4, 0});
  const float window = NSIM(left, right, diagonal, 2, 5);
  const float shortened = NSIM(left, right, diagonal, 1, 5);
  const float restored = NSIM(left, right, diagonal, 2, 5);
  if (!std::isfinite(window) || !std::isfinite(shortened) ||
      shortened <= window || restored != window) {
    std::cerr << "NSIM window control or restoration failed\n";
    return 1;
  }
  std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
            << R"({"supplied_path":)";
  PrintPath(path);
  std::cout << R"(,"similarity":)" << observed
            << R"(,"reverse_similarity":)" << alternative
            << R"(,"distance":)" << distance
            << R"(,"two_step_similarity":)" << window
            << R"(,"one_step_similarity":)" << shortened;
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
  std::cout << R"(,"waveform_attempts":)" << attempts << R"(,"peak_pairs":)";
  PrintPeakPairs();
  std::cout << "}\n";
}
