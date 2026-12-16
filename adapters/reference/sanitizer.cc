// Diagnostic-only ASan/UBSan replay driver for the unmodified pinned Google
// Zimtohrli reference. Never use outputs from a sanitizer build as comparison
// or qualification scores.
#include "hwy/detect_targets.h"
#include "zimt/zimtohrli.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static_assert(HWY_TARGETS == HWY_SSE2,
              "sanitizer replay requires the pinned static SSE2 Highway target");

namespace {

using zimtohrli::ChunkedAnalyzer;
using zimtohrli::Span;
using zimtohrli::Spectrogram;
using zimtohrli::Zimtohrli;

constexpr size_t kBlock = 564;

Spectrogram CloneSpectrogram(const Spectrogram& src) {
  Spectrogram copy(src.num_steps, src.num_dims);
  const size_t count = src.size();
  if (count > 0) {
    std::memcpy(copy.values.get(), src.values.get(), count * sizeof(float));
  }
  return copy;
}

bool ReplayEqualLength(const Zimtohrli& model, std::string_view label,
                       Span<const float> ref, Span<const float> est) {
  std::cout << "CASE " << label << "\n" << std::flush;
  auto spec_a = model.Analyze(ref);
  auto spec_b = model.Analyze(est);
  auto spec_a_aligned = CloneSpectrogram(spec_a);
  auto spec_b_aligned = CloneSpectrogram(spec_b);
  const float d_dtw = model.Distance(spec_a, spec_b);
  const float d_nodtw = model.DistanceWithoutDtw(spec_a_aligned, spec_b_aligned);
  if (!std::isfinite(d_dtw) || !std::isfinite(d_nodtw)) {
    std::cerr << "nonfinite distance for " << label << "\n";
    return false;
  }
  return true;
}

bool ReplayRectangular(const Zimtohrli& model, std::string_view label,
                       Span<const float> ref, Span<const float> est) {
  std::cout << "CASE " << label << "\n" << std::flush;
  auto spec_a = model.Analyze(ref);
  auto spec_b = model.Analyze(est);
  const float d_dtw = model.Distance(spec_a, spec_b);
  if (!std::isfinite(d_dtw)) {
    std::cerr << "nonfinite rectangular distance for " << label << "\n";
    return false;
  }
  return true;
}

bool ReadExact(std::ifstream& in, unsigned char* dst, size_t len) {
  if (len == 0) {
    return true;
  }
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len)));
}

bool ReadU32Le(std::ifstream& in, uint32_t& out) {
  unsigned char buf[4] = {};
  if (!ReadExact(in, buf, 4)) {
    return false;
  }
  out = static_cast<uint32_t>(buf[0]) |
        (static_cast<uint32_t>(buf[1]) << 8) |
        (static_cast<uint32_t>(buf[2]) << 16) |
        (static_cast<uint32_t>(buf[3]) << 24);
  return true;
}

bool ReadF32Vec(std::ifstream& in, size_t count, std::vector<float>& out) {
  if (count > (static_cast<size_t>(1) << 26)) {
    return false;
  }
  std::vector<unsigned char> raw(count * 4);
  if (!ReadExact(in, raw.data(), raw.size())) {
    return false;
  }
  out.resize(count);
  for (size_t i = 0; i < count; ++i) {
    const size_t off = i * 4;
    const uint32_t bits = static_cast<uint32_t>(raw[off]) |
                          (static_cast<uint32_t>(raw[off + 1]) << 8) |
                          (static_cast<uint32_t>(raw[off + 2]) << 16) |
                          (static_cast<uint32_t>(raw[off + 3]) << 24);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(float));
    if (!std::isfinite(value)) {
      return false;
    }
    out[i] = value;
  }
  return true;
}

int RunSynthetic(const Zimtohrli& model, const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::cerr << "unable to open synthetic corpus: " << path << "\n";
    return 2;
  }
  unsigned char magic[8] = {};
  if (!ReadExact(in, magic, 8) || std::memcmp(magic, "ZSAN0001", 8) != 0) {
    std::cerr << "invalid synthetic corpus header\n";
    return 2;
  }
  uint32_t case_count = 0;
  if (!ReadU32Le(in, case_count) || case_count == 0) {
    std::cerr << "invalid synthetic case count\n";
    return 2;
  }

  size_t total_channels = 0;
  std::vector<float> ref;
  std::vector<float> est;
  for (uint32_t idx = 0; idx < case_count; ++idx) {
    uint32_t id_len = 0;
    if (!ReadU32Le(in, id_len) || id_len == 0 || id_len > 256) {
      std::cerr << "invalid case id length at index " << idx << "\n";
      return 2;
    }
    std::vector<unsigned char> id_bytes(id_len);
    if (!ReadExact(in, id_bytes.data(), id_len)) {
      std::cerr << "truncated case id at index " << idx << "\n";
      return 2;
    }
    const std::string id(reinterpret_cast<const char*>(id_bytes.data()), id_len);
    for (unsigned char c : id_bytes) {
      if (c < 0x20 || c >= 0x7f) {
        std::cerr << "invalid control byte in case id at index " << idx << "\n";
        return 2;
      }
    }

    uint32_t channels = 0;
    uint32_t samples = 0;
    if (!ReadU32Le(in, channels) || !ReadU32Le(in, samples) ||
        (channels != 1 && channels != 2) || samples == 0 || samples > 1000000) {
      std::cerr << "invalid shape for case " << id << "\n";
      return 2;
    }
    const size_t total = static_cast<size_t>(channels) * static_cast<size_t>(samples);
    if (!ReadF32Vec(in, total, ref) || !ReadF32Vec(in, total, est)) {
      std::cerr << "truncated or nonfinite samples for case " << id << "\n";
      return 2;
    }

    for (uint32_t ch = 0; ch < channels; ++ch) {
      const size_t offset = static_cast<size_t>(ch) * static_cast<size_t>(samples);
      const std::string label = "synthetic:" + id + ":ch" + std::to_string(ch) +
                                ":n=" + std::to_string(samples);
      if (!ReplayEqualLength(model, label,
                             Span<const float>(ref.data() + offset, samples),
                             Span<const float>(est.data() + offset, samples))) {
        return 1;
      }
      ++total_channels;
    }
  }
  if (in.peek() != std::char_traits<char>::eof()) {
    std::cerr << "unexpected trailing bytes in synthetic corpus\n";
    return 2;
  }
  std::cout << "SUMMARY synthetic pairs=" << case_count
            << " channels=" << total_channels << "\n"
            << std::flush;
  return 0;
}

std::vector<float> Alternating(size_t n) {
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (i % 2 == 0) ? 1.0f : -1.0f;
  }
  return out;
}

int RunBoundary(const Zimtohrli& model) {
  std::vector<size_t> lengths;
  lengths.reserve(1 + 600 + 24);
  lengths.push_back(0);
  for (size_t n = 1; n <= 600; ++n) {
    lengths.push_back(n);
  }
  for (size_t mult = 2; mult <= 9; ++mult) {
    const size_t base = mult * kBlock;
    lengths.push_back(base - 1);
    lengths.push_back(base);
    lengths.push_back(base + 1);
  }

  size_t pairs = 0;
  for (size_t n : lengths) {
    if (n == 0) {
      std::vector<float> empty;
      if (!ReplayEqualLength(model, "boundary:len=0:silence",
                             Span<const float>(empty.data(), 0),
                             Span<const float>(empty.data(), 0))) {
        return 1;
      }
      ++pairs;
      continue;
    }
    const std::vector<float> silence(n, 0.0f);
    std::vector<float> imp_first(n, 0.0f);
    imp_first[0] = 1.0f;
    std::vector<float> imp_last(n, 0.0f);
    imp_last[n - 1] = -1.0f;
    const std::vector<float> alt = Alternating(n);
    std::vector<float> alt_flip = alt;
    alt_flip[n - 1] = -alt_flip[n - 1];

    const std::string prefix = "boundary:len=" + std::to_string(n) + ":";
    if (!ReplayEqualLength(model, prefix + "impulse_first", imp_first, silence) ||
        !ReplayEqualLength(model, prefix + "impulse_last", silence, imp_last) ||
        !ReplayEqualLength(model, prefix + "alternating", alt, alt_flip) ||
        !ReplayEqualLength(model, prefix + "silence", silence, silence)) {
      return 1;
    }
    pairs += 4;
  }

  constexpr std::pair<size_t, size_t> kRectPairs[] = {
      {0, 1},      {1, 0},      {1, 565},    {565, 1},
      {31, 33},    {33, 31},    {564, 1129}, {1129, 564},
      {1128, 2257}, {2257, 1128}, {3948, 4513}, {4513, 3948},
  };
  for (const auto& [na, nb] : kRectPairs) {
    const std::vector<float> ref = Alternating(na);
    std::vector<float> est(nb, 0.0f);
    if (nb > 0) {
      est[0] = 1.0f;
    }
    const std::string label =
        "boundary:rect=" + std::to_string(na) + "x" + std::to_string(nb);
    if (!ReplayRectangular(model, label, Span<const float>(ref.data(), na),
                           Span<const float>(est.data(), nb))) {
      return 1;
    }
    ++pairs;
  }

  std::cout << "SUMMARY boundary lengths=" << lengths.size()
            << " pairs=" << pairs << "\n"
            << std::flush;
  return 0;
}

int RunChunked(const Zimtohrli& model) {
  if (model.samples_per_perceptual_block != static_cast<int>(kBlock)) {
    std::cerr << "unexpected samples_per_perceptual_block: "
              << model.samples_per_perceptual_block << "\n";
    return 2;
  }
  constexpr size_t kLengths[] = {0,   1,   31,  32,   33,   563,
                                 564, 565, 1128, 1129, 4129, 5077};
  constexpr size_t kChunks[] = {1, 7, 31, 32, 33, 37, 563, 564, 565, 4097};

  size_t replays = 0;
  for (size_t n : kLengths) {
    std::vector<float> signal = Alternating(n);
    if (n >= 2) {
      signal[0] = 0.75f;
      signal[n - 1] = -0.5f;
    }
    const size_t expected_steps = (n == 0) ? 0 : (n + kBlock - 1) / kBlock;
    const size_t expected_values =
        expected_steps * static_cast<size_t>(zimtohrli::kNumRotators);

    for (size_t chunk_size : kChunks) {
      const std::string label = "chunked:len=" + std::to_string(n) +
                                ":chunk=" + std::to_string(chunk_size);
      std::cout << "CASE " << label << "\n" << std::flush;

      ChunkedAnalyzer analyzer(model.samples_per_perceptual_block);
      std::vector<float> frames;
      analyzer.Process(Span<const float>(signal.data(), 0), frames);
      for (size_t offset = 0; offset < n; offset += chunk_size) {
        const size_t take = std::min(chunk_size, n - offset);
        analyzer.Process(Span<const float>(signal.data() + offset, take), frames);
      }
      analyzer.Process(Span<const float>(signal.data(), 0), frames);
      analyzer.Flush(frames);

      if (analyzer.num_steps() != expected_steps ||
          frames.size() != expected_values) {
        std::cerr << "unexpected chunked frame count for " << label << "\n";
        return 1;
      }
      for (float value : frames) {
        if (!std::isfinite(value)) {
          std::cerr << "nonfinite chunked frame value for " << label << "\n";
          return 1;
        }
      }
      ++replays;
    }
  }
  std::cout << "SUMMARY chunked replays=" << replays << "\n" << std::flush;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const Zimtohrli model;
  if (argc == 3 && std::string_view(argv[1]) == "--synthetic") {
    return RunSynthetic(model, argv[2]);
  }
  if (argc == 2 && std::string_view(argv[1]) == "--boundary") {
    return RunBoundary(model);
  }
  if (argc == 2 && std::string_view(argv[1]) == "--chunked") {
    return RunChunked(model);
  }
  std::cerr << "usage: sanitizer (--synthetic CORPUS | --boundary | --chunked)\n";
  return 2;
}
