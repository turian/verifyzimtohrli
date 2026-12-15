// Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Adapted from BM_ZimtohrliFullPipeline. We replace Google Benchmark with
// per-pair wall and process clocks, a repeatability check and JSON output.
// https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/distance_benchmark_test.cc#L27-L59

#include <time.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "zimt/zimtohrli.h"

namespace {

std::vector<float> Tone(float frequency) {
  constexpr float sample_rate = 48000.0f;
  std::vector<float> samples(static_cast<size_t>(2.0f * sample_rate));
  const float angular_freq = 2.0f * M_PI * frequency / sample_rate;
  for (size_t i = 0; i < samples.size(); ++i) {
    samples[i] = 0.5f * std::sin(angular_freq * i);
  }
  return samples;
}

std::int64_t Nanos(clockid_t id) {
  timespec t{};
  if (clock_gettime(id, &t) != 0) {
    std::cerr << "Benchmark clock unavailable\n";
    std::exit(EXIT_FAILURE);
  }
  return t.tv_sec * 1000000000LL + t.tv_nsec;
}

struct Sample {
  double wall_seconds;
  double cpu_seconds;
  float distance;
};

void Write(const Sample& sample) {
  std::cout << "{\"wall_seconds\":" << sample.wall_seconds
            << ",\"cpu_seconds\":" << sample.cpu_seconds
            << ",\"distance\":" << sample.distance << '}';
}

}  // namespace

int main() {
  const auto a = Tone(440.0f);
  const auto b = Tone(445.0f);
  const zimtohrli::Zimtohrli model;
  std::array<Sample, 2 + 31> samples{};
  for (auto& sample : samples) {
    const auto wall = Nanos(CLOCK_MONOTONIC);
    const auto cpu = Nanos(CLOCK_PROCESS_CPUTIME_ID);
    {
      auto spec_a = model.Analyze({a.data(), a.size()});
      auto spec_b = model.Analyze({b.data(), b.size()});
      sample.distance = model.Distance(spec_a, spec_b);
    }  // Include both spectrogram destructors, as in the upstream loop.
    sample.cpu_seconds = (Nanos(CLOCK_PROCESS_CPUTIME_ID) - cpu) * 1e-9;
    sample.wall_seconds = (Nanos(CLOCK_MONOTONIC) - wall) * 1e-9;
    if (sample.cpu_seconds <= 0 || sample.wall_seconds <= 0 ||
        !std::isfinite(sample.distance) || sample.distance <= 0 ||
        sample.distance != samples.front().distance) {
      std::cerr << "Invalid timing or inconsistent distance\n";
      return EXIT_FAILURE;
    }
  }

  std::cout << std::setprecision(17) << "{\"first\":";
  Write(samples[0]);
  std::cout << ",\"warmup\":";
  Write(samples[1]);
  std::cout << ",\"measured\":[";
  for (size_t i = 2; i < samples.size(); ++i) {
    if (i != 2) std::cout << ',';
    Write(samples[i]);
  }
  std::cout << "]}\n";
  return std::cout ? EXIT_SUCCESS : EXIT_FAILURE;
}
