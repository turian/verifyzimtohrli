// Distances from the C++ library itself, on the binary32 pairs of the surface matrix.
//
//   surfaces pairs DIR NAME...    one line for each pair: fresh, repeated, streamed, one_analyzer
//   surfaces shared DIR NAME...   one reference spectrogram for every estimate, as compare.cc does
//
// "repeated" calls Distance again on the two spectrograms that the first call used.
// "one_analyzer" streams both clips through a single ChunkedAnalyzer, with a Flush after each.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zimt/zimtohrli.h"

using zimtohrli::ChunkedAnalyzer;
using zimtohrli::Spectrogram;
using zimtohrli::Zimtohrli;

std::vector<float> Load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)), {});
  if (bytes.empty() || bytes.size() % sizeof(float)) std::abort();
  std::vector<float> samples(bytes.size() / sizeof(float));
  std::memcpy(samples.data(), bytes.data(), bytes.size());
  return samples;
}

// The chunk ends of docs/synthetic.md, then the end of the clip.
Spectrogram Stream(ChunkedAnalyzer& analyzer, const std::vector<float>& samples) {
  std::vector<float> frames;
  size_t start = 0;
  for (size_t end : {1, 7, 31, 32, 63, 557, 563, 564, 565, 901, 1127, 1129, 3967, 4097}) {
    if (end >= samples.size()) break;
    analyzer.Process({samples.data() + start, end - start}, frames);
    start = end;
  }
  analyzer.Process({samples.data() + start, samples.size() - start}, frames);
  analyzer.Flush(frames);
  const size_t steps = frames.size() / zimtohrli::kNumRotators;
  return Spectrogram(steps, zimtohrli::kNumRotators, std::move(frames));
}

void Print(float distance) {
  uint32_t bits;
  std::memcpy(&bits, &distance, sizeof(bits));
  std::printf(" %08x", bits);
}

int main(int argc, char* argv[]) {
  if (argc < 4) return 2;
  const std::string mode = argv[1], dir = std::string(argv[2]) + "/";
  const Zimtohrli z;
  Spectrogram shared = z.Analyze(Load(dir + argv[3] + ".reference"));
  for (int i = 3; i < argc; ++i) {
    const std::vector<float> a = Load(dir + argv[i] + ".reference");
    const std::vector<float> b = Load(dir + argv[i] + ".estimate");
    std::printf("%s", argv[i]);
    Spectrogram spec_b = z.Analyze(b);
    if (mode == "shared") {
      Print(z.Distance(shared, spec_b));
    } else if (mode == "pairs") {
      Spectrogram spec_a = z.Analyze(a);
      Print(z.Distance(spec_a, spec_b));
      Print(z.Distance(spec_a, spec_b));
      ChunkedAnalyzer for_a(z.samples_per_perceptual_block), for_b(z.samples_per_perceptual_block);
      Spectrogram stream_a = Stream(for_a, a), stream_b = Stream(for_b, b);
      Print(z.Distance(stream_a, stream_b));
      ChunkedAnalyzer one(z.samples_per_perceptual_block);
      Spectrogram first = Stream(one, a), second = Stream(one, b);
      Print(z.Distance(first, second));
    } else {
      return 2;
    }
    std::printf("\n");
  }
}
