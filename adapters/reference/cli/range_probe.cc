// Score two raw binary32 files with Google's unchanged Analyze and Distance, as
// its Python binding does. Prints the binary32 bits and value of the distance.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "zimt/zimtohrli.h"

int main(int argc, char* argv[]) {
  if (argc != 3) return 2;
  auto load = [](const char* path) {
    std::vector<float> samples;
    FILE* file = std::fopen(path, "rb");
    float x;
    while (file && std::fread(&x, sizeof x, 1, file) == 1) samples.push_back(x);
    if (file) std::fclose(file);
    return samples;
  };
  const std::vector<float> a = load(argv[1]), b = load(argv[2]);
  if (a.empty() || b.empty()) return 2;
  const zimtohrli::Zimtohrli z{};
  zimtohrli::Spectrogram sa = z.Analyze(a);
  zimtohrli::Spectrogram sb = z.Analyze(b);
  const float distance = z.Distance(sa, sb);
  uint32_t bits;
  std::memcpy(&bits, &distance, 4);
  std::printf("%08x %.9g\n", bits, distance);
}
