// The reference peak before and after each comparison, without compare.cc's
// printing. "shared" analyses the reference once, as compare.cc does; "fresh"
// analyses it again for each estimate, as Google's Python binding does.
#include <cstdio>
#include <cstring>

#include "zimt/audio.h"
#include "zimt/mos.h"

int main(int argc, char* argv[]) {
  using namespace zimtohrli;
  const Zimtohrli z = {.full_scale_sine_db = 80};
  auto load = [](const char* path) {
    auto file = AudioFile::Load(path);
    CHECK_EQ(file.ok(), true);
    return file->AtRate(0, kSampleRate);
  };
  const std::vector<float> a = load(argv[1]);
  Spectrogram shared = z.Analyze(a);
  for (int i = 2; i < argc; ++i) {
    const std::vector<float> b = load(argv[i]);
    Spectrogram fresh_a = z.Analyze(a);
    Spectrogram fresh_b = z.Analyze(b);
    Spectrogram shared_b = z.Analyze(b);
    const float fresh = z.Distance(fresh_a, fresh_b);
    const float before = shared.max();
    const float reused = z.Distance(shared, shared_b);
    uint32_t fresh_bits, reused_bits;
    std::memcpy(&fresh_bits, &fresh, 4);
    std::memcpy(&reused_bits, &reused, 4);
    std::printf("estimate=%d peak_before=%.9g peak_after=%.9g fresh=%08x reused=%08x mos_fresh=%.9g mos_reused=%.9g\n",
                i - 2, before, shared.max(), fresh_bits, reused_bits, MOSFromZimtohrli(fresh),
                MOSFromZimtohrli(reused));
  }
}
