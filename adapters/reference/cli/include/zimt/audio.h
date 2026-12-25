// Stand-in for Google's audio loader, which needs libsndfile and a resampler.
// A file is raw little-endian float32, mono, at 48 kHz, or a WAV file of float32
// samples at 48 kHz with a 44-byte header, so nothing is decoded or resampled. compare.cc and zimtohrli.cc are Google's, unchanged.
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "zimt/zimtohrli.h"

struct SF_INFO {
  long frames;
  int samplerate;
  int channels;
  int format;
};

namespace zimtohrli {

inline std::string GetFormatName(int) { return "raw float32"; }

class AudioFile {
 public:
  static absl::StatusOr<AudioFile> Load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), {});
    if (bytes.empty() || bytes.size() % sizeof(float)) return absl::Status("cannot read " + path);
    const bool wav = bytes.compare(0, 4, "RIFF") == 0;
    uint16_t format = 3, channels = 1;
    uint32_t rate = 48000;
    if (wav) {
      if (bytes.size() <= 44 || bytes.compare(36, 4, "data") != 0) return absl::Status("not our WAV " + path);
      std::memcpy(&format, bytes.data() + 20, 2);
      std::memcpy(&channels, bytes.data() + 22, 2);
      std::memcpy(&rate, bytes.data() + 24, 4);
    }
    const size_t header = wav ? 44 : 0;
    const size_t frames = (bytes.size() - header) / sizeof(float) / channels;
    if (format != 3 || !channels || rate != 48000) return absl::Status("not float32 at 48 kHz " + path);
    AudioFile file;
    file.path_ = path;
    file.samples_.resize(frames * channels);
    std::memcpy(file.samples_.data(), bytes.data() + header, file.samples_.size() * sizeof(float));
    file.info_ = {static_cast<long>(frames), 48000, channels, 0};
    return file;
  }
  const std::string& Path() const { return path_; }
  const SF_INFO& Info() const { return info_; }
  std::vector<float> AtRate(size_t channel, float want_rate) const {
    CHECK_EQ(want_rate, 48000.0f);
    std::vector<float> samples(info_.frames);
    for (size_t i = 0; i < samples.size(); ++i) samples[i] = samples_[i * info_.channels + channel];
    return samples;
  }

 private:
  std::string path_;
  SF_INFO info_{};
  std::vector<float> samples_;
};

}  // namespace zimtohrli
