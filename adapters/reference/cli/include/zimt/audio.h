// Stand-in for Google's audio loader, which needs libsndfile and a resampler.
// A file is raw little-endian float32, mono, at 48 kHz, so nothing is decoded
// or resampled. compare.cc and zimtohrli.cc are Google's, unchanged.
#pragma once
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
    AudioFile file;
    file.path_ = path;
    file.samples_.resize(bytes.size() / sizeof(float));
    std::memcpy(file.samples_.data(), bytes.data(), bytes.size());
    file.info_ = {static_cast<long>(file.samples_.size()), 48000, 1, 0};
    return file;
  }
  const std::string& Path() const { return path_; }
  const SF_INFO& Info() const { return info_; }
  std::vector<float> AtRate(size_t, float want_rate) const {
    CHECK_EQ(want_rate, 48000.0f);
    return samples_;
  }

 private:
  std::string path_;
  SF_INFO info_{};
  std::vector<float> samples_;
};

}  // namespace zimtohrli
