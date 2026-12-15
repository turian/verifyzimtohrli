// Drive the same public analyzer in pristine and observed executables.
#include "zimt/zimtohrli.h"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  std::vector<float> samples(565);
  if (!std::cin.read(reinterpret_cast<char*>(samples.data()), samples.size() * sizeof(float)) ||
      std::cin.peek() != std::char_traits<char>::eof()) {
    return 1;
  }

  const zimtohrli::Zimtohrli model;
  if (argc == 1) {
    const auto frames = model.Analyze(samples);
    std::cout.write(reinterpret_cast<const char*>(frames.values.get()), frames.size() * sizeof(float));
  } else if (argc == 2 && std::string(argv[1]) == "--split") {
    zimtohrli::ChunkedAnalyzer analyzer(model.samples_per_perceptual_block);
    std::vector<float> frames;
    size_t start = 0;
    for (size_t end : {1, 31, 32, 563, 564, 565}) {
      analyzer.Process({samples.data() + start, end - start}, frames);
      start = end;
    }
    analyzer.Flush(frames);
    std::cout.write(reinterpret_cast<const char*>(frames.data()), frames.size() * sizeof(float));
  } else {
    return 2;
  }
  return std::cout ? 0 : 3;
}
