// Runs the checker on frames exported by scripts/export_replay.py, with no ROS: for matching Python and for timing.
//   check_file <frames.bin> <out.bin> [repeats]
// In:  int32 n, paths, steps, height, width; per frame: the mask (uint8), then x,y per step (float64).
// Out: per frame: int32 index, then one float64 margin per path.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include "plancheck/checker.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: check_file <frames.bin> <out.bin> [repeats]\n";
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  std::array<std::int32_t, 5> dim{};
  in.read(reinterpret_cast<char*>(dim.data()), sizeof dim);
  const auto [n, n_paths, steps, height, width] = dim;
  if (!in || n < 1 || n_paths < 1 || steps < 1 || height < 1 || width < 1) {
    std::cerr << "bad input file\n";
    return 1;
  }
  const int repeats = argc > 3 ? std::stoi(argv[3]) : 1;
  plancheck::Checker checker;
  std::ofstream out(argv[2], std::ios::binary);
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(height) * static_cast<std::size_t>(width));
  std::vector<plancheck::Path> paths(static_cast<std::size_t>(n_paths), plancheck::Path(static_cast<std::size_t>(steps)));
  std::vector<double> ms;
  for (int i = 0; i < n; ++i) {
    in.read(reinterpret_cast<char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
    for (auto& p : paths) in.read(reinterpret_cast<char*>(p.data()), static_cast<std::streamsize>(p.size() * sizeof(plancheck::Point)));
    if (!in) {
      std::cerr << "file ends early\n";
      return 1;
    }
    plancheck::Decision d;
    for (int k = 0; k < repeats; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      checker.set_mask(mask);
      d = checker.decide(paths);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const std::int32_t index = d.index;
    out.write(reinterpret_cast<const char*>(&index), sizeof index);
    out.write(reinterpret_cast<const char*>(d.margins.data()), static_cast<std::streamsize>(d.margins.size() * sizeof(double)));
  }
  std::ranges::sort(ms);
  std::printf("%zu checks: median %.2f ms, 99th percentile %.2f ms\n", ms.size(), ms[ms.size() / 2], ms[ms.size() * 99 / 100]);
}
