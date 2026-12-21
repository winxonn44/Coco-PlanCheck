#pragma once

// The path checker, with no ROS in it. A port of src/plancheck/{camera,clearance,checker}.py that gives the
// same margins and choices; distances come from VoroNav's C++ jump-flooding engine.

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "voronav/grid.hpp"

namespace plancheck {

enum Cell : std::uint8_t { kBlocked = 0, kWalkable = 1, kUnknown = 2 };
inline constexpr int kStop = -1;

struct Point {
  double x = 0.0;  // forward, metres
  double y = 0.0;  // left, metres
};
using Path = std::vector<Point>;

// Kannala-Brandt fisheye, level, `forward_m` ahead of the robot's origin. Defaults: FlowPilot at 384 x 216.
struct Camera {
  double f = 160.6, cx = 192.0, cy = 108.0, k1 = -0.027864114, k2 = 0.002959364;
  int width = 384, height = 216;
  double height_m = 0.456, forward_m = 0.38;

  // Ground point -> pixel {u, v}; NaN behind the camera.
  [[nodiscard]] std::array<double, 2> project(Point p) const noexcept;
};

struct Config {
  double px_per_m = 20.0;
  double ahead_m = 5.0, across_m = 6.0;  // size of the ground grid
  double half_width_m = 0.28;
  double max_m = 3.0;        // how far along the path to check
  double need_m = 0.0;       // room a path needs to pass
  double short_m = 1.2;      // a path that stays nearer than this is a planned stop
  int min_points = 5;        // fewer seen points than this is never called safe
  bool widest = true;        // fallback: the roomiest passing path, or else the next-ranked one
};

// Room per path in metres, and the path to drive.
struct Decision {
  int index = kStop;
  bool planned_stop = false;
  std::vector<double> margins;
};

class Checker {
 public:
  explicit Checker(Camera camera = {}, Config config = {});

  // Reads a height x width mask of Cell values. Throws std::invalid_argument on a wrong size or value.
  void set_mask(std::span<const std::uint8_t> mask);

  // Metres between the robot's side and the nearest edge at the tightest point. Negative: off walkable
  // ground. NaN: too little of the path could be checked, which is never the same as safe.
  [[nodiscard]] double margin(const Path& path) const;

  // Paths best first. Throws std::invalid_argument if there are none, or on a non-finite point.
  [[nodiscard]] Decision decide(std::span<const Path> paths) const;

  [[nodiscard]] bool is_short(const Path& path) const;
  [[nodiscard]] int choose(std::span<const double> margins, bool top_is_short) const;
  [[nodiscard]] const Camera& camera() const noexcept { return camera_; }

 private:
  Camera camera_;
  Config config_;
  std::vector<std::int32_t> pixel_of_cell_;  // the mask pixel each grid cell looks at, or -1; fixed by the camera
  voronav::Grid<std::uint8_t> grid_;
  voronav::Grid<double> signed_m_;  // metres to the edge: positive on walkable ground, negative off it
};

}  // namespace plancheck
