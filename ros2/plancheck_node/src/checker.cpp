#include "plancheck/checker.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "voronav/jfa.hpp"

namespace plancheck {
namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Metres from each cell to the nearest `target` cell: 0 on one, infinity if there is none.
voronav::Grid<double> distance_to(const voronav::Grid<std::uint8_t>& grid, std::uint8_t target, double px_per_m) {
  const int h = grid.height(), w = grid.width();
  const auto is = [&](int y, int x) { return grid(y, x) == target; };
  // Only target cells next to a non-target cell can be nearest to one (VoroNav's boundary_sites).
  voronav::Grid<std::uint8_t> sites(h, w, 0);
  bool any_target = false, any_site = false;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (!is(y, x)) continue;
      any_target = true;
      const bool edge = (y > 0 && !is(y - 1, x)) || (y + 1 < h && !is(y + 1, x)) || (x > 0 && !is(y, x - 1)) ||
                        (x + 1 < w && !is(y, x + 1));
      sites(y, x) = edge ? 1 : 0;
      any_site = any_site || edge;
    }
  }
  if (!any_target) return {h, w, kInf};
  voronav::Grid<double> out(h, w, 0.0);
  if (!any_site) return out;  // everything is a target
  const auto steps = voronav::step_schedule(h, w, voronav::Variant::JfaPlus2);
  const auto nearest = voronav::run_steps(voronav::init_nearest(std::as_const(sites).view()).view(), steps);
  const auto d2 = voronav::distance_sq(nearest.view());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (is(y, x)) continue;
      // Centre-to-centre distance overstates the gap to the cell's edge by half a cell.
      out(y, x) = std::max(std::sqrt(static_cast<double>(d2(y, x))) / px_per_m - 0.5 / px_per_m, 0.0);
    }
  }
  return out;
}

}  // namespace

std::array<double, 2> Camera::project(Point p) const noexcept {
  const double fwd = p.x - forward_m, right = -p.y, down = height_m;
  if (!(fwd > 0)) return {kNan, kNan};
  const double rho = std::hypot(right, down);
  const double theta = std::atan2(rho, fwd), t2 = theta * theta;
  const double scale = f * theta * (1 + k1 * t2 + k2 * (t2 * t2)) / std::max(rho, 1e-12);
  return {cx + scale * right, cy + scale * down};
}

Checker::Checker(Camera camera, Config config) : camera_(camera), config_(config) {
  const auto positive = [](double v) { return std::isfinite(v) && v > 0; };
  if (camera_.width <= 0 || camera_.height <= 0 || !positive(camera_.f) || !positive(camera_.height_m)) {
    throw std::invalid_argument("camera size, focal length and height must be positive");
  }
  if (!positive(config_.px_per_m) || !positive(config_.ahead_m) || !positive(config_.across_m) || !positive(config_.max_m) ||
      !positive(config_.half_width_m) || config_.min_points < 1 || !std::isfinite(config_.need_m)) {
    throw std::invalid_argument("grid, range and robot width must be positive");
  }
  const int h = static_cast<int>(std::lround(config_.ahead_m * config_.px_per_m));
  const int w = static_cast<int>(std::lround(config_.across_m * config_.px_per_m));
  grid_ = voronav::Grid<std::uint8_t>(h, w, kUnknown);
  signed_m_ = voronav::Grid<double>(h, w, 0.0);
  pixel_of_cell_.assign(grid_.size(), -1);
  const double step = 1.0 / config_.px_per_m;
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      const auto [u, v] = camera_.project({config_.ahead_m - (r + 0.5) * step, config_.across_m / 2 - (c + 0.5) * step});
      const double iu = std::floor(u + 0.5), iv = std::floor(v + 0.5);
      if (iu >= 0 && iu < camera_.width && iv >= 0 && iv < camera_.height) {  // false for NaN
        pixel_of_cell_[std::as_const(grid_).view().index(r, c)] = static_cast<std::int32_t>(iv) * camera_.width + static_cast<std::int32_t>(iu);
      }
    }
  }
}

void Checker::set_mask(std::span<const std::uint8_t> mask) {
  if (mask.size() != static_cast<std::size_t>(camera_.width) * static_cast<std::size_t>(camera_.height)) {
    throw std::invalid_argument("mask size does not match the camera");
  }
  if (std::ranges::any_of(mask, [](std::uint8_t v) { return v > kUnknown; })) {
    throw std::invalid_argument("mask values must be 0 (blocked), 1 (walkable) or 2 (unknown)");
  }
  for (std::size_t i = 0; i < pixel_of_cell_.size(); ++i) {
    grid_.data()[i] = pixel_of_cell_[i] < 0 ? static_cast<std::uint8_t>(kUnknown) : mask[static_cast<std::size_t>(pixel_of_cell_[i])];
  }
  const auto to_blocked = distance_to(grid_, kBlocked, config_.px_per_m);
  const auto to_walkable = distance_to(grid_, kWalkable, config_.px_per_m);
  for (std::size_t i = 0; i < grid_.size(); ++i) {
    signed_m_.data()[i] = grid_.data()[i] == kBlocked ? -to_walkable.data()[i] : to_blocked.data()[i];
  }
}

double Checker::margin(const Path& path) const {
  double tightest = kInf;
  int seen = 0;
  bool open = false;  // no edge in view at all
  for (const Point p : path) {
    const double r = std::floor((config_.ahead_m - p.x) * config_.px_per_m);
    const double c = std::floor((config_.across_m / 2 - p.y) * config_.px_per_m);
    if (!(std::hypot(p.x, p.y) <= config_.max_m) || r < 0 || r >= grid_.height() || c < 0 || c >= grid_.width()) continue;
    const int y = static_cast<int>(r), x = static_cast<int>(c);
    if (grid_(y, x) == kUnknown) continue;
    const double room = signed_m_(y, x);
    std::isfinite(room) ? static_cast<void>(++seen) : static_cast<void>(open = true);
    tightest = std::min(tightest, room);
  }
  return seen >= config_.min_points || open ? tightest - config_.half_width_m : kNan;
}

bool Checker::is_short(const Path& path) const {
  return std::ranges::all_of(path, [&](Point p) { return std::hypot(p.x, p.y) < config_.short_m; });
}

int Checker::choose(std::span<const double> margins, bool top_is_short) const {
  if (margins.empty()) return kStop;
  // A safety check must never turn a planned stop into a move, and a passing top path is always kept.
  const auto passes = [&](double m) { return m >= config_.need_m; };  // false for NaN
  if (top_is_short || passes(margins[0])) return 0;
  int best = kStop;
  for (std::size_t i = 1; i < margins.size(); ++i) {
    if (!passes(margins[i])) continue;
    if (best == kStop || (config_.widest && margins[i] > margins[static_cast<std::size_t>(best)])) best = static_cast<int>(i);
  }
  return best;
}

Decision Checker::decide(std::span<const Path> paths) const {
  if (paths.empty()) throw std::invalid_argument("no paths");
  Decision d;
  for (const Path& path : paths) {
    if (path.empty()) throw std::invalid_argument("a path has no points");
    if (!std::ranges::all_of(path, [](Point p) { return std::isfinite(p.x) && std::isfinite(p.y); })) {
      throw std::invalid_argument("a path has a point that is not a number");
    }
    d.margins.push_back(margin(path));
  }
  d.planned_stop = is_short(paths.front());
  d.index = choose(d.margins, d.planned_stop);
  return d;
}

}  // namespace plancheck
