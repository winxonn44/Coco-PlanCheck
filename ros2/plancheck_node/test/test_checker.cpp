#include <gtest/gtest.h>

#include <cmath>

#include "plancheck/checker.hpp"

using namespace plancheck;

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

Path straight(double y) {
  Path p;
  for (int i = 1; i <= 80; ++i) p.push_back({0.05 * i, y});
  return p;
}

// Walkable for |y| < half, judged by walking the ground grid's own cells through the camera.
std::vector<std::uint8_t> sidewalk(double half) {
  const Camera cam;
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(cam.width * cam.height), kBlocked);
  for (double x = 0.5; x < 60; x *= 1.002) {
    for (double y = -half; y <= half; y += 0.002 * x) {
      const auto [u, v] = cam.project({x, y});
      const int iu = static_cast<int>(std::floor(u + 0.5)), iv = static_cast<int>(std::floor(v + 0.5));
      if (iu >= 0 && iu < cam.width && iv >= 0 && iv < cam.height) mask[static_cast<std::size_t>(iv * cam.width + iu)] = kWalkable;
    }
  }
  return mask;
}

std::vector<std::uint8_t> filled(std::uint8_t v) { return std::vector<std::uint8_t>(384 * 216, v); }

}  // namespace

TEST(Camera, LeftIsLeftAndBehindIsNaN) {
  const Camera cam;
  EXPECT_LT(cam.project({2.0, 0.5})[0], cam.cx);  // y is left, u grows to the right
  EXPECT_GT(cam.project({2.0, 0.0})[1], cam.project({4.0, 0.0})[1]);  // nearer ground is lower
  EXPECT_TRUE(std::isnan(cam.project({0.2, 0.0})[0]));  // behind the camera, though ahead of the robot
}

TEST(Checker, KnownSidewalk) {
  Checker c;
  c.set_mask(sidewalk(1.0));
  EXPECT_NEAR(c.margin(straight(0.0)), 0.72, 0.1);
  EXPECT_NEAR(c.margin(straight(0.9)), -0.18, 0.1);
  EXPECT_NEAR(c.margin(straight(1.5)), -0.78, 0.1);
}

TEST(Checker, SwitchesOrStops) {
  Checker c;
  c.set_mask(sidewalk(1.0));
  EXPECT_EQ(c.decide(std::vector<Path>{straight(0.0), straight(0.3)}).index, 0);
  EXPECT_EQ(c.decide(std::vector<Path>{straight(1.5), straight(0.5), straight(0.0)}).index, 2);  // the widest
  EXPECT_EQ(Checker({}, {.widest = false}).choose(std::vector{-0.2, 0.1, 0.5}, false), 1);  // the next-ranked
  EXPECT_EQ(c.decide(std::vector<Path>{straight(1.5), straight(-1.5)}).index, kStop);
}

TEST(Checker, UnseenGroundIsNeverSafe) {
  Checker c;
  c.set_mask(filled(kUnknown));
  EXPECT_TRUE(std::isnan(c.margin(straight(0.0))));
  EXPECT_EQ(c.decide(std::vector<Path>{straight(0.0)}).index, kStop);
  EXPECT_EQ(c.choose(std::vector{kNan, kNan}, false), kStop);
}

TEST(Checker, NoMaskYetIsNeverSafe) { EXPECT_EQ(Checker().decide(std::vector<Path>{straight(0.0)}).index, kStop); }

TEST(Checker, AllOneKind) {
  Checker c;
  c.set_mask(filled(kWalkable));
  EXPECT_EQ(c.decide(std::vector<Path>{straight(0.5), straight(0.0)}).index, 0);
  c.set_mask(filled(kBlocked));
  EXPECT_EQ(c.decide(std::vector<Path>{straight(0.5), straight(0.0)}).index, kStop);
}

TEST(Checker, NeverTurnsAPlannedStopIntoAMove) {
  Checker c;
  c.set_mask(sidewalk(1.0));
  const Path stay(80, Point{0.1, 0.0});
  const auto d = c.decide(std::vector<Path>{stay, straight(0.0)});
  EXPECT_EQ(d.index, 0);
  EXPECT_TRUE(d.planned_stop);
}

TEST(Checker, RefusesBadInput) {
  Checker c;
  EXPECT_THROW(c.set_mask(std::vector<std::uint8_t>(10, 1)), std::invalid_argument);
  EXPECT_THROW(c.set_mask(filled(255)), std::invalid_argument);  // e.g. a 0/255 mask sent by mistake
  EXPECT_THROW((void)c.decide(std::vector<Path>{}), std::invalid_argument);
  EXPECT_THROW((void)c.decide(std::vector<Path>{Path{}}), std::invalid_argument);
  EXPECT_THROW((void)c.decide(std::vector<Path>{Path{{kNan, 0.0}}}), std::invalid_argument);
  EXPECT_THROW(Checker({}, {.max_m = -1}), std::invalid_argument);
}
