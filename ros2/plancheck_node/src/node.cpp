// ROS 2 wrapper: pairs each set of ranked paths with the mask of the same timestamp and publishes the choice.
// When in doubt it says STOP: no mask in time, a malformed message, or no passing path.

#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <string>

#include "nav_msgs/msg/path.hpp"
#include "plancheck/checker.hpp"
#include "plancheck_node/msg/choice.hpp"
#include "plancheck_node/msg/ranked_plans.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

using plancheck_node::msg::Choice;
using plancheck_node::msg::RankedPlans;
using sensor_msgs::msg::Image;
using Clock = std::chrono::steady_clock;

class CheckerNode : public rclcpp::Node {
 public:
  CheckerNode() : Node("plancheck"), checker_(read_camera(), read_config()) {
    wait_ = std::chrono::duration<double, std::milli>(declare_parameter("max_wait_ms", 200.0));
    const auto qos = rclcpp::QoS(50).reliable();
    choice_pub_ = create_publisher<Choice>("~/choice", qos);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("~/path", qos);  // only published when there is one to drive
    mask_sub_ = create_subscription<Image>("walkable_mask", qos, [this](Image::ConstSharedPtr m) { on_mask(std::move(m)); });
    plans_sub_ = create_subscription<RankedPlans>("ranked_plans", qos, [this](RankedPlans::ConstSharedPtr m) { on_plans(std::move(m)); });
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { expire(); });
    RCLCPP_INFO(get_logger(), "ready: masks must be %dx%d mono8", checker_.camera().width, checker_.camera().height);
  }

 private:
  struct Waiting {
    RankedPlans::ConstSharedPtr plans;
    Clock::time_point since;
  };

  plancheck::Camera read_camera() {
    plancheck::Camera c;
    c.f = declare_parameter("camera.f", c.f);
    c.cx = declare_parameter("camera.cx", c.cx);
    c.cy = declare_parameter("camera.cy", c.cy);
    c.k1 = declare_parameter("camera.k1", c.k1);
    c.k2 = declare_parameter("camera.k2", c.k2);
    c.width = static_cast<int>(declare_parameter("camera.width", c.width));
    c.height = static_cast<int>(declare_parameter("camera.height", c.height));
    c.height_m = declare_parameter("camera.height_m", c.height_m);
    c.forward_m = declare_parameter("camera.forward_m", c.forward_m);
    return c;
  }

  plancheck::Config read_config() {
    plancheck::Config c;
    c.half_width_m = declare_parameter("half_width_m", c.half_width_m);
    c.max_m = declare_parameter("max_m", c.max_m);
    c.need_m = declare_parameter("need_m", c.need_m);
    const auto rule = declare_parameter("fallback", std::string("widest"));
    if (rule != "widest" && rule != "next") throw std::invalid_argument("fallback must be 'widest' or 'next'");
    c.widest = rule == "widest";
    return c;
  }

  static std::int64_t stamp_of(const std_msgs::msg::Header& h) { return rclcpp::Time(h.stamp).nanoseconds(); }

  void on_mask(Image::ConstSharedPtr mask) {
    const auto stamp = stamp_of(mask->header);
    if (const auto it = waiting_.find(stamp); it != waiting_.end()) {
      const auto plans = it->second.plans;
      waiting_.erase(it);
      check(*plans, *mask);
      return;
    }
    masks_.push_back(std::move(mask));
    if (masks_.size() > 50) masks_.pop_front();
  }

  void on_plans(RankedPlans::ConstSharedPtr plans) {
    const auto stamp = stamp_of(plans->header);
    for (auto it = masks_.begin(); it != masks_.end(); ++it) {
      if (stamp_of((*it)->header) != stamp) continue;
      const auto mask = *it;
      masks_.erase(masks_.begin(), it + 1);  // older masks can't be needed any more
      check(*plans, *mask);
      return;
    }
    if (const auto old = waiting_.find(stamp); old != waiting_.end()) stop(*old->second.plans, Choice::NO_MASK);
    waiting_.insert_or_assign(stamp, Waiting{std::move(plans), Clock::now()});
  }

  void expire() {
    for (auto it = waiting_.begin(); it != waiting_.end();) {
      if (Clock::now() - it->second.since < wait_) {
        ++it;
        continue;
      }
      stop(*it->second.plans, Choice::NO_MASK);
      it = waiting_.erase(it);
    }
  }

  void stop(const RankedPlans& plans, std::uint8_t reason) {
    Choice out;
    out.header = plans.header;
    out.index = Choice::STOP;
    out.reason = reason;
    choice_pub_->publish(out);
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "STOP: %s", reason == Choice::NO_MASK ? "no mask for these paths" : "bad input");
  }

  void check(const RankedPlans& plans, const Image& mask) {
    const auto t0 = Clock::now();
    const auto& cam = checker_.camera();
    const auto w = static_cast<std::size_t>(cam.width), h = static_cast<std::size_t>(cam.height);
    plancheck::Decision d;
    try {
      if (mask.encoding != "mono8" || mask.width != w || mask.height != h || mask.step < w || mask.data.size() < mask.step * h) {
        throw std::invalid_argument("the mask must be mono8 at the camera's size");
      }
      pixels_.resize(w * h);
      for (std::size_t v = 0; v < h; ++v) std::memcpy(&pixels_[v * w], &mask.data[v * mask.step], w);  // rows may be padded
      checker_.set_mask(pixels_);
      paths_.resize(plans.paths.size());
      for (std::size_t i = 0; i < paths_.size(); ++i) {
        paths_[i].clear();
        for (const auto& p : plans.paths[i].poses) paths_[i].push_back({p.pose.position.x, p.pose.position.y});
      }
      if (paths_.size() > 127) throw std::invalid_argument("too many paths");
      d = checker_.decide(paths_);
    } catch (const std::invalid_argument& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", e.what());
      stop(plans, Choice::BAD_INPUT);
      return;
    }
    Choice out;
    out.header = plans.header;
    out.index = static_cast<std::int8_t>(d.index);
    out.reason = d.index == plancheck::kStop ? Choice::NO_SAFE_PATH
                 : d.index > 0               ? Choice::SWITCHED
                 : d.planned_stop            ? Choice::PLANNED_STOP
                                             : Choice::KEPT_TOP;
    out.margins = d.margins;
    if (d.index >= 0) out.path = plans.paths[static_cast<std::size_t>(d.index)];
    out.check_ms = std::chrono::duration<float, std::milli>(Clock::now() - t0).count();
    if (d.index >= 0) path_pub_->publish(out.path);
    choice_pub_->publish(out);
  }

  plancheck::Checker checker_;
  std::chrono::duration<double, std::milli> wait_{};
  std::deque<Image::ConstSharedPtr> masks_;
  std::map<std::int64_t, Waiting> waiting_;
  std::vector<std::uint8_t> pixels_;
  std::vector<plancheck::Path> paths_;
  rclcpp::Publisher<Choice>::SharedPtr choice_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Subscription<Image>::SharedPtr mask_sub_;
  rclcpp::Subscription<RankedPlans>::SharedPtr plans_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CheckerNode>());
  rclcpp::shutdown();
}
