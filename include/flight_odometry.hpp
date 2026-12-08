#pragma once

#include <memory>
#include <chrono>
#include <functional>
#include <nav_msgs/msg/odometry.hpp>

namespace rclcpp { class Node; }

namespace fast_lio
{
inline int64_t steady_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class FlightOdometry
{
public:
    using TimingSink = std::function<void(int64_t scan_end, int64_t enqueued, int64_t dequeued, int64_t published)>;
    using CountSink = std::function<void(const char*)>;
    explicit FlightOdometry(rclcpp::Node& node, TimingSink timing = {}, CountSink counts = {});
    ~FlightOdometry();
    FlightOdometry(const FlightOdometry&) = delete;
    FlightOdometry& operator=(const FlightOdometry&) = delete;

    // Submit one scan-end pose (laser-corrected or IMU-propagated) and its measured body twist.
    // Only laser-corrected samples provide independent position/velocity consistency evidence.
    void submit(const nav_msgs::msg::Odometry& scan, bool lidar_corrected = false);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace fast_lio
