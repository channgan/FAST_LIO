#pragma once

#include <memory>
#include <chrono>
#include <functional>
#include <Eigen/Core>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <rclcpp/publisher.hpp>

namespace rclcpp { class Node; }

namespace fast_lio
{
inline int64_t steady_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class FcImuCoverage;
class FlightOdometry
{
public:
    using TimingSink = std::function<void(int64_t scan_end, int64_t enqueued, int64_t dequeued, int64_t published)>;
    using CountSink = std::function<void(const char*)>;
    explicit FlightOdometry(rclcpp::Node& node, TimingSink timing = {}, CountSink counts = {},
                           const FcImuCoverage* fc_imu = nullptr);
    ~FlightOdometry();
    FlightOdometry(const FlightOdometry&) = delete;
    FlightOdometry& operator=(const FlightOdometry&) = delete;

    // Submit one scan-end pose (laser-corrected or IMU-propagated) and its measured body twist.
    // Every sample can expose inconsistency. Only laser-corrected windows can confirm health.
    void submit(const nav_msgs::msg::Odometry& scan, bool lidar_corrected = false);
    bool prediction_enabled() const;
    void prediction_anchor(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr&,
                           const nav_msgs::msg::Odometry&, const sensor_msgs::msg::Imu&,
                           const Eigen::Vector3d& ba, const Eigen::Vector3d& bg,
                           const Eigen::Vector3d& gravity, double scale);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace fast_lio
