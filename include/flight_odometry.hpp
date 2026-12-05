#pragma once

#include <memory>
#include <chrono>
#include <functional>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <rclcpp/publisher.hpp>
#include "imu_prediction.hpp"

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
    void submit(const nav_msgs::msg::Odometry& corrected_scan);
    bool prediction_enabled() const;
    void prediction_anchor(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr&,
                           const nav_msgs::msg::Odometry&, const sensor_msgs::msg::Imu&,
                           const ImuPrediction::V& ba, const ImuPrediction::V& bg,
                           const ImuPrediction::V& gravity, double scale);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace fast_lio
