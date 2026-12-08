#include "flight_odometry.hpp"
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <px4_msgs/msg/actuator_armed.hpp>
#include <px4_msgs/msg/vehicle_attitude.hpp>
#include <px4_msgs/msg/vehicle_land_detected.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <cmath>
#include <thread>

int main(int argc, char** argv)
{
    using namespace std::chrono_literals;
    using namespace px4_msgs::msg;
    using Residual = geometry_msgs::msg::Vector3Stamped;
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        rclcpp::Parameter("flight_output.rotation_fc_imu", std::vector<double>{1,0,0,0,1,0,0,0,1}),
        rclcpp::Parameter("flight_output.translation_fc_imu", std::vector<double>{0,0,0})});
    auto node = std::make_shared<rclcpp::Node>("laser_mapping", options);
    auto qos = rclcpp::SensorDataQoS();
    auto status = node->create_publisher<VehicleStatus>("/fmu/out/vehicle_status_v1", qos);
    auto land = node->create_publisher<VehicleLandDetected>("/fmu/out/vehicle_land_detected", qos);
    auto actuators = node->create_publisher<ActuatorArmed>("/fmu/out/actuator_armed", qos);
    auto attitude = node->create_publisher<VehicleAttitude>("/fmu/out/vehicle_attitude", qos);
    VehicleOdometry last;
    auto ev = node->create_subscription<VehicleOdometry>("/fmu/in/vehicle_visual_odometry", qos,
        [&](VehicleOdometry::ConstSharedPtr m) { last = *m; });
    int64_t last_high_end_ns = 0;
    bool nonzero_rms = false;
    auto raw = node->create_subscription<Residual>("lio/residual_window_m", qos, [&](Residual::ConstSharedPtr m) {
        if (m->header.frame_id == "local_frd" && std::hypot(m->vector.x, m->vector.y) > .080)
            last_high_end_ns = rclcpp::Time(m->header.stamp).nanoseconds();
    });
    auto rms = node->create_subscription<Residual>("lio/residual_rms_cm", qos, [&](Residual::ConstSharedPtr m) {
        if (m->vector.x > 0.) nonzero_rms = true;
    });
    fast_lio::FlightOdometry output(*node);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    auto wait_for = [&](const auto& predicate) {
        const auto limit = std::chrono::steady_clock::now() + 3s;
        while (!predicate() && std::chrono::steady_clock::now() < limit) {
            executor.spin_some();
            std::this_thread::sleep_for(2ms);
        }
        return predicate();
    };
    if (!wait_for([&] { return ev->get_publisher_count() && raw->get_publisher_count()
        && rms->get_publisher_count() && status->get_subscription_count() && actuators->get_subscription_count()
        && land->get_subscription_count() && attitude->get_subscription_count(); })) return 1;

    const auto base_ns = node->now().nanoseconds() - 1000000;
    const auto start = std::chrono::steady_clock::now();
    double position = 0.;
    for (int frame = 0; frame <= 74; ++frame) {
        std::this_thread::sleep_until(start + frame * 50ms);
        const rclcpp::Time stamp(base_ns + int64_t(frame) * 50000000);
        const uint64_t us = stamp.nanoseconds() / 1000;
        VehicleStatus s;
        s.timestamp = us;
        s.arming_state = frame < 20 || frame >= 59 ? s.ARMING_STATE_DISARMED : s.ARMING_STATE_ARMED;
        status->publish(s);
        VehicleLandDetected l;
        l.timestamp = us;
        l.landed = s.arming_state == s.ARMING_STATE_DISARMED;
        land->publish(l);
        ActuatorArmed k;
        k.timestamp = us;
        k.kill = (frame >= 20 && frame < 32) || (frame >= 55 && frame < 59);
        actuators->publish(k);
        VehicleAttitude a;
        a.timestamp_sample = a.timestamp = us;
        a.q = {1,0,0,0};
        attitude->publish(a);
        std::this_thread::sleep_for(6ms);
        executor.spin_some();

        nav_msgs::msg::Odometry scan;
        scan.header.stamp = stamp;
        scan.header.frame_id = "camera_init";
        scan.child_frame_id = "body";
        scan.pose.pose.orientation.w = 1;
        if ((frame >= 8 && frame <= 15) || (frame >= 20 && frame < 32) || (frame >= 43 && frame <= 46))
            position += .035;  // 7 cm per axis per 100 ms, 9.9 cm in 3D.
        scan.pose.pose.position.x = scan.pose.pose.position.y = position;
        // After the fault, feed healthy corrections in flight and again after Kill and landing.
        const bool prediction = (frame >= 42 && frame < 47) || (frame >= 59 && frame < 65);
        output.submit(scan, !prediction);
        if (!wait_for([&] { return last.timestamp_sample == us; })) return 1;
        if ((frame < 46 && last.quality < 0)
            || ((frame == 4 || frame == 40) && last.quality != 1)
            || (frame >= 46 && last.quality != -1)
            || (frame == 46 && !wait_for([&] { return last_high_end_ns == stamp.nanoseconds(); }))) {
            RCLCPP_ERROR(node->get_logger(), "unexpected quality %d at frame %d", int(last.quality), frame);
            return 1;
        }
    }
    return nonzero_rms ? 0 : 1;
}
