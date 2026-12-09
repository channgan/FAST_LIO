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
    const bool high_rate = argc == 2 && std::string(argv[1]) == "prediction";
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        rclcpp::Parameter("flight_output.prediction_100hz", high_rate),
        rclcpp::Parameter("flight_output.rotation_fc_imu", std::vector<double>{1,0,0,0,1,0,0,0,1}),
        rclcpp::Parameter("flight_output.translation_fc_imu", std::vector<double>{0,0,0})});
    auto node = std::make_shared<rclcpp::Node>("laser_mapping", options);
    node->declare_parameter("common.time_sync_en", false);
    node->declare_parameter("common.time_offset_lidar_to_imu", 0.);
    node->declare_parameter("common.imu_topic", std::string("test_imu"));
    auto qos = rclcpp::SensorDataQoS();
    auto imu_pub = node->create_publisher<sensor_msgs::msg::Imu>("test_imu", qos);
    auto local = node->create_publisher<nav_msgs::msg::Odometry>("test_local_odom", qos);
    auto status = node->create_publisher<VehicleStatus>("/fmu/out/vehicle_status_v1", qos);
    auto land = node->create_publisher<VehicleLandDetected>("/fmu/out/vehicle_land_detected", qos);
    auto actuators = node->create_publisher<ActuatorArmed>("/fmu/out/actuator_armed", qos);
    auto attitude = node->create_publisher<VehicleAttitude>("/fmu/out/vehicle_attitude", qos);
    VehicleOdometry last;
    std::vector<VehicleOdometry> received;
    auto ev = node->create_subscription<VehicleOdometry>("/fmu/in/vehicle_visual_odometry", qos,
        [&](VehicleOdometry::ConstSharedPtr m) { last = *m; if (high_rate) received.push_back(*m); });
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

    if (high_rate) {
        if (!wait_for([&] { return imu_pub->get_subscription_count(); })) return 1;
        // Keep the submitted scans healthy. Move only the predictor anchor to
        // prove that the actual EV stream can independently latch the fault.
        const int64_t base = node->now().nanoseconds() / 10000000 * 10000000;
        const auto start = std::chrono::steady_clock::now();
        double anchor_x = 0.;
        for (int tick = 0; tick < 360; ++tick) {
            std::this_thread::sleep_until(start + tick * 10ms);
            const rclcpp::Time stamp(base + int64_t(tick) * 10000000);
            sensor_msgs::msg::Imu imu;
            imu.header.stamp = stamp;
            imu.linear_acceleration.z = 1.;
            if (tick % 10 == 0) {
                VehicleStatus s;
                s.timestamp = stamp.nanoseconds() / 1000;
                s.arming_state = tick < 60 || tick >= 290 ? s.ARMING_STATE_DISARMED : s.ARMING_STATE_ARMED;
                status->publish(s);
                VehicleLandDetected l;
                l.timestamp = s.timestamp;
                l.landed = s.arming_state == s.ARMING_STATE_DISARMED;
                land->publish(l);
                ActuatorArmed k;
                k.timestamp = s.timestamp;
                k.kill = tick >= 280 && tick < 290;
                actuators->publish(k);
                VehicleAttitude a;
                a.timestamp_sample = a.timestamp = s.timestamp;
                a.q = {1,0,0,0};
                attitude->publish(a);
                std::this_thread::sleep_for(3ms);
                executor.spin_some();
            }
            // References and IMU stay current while scan corrections fall behind.
            // Resume 10 Hz corrections with the 417 ms latency observed in flight.
            if (tick % 10 == 0 && (tick < 80 || tick >= 120)) {
                const auto scan_stamp = tick >= 120 && tick < 200 ? stamp - rclcpp::Duration(0, 417000000) : stamp;
                nav_msgs::msg::Odometry scan;
                scan.header.stamp = scan_stamp;
                scan.header.frame_id = "camera_init";
                scan.child_frame_id = "body";
                scan.pose.pose.orientation.w = 1.;
                output.submit(scan, true);
                if (tick >= 200 && tick <= 250) anchor_x += .20;
                scan.pose.pose.position.x = anchor_x;
                auto anchor_imu = imu;
                anchor_imu.header.stamp = scan_stamp;
                output.prediction_anchor(local, scan, anchor_imu, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                         Eigen::Vector3d(0., 0., -9.81), 9.81);
            }
            imu_pub->publish(imu);
            executor.spin_some();
        }
        bool healthy = false, latched = false;
        size_t after_landing = 0, during_delayed_scans = 0;
        for (const auto& m : received) {
            const auto tick = (static_cast<int64_t>(m.timestamp_sample) * 1000 - base) / 10000000;
            if (m.quality == 1 && tick < 200) healthy = true;
            if ((latched && m.quality != -1) || (tick < 200 && m.quality < 0)) return 1;
            if (m.quality == -1) latched = true;
            if (tick >= 290 && m.quality == -1) ++after_landing;
            if (tick >= 145 && tick < 190 && m.quality == 1) ++during_delayed_scans;
        }
        RCLCPP_INFO(node->get_logger(), "100 Hz samples %zu, healthy %d, latched %d, failed after landing %zu",
                    received.size(), healthy, latched, after_landing);
        RCLCPP_INFO(node->get_logger(), "Healthy EV samples during 450 ms of delayed scans: %zu / 45",
                    during_delayed_scans);
        return healthy && latched && last_high_end_ns && after_landing >= 40 && during_delayed_scans >= 40 ? 0 : 1;
    }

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
