#include "flight_odometry.hpp"
#include <px4_msgs/msg/vehicle_attitude.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using Phase = std_msgs::msg::String;
using Scan = nav_msgs::msg::Odometry;

static void exercise(const std::string& mode, bool syncing_at_start)
{
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        rclcpp::Parameter("flight_output.rotation_fc_imu", std::vector<double>{1,0,0,0,1,0,0,0,1}),
        rclcpp::Parameter("flight_output.translation_fc_imu", std::vector<double>{0,0,0}),
        rclcpp::Parameter("flight_output.direct_publish", mode == "direct"),
        rclcpp::Parameter("flight_output.px4_namespace", std::string("/test_px4"))});
    auto node = std::make_shared<rclcpp::Node>("lio_ev_transport_test", options);
    const auto qos = rclcpp::SensorDataQoS();
    auto status = node->create_publisher<VehicleStatus>("/test_px4/fmu/out/vehicle_status_v1", qos);
    auto attitude = node->create_publisher<VehicleAttitude>("/test_px4/fmu/out/vehicle_attitude", qos);
    std::vector<VehicleOdometry> received;
    auto ev = node->create_subscription<VehicleOdometry>("/test_px4/fmu/in/vehicle_visual_odometry", qos,
        [&](VehicleOdometry::ConstSharedPtr m) { received.push_back(*m); });
    rclcpp::Publisher<Phase>::SharedPtr phases;
    std::string observed;
    auto monitor = node->create_subscription<Phase>("/test_px4/dds/session_phase", 1,
        [&](Phase::ConstSharedPtr m) { observed = m->data; });
    std::mutex mutex;
    std::vector<std::string> outcomes;
    fast_lio::FlightOdometry output(*node, {}, [&](const char* reason) {
        std::lock_guard<std::mutex> guard(mutex);
        outcomes.emplace_back(reason);
    });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    auto wait_for = [&](auto condition, const std::string& error) {
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!condition()) {
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error(error);
            executor.spin_some();
            std::this_thread::sleep_for(2ms);
        }
    };
    wait_for([&] {
        return ev->get_publisher_count() == 1 && status->get_subscription_count() == 1 &&
               attitude->get_subscription_count() == 1;
    }, "EV and reference endpoints did not match");
    auto set_phase = [&](const std::string& phase) {
        if (!phases) {
            phases = node->create_publisher<Phase>("/test_px4/dds/session_phase", 1);
            wait_for([&] { return monitor->get_publisher_count() == 1 && phases->get_subscription_count() > 0; },
                     "phase monitor did not match");
        }
        Phase state;
        state.data = "test-session " + phase + " " + std::to_string(fast_lio::steady_ns());
        phases->publish(state);
        wait_for([&] { return observed == state.data; }, "phase monitor did not receive " + state.data);
    };

    auto scan = [&] {
        Scan msg;
        msg.header.stamp = node->now();
        msg.header.frame_id = "camera_init";
        msg.child_frame_id = "body";
        msg.pose.pose.orientation.w = 1;
        return msg;
    };
    auto reference = [&](const Scan& msg, uint8_t arming_state, bool send_attitude) {
        const auto us = rclcpp::Time(msg.header.stamp).nanoseconds() / 1000;
        VehicleStatus s;
        s.timestamp = us;
        s.arming_state = arming_state;
        status->publish(s);
        if (send_attitude) {
            VehicleAttitude a;
            a.timestamp_sample = a.timestamp = us;
            a.q = {1,0,0,0};
            attitude->publish(a);
        }
        const auto end = std::chrono::steady_clock::now() + 50ms;
        while (std::chrono::steady_clock::now() < end) executor.spin_once(2ms);
    };
    auto submit = [&](const Scan& msg, const std::string& expected) {
        size_t before;
        {
            std::lock_guard<std::mutex> guard(mutex);
            before = outcomes.size();
        }
        const auto before_received = received.size();
        output.submit(msg);
        wait_for([&] {
            std::lock_guard<std::mutex> guard(mutex);
            return outcomes.size() > before;
        }, "missing send outcome: " + expected);
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (outcomes.at(before) != expected)
                throw std::runtime_error("expected " + expected + ", got " + outcomes.at(before));
        }
        if (expected == "px4.published") {
            wait_for([&] { return received.size() > before_received; }, "published EV did not arrive");
            const auto sample = static_cast<uint64_t>(rclcpp::Time(msg.header.stamp).nanoseconds() / 1000);
            if (received.back().timestamp_sample != sample) throw std::runtime_error("wrong EV sample");
        } else if (received.size() != before_received) {
            throw std::runtime_error("unexpected EV for rejected scan");
        }
    };
    if (syncing_at_start) set_phase("READY_SYNCING");
    submit(scan(), "px4.status_missing_or_stale");
    auto first = scan();
    reference(first, VehicleStatus::ARMING_STATE_ARMED, false);
    submit(first, "px4.init_armed");
    first = scan();
    reference(first, VehicleStatus::ARMING_STATE_DISARMED, false);
    submit(first, "px4.init_attitude_missing");
    first = scan();
    reference(first, VehicleStatus::ARMING_STATE_DISARMED, true);
    submit(first, "px4.published");
    const auto origin_counter = received.back().reset_counter;

    for (const auto* phase : {"READY_SYNCING", "READY_SYNCED", "READY_SYNCING"}) {
        set_phase(phase);
        auto next = scan();
        reference(next, VehicleStatus::ARMING_STATE_ARMED, true);
        submit(next, "px4.published");
        if (received.back().reset_counter != origin_counter) throw std::runtime_error("EV origin changed");
    }
    auto bad = scan();
    bad.pose.pose.position.x = std::numeric_limits<double>::quiet_NaN();
    submit(bad, "px4.invalid_body_state");
    submit(bad, "px4.nonincreasing_or_zero_stamp");
    // A stale status and attitude must not poison the session or change its origin.
    auto old = first;
    old.header.stamp.sec -= 6;
    reference(old, VehicleStatus::ARMING_STATE_DISARMED, true);
    submit(scan(), "px4.published");
    auto fresh = scan();
    reference(fresh, VehicleStatus::ARMING_STATE_ARMED, true);
    submit(fresh, "px4.published");
    if (received.back().reset_counter != origin_counter) throw std::runtime_error("rollback reset EV origin");

    auto second_status = node->create_publisher<VehicleStatus>("/test_px4/fmu/out/vehicle_status_v1", qos);
    auto second_attitude = node->create_publisher<VehicleAttitude>("/test_px4/fmu/out/vehicle_attitude", qos);
    wait_for([&] { return second_status->get_subscription_count() && second_attitude->get_subscription_count(); },
             "additional reference publishers did not match");
    fresh = scan();
    reference(fresh, VehicleStatus::ARMING_STATE_ARMED, true);
    submit(fresh, "px4.published");
    if (received.back().reset_counter != origin_counter || received.back().quality != 0)
        throw std::runtime_error("reference conflict changed origin or reported known quality");

    auto duplicate = node->create_publisher<VehicleOdometry>("/test_px4/fmu/in/vehicle_visual_odometry", qos);
    wait_for([&] { return ev->get_publisher_count() == 2; }, "EV conflict not visible");
    std::this_thread::sleep_for(120ms);
    submit(scan(), "px4.duplicate_publisher");
    duplicate.reset();
    wait_for([&] { return ev->get_publisher_count() == 1; }, "EV conflict did not clear");
    std::this_thread::sleep_for(120ms);
    submit(scan(), "px4.published");
    if (received.back().reset_counter != origin_counter) throw std::runtime_error("EV conflict reset origin");
    if (received.size() != 8) throw std::runtime_error("unexpected total EV samples");
}

int main(int argc, char** argv)
{
    if (argc != 2 || (std::string(argv[1]) != "direct" && std::string(argv[1]) != "queued")) return 2;
    rclcpp::init(argc, argv);
    try {
        exercise(argv[1], false);  // Initialize before a DDS phase publisher exists.
        exercise(argv[1], true);   // Initialize with a known unconverged session.
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
