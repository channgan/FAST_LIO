#include "flight_odometry.hpp"
#include "imu_prediction.hpp"
#include <odom_variance_bridge/position_consistency.hpp>
#include <px4_msgs/msg/actuator_armed.hpp>
#include <px4_msgs/msg/vehicle_land_detected.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include "flight_odometry_geometry.hpp"

#include <px4_msgs/msg/vehicle_attitude.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcpputils/filesystem_helper.hpp>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace fast_lio {
namespace {
using flight::BodyState;
using flight::Quaternion;
using flight::Transform;
using flight::Vector;
using Raw = nav_msgs::msg::Odometry;
using Attitude = px4_msgs::msg::VehicleAttitude;
using Residual = geometry_msgs::msg::Vector3Stamped;
using Ev = px4_msgs::msg::VehicleOdometry;
using Status = px4_msgs::msg::VehicleStatus;
using Land = px4_msgs::msg::VehicleLandDetected;
using Actuators = px4_msgs::msg::ActuatorArmed;
using Clock = std::chrono::steady_clock;

constexpr uint64_t pairing_us = 50000;
constexpr uint64_t attitude_history_us = 500000 + pairing_us;

uint64_t difference(uint64_t a, uint64_t b) { return a >= b ? a - b : b - a; }

Quaternion px4_q(const std::array<float, 4>& q) { return {q[0], q[1], q[2], q[3]}; }
std::array<float, 3> float_array(const Vector& v)
{
    return {static_cast<float>(v.x()), static_cast<float>(v.y()), static_cast<float>(v.z())};
}

bool body_state(const Raw& msg, const Transform& imu_from_fc, BodyState& body)
{
    if (msg.header.frame_id != "camera_init" || msg.child_frame_id != "body") return false;
    const auto& pose = msg.pose.pose;
    const Quaternion q(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    const Vector p(pose.position.x, pose.position.y, pose.position.z);
    const auto& twist = msg.twist.twist;
    const Vector v(twist.linear.x, twist.linear.y, twist.linear.z);
    const Vector w(twist.angular.x, twist.angular.y, twist.angular.z);
    if (!flight::valid(q) || !p.allFinite() || !v.allFinite() || !w.allFinite()) return false;
    Transform world_from_imu = Transform::Identity();
    world_from_imu.linear() = q.normalized().toRotationMatrix();
    world_from_imu.translation() = p;
    body = flight::at_fc(world_from_imu, v, w, imu_from_fc);
    return true;
}

uint8_t next_reset_counter(std::string ns, size_t domain)
{
    const char* ros_home = std::getenv("ROS_HOME");
    const char* home = std::getenv("HOME");
    if ((!ros_home || !*ros_home) && (!home || !*home)) throw std::runtime_error("missing ROS_HOME and HOME");
    const std::string folder = ros_home && *ros_home ? ros_home : std::string(home) + "/.ros";
    rcpputils::fs::create_directories(folder);
    std::replace(ns.begin(), ns.end(), '/', '_');
    const std::string path = folder + "/lio_ev_reset_" + std::to_string(domain) + "_" + ns;
    const std::string tmp = path + "." + std::to_string(getpid()) + ".tmp";
    // Share the previous bridge's counter file. Serialize concurrent restarts
    // and replace atomically so that a new local origin has a distinct counter.
    const int fd = ::open((path + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("cannot open EV reset counter lock");
    struct File { int fd; ~File() { ::close(fd); } } lock{fd};
    if (::flock(fd, LOCK_EX) != 0) throw std::runtime_error("cannot lock EV reset counter");
    int old = -1;
    if (rcpputils::fs::exists(path)) {
        std::ifstream previous(path);
        if (!(previous >> old) || old < 0 || old > 255) throw std::runtime_error("invalid EV reset counter");
    }
    const auto next = static_cast<uint8_t>(old + 1);
    std::ofstream file(tmp, std::ios::trunc);
    file << static_cast<int>(next);
    file.close();
    if (!file || std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("cannot save EV reset counter");
    return next;
}

// Bind each reference to one writer. A discarded frame never advances the
// timestamp or refreshes the last valid observation.
enum class Rollback { Skip, Latch };
constexpr uint64_t severe_rollback_us = 5'000'000;
struct Reference {
    std::array<uint8_t, RMW_GID_STORAGE_SIZE> id{};
    uint64_t stamp = 0;
    bool fault = false;
    bool rollback_reported = false;

    bool accept(size_t writers, const rclcpp::MessageInfo& info, uint64_t next, Rollback rollback)
    {
        if (!next || fault) return false;
        if (!writers) return false;
        const auto& gid = info.get_rmw_message_info().publisher_gid.data;
        if (writers != 1 || std::all_of(gid, gid + id.size(), [](uint8_t v) { return v == 0; }) ||
            (stamp && std::memcmp(id.data(), gid, id.size()) != 0)) {
            fault = true;
            return false;
        }
        if (next <= stamp) {
            if (next < stamp && rollback == Rollback::Latch) {
                fault = true;
            } else if (stamp - next > severe_rollback_us && !rollback_reported) {
                RCLCPP_WARN(rclcpp::get_logger("flight_odometry"),
                            "Skipping PX4 reference %.3f s behind last accepted timestamp",
                            static_cast<double>(stamp - next) * 1e-6);
                rollback_reported = true;
            }
            return false;
        }
        rollback_reported = false;
        std::copy_n(gid, id.size(), id.begin());
        stamp = next;
        return true;
    }
};

// PX4 republishes land and actuator state while unchanged (at least 1 Hz).
// Record transitions even when several callbacks arrive between LIO scans.
struct GateInput {
    Reference source;
    int value = -1;
    uint64_t changed_us = 0;
    Clock::time_point received{};

    void update(size_t writers, const rclcpp::MessageInfo& info, uint64_t stamp,
                int next, uint64_t& revision, Rollback rollback = Rollback::Latch)
    {
        const auto now = Clock::now();
        const auto previous = source.stamp;
        if (!source.accept(writers, info, stamp, rollback)) return;
        if (value != next || now - received > std::chrono::seconds(2) || stamp - previous > 2000000) {
            changed_us = stamp;
            ++revision;
        }
        value = next;
        received = now;
    }

    bool fresh(uint64_t now) const
    {
        return source.stamp && !source.fault && Clock::now() - received <= std::chrono::seconds(2)
            && difference(now, source.stamp) <= 2000000;
    }
};

Attitude::ConstSharedPtr nearest_attitude(const std::deque<Attitude::ConstSharedPtr>& history, uint64_t sample)
{
    const auto best = std::min_element(history.begin(), history.end(), [sample](const auto& a, const auto& b) {
        return difference(a->timestamp_sample, sample) < difference(b->timestamp_sample, sample);
    });
    return best != history.end() && difference((*best)->timestamp_sample, sample) <= pairing_us ? *best : nullptr;
}

} // namespace

class FlightOdometry::Impl {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Impl(rclcpp::Node& node, TimingSink timing, CountSink counts) : node_(node), timing_(std::move(timing)), counts_(std::move(counts))
    {
        const auto depth = node.declare_parameter<int>("flight_output.queue_depth", 32);
        if (depth < 1 || depth > 4096) throw std::invalid_argument("flight_output.queue_depth must be 1..4096");
        depth_ = static_cast<size_t>(depth);
        const auto rotation = node.declare_parameter<std::vector<double>>("flight_output.rotation_fc_imu", std::vector<double>{});
        const auto offset = node.declare_parameter<std::vector<double>>("flight_output.translation_fc_imu", std::vector<double>{});
        imu_from_fc_ = flight::fc_from_imu(rotation, offset).inverse();
        ns_ = node.declare_parameter<std::string>("flight_output.px4_namespace", "");
        const auto start = ns_.find_first_not_of('/');
        ns_ = start == std::string::npos ? "" : ns_.substr(start, ns_.find_last_not_of('/') - start + 1);
        const std::string fmu = ns_.empty() ? "/fmu/" : "/" + ns_ + "/fmu/";
        const auto px4_qos = rclcpp::SensorDataQoS().keep_last(depth_);
        ev_ = node.create_publisher<Ev>(fmu + "in/vehicle_visual_odometry", px4_qos);
        group_ = node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions options;
        options.callback_group = group_;
        status_sub_ = node.create_subscription<Status>(fmu + "out/vehicle_status_v1", px4_qos,
            [this](Status::ConstSharedPtr m, const rclcpp::MessageInfo& info) {
                std::lock_guard<std::mutex> guard(ref_mutex_);
                arming_.update(status_sub_->get_publisher_count(), info, m->timestamp, m->arming_state,
                               gate_revision_, Rollback::Skip);
            }, options);
        land_sub_ = node.create_subscription<Land>(fmu + "out/vehicle_land_detected", px4_qos,
            [this](Land::ConstSharedPtr m, const rclcpp::MessageInfo& info) {
                std::lock_guard<std::mutex> guard(ref_mutex_);
                landed_.update(land_sub_->get_publisher_count(), info, m->timestamp, m->landed, gate_revision_);
            }, options);
        actuator_sub_ = node.create_subscription<Actuators>(fmu + "out/actuator_armed", px4_qos,
            [this](Actuators::ConstSharedPtr m, const rclcpp::MessageInfo& info) {
                std::lock_guard<std::mutex> guard(ref_mutex_);
                kill_.update(actuator_sub_->get_publisher_count(), info, m->timestamp, m->kill, gate_revision_);
            }, options);
        attitude_sub_ = node.create_subscription<Attitude>(fmu + "out/vehicle_attitude", px4_qos,
            [this](Attitude::ConstSharedPtr m, const rclcpp::MessageInfo& info) {
                if (!flight::valid(px4_q(m->q))) return;
                std::lock_guard<std::mutex> guard(ref_mutex_);
                if (!attitude_id_.accept(attitude_sub_->get_publisher_count(), info, m->timestamp_sample,
                                         Rollback::Skip)) return;
                attitudes_.push_back(m);
                while (attitudes_.size() > 1 &&
                       (m->timestamp_sample - attitudes_.front()->timestamp_sample > attitude_history_us ||
                        attitudes_.size() > 8192))
                    attitudes_.pop_front();
            }, options);
        const std::string prefix = ns_.empty() ? "/" : "/" + ns_ + "/";
        residual_ = node.create_publisher<Residual>(prefix + "lio/residual_cm", px4_qos);
        residual_rms_ = node.create_publisher<Residual>(prefix + "lio/residual_rms_cm", px4_qos);
        residual_window_ = node.create_publisher<Residual>(prefix + "lio/residual_window_m", px4_qos);
        direct_publish_ = node.declare_parameter<bool>("flight_output.direct_publish", true);
        const auto path = node.declare_parameter<std::string>("diagnostics.send_csv", "");
        if (!path.empty()) {
            send_log_.open(path);
            if (!send_log_) throw std::runtime_error("Cannot open send timing log: " + path);
            send_log_ << "scan_end_ns,start_ns,publish_ns,returned_ns\n";
        }
        prediction_enabled_ = node.declare_parameter<bool>("flight_output.prediction_100hz", false);
        if (prediction_enabled_) {
            if (node.get_parameter("common.time_sync_en").as_bool() ||
                node.get_parameter("use_sim_time").as_bool())
                throw std::invalid_argument("100 Hz prediction needs fixed IMU offset and real clock");
            const double offset = node.get_parameter("common.time_offset_lidar_to_imu").as_double();
            if (!std::isfinite(offset) || std::abs(offset) > 10.)
                throw std::invalid_argument("invalid prediction IMU offset");
            imu_offset_ns_ = std::llround(offset * 1e9);
            pred_group_ = node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
            rclcpp::SubscriptionOptions prediction_options;
            prediction_options.callback_group = pred_group_;
            pred_imu_ = node.create_subscription<sensor_msgs::msg::Imu>(
                node.get_parameter("common.imu_topic").as_string(), rclcpp::SensorDataQoS().keep_last(30),
                [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {
                    try { predict_imu(*msg); }
                    catch (const std::exception& e) {
                        if (rclcpp::ok())
                            RCLCPP_ERROR_THROTTLE(node_.get_logger(), *node_.get_clock(), 1000, "LIO prediction: %s", e.what());
                    }
                }, prediction_options);
            rclcpp::ExecutorOptions ex_options;
            ex_options.context = node.get_node_base_interface()->get_context();
            pred_executor_.reset(new rclcpp::executors::SingleThreadedExecutor(ex_options));
            pred_executor_->add_callback_group(pred_group_, node.get_node_base_interface());
        }
        if (!direct_publish_) worker_ = std::thread([this] { run(); });
        try {
            if (pred_executor_) pred_worker_ = std::thread([this] {
                while (!pred_stop_ && rclcpp::ok(node_.get_node_base_interface()->get_context()))
                    pred_executor_->spin_once(std::chrono::milliseconds(10));
            });
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~Impl() { stop_workers(); }

    void stop_workers()
    {
        pred_stop_ = true;
        if (pred_worker_.joinable()) pred_worker_.join();
        {
            std::lock_guard<std::mutex> guard(queue_mutex_);
            stopping_ = true;
            queue_.clear();
        }
        wake_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    using Imu = sensor_msgs::msg::Imu;
    static ImuPrediction::Sample sample_of(const Imu& imu, int64_t stamp)
    {
        const auto& a = imu.linear_acceleration;
        const auto& w = imu.angular_velocity;
        return {stamp, {a.x, a.y, a.z}, {w.x, w.y, w.z}};
    }

    bool prediction_enabled() const { return prediction_enabled_; }

    void prediction_anchor(const rclcpp::Publisher<Raw>::SharedPtr& publisher,
                           const Raw& m, const Imu& imu, const Vector& ba, const Vector& bg,
                           const Vector& gravity, double scale)
    {
        if (!prediction_enabled_) return;
        const auto& p = m.pose.pose.position;
        const auto& q = m.pose.pose.orientation;
        const auto& v = m.twist.twist.linear;
        ImuPrediction::State s;
        s.ns = rclcpp::Time(m.header.stamp).nanoseconds();
        if (s.ns != rclcpp::Time(imu.header.stamp).nanoseconds()) return;
        s.position = Vector(p.x, p.y, p.z);
        s.rotation = Quaternion(q.w, q.x, q.y, q.z);
        s.velocity = s.rotation * Vector(v.x, v.y, v.z);
        s.accel_bias = ba; s.gyro_bias = bg; s.gravity = gravity; s.accel_scale = scale;
        std::lock_guard<std::mutex> guard(pred_mutex_);
        if (prediction_.anchor(s, sample_of(imu, s.ns))) pred_local_ = publisher;
    }

    void predict_imu(const Imu& imu)
    {
        const int64_t stamp = rclcpp::Time(imu.header.stamp).nanoseconds() - imu_offset_ns_;
        if (stamp <= 0 || stamp > node_.now().nanoseconds()) return;
        {
            std::lock_guard<std::mutex> guard(pred_mutex_);
            // Late samples still describe real motion between the scan and a fresh output.
            if (!prediction_.push(sample_of(imu, stamp))) return;
        }
        for (;;) {
            const int64_t now = node_.now().nanoseconds();
            ImuPrediction::Output p;
            Transform local_from_world;
            uint8_t reset_counter;
            int64_t reference_stamp;
            rclcpp::Publisher<Raw>::SharedPtr local_pub;
            {
                std::lock_guard<std::mutex> guard(pred_mutex_);
                if (!prediction_.predict(now, p)) return;
                local_from_world = pred_local_from_world_;
                reset_counter = pred_reset_;
                reference_stamp = pred_reference_ns_;
                local_pub = pred_local_;
            }
            publish_prediction(p, now, local_pub, local_from_world, reference_stamp, reset_counter);
        }
    }

    void publish_prediction(const ImuPrediction::Output& p, int64_t now,
                            const rclcpp::Publisher<Raw>::SharedPtr& local_pub,
                            const Transform& local_from_world, int64_t reference_stamp, uint8_t reset_counter)
    {
        Raw msg;
        msg.header.stamp = rclcpp::Time(p.state.ns, node_.get_clock()->get_clock_type());
        msg.header.frame_id = "camera_init";
        msg.child_frame_id = "body";
        auto& pos = msg.pose.pose.position;
        auto& ori = msg.pose.pose.orientation;
        const auto& rot = p.state.rotation;
        pos.x = p.state.position.x(); pos.y = p.state.position.y(); pos.z = p.state.position.z();
        ori.w = rot.w(); ori.x = rot.x(); ori.y = rot.y(); ori.z = rot.z();
        const Vector v = rot.conjugate() * p.state.velocity;
        auto& twist = msg.twist.twist;
        twist.linear.x = v.x(); twist.linear.y = v.y(); twist.linear.z = v.z();
        twist.angular.x = p.angular_body.x(); twist.angular.y = p.angular_body.y(); twist.angular.z = p.angular_body.z();
        msg.pose.covariance.fill(std::numeric_limits<double>::quiet_NaN());
        msg.twist.covariance.fill(std::numeric_limits<double>::quiet_NaN());
        if (local_pub) {
            local_pub->publish(msg);
            count("lio.published");
        }
        if (reference_stamp <= 0 || now < reference_stamp || ev_conflict_) return;
        BodyState body;
        if (!body_state(msg, imu_from_fc_, body)) return;
        const Transform local_from_flu = local_from_world * body.world_from_fc;
        const Quaternion out_q(local_from_flu.linear() * flight::flu_frd());
        Ev out;
        out.timestamp = static_cast<uint64_t>(now / 1000);
        out.timestamp_sample = static_cast<uint64_t>(p.state.ns / 1000);
        out.pose_frame = Ev::POSE_FRAME_FRD;
        out.velocity_frame = Ev::VELOCITY_FRAME_BODY_FRD;
        out.position = float_array(local_from_flu.translation());
        out.q = {{float(out_q.w()), float(out_q.x()), float(out_q.y()), float(out_q.z())}};
        out.velocity = float_array(flight::flu_frd() * body.linear_fc);
        out.angular_velocity = float_array(flight::flu_frd() * body.angular_fc);
        out.position_variance.fill(std::numeric_limits<float>::quiet_NaN());
        out.orientation_variance = out.velocity_variance = out.position_variance;
        out.reset_counter = reset_counter;
        out.quality = update_quality(out, p.state.ns, local_from_flu.translation(), local_from_flu.linear() * body.linear_fc,
                                     false, true);
        if (ev_conflict_) return;
        ev_->publish(out);
        count("px4.published");
    }

    void submit(const Raw& m, bool lidar_corrected)
    {
        if (direct_publish_) {
            process(m, lidar_corrected, steady_ns(), false);
            return;
        }
        std::unique_lock<std::mutex> guard(queue_mutex_);
        if (stopping_) return;
        if (queue_.size() == depth_) {
            queue_.pop_front();
            ++overwrites_;
            count("px4.queue_overwrite");
        }
        queue_.push_back({m, lidar_corrected});
        const auto enqueued = steady_ns();
        guard.unlock();
        wake_.notify_one();
        if (timing_) timing_(rclcpp::Time(m.header.stamp).nanoseconds(), enqueued, 0, 0);
    }

private:
    void run()
    {
        for (;;) {
            QueuedScan scan;
            int64_t dequeued;
            size_t dropped;
            {
                std::unique_lock<std::mutex> guard(queue_mutex_);
                wake_.wait(guard, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_) return;
                scan = std::move(queue_.front());
                queue_.pop_front();
                dequeued = steady_ns();
                dropped = overwrites_;
            }
            if (dropped != reported_overwrites_) {
                interrupt_scan();
                reported_overwrites_ = dropped;
                RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 1000,
                    "Flight odometry send queue full; discarded %zu older states in this session", dropped);
            }
            process(scan.msg, scan.lidar_corrected, dequeued, true);
        }
    }

    void process(const Raw& msg, bool lidar_corrected, int64_t started, bool queued)
    {
        try {
            int64_t published = 0, returned = 0;
            send(msg, lidar_corrected, published, returned);
            const auto stamp = rclcpp::Time(msg.header.stamp).nanoseconds();
            if (timing_) timing_(stamp, 0, queued ? started : 0, published);
            if (send_log_.is_open() && returned)
                send_log_ << stamp << ',' << started << ',' << published << ',' << returned << '\n';
        } catch (const std::exception& e) {
            if (rclcpp::ok())
                RCLCPP_ERROR_THROTTLE(node_.get_logger(), *node_.get_clock(), 1000, "Flight odometry: %s", e.what());
        }
    }

    void count(const char* reason) { if (counts_) counts_(reason); }

    // Check on the scan thread. Resume predictions only with a new scan reference.
    bool sole_ev_publisher()
    {
        if (Clock::now() >= next_graph_check_) {
            next_graph_check_ = Clock::now() + std::chrono::milliseconds(100);
            const bool conflict = node_.count_publishers(ev_->get_topic_name()) > 1;
            if (conflict && !ev_conflict_) {
                ev_conflict_ = true;
                std::lock_guard<std::mutex> guard(pred_mutex_);
                pred_reference_ns_ = 0;
                RCLCPP_ERROR(node_.get_logger(), "Multiple visual odometry publishers, pausing EV");
            } else if (!conflict && ev_conflict_) {
                ev_conflict_ = false;
                RCLCPP_INFO(node_.get_logger(), "EV publisher conflict cleared, waiting for valid scan");
            }
        }
        return !ev_conflict_;
    }

    void send(const Raw& m, bool lidar_corrected, int64_t& published, int64_t& returned)
    {
        const auto skip = [this](const char* reason) { interrupt_scan(); count(reason); };
        if (m.header.stamp.sec < 0 || m.header.stamp.nanosec >= 1000000000) return skip("px4.invalid_stamp");
        const uint64_t sample = static_cast<uint64_t>(rclcpp::Time(m.header.stamp).nanoseconds()) / 1000;
        if (!sample || sample <= last_sample_) return skip("px4.nonincreasing_or_zero_stamp");
        const int64_t now = node_.now().nanoseconds() / 1000;
        if (now <= 0 || sample > static_cast<uint64_t>(now)) return skip("px4.future_stamp");
        last_sample_ = sample;
        if (!sole_ev_publisher()) return skip("px4.duplicate_publisher");
        Attitude::ConstSharedPtr attitude;
        if (!ev_locked_) {
            std::lock_guard<std::mutex> guard(ref_mutex_);
            if (arming_.source.fault || attitude_id_.fault) return skip("px4.reference_fault");
            if (!arming_.fresh(now)) return skip("px4.status_missing_or_stale");
            if (arming_.value != Status::ARMING_STATE_DISARMED) return skip("px4.init_armed");
            attitude = nearest_attitude(attitudes_, sample);
        }
        BodyState body;
        if (!body_state(m, imu_from_fc_, body)) return skip("px4.invalid_body_state");
        if (!ev_locked_) {
            if (!attitude) return skip("px4.init_attitude_missing");
            if (body.angular_fc.norm() > .12) return skip("px4.init_rotating");
            local_from_world_ = flight::initial_local_frd(body, px4_q(attitude->q));
            try {
                reset_counter_ = next_reset_counter(ns_, node_.get_node_base_interface()->get_context()->get_domain_id());
            } catch (const std::exception& e) {
                RCLCPP_ERROR_THROTTLE(node_.get_logger(), *node_.get_clock(), 1000,
                                      "Cannot initialize EV origin: %s", e.what());
                return skip("px4.origin_init_failed");
            }
            ev_locked_ = true;
            RCLCPP_INFO(node_.get_logger(), "Direct FC-IMU external odometry on %s (reset counter %u)",
                        ev_->get_topic_name(), static_cast<unsigned>(reset_counter_));
        }
        const Transform local_from_flu = local_from_world_ * body.world_from_fc;
        const Quaternion q(local_from_flu.linear() * flight::flu_frd());
        Ev out;
        const int64_t sent = node_.now().nanoseconds() / 1000;
        if (sent <= 0 || sample > static_cast<uint64_t>(sent)) return skip("px4.future_stamp");
        out.timestamp = static_cast<uint64_t>(sent);
        out.timestamp_sample = sample;
        out.pose_frame = Ev::POSE_FRAME_FRD;
        out.velocity_frame = Ev::VELOCITY_FRAME_BODY_FRD;
        out.position = float_array(local_from_flu.translation());
        out.q = {{static_cast<float>(q.w()), static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z())}};
        out.velocity = float_array(flight::flu_frd() * body.linear_fc);
        out.angular_velocity = float_array(flight::flu_frd() * body.angular_fc);
        out.position_variance.fill(std::numeric_limits<float>::quiet_NaN());
        out.orientation_variance = out.velocity_variance = out.position_variance;
        out.reset_counter = reset_counter_;
        const Vector world_velocity = local_from_flu.linear() * body.linear_fc;
        out.quality = update_quality(out, rclcpp::Time(m.header.stamp).nanoseconds(), local_from_flu.translation(),
                                     world_velocity, lidar_corrected, false);
        if (prediction_enabled_) {
            // The scan updates the origin/reference and predictor anchor, but only
            // the 100 Hz prediction is published on the existing DDS topic.
            std::lock_guard<std::mutex> guard(pred_mutex_);
            pred_reference_ns_ = static_cast<int64_t>(sample) * 1000;
            pred_reset_ = reset_counter_;
            pred_local_from_world_ = local_from_world_;
        } else {
            published = steady_ns();
            ev_->publish(out);
            returned = steady_ns();
            count("px4.published");
        }
        check_residual(m, local_from_flu.translation(), world_velocity);
    }

    void interrupt_scan()
    {
        std::lock_guard<std::mutex> guard(quality_mutex_);
        scan_monitor_.interrupt();
    }

    // Scan corrections and the published IMU predictions have different sample
    // clocks. Keep their windows separate. Only scans can establish health.
    int8_t update_quality(const Ev& out, int64_t stamp_ns, const Vector& position, const Vector& velocity,
                          bool lidar_corrected, bool prediction)
    {
        std::lock_guard<std::mutex> reference_guard(ref_mutex_);
        std::lock_guard<std::mutex> quality_guard(quality_mutex_);
        if (gate_revision_ != used_gate_revision_) {
            scan_monitor_.interrupt();
            prediction_monitor_.interrupt();
            used_gate_revision_ = gate_revision_;
        }
        auto& monitor = prediction ? prediction_monitor_ : scan_monitor_;
        const uint64_t now = out.timestamp, sample = out.timestamp_sample;
        const bool valid = arming_.fresh(now) && landed_.fresh(now) && kill_.fresh(now)
            && (arming_.value == Status::ARMING_STATE_ARMED || arming_.value == Status::ARMING_STATE_DISARMED)
            && !kill_.value && sample >= std::max({arming_.changed_us, landed_.changed_us, kill_.changed_us})
            && difference(now, sample) <= 2000000;
        if (!valid) {
            monitor.interrupt();
            return fault_reported_ ? -1 : 0;
        }
        const bool airborne = arming_.value == Status::ARMING_STATE_ARMED && !landed_.value;
        // Trigger only from the stream actually sent to PX4. With prediction
        // enabled, scan-end samples supply independent evidence of health.
        const bool published_stream = prediction == prediction_enabled_;
        monitor.update_world(stamp_ns, out.reset_counter, position, velocity, airborne && published_stream, lidar_corrected);
        if (monitor.failed()) fault_reported_ = true;
        if (published_stream && residual_window_->get_subscription_count()) {
            for (const auto& window : monitor.completed_windows()) publish_window(window);
        }
        return fault_reported_ ? -1 : scan_monitor_.quality();
    }

    void publish_window(const lio_output::FlightResidualMonitor::Measurement& window)
    {
        Residual msg;
        msg.header.stamp = rclcpp::Time(window.end_ns);
        msg.header.frame_id = "local_frd";
        msg.vector.x = window.residual_m.x();
        msg.vector.y = window.residual_m.y();
        msg.vector.z = window.residual_m.z();
        residual_window_->publish(msg);
    }

    void check_residual(const Raw& scan, const Vector& position, const Vector& velocity)
    {
        constexpr int64_t window = 100000000;
        const auto stamp = rclcpp::Time(scan.header.stamp).nanoseconds();
        const auto gap = stamp - previous_stamp_;
        // Split a slightly late 10 Hz scan at the exact window boundary.
        if (!previous_stamp_ || gap <= 0 || gap > window * 3 / 2) {
            consistency_ = {};
            consistency_.update_world(stamp, reset_counter_, position, velocity);
            next_boundary_ = stamp + window;
        } else {
            while (next_boundary_ <= stamp) {
                const double f = static_cast<double>(next_boundary_ - previous_stamp_) / gap;
                const auto result = consistency_.update_world(next_boundary_, reset_counter_,
                    previous_position_ + f * (position - previous_position_),
                    previous_velocity_ + f * (velocity - previous_velocity_));
                const auto publish = [&](const auto& publisher, const auto& value) {
                    if (!value || !publisher->get_subscription_count()) return;
                    Residual msg;
                    msg.header.stamp = rclcpp::Time(next_boundary_);
                    msg.header.frame_id = "local_frd";
                    msg.vector.x = value->x();
                    msg.vector.y = value->y();
                    msg.vector.z = value->z();
                    publisher->publish(msg);
                };
                publish(residual_, result.residual_cm);
                publish(residual_rms_, result.residual_rms_cm);
                next_boundary_ += window;
            }
            if (stamp != next_boundary_ - window)
                consistency_.update_world(stamp, reset_counter_, position, velocity);
        }
        previous_stamp_ = stamp;
        previous_position_ = position;
        previous_velocity_ = velocity;
    }

    rclcpp::Publisher<Residual>::SharedPtr residual_, residual_rms_, residual_window_;
    std::mutex quality_mutex_;
    lio_output::FlightResidualMonitor scan_monitor_, prediction_monitor_;
    std::atomic<bool> fault_reported_{false};
    lio_output::PositionConsistency consistency_;
    int64_t previous_stamp_{0}, next_boundary_{0};
    Vector previous_position_{Vector::Zero()}, previous_velocity_{Vector::Zero()};
    rclcpp::Node& node_;
    size_t depth_;
    std::string ns_;
    Transform imu_from_fc_, local_from_world_;
    bool ev_locked_ = false;
    std::atomic<bool> ev_conflict_{false};
    uint8_t reset_counter_ = 0;
    uint64_t last_sample_ = 0;
    Clock::time_point next_graph_check_{};
    rclcpp::Publisher<Ev>::SharedPtr ev_;
    rclcpp::CallbackGroup::SharedPtr group_;
    rclcpp::Subscription<Attitude>::SharedPtr attitude_sub_;
    rclcpp::Subscription<Status>::SharedPtr status_sub_;
    std::mutex ref_mutex_;
    rclcpp::Subscription<Land>::SharedPtr land_sub_;
    rclcpp::Subscription<Actuators>::SharedPtr actuator_sub_;
    Reference attitude_id_;
    GateInput arming_, landed_, kill_;
    uint64_t gate_revision_ = 0, used_gate_revision_ = 0;
    std::deque<Attitude::ConstSharedPtr> attitudes_;
    std::mutex queue_mutex_;
    std::condition_variable wake_;
    struct QueuedScan { Raw msg; bool lidar_corrected; };
    std::deque<QueuedScan> queue_;
    TimingSink timing_;
    CountSink counts_;
    bool direct_publish_ = false;
    std::ofstream send_log_;
    size_t overwrites_ = 0, reported_overwrites_ = 0;
    bool stopping_ = false;
    std::thread worker_;
    ImuPrediction prediction_;
    std::mutex pred_mutex_;
    int64_t imu_offset_ns_{}, pred_reference_ns_{};
    Transform pred_local_from_world_{Transform::Identity()};
    uint8_t pred_reset_{};
    rclcpp::Publisher<Raw>::SharedPtr pred_local_;
    bool prediction_enabled_{false};
    rclcpp::Subscription<Imu>::SharedPtr pred_imu_;
    rclcpp::CallbackGroup::SharedPtr pred_group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> pred_executor_;
    std::atomic<bool> pred_stop_{false};
    std::thread pred_worker_;
};

FlightOdometry::FlightOdometry(rclcpp::Node& node, TimingSink timing, CountSink counts)
    : impl_(new Impl(node, std::move(timing), std::move(counts))) {}
FlightOdometry::~FlightOdometry() = default;
void FlightOdometry::submit(const nav_msgs::msg::Odometry& msg, bool lidar_corrected)
{
    impl_->submit(msg, lidar_corrected);
}
bool FlightOdometry::prediction_enabled() const { return impl_->prediction_enabled(); }
void FlightOdometry::prediction_anchor(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr& publisher,
                                      const nav_msgs::msg::Odometry& msg, const sensor_msgs::msg::Imu& imu,
                                      const ImuPrediction::V& ba, const ImuPrediction::V& bg,
                                      const ImuPrediction::V& gravity, double scale)
{
    impl_->prediction_anchor(publisher, msg, imu, ba, bg, gravity, scale);
}
} // namespace fast_lio
