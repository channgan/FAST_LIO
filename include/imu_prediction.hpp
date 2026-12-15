#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <deque>
#include "fc_imu_coverage.hpp"

namespace fast_lio {

class ImuPrediction {
public:
    using V = Eigen::Vector3d;
    using Q = Eigen::Quaterniond;
    struct Sample { int64_t ns; V accel, gyro; };
    struct State {
        int64_t ns{};
        V position{V::Zero()}, velocity{V::Zero()};
        Q rotation{Q::Identity()};
        V accel_bias{V::Zero()}, gyro_bias{V::Zero()}, gravity{V::Zero()};
        double accel_scale{1.};
    };
    struct Output { State state; V angular_body; };

    static constexpr int64_t period_ns = 10000000;
    static constexpr int64_t freshness_ns = 30000000;

    bool push(Sample s) {
        if (s.ns <= 0 || !s.accel.allFinite() || !s.gyro.allFinite()) return false;
        if (!history_.empty() && s.ns <= history_.back().ns) {
            // A duplicate or reordered packet must not move the time watermark backwards.
            return false;
        }
        history_.push_back(s);
        while (history_.size() > 512 || (history_.size() > 2 && s.ns - history_.front().ns > 1000000000))
            history_.pop_front();
        return true;
    }

    bool anchor(State state, Sample sample) {
        if (state.ns <= anchor_.ns || state.ns <= 0 || sample.ns != state.ns ||
            !state.position.allFinite() || !state.velocity.allFinite() ||
            !state.rotation.coeffs().allFinite() || state.rotation.norm() < 0.9 ||
            state.rotation.norm() > 1.1 || !state.gravity.allFinite() ||
            state.gravity.norm() < 8. || state.gravity.norm() > 11. ||
            !state.accel_bias.allFinite() || !state.gyro_bias.allFinite() ||
            !std::isfinite(state.accel_scale) || state.accel_scale <= 0. ||
            !sample.accel.allFinite() || !sample.gyro.allFinite()) return false;
        state.rotation.normalize();
        anchor_ = state;
        anchor_imu_ = sample;
        return true;
    }

    // Drain the covered grid in order. A delayed callback may cover several fresh samples.
    bool predict(int64_t now, Output& out) {
        if (!anchor_.ns || history_.empty()) return false;
        const auto latest = history_.back().ns;
        if (now < latest || now - latest > freshness_ns) return false;
        const auto after_anchor_or_output = (std::max(anchor_.ns, last_output_) / period_ns + 1) * period_ns;
        const auto first_fresh = ((now - freshness_ns + period_ns - 1) / period_ns) * period_ns;
        const auto target = std::max(after_anchor_or_output, first_fresh);
        if (target > latest) return false;
        auto state = anchor_;
        Sample prev = anchor_imu_;
        for (const Sample& cur : history_) {
            if (cur.ns <= prev.ns) continue;
            // Use measured endpoints across a short gap. A whole scan without
            // samples needs a new scan anchor, even if the latest IMU is fresh.
            if (cur.ns - prev.ns >= FcImuCoverage::scan_period_ns) return false;
            if (cur.ns >= target) {
                const double f = static_cast<double>(target - prev.ns) / (cur.ns - prev.ns);
                Sample end{target, prev.accel + f * (cur.accel - prev.accel),
                    prev.gyro + f * (cur.gyro - prev.gyro)};
                integrate(state, prev, end);
                if (!state.position.allFinite() || !state.velocity.allFinite() ||
                    !state.rotation.coeffs().allFinite()) return false;
                out = {state, end.gyro - state.gyro_bias};
                last_output_ = target;
                return true;
            }
            integrate(state, prev, cur);
            prev = cur;
        }
        return false;
    }

private:
    static Q delta(const V& angle) {
        const double n = angle.norm();
        if (n < 1e-10) return Q::Identity();
        return Q(Eigen::AngleAxisd(n, angle / n));
    }

    static void integrate(State& s, const Sample& prev, const Sample& next) {
        const double dt = (next.ns - prev.ns) * 1e-9;
        const V gyro = ((next.gyro + prev.gyro) * .5 - s.gyro_bias) * dt;
        const V acc = (s.rotation * delta(gyro * .5)) *
            ((next.accel + prev.accel) * (.5 * s.accel_scale) - s.accel_bias) + s.gravity;
        s.position += s.velocity * dt + acc * (.5 * dt * dt);
        s.velocity += acc * dt;
        s.rotation = (s.rotation * delta(gyro)).normalized();
        s.ns = next.ns;
    }

    State anchor_;
    Sample anchor_imu_{0, V::Zero(), V::Zero()};
    std::deque<Sample, Eigen::aligned_allocator<Sample>> history_;
    int64_t last_output_{};
};
} // namespace fast_lio
