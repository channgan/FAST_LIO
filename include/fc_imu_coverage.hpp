#pragma once

#include <cstddef>
#include <cstdint>

namespace fast_lio {

// Source sample times, independent of the order in which DDS dispatches IMU
// and LiDAR callbacks. The estimator carries its last IMU between scan updates.
class FcImuCoverage {
public:
    static constexpr int64_t scan_period_ns = 100000000; // one MID360 scan
    bool enabled = false;

    template<class Imus, class ClearScans>
    bool accept_imu(int64_t ns, Imus& imus, ClearScans clear_scans) {
        if (!enabled) return true;
        if (ns <= 0) return false;
        const auto step = ns - latest_;
        // A cold-start clock change invalidates scans waiting for their first IMU segment.
        if (!started_ && latest_ && (step > scan_period_ns || step < -scan_period_ns)) {
            clear_scans();
            imus.clear();
            first_ = ns;
        } else if (step <= 0) {
            return false;
        }
        if (!first_) first_ = ns;
        latest_ = ns;
        return true;
    }

    // While waiting for the very first scan, keep a bounded history and
    // remember exactly how far back a delayed first scan can be covered.
    template<class Imus, class Stamp>
    void trim_startup(Imus& imus, bool no_scans, Stamp stamp) {
        if (!enabled || started_ || !no_scans) return;
        while (imus.size() > 128) imus.pop_front();
        if (!imus.empty()) first_ = stamp(imus.front());
    }

    bool accept_scan(int64_t begin_ns, std::size_t queued) const {
        if (!enabled) return true;
        return first_ && begin_ns >= first_ &&
               begin_ns - latest_ <= scan_period_ns && queued < 3;
    }

    void frame_consumed() { if (enabled) started_ = true; }

private:
    int64_t first_ = 0, latest_ = 0;
    bool started_ = false;
};

} // namespace fast_lio
