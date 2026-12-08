#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fast_lio {

// Source sample times, independent of the order in which DDS dispatches IMU
// and LiDAR callbacks. The estimator carries its last IMU between scan updates.
class FcImuCoverage {
public:
    static constexpr int64_t max_gap_ns = 100000000; // one MID360 scan
    bool enabled = false;

    template<class Imus, class ClearScans, class Fault>
    bool accept_imu(int64_t ns, Imus& imus, ClearScans clear_scans, Fault fault) {
        if (!enabled) return true;
        if (faulted_ || ns <= 0) return false;
        const auto step = ns - latest_;
        if (step <= 0 && step >= -max_gap_ns) return false;
        if (latest_ && (step > max_gap_ns || step < -max_gap_ns)) {
            clear_scans();
            imus.clear();
            if (started_) {
                faulted_ = true;
                fault(step);
                return false;
            }
            first_ = ns;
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
        return !faulted_ && first_ && begin_ns >= first_ &&
               begin_ns - latest_ <= max_gap_ns && queued < 3;
    }

    bool faulted() const { return faulted_; }
    void frame_consumed() { if (enabled) started_ = true; }

private:
    int64_t first_ = 0, latest_ = 0;
    bool started_ = false;
    std::atomic<bool> faulted_{false};
};

} // namespace fast_lio
