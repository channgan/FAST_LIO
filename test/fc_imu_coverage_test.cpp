#include "fc_imu_coverage.hpp"

#include <cassert>
#include <deque>

int main()
{
    using fast_lio::FcImuCoverage;
    constexpr int64_t ms = 1000000;
    const int64_t base = 1800000000000000000LL;
    FcImuCoverage gate;
    std::deque<int64_t> imu;
    std::size_t scans = 0;
    int64_t fault_step = 0;
    auto append = [&](int64_t stamp) {
        if (!gate.accept_imu(stamp, imu, [&] { scans = 0; },
                             [&](int64_t gap) { fault_step = gap; })) return false;
        imu.push_back(stamp);
        gate.trim_startup(imu, scans == 0, [](int64_t ns) { return ns; });
        return true;
    };

    // A Livox-native session retains its existing queue behaviour.
    assert(gate.accept_scan(base, 300));
    assert(append(base));
    assert(append(base + 500 * ms));
    imu.clear();
    gate.enabled = true;

    // A delayed boot or orders-of-magnitude timestamp mismatch cannot enqueue scans.
    for (int i = 0; i < 2000; ++i) assert(!gate.accept_scan(base + i * ms, scans));
    assert(append(base));
    assert(!gate.accept_scan(base - ms, scans));
    assert(gate.accept_scan(base + 5 * ms, scans));
    ++scans;
    assert(!append(base));
    assert(!append(base - ms));
    assert(!gate.accept_scan(base + 101 * ms, scans));

    // A lone cold-start sample may be replaced by a different continuous segment.
    const int64_t restart = base + 3000 * ms;
    assert(append(restart));
    assert(scans == 0 && imu.size() == 1 && !fault_step);
    for (int i = 1; i <= 500; ++i) assert(append(restart + i * 5 * ms));
    assert(imu.size() == 128);
    assert(!gate.accept_scan(imu.front() - 1, 0));
    assert(gate.accept_scan(imu.front(), 0));
    assert(!gate.accept_scan(imu.back(), 3));

    gate.frame_consumed();
    const auto before = imu.back();
    // Delivery may be bursty. Only increments in the sample timestamps matter.
    assert(append(before + 15 * ms));
    assert(append(before + 115 * ms)); // exactly 100 ms remains admissible
    ++scans;
    assert(!append(before + 215 * ms + 1));
    assert(fault_step == 100 * ms + 1);
    assert(!scans && imu.empty() && gate.faulted());
    assert(!gate.accept_scan(before + 220 * ms, 0));
    assert(!append(before + 225 * ms));

    // Replaying or resetting a clock cannot stitch a new epoch to a live map.
    FcImuCoverage rewind;
    rewind.enabled = true;
    auto clear = [] {};
    auto fail = [&](int64_t gap) { fault_step = gap; };
    assert(rewind.accept_imu(base, imu, clear, fail));
    rewind.frame_consumed();
    assert(!rewind.accept_imu(base - 101 * ms, imu, clear, fail));
    assert(rewind.faulted() && fault_step == -101 * ms);
}
