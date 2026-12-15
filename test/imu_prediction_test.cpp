#include "imu_prediction.hpp"
#include <cassert>
#include <iostream>

int main() {
    using P = fast_lio::ImuPrediction;
    using V = P::V;
    const int64_t zero = 1000000000;
    P predictor;
    P::State init;
    init.ns = zero;
    init.gravity = V(0, 0, -9.81);
    init.accel_scale = 9.81;
    init.accel_bias = V(.2, 0, 0);
    const auto input = [&](int64_t ns) { return P::Sample{ns, V(1.2 / 9.81, 0, 1), V::Zero()}; };
    assert(predictor.anchor(init, input(zero)));
    P::Output out;
    int count = 0;
    for (int i=1; i<=40; ++i) {
        const auto ns = zero+i*5000000;
        assert(predictor.push(input(ns)));
        if (predictor.predict(ns, out)) {
            ++count;
            assert(out.state.ns == zero + count*10000000);
        }
    }
    assert(count == 20);
    assert(std::abs(out.state.position.x()-.02) < 1e-12);
    assert(std::abs(out.state.velocity.x()-.20) < 1e-12);
    assert(out.state.position.z() == 0.);
    assert(!predictor.predict(zero+200000000, out));
    assert(!predictor.predict(zero+300000000, out));
    // An older scan can become the new anchor; replay queued IMU to now.
    init.ns = zero+180000000;
    init.position.x() = .5;
    assert(predictor.anchor(init,input(init.ns)));
    assert(predictor.push(input(zero+210000000)));
    assert(predictor.predict(zero+210000000,out));
    assert(std::abs(out.state.position.x()-.50045) < 1e-12);
    assert(!predictor.push(input(zero+205000000)));
    // Flight 64: no estimate until the second endpoint arrives. A gap just
    // over 30 ms must not suspend the predictor until the next scan.
    const auto resumed = zero + 240019000;
    assert(!predictor.predict(resumed, out));
    assert(predictor.push(input(resumed)));
    for (const int ms : {220, 230, 240}) {
        assert(predictor.predict(resumed, out));
        assert(out.state.ns == zero + ms * 1000000);
        const double dt = (ms - 180) * .001;
        assert(std::abs(out.state.position.x() - .5 - .5 * dt * dt) < 1e-10);
        assert(std::abs(out.state.velocity.x() - dt) < 1e-10);
    }
    assert(!predictor.predict(resumed, out));
    const auto outage = resumed + fast_lio::FcImuCoverage::scan_period_ns;
    assert(predictor.push(input(outage)));
    assert(!predictor.predict(outage, out));
    init.ns = outage;
    assert(predictor.anchor(init, input(outage)));
    assert(predictor.push(input(outage + P::period_ns)));
    assert(predictor.predict(outage + P::period_ns, out));
    assert(out.state.ns == zero + 350000000);

    // Delayed delivery must keep the integration history and emit only fresh, covered grid times.
    P delayed;
    init.ns = zero;
    init.position.setZero();
    assert(delayed.anchor(init, input(zero)));
    const auto now = zero + 85000000;
    for (int i = 1; i <= 10; ++i) {
        assert(delayed.push(input(zero + i * 5000000)));
        assert(!delayed.predict(now, out));
    }
    assert(delayed.push(input(zero + 75000000)));
    for (const int64_t ms : {60, 70}) {
        assert(delayed.predict(now, out));
        assert(out.state.ns == zero + ms * 1000000);
        const double dt = ms * .001;
        assert(std::abs(out.state.position.x() - .5 * dt * dt) < 1e-10);
    }
    assert(!delayed.predict(now, out));
    assert(delayed.push(input(zero + 80000000)));
    assert(delayed.predict(now, out));
    assert(out.state.ns == zero + 80000000);
    assert(!delayed.predict(now, out));

    // A scan correction can arrive 417 ms late while its complete IMU history is available.
    P late_scan;
    for (int ms = 5; ms <= 415; ms += 5) {
        assert(late_scan.push(input(zero + ms * 1000000)));
    }
    assert(late_scan.anchor(init, input(zero)));
    const auto arrival = zero + 417000000;
    for (const int ms : {390, 400, 410}) {
        assert(late_scan.predict(arrival, out));
        assert(out.state.ns == zero + ms * 1000000);
        const double dt = ms * .001;
        assert(std::abs(out.state.position.x() - .5 * dt * dt) < 1e-10);
    }
    assert(!late_scan.predict(arrival, out));

    P rot;
    init.ns = zero;
    init.position.setZero(); init.accel_bias.setZero(); init.gyro_bias = V(0,0,.1);
    auto spin = [](int64_t ns) { return P::Sample{ns, V(0,0,1.), V(0,0,1.1)}; };
    assert(rot.anchor(init,spin(zero)));
    for(int i=1;i<=20;++i){
        auto ns=zero+i*5000000; assert(rot.push(spin(ns))); rot.predict(ns,out);
    }
    assert(std::abs(Eigen::AngleAxisd(out.state.rotation).angle()-.1)<1e-12);
    assert(out.state.position.norm()<1e-10);
    assert(std::abs(out.angular_body.z()-1.)<1e-12);
    std::cout << "100 Hz cadence, acceleration, gravity/bias, delayed reanchor, yaw, invalid input, and gap checks passed\n";
}
