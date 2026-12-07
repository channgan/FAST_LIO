#include "preprocess.h"

#include <cstdlib>
#include <iostream>

namespace {
using CloudMessage = livox_ros_driver2::msg::CustomMsg;

CloudMessage::UniquePtr scan(size_t count, float start, float step)
{
    auto msg = std::make_unique<CloudMessage>();
    msg->point_num = count;
    msg->points.resize(count);
    for (size_t i = 0; i < count; ++i) {
        auto& point = msg->points[i];
        point.x = start + i * step;
        point.reflectivity = i;
        point.offset_time = i * 1000;
    }
    return msg;
}

void check(bool ok, const char* reason)
{
    if (!ok) {
        std::cerr << reason << '\n';
        std::exit(EXIT_FAILURE);
    }
}
}  // namespace

int main()
{
    Preprocess pre;
    pre.set(false, AVIA, 0.5, 3);
    PointCloudXYZI::Ptr output(new PointCloudXYZI());
    auto msg = scan(14, 1.0f, 0.05f);
    msg->points[1].tag = 0x20;  // Invalid return, so the first selected point is index 4.
    msg->points[7].x = msg->points[6].x;
    pre.process(msg, output);
    check(output->size() == 3, "Every third valid return with duplicate rejection");
    check((*output)[0].intensity == 4 && (*output)[1].intensity == 10 && (*output)[2].intensity == 13,
          "Original sampling phase and raw-neighbor comparison");

    pre.set(true, AVIA, 0.5, 3);
    pre.process(scan(30, 2.0f, 0.05f), output);
    check(!output->empty(), "Features on a regular scan line");
    pre.process(scan(12, 0.1f, 0.01f), output);
    check(output->empty(), "A scan line inside the blind range has no features");
    pre.process(scan(10, 2.0f, 0.001f), output);
    check(pre.typess[0].front().ftype == Nor && pre.typess[0].back().ftype == Nor,
          "A short segment does not supply the endpoints of a complete plane group");
}
