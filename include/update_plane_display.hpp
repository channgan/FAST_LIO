#pragma once

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker.hpp>

namespace fast_lio {
// Each glyph represents one Jacobian row at its last linearization.
class UpdatePlaneDisplay {
    using Marker = visualization_msgs::msg::Marker;
    rclcpp::Publisher<Marker>::SharedPtr publisher_;
    Eigen::Matrix3d rotation_;
    Eigen::Vector3d translation_;
public:
    void init(rclcpp::Node& node) {
        publisher_ = node.create_publisher<Marker>("update_planes", 1);
    }
    void record_pose(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation) {
        rotation_ = rotation;
        translation_ = translation;
    }
    template<class Cloud>
    void publish(const rclcpp::Time& stamp, int count, const Cloud& points, const Cloud& normals) {
        if (!publisher_->get_subscription_count()) return;
        Marker m;
        m.header.frame_id = "camera_init";
        m.header.stamp = stamp;
        m.ns = "update_planes";
        m.type = Marker::TRIANGLE_LIST;
        m.action = count ? Marker::ADD : Marker::DELETE;
        m.pose.orientation.w = 1;
        m.scale.x = m.scale.y = m.scale.z = 1;
        m.color.a = 1;
        m.points.reserve(6 * count);
        m.colors.reserve(6 * count);
        for (int i = 0; i < count; ++i) {
            const auto& hit = points.points[i];
            const auto& row = normals.points[i];
            const Eigen::Vector3d n(row.x, row.y, row.z);
            const Eigen::Vector3d world = rotation_ * Eigen::Vector3d(hit.x, hit.y, hit.z) + translation_;
            const Eigen::Vector3d center = world - row.intensity * n / n.squaredNorm();
            const Eigen::Vector3d u = 0.10 * n.unitOrthogonal();
            const Eigen::Vector3d v = n.normalized().cross(u);
            auto color = m.color;
            color.r = std::abs(n.x()); color.g = std::abs(n.y()); color.b = std::abs(n.z());
            for (int k : {0, 1, 3, 0, 3, 2}) {
                const Eigen::Vector3d corner = center + ((k & 1) ? u : -u) + ((k & 2) ? v : -v);
                geometry_msgs::msg::Point p;
                p.x = corner.x(); p.y = corner.y(); p.z = corner.z();
                m.points.push_back(p);
                m.colors.push_back(color);
            }
        }
        publisher_->publish(m);
    }
};
}  // namespace fast_lio
