#pragma once

#include <array>
#include <Eigen/Core>

namespace fast_lio
{
inline void set_pose_covariance(std::array<double, 36>& output,
                                const Eigen::Matrix<double, 6, 6>& position_rotation_covariance,
                                const Eigen::Matrix3d& body_to_world)
{
    // Position errors are in the world frame; the filter's rotation errors are in body axes.
    Eigen::Matrix<double, 6, 6> to_fixed_axes = Eigen::Matrix<double, 6, 6>::Identity();
    to_fixed_axes.bottomRightCorner<3, 3>() = body_to_world;
    Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> covariance(output.data());
    covariance = to_fixed_axes * position_rotation_covariance * to_fixed_axes.transpose();
}
} // namespace fast_lio
