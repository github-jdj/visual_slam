#ifndef VISUAL_SLAM_H
#define VISUAL_SLAM_H

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Path.h>
#include <cv_bridge/cv_bridge.h>
#include <pangolin/pangolin.h>

struct Frame {
    double timestamp;
    cv::Mat image;
};

struct Pose {
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    Eigen::Matrix4d T;
    Pose() : R(Eigen::Matrix3d::Identity()), t(Eigen::Vector3d::Zero()) {
        T.setIdentity();
        T.block<3,3>(0,0) = R;
        T.block<3,1>(0,3) = t;
    }
};

struct CameraIntrinsics {
    double fx, fy, cx, cy;
    cv::Mat K;
    cv::Mat dist_coeffs;
};

class VisualSLAM {
public:
    VisualSLAM(ros::NodeHandle& nh);
    ~VisualSLAM();
    void imageCallback(const sensor_msgs::ImageConstPtr& msg);
    void visualize();

private:
    void extractORB(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors);
    std::vector<cv::DMatch> matchFeatures(const cv::Mat& desc1, const cv::Mat& desc2);
    bool estimatePose(const std::vector<cv::KeyPoint>& kp1, const std::vector<cv::KeyPoint>& kp2,
                     const std::vector<cv::DMatch>& matches, Eigen::Matrix3d& R, Eigen::Vector3d& t);
    void triangulatePoints(const std::vector<cv::KeyPoint>& kp1, const std::vector<cv::KeyPoint>& kp2,
                          const std::vector<cv::DMatch>& matches, const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                          std::vector<Eigen::Vector3d>& points3D);
    void updateGlobalPose(const Pose& relative, Pose& global);
    void publishPose(const Pose& pose, const ros::Time& timestamp);
    void publishTrajectory();

    ros::NodeHandle nh_;
    ros::Subscriber image_sub_;
    ros::Publisher pose_pub_;
    ros::Publisher traj_pub_;
    CameraIntrinsics intrinsics_;
    std::vector<Frame> frames_;
    std::vector<Pose> trajectory_;
    std::vector<Eigen::Vector3d> points3D_;
    Pose global_pose_;
    nav_msgs::Path trajectory_msg_;
    bool visualize_enabled_;
};

#endif