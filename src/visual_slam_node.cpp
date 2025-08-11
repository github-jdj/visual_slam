#include <visual_slam/visual_slam.h>
#include <thread>

VisualSLAM::VisualSLAM(ros::NodeHandle& nh) : nh_(nh), visualize_enabled_(true) {
    // 初始化相机内参（TUM fr1/xyz）
    intrinsics_.fx = 517.3; intrinsics_.fy = 516.5;
    intrinsics_.cx = 318.6; intrinsics_.cy = 255.3;
    intrinsics_.K = (cv::Mat_<double>(3, 3) << intrinsics_.fx, 0, intrinsics_.cx,
                     0, intrinsics_.fy, intrinsics_.cy, 0, 0, 1);
    intrinsics_.dist_coeffs = (cv::Mat_<double>(1, 5) << 0.2624, -0.9531, 0.0053, -0.0026, 1.1633);

    // ROS话题
    image_sub_ = nh_.subscribe("/usb_cam/image_raw", 10, &VisualSLAM::imageCallback, this);
    pose_pub_ = nh_.advertise<geometry_msgs::PoseStamped>("/slam/pose", 10);
    traj_pub_ = nh_.advertise<nav_msgs::Path>("/slam/trajectory", 10);
    trajectory_msg_.header.frame_id = "world";

    // 初始化轨迹
    trajectory_.push_back(global_pose_);
}

VisualSLAM::~VisualSLAM() {
    if (visualize_enabled_) {
        pangolin::Quit();
    }
}

void VisualSLAM::imageCallback(const sensor_msgs::ImageConstPtr& msg) {
    // 转换ROS图像
    cv_bridge::CvImagePtr cv_ptr;
    try {
        cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);
    } catch (cv_bridge::Exception& e) {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
    }

    Frame frame;
    frame.timestamp = msg->header.stamp.toSec();
    frame.image = cv_ptr->image;
    if (frame.image.empty()) {
        ROS_ERROR("Received empty image!");
        return;
    }

    // 畸变校正
    cv::Mat undistorted;
    cv::undistort(frame.image, undistorted, intrinsics_.K, intrinsics_.dist_coeffs);
    frame.image = undistorted;

    frames_.push_back(frame);
    if (frames_.size() < 2) return;

    // 特征提取与匹配
    std::vector<cv::KeyPoint> kp1, kp2;
    cv::Mat desc1, desc2;
    extractORB(frames_[frames_.size()-2].image, kp1, desc1);
    extractORB(frames_[frames_.size()-1].image, kp2, desc2);
    if (kp1.empty() || kp2.empty() || desc1.empty() || desc2.empty()) {
        ROS_ERROR("Frame %lu: Feature extraction failed!", frames_.size()-1);
        frames_.pop_back();
        return;
    }

    auto matches = matchFeatures(desc1, desc2);
    if (matches.size() < 20) {
        ROS_ERROR("Frame %lu: Too few matches (%lu)!", frames_.size()-1, matches.size());
        frames_.pop_back();
        return;
    }

    // 位姿估计
    Eigen::Matrix3d R;
    Eigen::Vector3d t;

    if (!estimatePose(kp1, kp2, matches, R, t)) {  // 移除 intrinsics_.K 参数

        ROS_ERROR("Frame %lu: Pose estimation failed!", frames_.size()-1);
        frames_.pop_back();
        return;
    }

    // 更新全局位姿
    Pose relative_pose;
    relative_pose.R = R;
    relative_pose.t = t;
    updateGlobalPose(relative_pose, global_pose_);
    trajectory_.push_back(global_pose_);
    publishPose(global_pose_, msg->header.stamp);
    publishTrajectory();

    // 三角化
    std::vector<Eigen::Vector3d> points3D;

    triangulatePoints(kp1, kp2, matches, R, t, points3D);  // 移除 intrinsics_.K 参数

    points3D_.insert(points3D_.end(), points3D.begin(), points3D.end());
    ROS_INFO("Frame %lu: Keypoints=%lu, Matches=%lu, 3D points=%lu", 
             frames_.size()-1, kp1.size(), matches.size(), points3D.size());

    // 清理旧帧
    if (frames_.size() > 2) frames_.erase(frames_.begin());
}

void VisualSLAM::extractORB(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors) {
    if (image.empty()) {
        ROS_ERROR("Input image is empty!");
        return;
    }
    cv::Ptr<cv::ORB> orb = cv::ORB::create(500);
    orb->detectAndCompute(image, cv::noArray(), keypoints, descriptors);
    if (keypoints.empty() || descriptors.empty()) {
        ROS_ERROR("No keypoints or descriptors!");
    }
}

std::vector<cv::DMatch> VisualSLAM::matchFeatures(const cv::Mat& desc1, const cv::Mat& desc2) {
    if (desc1.empty() || desc2.empty()) {
        ROS_ERROR("Descriptors empty!");
        return {};
    }
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(desc1, desc2, knn_matches, 2);
    std::vector<cv::DMatch> good_matches;
    for (const auto& m : knn_matches) {
        if (m.size() >= 2 && m[0].distance < 0.75 * m[1].distance) {
            good_matches.push_back(m[0]);
        }
    }
    return good_matches;
}

bool VisualSLAM::estimatePose(const std::vector<cv::KeyPoint>& kp1, const std::vector<cv::KeyPoint>& kp2,
                              const std::vector<cv::DMatch>& matches, Eigen::Matrix3d& R, Eigen::Vector3d& t) {
    if (matches.size() < 8) {
        ROS_ERROR("Too few matches: %lu", matches.size());
        return false;
    }
    std::vector<cv::Point2f> points1, points2;
    for (const auto& m : matches) {
        if (m.queryIdx >= kp1.size() || m.trainIdx >= kp2.size()) {
            ROS_ERROR("Invalid match indices: queryIdx=%d, trainIdx=%d", m.queryIdx, m.trainIdx);
            return false;
        }
        points1.push_back(kp1[m.queryIdx].pt);
        points2.push_back(kp2[m.trainIdx].pt);
    }
    if (points1.empty()) {
        ROS_ERROR("No valid points for pose estimation!");
        return false;
    }
    cv::Mat E = cv::findEssentialMat(points1, points2, intrinsics_.K, cv::RANSAC, 0.999, 1.0);
    if (E.empty()) {
        ROS_ERROR("Failed to compute essential matrix!");
        return false;
    }
    cv::Mat R_cv, t_cv;
    int inliers = cv::recoverPose(E, points1, points2, intrinsics_.K, R_cv, t_cv);
    if (inliers < 10) {
        ROS_ERROR("Too few inliers: %d", inliers);
        return false;
    }

    R << R_cv.at<double>(0,0), R_cv.at<double>(0,1), R_cv.at<double>(0,2),
         R_cv.at<double>(1,0), R_cv.at<double>(1,1), R_cv.at<double>(1,2),
         R_cv.at<double>(2,0), R_cv.at<double>(2,1), R_cv.at<double>(2,2);

    t = Eigen::Vector3d(t_cv.at<double>(0), t_cv.at<double>(1), t_cv.at<double>(2));
    return true;
}

void VisualSLAM::triangulatePoints(const std::vector<cv::KeyPoint>& kp1, const std::vector<cv::KeyPoint>& kp2,
                                   const std::vector<cv::DMatch>& matches, const Eigen::Matrix3d& R,
                                   const Eigen::Vector3d& t, std::vector<Eigen::Vector3d>& points3D) {
    if (matches.empty()) {
        ROS_ERROR("No matches for triangulation!");
        return;
    }
    cv::Mat P1 = intrinsics_.K * cv::Mat::eye(3, 4, CV_64F);
    cv::Mat R_cv(3, 3, CV_64F), t_cv(3, 1, CV_64F);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R_cv.at<double>(i,j) = R(i,j);
        t_cv.at<double>(i) = t(i);
    }
    cv::Mat P2 = intrinsics_.K * (cv::Mat_<double>(3, 4) << 
                                  R_cv.at<double>(0,0), R_cv.at<double>(0,1), R_cv.at<double>(0,2), t_cv.at<double>(0),
                                  R_cv.at<double>(1,0), R_cv.at<double>(1,1), R_cv.at<double>(1,2), t_cv.at<double>(1),
                                  R_cv.at<double>(2,0), R_cv.at<double>(2,1), R_cv.at<double>(2,2), t_cv.at<double>(2));
    std::vector<cv::Point2f> points1, points2;
    for (const auto& m : matches) {
        if (m.queryIdx >= kp1.size() || m.trainIdx >= kp2.size()) {
            ROS_ERROR("Invalid match indices in triangulation!");
            continue;
        }
        points1.push_back(kp1[m.queryIdx].pt);
        points2.push_back(kp2[m.trainIdx].pt);
    }
    if (points1.empty()) {
        ROS_ERROR("No valid points for triangulation!");
        return;
    }
    cv::Mat points4D;
    cv::triangulatePoints(P1, P2, points1, points2, points4D);
    for (int i = 0; i < points4D.cols; ++i) {
        cv::Mat p = points4D.col(i);
        if (p.at<float>(3) == 0) {
            ROS_WARN("Invalid depth in triangulation!");
            continue;
        }
        Eigen::Vector3d point3D(p.at<float>(0) / p.at<float>(3),
                                p.at<float>(1) / p.at<float>(3),
                                p.at<float>(2) / p.at<float>(3));
        if (point3D.z() > 0 && point3D.z() < 10) {
            points3D.push_back(point3D);
        }
    }
}

void VisualSLAM::updateGlobalPose(const Pose& relative, Pose& global) {
    global.R = global.R * relative.R;
    global.t = global.t + global.R * relative.t;
    global.T.setIdentity();
    global.T.block<3,3>(0,0) = global.R;
    global.T.block<3,1>(0,3) = global.t;
}

void VisualSLAM::publishPose(const Pose& pose, const ros::Time& timestamp) {
    geometry_msgs::PoseStamped pose_msg;
    pose_msg.header.stamp = timestamp;
    pose_msg.header.frame_id = "world";
    pose_msg.pose.position.x = pose.t.x();
    pose_msg.pose.position.y = pose.t.y();
    pose_msg.pose.position.z = pose.t.z();
    Eigen::Quaterniond q(pose.R);
    pose_msg.pose.orientation.x = q.x();
    pose_msg.pose.orientation.y = q.y();
    pose_msg.pose.orientation.z = q.z();
    pose_msg.pose.orientation.w = q.w();
    pose_pub_.publish(pose_msg);
}

void VisualSLAM::publishTrajectory() {
    trajectory_msg_.poses.clear();
    for (const auto& pose : trajectory_) {
        geometry_msgs::PoseStamped pose_msg;
        pose_msg.header.frame_id = "world";
        pose_msg.pose.position.x = pose.t.x();
        pose_msg.pose.position.y = pose.t.y();
        pose_msg.pose.position.z = pose.t.z();
        Eigen::Quaterniond q(pose.R);
        pose_msg.pose.orientation.x = q.x();
        pose_msg.pose.orientation.y = q.y();
        pose_msg.pose.orientation.z = q.z();
        pose_msg.pose.orientation.w = q.w();
        trajectory_msg_.poses.push_back(pose_msg);
    }
    trajectory_msg_.header.stamp = ros::Time::now();
    traj_pub_.publish(trajectory_msg_);
}

void VisualSLAM::visualize() {
    if (!visualize_enabled_) return;
    pangolin::CreateWindowAndBind("Visual SLAM", 1024, 768);
    glEnable(GL_DEPTH_TEST);
    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(0, -0.1, -1.8, 0, 0, 0, 0.0, -1.0, 0.0)
    );
    pangolin::View& d_cam = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, 0.0, 1.0, -1024.0f/768.0f)
        .SetHandler(new pangolin::Handler3D(s_cam));

    while (!pangolin::ShouldQuit() && ros::ok()) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        d_cam.Activate(s_cam);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);

        // 绘制轨迹
        glColor3f(1.0, 1.0, 0.0); // 黄色
        glBegin(GL_LINE_STRIP);
        for (const auto& pose : trajectory_) {
            glVertex3d(pose.t.x(), pose.t.y(), pose.t.z());
        }
        glEnd();

        // 绘制3D点云
        glPointSize(2);
        glColor3f(0.0, 1.0, 0.0); // 绿色
        glBegin(GL_POINTS);
        for (const auto& p : points3D_) {
            glVertex3d(p.x(), p.y(), p.z());
        }
        glEnd();

        pangolin::FinishFrame();
        ros::spinOnce();
    }
}
int main(int argc, char** argv) {
    ros::init(argc, argv, "visual_slam_node");
    ros::NodeHandle nh;
    VisualSLAM slam(nh);

    // 启动Pangolin可视化线程
    std::thread vis_thread(&VisualSLAM::visualize, &slam);
    ros::spin();
    vis_thread.join();
    return 0;
}