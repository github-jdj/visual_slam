cmake_minimum_required(VERSION 3.0.2)
project(visual_slam)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  image_transport
  cv_bridge
)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Pangolin REQUIRED)
find_library(G2O_CORE_LIBRARY NAMES g2o_core PATHS /usr/local/lib)
find_library(G2O_STUFF_LIBRARY NAMES g2o_stuff PATHS /usr/local/lib)
find_library(G2O_TYPES_SLAM3D_LIBRARY NAMES g2o_types_slam3d PATHS /usr/local/lib)
find_library(G2O_SOLVER_EIGEN_LIBRARY NAMES g2o_solver_eigen PATHS /usr/local/lib)

catkin_package()

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${Pangolin_INCLUDE_DIRS}
  /usr/local/include/g2o
)

add_executable(visual_slam_node src/visual_slam_node.cpp)
target_link_libraries(visual_slam_node
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${EIGEN3_LIBRARIES}
  ${Pangolin_LIBRARIES}
  ${G2O_CORE_LIBRARY}
  ${G2O_STUFF_LIBRARY}
  ${G2O_TYPES_SLAM3D_LIBRARY}
  ${G2O_SOLVER_EIGEN_LIBRARY}
)