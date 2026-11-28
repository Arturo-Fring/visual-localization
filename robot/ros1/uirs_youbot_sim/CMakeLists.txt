cmake_minimum_required(VERSION 3.0.2)
project(uirs_youbot_sim)
find_package(catkin REQUIRED)
find_package(gazebo REQUIRED)
catkin_package(LIBRARIES uirs_mecanum_friction_plugin)
include_directories(${catkin_INCLUDE_DIRS} ${GAZEBO_INCLUDE_DIRS})
link_directories(${GAZEBO_LIBRARY_DIRS})
add_library(uirs_mecanum_friction_plugin SHARED src/mecanum_friction_plugin.cpp)
target_link_libraries(uirs_mecanum_friction_plugin ${GAZEBO_LIBRARIES})
install(TARGETS uirs_mecanum_friction_plugin
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)
install(DIRECTORY launch urdf worlds config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
catkin_install_python(PROGRAMS scripts/move_forward.py scripts/check_stationary.py scripts/build_mecanum_model.py scripts/probe_mecanum.py scripts/diagnose_mecanum.py scripts/check_camera_motion.py scripts/publish_ground_truth.py scripts/record_session.py scripts/export_session.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
