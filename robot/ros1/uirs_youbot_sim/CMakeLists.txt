cmake_minimum_required(VERSION 3.0.2)
project(uirs_youbot_sim)
find_package(catkin REQUIRED)
catkin_package()
install(DIRECTORY launch urdf worlds config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
catkin_install_python(PROGRAMS scripts/move_forward.py scripts/check_stationary.py scripts/build_mecanum_model.py scripts/probe_mecanum.py scripts/diagnose_mecanum.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
