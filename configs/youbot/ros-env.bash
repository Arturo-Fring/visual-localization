# Загружать через source в отдельной оболочке ROS Noetic.
case "${1-}" in
    robot)  local_ip=192.168.77.2 ;;
    laptop) local_ip=192.168.77.1 ;;
    *) echo 'source ros-env.bash robot|laptop' >&2; return 2 ;;
esac
source /opt/ros/noetic/setup.bash || return 1
unset ROS_HOSTNAME ROS_NAMESPACE ROS_IPV6
export ROS_IP="$local_ip" ROS_MASTER_URI=http://192.168.77.2:11311
unset local_ip
