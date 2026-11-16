"""Static checks for our own Gazebo / ROS launch files; does not need ROS."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1] / "robot" / "ros1" / "uirs_youbot_sim"


class GazeboFilesTests(unittest.TestCase):
    def test_xml_files_parse(self):
        for path in list(ROOT.glob("launch/*.launch")) + list(ROOT.glob("urdf/*.xacro")) + list(ROOT.glob("worlds/*.world")) + [ROOT / "package.xml"]:
            with self.subTest(path=path):
                ET.parse(path)

    def test_camera_has_optical_frame_and_topics(self):
        root = ET.parse(ROOT / "urdf" / "youbot_with_camera.urdf.xacro").getroot()
        self.assertIsNotNone(root.find(".//link[@name='uirs_camera_link']"))
        self.assertIsNotNone(root.find(".//link[@name='uirs_camera_optical_frame']"))
        plugin = root.find(".//plugin[@filename='libgazebo_ros_camera.so']")
        self.assertIsNotNone(plugin)
        self.assertEqual(plugin.findtext("cameraName"), "front_camera")
        self.assertEqual(plugin.findtext("imageTopicName"), "image_raw")
        self.assertEqual(plugin.findtext("cameraInfoTopicName"), "camera_info")

    def test_launch_runs_sim_and_controller_and_sets_watchdog(self):
        root = ET.parse(ROOT / "launch" / "first_room.launch").getroot()
        self.assertTrue(any("gazebo_ros" in (node.get("file") or "") for node in root.findall("include")))
        self.assertTrue(any(node.get("type") == "spawn_model" for node in root.findall("node")))
        watchdog = root.find(".//param[@name='/base_controller/cmd_vel_timeout']")
        self.assertIsNotNone(watchdog)
        self.assertEqual(watchdog.get("value"), "0.5")

    def test_steering_pid_parameters_are_overridable(self):
        root = ET.parse(ROOT / "launch" / "first_room.launch").getroot()
        args = {arg.get("name"): arg.get("default") for arg in root.findall("arg")}
        self.assertEqual(args["steering_p"], "100.0")
        self.assertEqual(args["steering_i"], "0.0")
        self.assertEqual(args["steering_d"], "1.0")
        for wheel in ("fl", "fr", "bl", "br"):
            for name in ("p", "i", "d"):
                item = root.find(
                    "./param[@name='/base_controller/pid_gains/caster_joint_%s/%s']"
                    % (wheel, name)
                )
                self.assertIsNotNone(item)
                self.assertEqual(item.get("value"), "$(arg steering_%s)" % name)

    def test_first_world_contains_landmarks(self):
        root = ET.parse(ROOT / "worlds" / "first_room.world").getroot()
        models = {model.get("name") for model in root.findall("./world/model")}
        self.assertTrue({"cabinet", "blue_table", "back_wall"}.issubset(models))


if __name__ == "__main__":
    unittest.main()
