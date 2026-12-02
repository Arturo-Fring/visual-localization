"""Контракт исследовательского адаптера mecanum без ROS и Gazebo."""
from pathlib import Path
import ast
import importlib.util
import math
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1] / "robot" / "ros1" / "uirs_youbot_sim"
SCRIPT = ROOT / "scripts" / "build_mecanum_model.py"
spec = importlib.util.spec_from_file_location("build_mecanum_model", SCRIPT)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def fixture_robot():
    chunks = ["<robot name='youbot'>"]
    for corner in ("fl", "fr", "bl", "br"):
        chunks.extend((
            "<joint name='caster_joint_%s' type='continuous'>" % corner,
            "<parent link='base_link'/><child link='caster_link_%s'/>" % corner,
            "<axis xyz='0 0 1'/><limit effort='30' velocity='10'/>",
            "<dynamics damping='1'/><safety_controller k_velocity='10'/>",
            "</joint>",
            "<joint name='wheel_joint_%s' type='continuous'><axis xyz='0 1 0'/></joint>" % corner,
            "<link name='wheel_link_%s'><collision><geometry><cylinder radius='0.0475' length='0.0475'/></geometry></collision></link>" % corner,
            "<transmission name='caster_%s'><joint name='caster_joint_%s'/></transmission>" % (corner, corner),
            "<transmission name='wheel_%s'><joint name='wheel_joint_%s'/></transmission>" % (corner, corner),
        ))
    chunks.append("<gazebo><plugin filename='libgazebo_ros_camera.so'/></gazebo>")
    chunks.append("</robot>")
    return "".join(chunks)


class MecanumModelTests(unittest.TestCase):
    def test_drive_wheels_fixed_steering_and_roller_surrogate(self):
        output = adapter.adapt_mecanum_model(fixture_robot())
        root = ET.fromstring(output)
        self.assertEqual(len(root.findall("transmission")), 4)
        self.assertIsNotNone(root.find(".//plugin[@filename='libgazebo_ros_camera.so']"))
        for corner in ("fl", "fr", "bl", "br"):
            caster = root.find("./joint[@name='caster_joint_%s']" % corner)
            self.assertEqual(caster.get("type"), "fixed")
            self.assertIsNone(caster.find("./axis"))
            self.assertIsNone(caster.find("./limit"))
            self.assertEqual(
                root.find("./joint[@name='wheel_joint_%s']/axis" % corner).get("xyz"),
                "0 -1 0" if corner in ("fl", "bl") else "0 1 0"
            )
            self.assertIsNotNone(root.find(
                "./link[@name='wheel_link_%s']/collision/geometry/sphere" % corner
            ))
            self.assertEqual(
                root.find("./gazebo[@reference='wheel_link_%s']/fdir1" % corner).text,
                adapter.ROLLER_DIRECTIONS[corner]
            )
            self.assertFalse(any(
                t.find("joint") is not None and
                t.find("joint").get("name") == "caster_joint_" + corner
                for t in root.findall("transmission")
            ))


    def test_explicit_passive_roller_model(self):
        root = ET.fromstring(adapter.adapt_mecanum_model(
            fixture_robot(), friction_mode="rollers"))
        self.assertEqual(len(root.findall("transmission")), 4)
        self.assertIsNone(root.find(
            "./gazebo/plugin[@filename='libuirs_mecanum_friction_plugin.so']"))
        rollers = [j for j in root.findall("./joint")
                   if "_roller_" in j.get("name", "")]
        self.assertEqual(len(rollers), 4 * adapter.ROLLER_COUNT)
        for corner in ("fl", "fr", "bl", "br"):
            self.assertIsNotNone(root.find(
                "./link[@name='wheel_link_%s']/collision/geometry/cylinder" % corner))
            self.assertIsNone(root.find(
                "./link[@name='wheel_link_%s']/collision/geometry/sphere" % corner))
            base = root.find(
                "./joint[@name='wheel_%s_roller_00_joint']" % corner)
            self.assertIsNotNone(base)
            self.assertEqual(base.get("type"), "continuous")
            self.assertEqual(base.find("./parent").get("link"), "wheel_link_" + corner)
            axis = [float(v) for v in base.find("./axis").get("xyz").split()]
            self.assertAlmostEqual(sum(v * v for v in axis), 1.0, places=7)
            expected_sign = adapter.ROLLER_HANDEDNESS[corner]
            self.assertAlmostEqual(axis[1], expected_sign / math.sqrt(2), places=7)
            roller = root.find("./link[@name='wheel_%s_roller_00']" % corner)
            self.assertIsNotNone(roller.find("./collision/geometry/cylinder"))
        self.assertIsNotNone(root.find(
            ".//plugin[@filename='libgazebo_ros_camera.so']"))

    def test_askenavn_joint_signs_for_x_y_yaw(self):
        # Extract just the pure sign/matrix function without importing ROS.
        script = ROOT / "scripts" / "diagnose_mecanum.py"
        tree = ast.parse(script.read_text())
        fn = next(item for item in tree.body
                  if isinstance(item, ast.FunctionDef) and
                  item.name == "expected_joint_speeds")
        scope = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(script), "exec"), scope)
        f = scope["expected_joint_speeds"]
        x = f(0.2, 0, 0, 0.0475, 0.456, 0.316)
        y = f(0, 0.1, 0, 0.0475, 0.456, 0.316)
        yaw = f(0, 0, 0.3, 0.0475, 0.456, 0.316)
        for actual, target in zip(x, (-4.210526, 4.210526, -4.210526, 4.210526)):
            self.assertAlmostEqual(actual, target, places=5)
        for actual, target in zip(y, (2.105263, 2.105263, -2.105263, -2.105263)):
            self.assertAlmostEqual(actual, target, places=5)
        for actual, target in zip(yaw, (2.437895, 2.437895, 2.437895, 2.437895)):
            self.assertAlmostEqual(actual, target, places=5)

    def test_dynamic_friction_adds_only_single_plugin(self):
        root = ET.fromstring(adapter.adapt_mecanum_model(
            fixture_robot(), friction_mode="dynamic"))
        plugin = root.find(
            "./gazebo/plugin[@filename='libuirs_mecanum_friction_plugin.so']")
        self.assertIsNotNone(plugin)
        self.assertEqual(plugin.findtext("baseLink"), "base_link")
        self.assertEqual(plugin.findtext("muPrimary"), "1.0")
        self.assertEqual(plugin.findtext("muSecondary"), "0.05")
        self.assertEqual(len(root.findall(
            "./gazebo/plugin[@filename='libuirs_mecanum_friction_plugin.so']")), 1)
        launch = ET.parse(ROOT / "launch" / "first_room_mecanum.launch").getroot()
        self.assertIsNotNone(launch.find(
            "./arg[@name='friction_mode'][@default='rollers']"))

    def test_fail_loudly_on_incompatible_upstream_model(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            adapter.adapt_mecanum_model("<robot name='youbot'/>")

    def test_mecanum_launch_uses_one_base_controller(self):
        root = ET.parse(ROOT / "launch" / "first_room_mecanum.launch").getroot()
        self.assertIsNotNone(root.find(".//param[@name='robot_description']"))
        self.assertTrue(any(n.get("args") == "mecanum_base"
                            for n in root.findall("node")))
        self.assertFalse(any(n.get("args") == "base_controller"
                             for n in root.findall("node")))
        bridges = [n.get("args") for n in root.findall("node")
                   if n.get("pkg") == "topic_tools"]
        self.assertIn("/cmd_vel /mecanum_base/cmd_vel", bridges)
        self.assertIn("/mecanum_base/odom /odom", bridges)

    def test_config_maps_four_drive_wheels_not_steering(self):
        data = (ROOT / "config" / "mecanum_controller.yaml").read_text()
        for corner, label in (
            ("fl", "front_left"), ("fr", "front_right"),
            ("bl", "back_left"), ("br", "back_right")
        ):
            self.assertIn(label + "_wheel_joint: wheel_joint_" + corner, data)
        self.assertNotIn("caster_joint_fl\n", data)


if __name__ == "__main__":
    unittest.main()
