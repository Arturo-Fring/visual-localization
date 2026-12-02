"""Регрессионные проверки необязательной интеграции ROS1 и AWS Small House."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parents[1]
SIM=BASE/"robot/ros1/uirs_youbot_sim"
TOOLS=SIM/"tools"


class SmallHouseIntegrationTests(unittest.TestCase):
    def test_existing_room_defaults_unchanged_and_spawn_is_configurable(self):
        root=ET.parse(SIM/"launch/first_room_mecanum.launch").getroot()
        args={el.get("name"):el.get("default") for el in root.findall("arg")}
        self.assertEqual(args["world_name"],"$(find uirs_youbot_sim)/worlds/first_room.world")
        self.assertEqual(args["friction_mode"],"rollers")
        self.assertEqual(args["spawn_x"],"0")
        self.assertEqual(args["spawn_y"],"0")
        self.assertEqual(args["spawn_z"],"0.15")
        self.assertEqual(args["spawn_yaw"],"0")
        self.assertIn("$(arg world_name)",ET.tostring(root,encoding="unicode"))
        node=next(n for n in root.findall("node") if n.get("type")=="spawn_model")
        self.assertIn("-Y $(arg spawn_yaw)",node.get("args"))

    def test_house_launch_reuses_camera_and_mecanum_controller(self):
        root=ET.parse(SIM/"launch/small_house_mecanum.launch").getroot()
        include=root.find("./include")
        self.assertEqual(include.get("file"),
                         "$(find uirs_youbot_sim)/launch/first_room_mecanum.launch")
        args={e.get("name"):e.get("value") for e in include.findall("arg")}
        self.assertEqual(args["friction_mode"],"$(arg friction_mode)")
        self.assertEqual(args["world_name"],
                         "$(find aws_robomaker_small_house_world)/worlds/small_house.world")
        self.assertEqual(args["spawn_x"],"$(arg spawn_x)")

    def test_shell_tools_syntax_and_pin_match(self):
        for name in ("install_small_house.sh","small_house_env.sh"):
            result=subprocess.run(["bash","-n",str(TOOLS/name)],
                                  capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
        install=(TOOLS/"install_small_house.sh").read_text()
        env=(TOOLS/"small_house_env.sh").read_text()
        sha="dd44be6205b2e6577bf641300dacc1699cb2ca81"
        self.assertIn(sha,install)
        self.assertIn(sha,env)
        self.assertIn('catkin_make -j2',install)
        self.assertIn("GAZEBO_MODEL_PATH",env)

    def test_model_asset_preflight_with_synthetic_local_fixtures(self):
        spec=importlib.util.spec_from_file_location(
            "check_small_house_assets",TOOLS/"check_small_house_assets.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"worlds").mkdir()
            (root/"models").mkdir()
            names=["test_%02d"%i for i in range(31)]
            body="<sdf version='1.6'><world name='default'>"
            for name in names:
                body+=("<model name='"+name+"'><static>true</static>"
                       "<include><uri>model://"+name+"</uri></include></model>")
                d=root/"models"/name
                d.mkdir()
                (d/"model.sdf").write_text("<sdf/>")
                (d/"model.config").write_text("<model/>")
            (root/"worlds/small_house.world").write_text(body+"</world></sdf>")
            out=module.inspect_assets(root)
            self.assertEqual(out["placed_models"],31)
            self.assertEqual(out["distinct_local_models"],31)
            (root/"models/test_30/model.sdf").unlink()
            with self.assertRaisesRegex(ValueError,"Missing local Gazebo models"):
                module.inspect_assets(root)


if __name__=="__main__":
    unittest.main()
