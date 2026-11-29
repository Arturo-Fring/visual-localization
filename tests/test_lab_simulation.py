"""Offline guards for the deliberately narrow first-room capture scenario."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
import os
import subprocess
import sys
import tempfile
import socket

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('lab_simulation', ROOT/'scripts/lab_simulation.py')
sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sim)


class SimulationGuardTests(unittest.TestCase):
    def test_duplicate_host_output_never_invokes_podman_or_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root/'existing'
            output.mkdir()
            fake = root/'podman'
            called = root/'called'
            fake.write_text('#!/bin/sh\ntouch "$LAB_TEST_CALLED"\nexit 3\n')
            fake.chmod(0o755)
            result = subprocess.run(['bash',str(ROOT/'scripts/lab_simulation_host.sh'),
                                     '--execute','--output',str(output)],capture_output=True,
                                    env={**os.environ,'PATH':str(root)+':'+os.environ['PATH'],
                                         'DISPLAY':':test','XAUTHORITY':'test','LAB_TEST_CALLED':str(called)})
            self.assertEqual(result.returncode,2)
            self.assertFalse(called.exists())

    def test_port_preflight_accepts_time_wait_but_rejects_live_listener(self):
        try:
            listener = socket.socket()
        except PermissionError:
            self.skipTest('Sandbox disables sockets; run this test on host')
        with listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            listener.listen()
            with self.assertRaises(OSError):
                sim.require_unused_port(port)
            with socket.create_connection(('127.0.0.1', port)) as client:
                connection, _ = listener.accept()
                connection.close()
                client.recv(1)
        sim.require_unused_port(port)

    def test_cleanup_stops_only_children_with_this_run_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            own = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                   env={**os.environ, 'ROS_LOG_DIR':temp}, start_new_session=True)
            other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                     env={**os.environ, 'ROS_LOG_DIR':temp+'-other'}, start_new_session=True)
            try:
                sim.cleanup_owned_processes(Path(temp))
                own.wait(timeout=3)
                self.assertIsNone(other.poll())
            finally:
                for proc in (own, other):
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait()

    def setUp(self):
        self.config = json.loads((ROOT/'configs/lab/first-room-smoke.json').read_text())

    def test_default_route_has_conservative_collision_clearance(self):
        report = sim.validate_config(self.config)
        self.assertEqual(report['scene'], 'first_room')
        self.assertGreater(report['clearance_m'], 0.5)
        self.assertGreater(report['route_sim_s'], 0)

    def test_unverified_scene_pose_or_excess_speed_is_rejected(self):
        for change in [{'scene':'small_house'}, {'spawn':[2.6,0,0.15,0]},
                       {'ros_port':11311}, {'segments':[{'vx':1,'vy':0,'wz':0,'seconds':1}]},
                       {'segments':[{'vx':float('nan'),'vy':0,'wz':0,'seconds':1}]}]:
            cfg = copy.deepcopy(self.config)
            cfg.update(change)
            with self.assertRaises(ValueError):
                sim.validate_config(cfg)

    def test_simulator_guard_rejects_real_or_wrong_master(self):
        sim.assert_simulation(True, 'http://127.0.0.1:11371', 11371, True)
        for args in [(False,'http://127.0.0.1:11371',11371,True),
                     (True,'http://robot:11371',11371,True),
                     (True,'http://127.0.0.1:11311',11371,True),
                     (True,'http://127.0.0.1:11371',11371,False)]:
            with self.assertRaises(RuntimeError):
                sim.assert_simulation(*args)
