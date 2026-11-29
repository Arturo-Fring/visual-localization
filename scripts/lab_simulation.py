#!/usr/bin/env python3
"""Bounded first_room acquisition; run inside prepared ROS container, dry-run default.

GT here controls a simulation experiment and verifies safety; it is never a
localizer input. Existing record_session/export_session own the data format.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
from exp021_review_map import crosses_box, parse_world_obstacles
from uirs.research.lab import disk_preflight, hash_file, stop_group, write_json

WORLD = ROOT/'robot/ros1/uirs_youbot_sim/worlds/first_room.world'
ROS_SCRIPTS = ROOT/'robot/ros1/uirs_youbot_sim/scripts'


def validate_config(config: dict) -> dict:
    """Only the reviewed first_room geometry is authorized by this runner.

    Bound the robot centre by a disk radius D about spawn; inflate collision
    boxes by footprint circumradius R. The square enclosing D is conservative:
    distance(spawn, box) > D+R implies every permitted pose has clearance.
    This is a geometric preflight, not a proof of dynamic traversability.
    """
    if config['scene'] != 'first_room' or config['spawn'] != [0, 0, .15, 0]:
        raise ValueError('Only reviewed first_room origin spawn is supported')
    if not (1024 < config['ros_port'] < 65536 and config['ros_port'] != 11311
            and 1024 < config['gazebo_port'] < 65536
            and config['gazebo_port'] != config['ros_port']):
        raise ValueError('Use separate non-default localhost master ports')
    if not (.6 <= config['clearance_m'] <= 1 and 0 < config['max_displacement_m'] <= .7):
        raise ValueError('Invalid footprint or motion envelope')
    if not 5 <= config['record_seconds'] <= 30 or not 60 <= config['wall_timeout_s'] <= 600:
        raise ValueError('Invalid duration')
    duration = 0.0
    for segment in config['segments']:
        values = [segment[k] for k in ('vx','vy','wz','seconds')]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Non-finite command')
        if (math.hypot(segment['vx'],segment['vy']) > .1 or abs(segment['wz']) > .2
                or not 0 < segment['seconds'] <= 3):
            raise ValueError('Command exceeds smoke speed/time bounds')
        duration += segment['seconds']
    if not config['segments'] or duration + 3 > config['record_seconds']:
        raise ValueError('Recording must cover the route and settling')
    obstacles = parse_world_obstacles(WORLD)
    # Fail closed if the reviewed toy world gains unknown includes or collision shapes.
    tree = ET.parse(WORLD).getroot()
    includes = [i.text for i in tree.findall('./world/include/uri')]
    collisions = tree.findall('./world/model/link/collision')
    if set(includes) != {'model://sun','model://ground_plane'} or len(collisions) != len(obstacles):
        raise ValueError('World collision geometry requires a new review')
    inflated = config['clearance_m'] + config['max_displacement_m']
    if any(crosses_box((0,0),(0,0),o['bounds_xy_m'],inflated) for o in obstacles):
        raise ValueError('Motion envelope intersects inflated collision geometry')
    return {'scene':config['scene'], 'clearance_m':config['clearance_m'],
            'route_sim_s':duration, 'world_sha256':hash_file(WORLD),
            'obstacles':obstacles, 'traversal_verified':False}


def assert_simulation(use_sim_time: bool, master: str, port: int, gazebo_ok: bool) -> None:
    uri = urlparse(master)
    if not (use_sim_time is True and uri.hostname == '127.0.0.1'
            and uri.port == port and port != 11311 and gazebo_ok):
        raise RuntimeError('Refusing motion: isolated live Gazebo was not verified')


def require_unused_port(port: int) -> None:
    with socket.socket() as probe:
        # Match ROS server behavior: TIME_WAIT after our previous run is harmless;
        # a live listener still prevents bind. Do not use SO_REUSEPORT.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))


def cleanup_owned_processes(log_dir: Path) -> None:
    """ROS starts independent process groups; identify only our unique run marker."""
    marker = ('ROS_LOG_DIR=' + str(log_dir)).encode()

    def owned() -> list[int]:
        matches = []
        for path in Path('/proc').iterdir():
            if path.name.isdigit() and int(path.name) != os.getpid():
                try:
                    if marker in (path/'environ').read_bytes().split(b'\0'):
                        matches.append(int(path.name))
                except OSError:
                    pass
        return matches

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        remaining = owned()
        if not remaining:
            return
        for pid in remaining:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(.5)


def execute(config: dict, output: Path, run_id: str) -> None:
    import rospy
    from gazebo_msgs.srv import GetModelState
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, CameraInfo
    from rosgraph_msgs.msg import Clock
    from controller_manager_msgs.srv import ListControllers

    report = validate_config(config)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', config)
    write_json(output/'preflight.json', report)
    deadline = time.monotonic() + config['wall_timeout_s']
    master = 'http://127.0.0.1:%d' % config['ros_port']
    os.environ.update(ROS_MASTER_URI=master, ROS_IP='127.0.0.1',
                      GAZEBO_MASTER_URI='http://127.0.0.1:%d' % config['gazebo_port'],
                      ROS_LOG_DIR=str(output/'ros-logs'), GAZEBO_MODEL_DATABASE_URI='')
    os.environ['ROS_PACKAGE_PATH'] = str(ROOT/'robot/ros1')+':'+os.environ.get('ROS_PACKAGE_PATH','')
    procs, logs = [], []
    publisher = None
    samples = []
    status = {'status':'running','run_id':run_id}
    write_json(output/'status.json', status)
    resource_samples = []
    next_sample = 0.0

    def start(argv: list[str], name: str) -> subprocess.Popen:
        log = (output/name).open('wb')
        logs.append(log)
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(proc)
        return proc

    def alive() -> None:
        nonlocal next_sample
        if time.monotonic() > deadline:
            raise RuntimeError('Whole simulation wall timeout')
        if rospy.is_shutdown():
            raise RuntimeError('ROS shutdown')
        if procs[0].poll() is not None:
            raise RuntimeError('Owned roslaunch exited')
        if any(p.poll() not in (None, 0) for p in procs):
            raise RuntimeError('Owned child failed')
        if __import__('shutil').disk_usage('/').free < 30_000_000_000:
            raise RuntimeError('System disk reserve reached')
        if time.monotonic() >= next_sample:
            # Unlike host podman RSS, this includes all marked ROS process groups.
            marker = ('ROS_LOG_DIR='+str(output/'ros-logs')).encode()
            residents = 0
            processes = 0
            for path in Path('/proc').iterdir():
                if not path.name.isdigit(): continue
                try:
                    if marker not in (path/'environ').read_bytes().split(b'\0'): continue
                    for line in (path/'status').read_text().splitlines():
                        if line.startswith('VmRSS:'):
                            residents += int(line.split()[1])*1024
                            processes += 1
                except OSError: pass
            resource_samples.append({'wall_monotonic_s':time.monotonic(),
                                     'marked_processes':processes,'rss_sum_bytes':residents})
            write_json(output/'container-resources.json',resource_samples)
            next_sample = time.monotonic()+1

    def stop_motion() -> None:
        if publisher is not None:
            for _ in range(10):
                try:
                    publisher.publish(Twist())
                except rospy.ROSException:
                    break
                time.sleep(.03)

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Signal %d' % signum)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for port in (config['ros_port'], config['gazebo_port']):
            require_unused_port(port)
        launch = ROOT/'robot/ros1/uirs_youbot_sim/launch/first_room_mecanum.launch'
        start(['roslaunch', '-p', str(config['ros_port']), str(launch),
               'gui:=false', 'friction_mode:=rollers', 'world_name:='+str(WORLD)], 'gazebo.log')
        rospy.init_node('uirs_lab_capture', anonymous=True, disable_signals=True)
        signal.signal(signal.SIGINT, interrupted)
        rospy.wait_for_service('/gazebo/get_model_state', timeout=90)
        state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
        for topic, kind in [('/clock',Clock),('/odom',Odometry),
                            ('/uirs/front_camera/image_raw',Image),
                            ('/uirs/front_camera/camera_info',CameraInfo)]:
            rospy.wait_for_message(topic, kind, timeout=60)
        rospy.wait_for_service('/controller_manager/list_controllers', timeout=30)
        controllers = rospy.ServiceProxy('/controller_manager/list_controllers',ListControllers)()
        if not any(c.name == 'mecanum_base' and c.state == 'running' for c in controllers.controller):
            raise RuntimeError('Mecanum controller is not running')
        assert_simulation(rospy.get_param('/use_sim_time',False), os.environ['ROS_MASTER_URI'],
                          config['ros_port'], state('youbot','world').success)
        description = rospy.get_param('/robot_description')
        (output/'robot.urdf').write_text(description)
        write_json(output/'provenance.json', {'world_sha256':hash_file(WORLD),
                   'source_sha256':{str(p.relative_to(ROOT)):hash_file(p) for p in [
                       Path(__file__),ROOT/'scripts/lab_ros_entry.sh',ROOT/'scripts/lab_simulation_host.sh',
                       ROS_SCRIPTS/'record_session.py',ROS_SCRIPTS/'publish_ground_truth.py',
                       ROS_SCRIPTS/'export_session.py',launch]},
                   'robot_urdf_sha256':hash_file(output/'robot.urdf'),
                   'git_sha':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                   'git_diff_sha256':__import__('hashlib').sha256(subprocess.check_output(['git','-C',str(ROOT),'diff'])).hexdigest(),
                   'ros_master':master, 'gazebo_master':os.environ['GAZEBO_MASTER_URI']})
        publisher = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        connected_until = time.monotonic()+10
        while not publisher.get_num_connections():
            alive()
            if time.monotonic() > connected_until:
                raise RuntimeError('No simulated velocity subscriber')
            time.sleep(.05)
        stop_motion()
        recorder = start([sys.executable,str(ROS_SCRIPTS/'record_session.py'),
                          '--run-id',run_id,'--seconds',str(config['record_seconds']),
                          '--output-root',str(output/'recordings')], 'record.log')
        while 'RECORDING ' not in (output/'record.log').read_text(errors='replace'):
            alive()
            if recorder.poll() is not None:
                raise RuntimeError('Recorder exited before readiness')
            time.sleep(.1)
        for index, segment in enumerate(config['segments']):
            begin = rospy.Time.now().to_sec()
            last_sim, last_advance = begin, time.monotonic()
            before = state('youbot','world')
            try:
                while rospy.Time.now().to_sec() - begin < segment['seconds']:
                    alive()
                    now = rospy.Time.now().to_sec()
                    if now < last_sim:
                        raise RuntimeError('Simulation clock moved backwards')
                    if now > last_sim:
                        last_sim, last_advance = now, time.monotonic()
                    if time.monotonic() - last_advance > 3:
                        raise RuntimeError('Stalled simulation clock')
                    pose = state('youbot','world')
                    assert_simulation(rospy.get_param('/use_sim_time',False), master,
                                      config['ros_port'], pose.success)
                    p, q = pose.pose.position, pose.pose.orientation
                    # z and roll/pitch guard detects falling/tipping; yaw is unconstrained.
                    vertical = 1-2*(q.x*q.x+q.y*q.y)
                    if math.hypot(p.x,p.y) > config['max_displacement_m'] or not -.05 < p.z < .5 or vertical < .95:
                        raise RuntimeError('Robot left conservative pose envelope')
                    if recorder.poll() is not None:
                        raise RuntimeError('Recording ended before route')
                    cmd = Twist()
                    cmd.linear.x, cmd.linear.y, cmd.angular.z = segment['vx'], segment['vy'], segment['wz']
                    publisher.publish(cmd)
                    samples.append({'segment':index,'sim_s':now,'x':p.x,'y':p.y,'z':p.z})
                    time.sleep(.05)
            finally:
                stop_motion()
                write_json(output/'motion-evaluation-only.json', samples)
            after = state('youbot','world')
            if math.hypot(segment['vx'],segment['vy']) > 0 and math.hypot(
                    after.pose.position.x-before.pose.position.x,
                    after.pose.position.y-before.pose.position.y) < .02:
                raise RuntimeError('Commanded translation did not move robot by 2 cm')
        while recorder.poll() is None:
            alive()
            time.sleep(.1)
        if recorder.returncode:
            raise RuntimeError('Recording failed')
        session = output/'recordings'/run_id
        exporter = start([sys.executable,str(ROS_SCRIPTS/'export_session.py'),
                          '--session',str(session),'--image-hz','2'], 'export.log')
        while exporter.poll() is None:
            alive()
            time.sleep(.1)
        if exporter.returncode:
            raise RuntimeError('Export failed')
        import rosbag
        with rosbag.Bag(str(session/'sensors.bag')) as bag:
            topics = bag.get_type_and_topic_info().topics
            if any('ground_truth' in topic or topic.startswith('/gazebo/') for topic in topics):
                raise RuntimeError('Evaluation data leaked into sensor bag')
            write_json(output/'sensor-topics.json',{topic:info.message_count for topic,info in topics.items()})
        status.update(status='passed', session=str(session), motion_samples=len(samples))
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        stop_motion()
        for proc in reversed(procs):
            stop_group(proc, grace=25)
        cleanup_owned_processes(output/'ros-logs')
        for stream in logs:
            stream.close()
        status['peak_sampled_container_rss_sum_bytes'] = max((s['rss_sum_bytes'] for s in resource_samples),default=0)
        write_json(output/'status.json', status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/lab/first-room-smoke.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-id',default='first_room_smoke_001')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--cleanup',action='store_true',help='Stop processes bearing this output marker only')
    args = parser.parse_args()
    if args.cleanup:
        cleanup_owned_processes(args.output.resolve()/'ros-logs')
        return
    config = json.loads(args.config.read_text())
    report = validate_config(config)
    print(json.dumps(report,indent=2),flush=True)
    if args.execute:
        disk_preflight(ROOT/'.lab', 2_000_000_000, [Path.home()/'workbench'])
        execute(config,args.output.resolve(),args.run_id)


if __name__ == '__main__':
    main()
