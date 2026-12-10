"""Программное управление виртуальной RGB-D камерой Gazebo.

Сценарий эксперимента запускает мир; `spawn` создаёт камеру в этом мире.
`capture` перемещает только эту камеру, ждёт новую синхронную пару RGB/depth
и проверяет достигнутую истинную позу. Команды роботу не отправляются.
Импорт модуля не инициализирует ROS.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CameraSettings:
    """Параметры RGB-D сенсора: расстояния в метрах, поле зрения в радианах."""

    model_name: str = "uirs_survey_camera"
    namespace: str = "/uirs_survey"
    width: int = 320
    height: int = 240
    horizontal_fov: float = 1.22173
    near_m: float = 0.05
    far_m: float = 15.0
    update_hz: float = 5.0

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.model_name):
            raise ValueError("Invalid Gazebo camera model name")
        if not re.fullmatch(r"/[A-Za-z][A-Za-z0-9_]*(/[A-Za-z][A-Za-z0-9_]*)*", self.namespace):
            raise ValueError("Invalid ROS camera namespace")
        if (type(self.width) is not int or type(self.height) is not int
                or not 1 <= self.width <= 1920 or not 1 <= self.height <= 1080):
            raise ValueError("Camera dimensions must be positive and bounded")
        values = (self.horizontal_fov, self.near_m, self.far_m, self.update_hz)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Camera optics and rate must be finite")
        if not (0 < self.horizontal_fov < math.pi and
                0 < self.near_m < self.far_m and self.update_hz > 0):
            raise ValueError("Invalid camera FOV, clipping range or update rate")

    @classmethod
    def from_mapping(cls, config: dict) -> "CameraSettings":
        """Прочитать прежний конфиг съёмки с необязательными настройками сенсора."""
        return cls(**{name: config[name] for name in cls.__dataclass_fields__
                      if name in config})

    @property
    def topic_prefix(self) -> str:
        return self.namespace + "/camera"

    @property
    def optical_frame(self) -> str:
        """Сохранить прежнее имя кадра по умолчанию и уникальность других камер."""
        if self.model_name == "uirs_survey_camera":
            return "survey_camera_optical"
        return self.model_name + "_optical"


def camera_sdf(settings: CameraSettings) -> str:
    """Построить SDF перемещаемой RGB-D камеры с согласованными границами глубины."""
    return """<sdf version="1.6"><model name="%s"><static>true</static>
<link name="camera_link"><gravity>false</gravity>
<sensor name="rgbd" type="depth"><always_on>true</always_on><update_rate>%s</update_rate>
<camera><horizontal_fov>%s</horizontal_fov><image><width>%s</width><height>%s</height>
<format>R8G8B8</format></image><clip><near>%s</near><far>%s</far></clip></camera>
<plugin name="rgbd_ros" filename="libgazebo_ros_openni_kinect.so">
<robotNamespace>%s</robotNamespace><cameraName>camera</cameraName>
<frameName>%s</frameName><imageTopicName>rgb</imageTopicName>
<cameraInfoTopicName>camera_info</cameraInfoTopicName><depthImageTopicName>depth</depthImageTopicName>
<depthImageCameraInfoTopicName>depth_info</depthImageCameraInfoTopicName>
<Cx>%s</Cx><Cy>%s</Cy><CxPrime>%s</CxPrime>
<pointCloudTopicName>points</pointCloudTopicName><pointCloudCutoff>%s</pointCloudCutoff>
<pointCloudCutoffMax>%s</pointCloudCutoffMax><updateRate>0</updateRate>
</plugin></sensor></link></model></sdf>""" % (
        settings.model_name, settings.update_hz, settings.horizontal_fov,
        settings.width, settings.height, settings.near_m, settings.far_m,
        settings.namespace, settings.optical_frame,
        # ROS-плагин по умолчанию использует (размер+1)/2. Рендер Gazebo
        # требует (размер-1)/2 для нумерации центров пикселей с нуля.
        (settings.width - 1) / 2, (settings.height - 1) / 2,
        (settings.width - 1) / 2, settings.near_m, settings.far_m,
    )


class SynchronizedImages:
    """Синхронизация по времени симулятора с отсечением кадров старой позы."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.frames: dict = {}

    def receive(self, message: object, kind: str) -> None:
        with self.condition:
            stamp = message.header.stamp.to_nsec()
            self.frames.setdefault(stamp, {})[kind] = message
            for old in sorted(self.frames)[:-12]:
                del self.frames[old]
            self.condition.notify_all()

    def wait(self, earliest_ns: int, timeout_s: float,
             check: Callable[[], None]) -> tuple[object, object]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            check()
            with self.condition:
                for stamp, pair in sorted(self.frames.items()):
                    if stamp >= earliest_ns and set(pair) == {"rgb", "depth"}:
                        return pair["rgb"], pair["depth"]
                self.condition.wait(0.1)
        available = {stamp: sorted(pair) for stamp, pair in self.frames.items()}
        raise RuntimeError("No new exact-timestamp RGB/depth pair after pose settling: "
                           + str(available))


def quaternion_from_rpy(roll: float, pitch: float, yaw: float) -> list[float]:
    """Вернуть xyzw для поворота link→world: Rz(yaw)Ry(pitch)Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]


class FreeCamera:
    """Одна камера Gazebo, независимая от драйвера youBot.

    `capture` возвращает ROS-сообщения RGB/depth и проверенную фактическую
    позу xyz/rpy в метрах и радианах. Вызывающий код отдельно сохраняет
    пиксели и GT; фактическая поза не входит во вход локализатора.
    """

    def __init__(self, model_name: str, synchronized, *, settle_ns: int = 400_000_000):
        import rospy
        from gazebo_msgs.msg import ModelState
        from gazebo_msgs.srv import SetModelState, GetModelState
        from tf.transformations import euler_from_quaternion

        self.model_name = model_name
        self.synchronized = synchronized
        self.set_pose = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.get_pose = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.model_state_type = ModelState
        self.now_ns = lambda: rospy.Time.now().to_nsec()
        self.euler_from_quaternion = euler_from_quaternion
        self.settle_ns = settle_ns
        self.subscribers: list[object] = []
        self.camera_info = None
        self.owns_model = False

    @classmethod
    def spawn(cls, settings: CameraSettings, *, timeout_s: float = 30) -> "FreeCamera":
        """Создать камеру в уже работающем мире Gazebo и подключиться к ней.

        Вызывающий код инициализирует rospy и владеет процессом мира.
        Создаётся только виртуальная камера; сервисы робота не вызываются.
        """
        import rospy
        from gazebo_msgs.srv import SpawnModel, DeleteModel
        from geometry_msgs.msg import Pose
        from sensor_msgs.msg import CameraInfo, Image

        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=timeout_s)
        initial = Pose()
        initial.position.z = 1.1
        initial.orientation.w = 1
        response = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(
            settings.model_name, camera_sdf(settings), settings.namespace,
            initial, "world",
        )
        if not response.success:
            raise RuntimeError(response.status_message)
        synchronized = SynchronizedImages()
        delete_model = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
        try:
            camera = cls(settings.model_name, synchronized)
        except BaseException:
            delete_model(settings.model_name)
            raise
        camera.delete_model = delete_model
        camera.owns_model = True
        try:
            for kind in ("rgb", "depth"):
                camera.subscribers.append(rospy.Subscriber(
                    settings.topic_prefix + "/" + kind, Image,
                    synchronized.receive, callback_args=kind, queue_size=4,
                ))
            camera.camera_info = rospy.wait_for_message(
                settings.topic_prefix + "/camera_info", CameraInfo, timeout=timeout_s
            )
        except BaseException:
            camera.close()
            raise
        return camera

    def close(self) -> None:
        """Освободить подписки и удалить только созданную этой сессией камеру."""
        try:
            for subscriber in self.subscribers:
                subscriber.unregister()
        finally:
            self.subscribers = []
            if getattr(self, "owns_model", False):
                self.owns_model = False
                try:
                    self.delete_model(self.model_name)
                except Exception:
                    # При остановке Gazebo модель исчезает вместе с миром.
                    pass

    def __enter__(self) -> "FreeCamera":
        """Разрешить явное владение камерой через контекстный менеджер."""
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        """Освободить камеру при любом исходе съёмки."""
        self.close()

    def capture(self, xyz_rpy: list[float], check: Callable[[], None]) -> tuple[object, object, list[float]]:
        """Переместить камеру в 6-DoF позу и вернуть новую синхронную RGB-D пару."""
        if len(xyz_rpy) != 6 or not all(math.isfinite(v) for v in xyz_rpy):
            raise ValueError("Expected finite xyz/rpy pose in metres/radians")
        request = self.model_state_type(model_name=self.model_name, reference_frame="world")
        request.pose.position.x, request.pose.position.y, request.pose.position.z = xyz_rpy[:3]
        q = quaternion_from_rpy(*xyz_rpy[3:])
        (request.pose.orientation.x, request.pose.orientation.y,
         request.pose.orientation.z, request.pose.orientation.w) = q
        result = self.set_pose(request)
        if not result.success:
            raise RuntimeError(result.status_message)
        earliest = self.now_ns() + self.settle_ns
        rgb, depth = self.synchronized.wait(earliest, 15, check)
        actual = self.get_pose(self.model_name, "world")
        if not actual.success:
            raise RuntimeError(actual.status_message)
        xyz = [actual.pose.position.x, actual.pose.position.y, actual.pose.position.z]
        aq = actual.pose.orientation
        actual_q = [aq.x, aq.y, aq.z, aq.w]
        if (math.dist(xyz, xyz_rpy[:3]) > 1e-4 or
                abs(sum(a * b for a, b in zip(q, actual_q))) < 1 - 1e-6):
            raise RuntimeError("Virtual camera did not reach requested pose")
        return rgb, depth, xyz + list(self.euler_from_quaternion(actual_q))
