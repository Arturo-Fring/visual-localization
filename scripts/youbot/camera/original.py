import cv2
import rospy
import time
from sensor_msgs.msg import CompressedImage

rospy.init_node("d435_camera_test")

pub = rospy.Publisher(
    "/d435_test/color/compressed",
    CompressedImage,
    queue_size=1
)

cap = cv2.VideoCapture(4, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Cannot open D435")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

next_publish = time.monotonic()

try:
    while not rospy.is_shutdown():
        ok, frame = cap.read()

        if not ok:
            continue

        now = time.monotonic()

        if now < next_publish:
            continue

        next_publish = now + 0.2

        ok, encoded = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, 75]
        )

        if not ok:
            continue

        msg = CompressedImage()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "d435_test_optical_frame"
        msg.format = "jpeg"
        msg.data = encoded.tobytes()

        pub.publish(msg)

        rospy.loginfo_throttle(
            5, "Published JPEG: %d bytes" % len(msg.data)
        )

finally:
    cap.release()
