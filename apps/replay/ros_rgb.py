#!/usr/bin/env python3
"""Передавать последние кадры sensor_msgs/Image с ROS 1 на локальный сервер."""
import argparse
import time
from uuid import uuid4
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/uirs/front_camera/image_raw")
    parser.add_argument("--url", default="http://127.0.0.1:8765/api/rgb")
    parser.add_argument("--hz", type=float, default=2.)
    parser.add_argument("--frames", type=int, help="Остановиться после N доставленных кадров")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if (url.scheme, url.hostname, url.path) != ("http", "127.0.0.1", "/api/rgb"):
        parser.error("Нужен loopback URL /api/rgb")
    if not 0 < args.hz <= 10 or (args.frames is not None and args.frames < 1):
        parser.error("Допустимы 0 < Hz ≤ 10 и положительное число кадров")
    rospy.init_node("uirs_replay_rgb", anonymous=True)
    bridge = CvBridge()
    client = build_opener(ProxyHandler({}))
    last, sent = 0., 0
    session = uuid4().hex

    def send(msg):
        nonlocal last, sent
        now = time.monotonic()
        if now-last < 1/args.hz:
            return
        last = now
        try:
            img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, jpg = cv2.imencode(".jpg", img)
            if not ok:
                return
            request = Request(args.url, jpg.tobytes(),
                              {"Content-Type": "image/jpeg", "X-ROS-Stamp": str(msg.header.stamp.to_sec()),
                               "X-ROS-Session": session})
            with client.open(request, timeout=3) as reply:
                if reply.status != 204:
                    return
            sent += 1
            if args.frames is not None and sent >= args.frames:
                rospy.signal_shutdown("Доставлены кадры: " + str(sent))
        except (OSError, ValueError, cv2.error, CvBridgeError, TypeError) as exc:
            rospy.logwarn_throttle(5., "RGB: %s", exc)

    rospy.Subscriber(args.topic, Image, send, queue_size=1, buff_size=4_000_000)
    rospy.spin()
    print("Кадров передано:", sent, flush=True)


if __name__ == "__main__":
    main()
