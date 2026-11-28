"""Camera PNG exporter tests require no ROS installation."""
from pathlib import Path
import importlib.util
import struct
import tempfile
import unittest
import zlib

SCRIPT = Path(__file__).resolve().parents[1] / "robot/ros1/uirs_youbot_sim/scripts/export_session.py"
spec = importlib.util.spec_from_file_location("export_session", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Img:
    def __init__(self, width, height, step, encoding, data):
        self.width = width
        self.height = height
        self.step = step
        self.encoding = encoding
        self.data = data


def unpack_png(png):
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pos, data = 8, b""
    while pos < len(png):
        size = struct.unpack(">I", png[pos:pos+4])[0]
        kind = png[pos+4:pos+8]
        payload = png[pos+8:pos+8+size]
        if kind == b"IDAT":
            data += payload
        pos += size+12
    return zlib.decompress(data)


class BagImageTests(unittest.TestCase):
    def test_rgb_with_padding(self):
        image = Img(2, 1, 8, "rgb8", b"\x01\x02\x03\x04\x05\x06\xff\xff")
        self.assertEqual(unpack_png(module.image_as_png(image)),
                         b"\x00\x01\x02\x03\x04\x05\x06")

    def test_bgr_and_rgba(self):
        self.assertEqual(unpack_png(module.image_as_png(
            Img(1, 1, 3, "bgr8", b"\x01\x02\x03"))),
            b"\x00\x03\x02\x01")
        self.assertEqual(unpack_png(module.image_as_png(
            Img(1, 1, 4, "rgba8", b"\x07\x08\x09\xff"))),
            b"\x00\x07\x08\x09")

    def test_mono_and_invalid(self):
        self.assertEqual(unpack_png(module.image_as_png(
            Img(1, 1, 1, "mono8", b"\x81"))),
            b"\x00\x81\x81\x81")
        with self.assertRaises(ValueError):
            module.image_as_png(Img(1, 1, 1, "16UC1", b"\x00"))
        with self.assertRaises(ValueError):
            module.image_as_png(Img(2, 1, 6, "rgb8", b"\x00"))


if __name__ == "__main__":
    unittest.main()
