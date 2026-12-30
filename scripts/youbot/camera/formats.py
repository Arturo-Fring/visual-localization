"""Только перечисление форматов V4L2 для D435 на Linux x86_64."""
import fcntl
import errno
import glob
import struct
from pathlib import Path


def entries(fd, request, size, *args):
    for index in range(256):
        buf = bytearray(size)
        struct.pack_into('=I' + 'I' * len(args), buf, 0, index, *args)
        try:
            fcntl.ioctl(fd, request, buf)
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                break
            raise
        yield buf


for path in sorted(glob.glob('/dev/video[0-9]*')):
    name = Path('/sys/class/video4linux', Path(path).name, 'name').read_text()
    if 'RealSense' not in name:
        continue
    with open(path, 'rb', buffering=0) as fd:
        print(path)
        # VIDIOC_ENUM_FMT, VIDIOC_ENUM_FRAMESIZES, VIDIOC_ENUM_FRAMEINTERVALS.
        for fmt in entries(fd, 0xc0405602, 64, 1):
            code = struct.unpack_from('=I', fmt, 44)[0]
            print(' ', fmt[44:48].decode('ascii', 'replace').rstrip())
            for size in entries(fd, 0xc02c564a, 44, code):
                kind, width, height = struct.unpack_from('=III', size, 8)
                if kind != 1:
                    continue
                rates = []
                for item in entries(fd, 0xc034564b, 52, code, width, height):
                    kind, num, den = struct.unpack_from('=III', item, 16)
                    if kind == 1 and num:
                        rates.append(den / num)
                print('   ', width, height, rates)
