"""RGB D435 и агрегаты измерений. Кадры на диск не записываются."""
import argparse
import glob
import json
import os
import struct
import subprocess
import time
from pathlib import Path

clock = time.monotonic
HZ = os.sysconf('SC_CLK_TCK')


def ui_cpu():
    ticks = {}
    for stat in glob.glob('/proc/[0-9]*/stat'):
        try:
            fields = Path(stat).read_text().split()
            if fields[1] in ('(flurry)', '(Xorg)'):
                ticks[fields[0] + fields[1]] = int(fields[13]) + int(fields[14])
        except OSError:
            pass
    return ticks


def snapshot(interface):
    cpu = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    base = Path('/sys/class/net', interface, 'statistics')
    return dict(t=clock(), process=time.process_time(), total=sum(cpu),
                idle=cpu[3] + cpu[4], ui=ui_cpu() if interface == 'enp0s25' else {},
                **{k: int((base / k).read_text()) for k in
                   ('tx_bytes', 'rx_bytes', 'tx_dropped', 'rx_dropped', 'tx_errors', 'rx_errors')})


def memory():
    def mib(file, field):
        with open(file) as data:
            return next(int(line.split()[1]) / 1024 for line in data if line.startswith(field))
    return mib('/proc/self/status', 'VmRSS:'), mib('/proc/meminfo', 'MemAvailable:')


def report(start, end, samples):
    seconds = end['t'] - start['t']
    out = {k: end[k] - start[k] for k in start if k.startswith(('tx_', 'rx_'))}
    out.update(seconds=seconds, cpu_one=100 * (end['process'] - start['process']) / seconds,
               cpu_all=100 * (1 - (end['idle'] - start['idle']) / (end['total'] - start['total'])),
               gui_cpu_one={k: 100 * (end['ui'][k] - v) / HZ / seconds
                            for k, v in start['ui'].items() if k in end['ui']},
               rss_peak_mib=max(m[0] for m in samples),
               available_min_mib=min(m[1] for m in samples))
    return out


def series(times):
    gaps = [round(1000 * (b - a), 3) for a, b in zip(times, times[1:])]
    return dict(count=len(times), intervals_ms=gaps,
                fps=(len(times)-1) / (times[-1]-times[0]) if gaps else 0)


def emit(result):
    print('MEASURE ' + json.dumps(result, sort_keys=True), flush=True)


def baseline(args):
    first = snapshot(args.interface)
    samples = []
    while clock() - first['t'] < args.seconds:
        samples.append(memory())
        time.sleep(0.5)
    emit(report(first, snapshot(args.interface), samples))


def receive(args):
    import rospy
    rospy.init_node('d435_measure', anonymous=True)
    arrivals, sizes, seqs, samples = [], [], [], []
    start = snapshot(args.interface)
    last = None
    def collect(msg):
        now = clock()
        # Первое поле Header — uint32 seq. Буфер ROS уже сериализован.
        seqs.append(struct.unpack_from('<I', msg._buff)[0])
        sizes.append(len(msg._buff))
        arrivals.append(now)

    sub = rospy.Subscriber(args.topic, rospy.AnyMsg, collect, queue_size=4,
                           buff_size=4 * 1024 * 1024)
    while not rospy.is_shutdown() and clock() - start['t'] < args.seconds + 40:
        samples.append(memory())
        if arrivals and sub.get_num_connections() == 0:
            break
        if sub.get_num_connections() > 1:
            raise RuntimeError('Более одного издателя')
        if not arrivals:
            last = snapshot(args.interface)
        time.sleep(0.1)
    sub.unregister()
    end = snapshot(args.interface)
    if len(arrivals) < 2:
        raise RuntimeError('Не получены кадры')
    emit(dict(host=report(last or start, end, samples), receive=series(arrivals),
              message_bytes=sizes, seq=seqs,
              topic_Bps=sum(sizes[1:]) / (arrivals[-1] - arrivals[0])))


def publish(args):
    import cv2
    import rospy
    from sensor_msgs.msg import CompressedImage, Image
    if 'RealSense' not in Path('/sys/class/video4linux/video%d/name' % args.device).read_text():
        raise RuntimeError('Устройство не RealSense')
    if subprocess.run(['fuser', '/dev/video%d' % args.device],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError('Камера занята. Завершите только свою ноду.')
    if not rospy.get_master().getPid()[0] == 1:
        raise RuntimeError('Нет ответа от Master')
    rospy.init_node('d435_rgb', anonymous=True)
    jpeg = args.mode == 'jpeg'
    pub = rospy.Publisher(args.topic, CompressedImage if jpeg else Image, queue_size=1)
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError('Камера недоступна')
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.capture)
        actual = [cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                        cv2.CAP_PROP_FPS)]
        print('V4L2', actual, args.topic, flush=True)
        for _ in range(10):
            if not cap.grab():
                raise RuntimeError('Не удалось получить кадр')
        if args.seconds:
            limit = clock() + 15
            while pub.get_num_connections() == 0 and clock() < limit:
                cap.grab()
            if pub.get_num_connections() != 1:
                raise RuntimeError('Нужен ровно один подписчик')
        frames, sent, payloads, samples = [], [], [], []
        bad = skipped = errors = 0
        start = snapshot(args.interface)
        next_send = next_sample = start['t']
        while not rospy.is_shutdown():
            if args.seconds and clock() - start['t'] >= args.seconds:
                break
            ok, frame = cap.read()
            now = clock()
            if not ok:
                bad += 1
                if bad >= 10:
                    raise RuntimeError('Ошибки захвата')
                continue
            if args.seconds:
                frames.append(now)
                if pub.get_num_connections() != 1:
                    raise RuntimeError('Изменилось число подписчиков')
                if now >= next_sample:
                    samples.append(memory())
                    next_sample = now + 0.5
            if now < next_send:
                skipped += 1
                continue
            if args.fps:
                period = 1 / args.fps
                next_send += (int((now - next_send) / period) + 1) * period
            stamp = rospy.Time.now()
            if (args.width, args.height) != (args.out_width, args.out_height):
                frame = cv2.resize(frame, (args.out_width, args.out_height), interpolation=cv2.INTER_AREA)
            if frame.shape[:2] != (args.out_height, args.out_width):
                raise RuntimeError('Неверный размер кадра')
            if jpeg:
                ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                if not ok:
                    errors += 1
                    continue
                msg = CompressedImage(format='jpeg', data=data.tobytes())
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                msg = Image(height=args.out_height, width=args.out_width, encoding='rgb8',
                            step=args.out_width * 3, data=rgb.tobytes())
            msg.header.stamp = stamp
            msg.header.frame_id = 'd435_test_optical_frame'
            pub.publish(msg)
            if args.seconds:
                sent.append(clock())
                payloads.append(len(msg.data))
        if args.seconds:
            end = snapshot(args.interface)
            time.sleep(0.5)
            emit(dict(robot=report(start, end, samples), actual=actual, capture=series(frames),
                      publish=series(sent), payload_bytes=payloads, failed_read=bad,
                      skipped=skipped, encode_errors=errors, subscribers=1, config=vars(args)))
    finally:
        cap.release()
        pub.unregister()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['baseline', 'receive', 'publish'])
    parser.add_argument('--interface', default='enp0s25')
    parser.add_argument('--device', type=int, default=4)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--out-width', type=int)
    parser.add_argument('--out-height', type=int)
    parser.add_argument('--capture', type=int, default=15)
    parser.add_argument('--fps', type=float, default=5)
    parser.add_argument('--quality', type=int, default=75)
    parser.add_argument('--mode', choices=['jpeg', 'raw'], default='jpeg')
    parser.add_argument('--seconds', type=int, default=0)
    args = parser.parse_args()
    args.out_width = args.out_width or args.width
    args.out_height = args.out_height or args.height
    if not (1 <= args.quality <= 100 and args.fps >= 0 and args.capture > 0 and
            min(args.width, args.height, args.out_width, args.out_height) > 0 and
            args.seconds >= 0):
        parser.error('Недопустимые параметры камеры')
    args.topic = '/d435_test/color/' + ('compressed' if args.mode == 'jpeg' else 'image_raw')
    {'baseline': baseline, 'receive': receive, 'publish': publish}[args.role](args)


if __name__ == '__main__':
    main()
