/* Короткая проверка потоков V4L2. В stdout попадают только счётчики. */
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct stream {
    const char *path;
    unsigned format, count, bad, gaps, last, bytes;
    int fd, changed, streaming;
    struct v4l2_format before;
    struct v4l2_streamparm rate;
    void *ptr[4];
    size_t length[4];
};

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

#define CHECK(expr) do { if ((expr) < 0) { perror(#expr); return -1; } } while (0)
static int configure(struct stream *s) {
    int fd = open(s->path, O_RDWR | O_NONBLOCK);
    CHECK(fd);
    s->fd = fd;
    struct v4l2_capability cap = {0};
    CHECK(ioctl(fd, VIDIOC_QUERYCAP, &cap));
    if (!strstr((char *)cap.card, "RealSense")) return -1;
    s->before.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    s->rate.type = s->before.type;
    CHECK(ioctl(fd, VIDIOC_G_FMT, &s->before));
    CHECK(ioctl(fd, VIDIOC_G_PARM, &s->rate));
    struct v4l2_format fmt = {.type = s->before.type};
    fmt.fmt.pix.width = 640;
    fmt.fmt.pix.height = 480;
    fmt.fmt.pix.pixelformat = s->format;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    CHECK(ioctl(fd, VIDIOC_S_FMT, &fmt));
    s->changed = 1;
    if (fmt.fmt.pix.width != 640 || fmt.fmt.pix.height != 480 ||
        fmt.fmt.pix.pixelformat != s->format) return -1;
    struct v4l2_streamparm rate = s->rate;
    rate.parm.capture.timeperframe = (struct v4l2_fract){1,6};
    CHECK(ioctl(fd, VIDIOC_S_PARM, &rate));
    struct v4l2_fract interval = rate.parm.capture.timeperframe;
    printf("%s %.4s 640x480 interval %u/%u\n", s->path, (char *)&s->format,
           interval.numerator, interval.denominator);
    return 0;
}

static int start(struct stream *s) {
    int fd = s->fd;
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    struct v4l2_requestbuffers req = {.type = type, .memory = V4L2_MEMORY_MMAP, .count = 4};
    CHECK(ioctl(fd, VIDIOC_REQBUFS, &req));
    if (!req.count || req.count > 4) return -1;
    for (unsigned i = 0; i < req.count; i++) {
        struct v4l2_buffer b = {.type = type, .memory = req.memory, .index = i};
        CHECK(ioctl(fd, VIDIOC_QUERYBUF, &b));
        s->length[i] = b.length;
        s->ptr[i] = mmap(NULL, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
        if (s->ptr[i] == MAP_FAILED) return -1;
        CHECK(ioctl(fd, VIDIOC_QBUF, &b));
    }
    CHECK(ioctl(fd, VIDIOC_STREAMON, &type));
    s->streaming = 1;
    return 0;
}

static int read_frame(struct stream *s) {
    struct v4l2_buffer b = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE, .memory = V4L2_MEMORY_MMAP};
    if (ioctl(s->fd, VIDIOC_DQBUF, &b) < 0) return errno == EAGAIN ? 0 : -1;
    if (s->count && b.sequence > s->last + 1) s->gaps += b.sequence - s->last - 1;
    s->last = b.sequence;
    s->count++;
    s->bytes = b.bytesused;
    if ((b.flags & V4L2_BUF_FLAG_ERROR) || b.bytesused != 640*480*2) s->bad++;
    CHECK(ioctl(s->fd, VIDIOC_QBUF, &b));
    return 0;
}

static int stop(struct stream *s) {
    if (s->fd < 0) return 0;
    int fd = s->fd;
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (s->streaming) ioctl(fd, VIDIOC_STREAMOFF, &type);
    for (int i = 0; i < 4; i++)
        if (s->ptr[i] && s->ptr[i] != MAP_FAILED) munmap(s->ptr[i], s->length[i]);
    struct v4l2_requestbuffers req = {.type = type, .memory = V4L2_MEMORY_MMAP};
    ioctl(fd, VIDIOC_REQBUFS, &req);
    return 0;
}

static int restore(struct stream *s) {
    int fd = s->fd;
    if (fd < 0) return 0;
    int rc = 0;
    if (s->changed && ioctl(fd, VIDIOC_S_FMT, &s->before) < 0) rc = 1;
    if (s->changed && ioctl(fd, VIDIOC_S_PARM, &s->rate) < 0) rc = 1;
    struct v4l2_format actual = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
    struct v4l2_streamparm rate = {.type = actual.type};
    if (ioctl(fd, VIDIOC_G_FMT, &actual) < 0 || ioctl(fd, VIDIOC_G_PARM, &rate) < 0 ||
        actual.fmt.pix.pixelformat != s->before.fmt.pix.pixelformat ||
        actual.fmt.pix.width != s->before.fmt.pix.width || actual.fmt.pix.height != s->before.fmt.pix.height ||
        memcmp(&rate.parm.capture.timeperframe, &s->rate.parm.capture.timeperframe, sizeof(struct v4l2_fract))) rc = 1;
    close(fd);
    printf("%s count=%u bad=%u gaps=%u bytes_last=%u restore_errors=%d\n",
           s->path, s->count, s->bad, s->gaps, s->bytes, rc);
    return rc || s->count < 12 || s->bad;
}

int main(int argc, char **argv) {
    struct stream streams[] = {
        {.path="/dev/video0", .format=V4L2_PIX_FMT_Z16, .fd=-1},
        {.path="/dev/video2", .format=V4L2_PIX_FMT_Y8I, .fd=-1},
        {.path="/dev/video4", .format=V4L2_PIX_FMT_YUYV, .fd=-1}
    };
    struct pollfd fds[3] = {0};
    if (argc != 2) return 2;
    setbuf(stdout, NULL);
    int mask = atoi(argv[1]), failed = 0;
    if (mask < 1 || mask > 7) return 2;
    for (int i = 0; i < 3; i++) {
        fds[i].fd = -1;
        if (!(mask & (1 << i))) continue;
        if (configure(&streams[i])) { failed = 1; break; }
    }
    for (int i = 0; i < 3 && !failed; i++) {
        if (streams[i].fd < 0) continue;
        if (start(&streams[i])) { failed = 1; break; }
        fds[i] = (struct pollfd){.fd=streams[i].fd, .events=POLLIN};
    }
    double t = now();
    while (!failed && now() - t < 4.0) {
        if (poll(fds, 3, 1500) <= 0) { failed = 1; break; }
        for (int i = 0; i < 3; i++)
            if (fds[i].revents && (!(fds[i].revents & POLLIN) || read_frame(&streams[i]))) failed = 1;
    }
    printf("elapsed=%.3f s\n", now() - t);
    for (int i = 2; i >= 0; i--) failed |= stop(&streams[i]);
    for (int i = 2; i >= 0; i--) failed |= restore(&streams[i]);
    return failed;
}
