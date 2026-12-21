#!/usr/bin/env python3
"""Replay saved frames through the real ROS 2 node and compare its choices with the Python version's.

    replay.py bag   <frames.bin> <bag folder> [frames]   # write the bag
    replay.py check <bag folder> <expected.npz>          # start the node, play the bag, compare
    replay.py faults                                     # missing mask, wrong mask, bad path: must all STOP
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from plancheck_node.msg import Choice, RankedPlans
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image

HZ = 4
QOS = QoSProfile(depth=2000)


def stamp(i):
    t = 1_000_000_000 + i * 1_000_000_000 // HZ
    return Time(sec=t // 1_000_000_000, nanosec=t % 1_000_000_000)


def mask_msg(i, mask, encoding="mono8"):
    m = Image(height=mask.shape[0], width=mask.shape[1], encoding=encoding, step=mask.shape[1], data=mask.tobytes())
    m.header.stamp, m.header.frame_id = stamp(i), "camera"
    return m


def plans_msg(i, plans):
    m = RankedPlans()
    m.header.stamp, m.header.frame_id = stamp(i), "base_link"
    for p in plans:
        path = PathMsg(header=m.header)
        for x, y in p:
            pose = PoseStamped(header=m.header)
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            path.poses.append(pose)
        m.paths.append(path)
    return m


def write_bag(src, dst, count=None):
    import rosbag2_py
    from rclpy.serialization import serialize_message

    raw = open(src, "rb").read()
    n, k, steps, h, w = np.frombuffer(raw, np.int32, 5)
    n = min(n, int(count)) if count else n
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=dst, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for j, (topic, kind) in enumerate((("/walkable_mask", "sensor_msgs/msg/Image"), ("/ranked_plans", "plancheck_node/msg/RankedPlans"))):
        writer.create_topic(rosbag2_py.TopicMetadata(id=j, name=topic, type=kind, serialization_format="cdr"))
    at = 20
    for i in range(n):
        mask = np.frombuffer(raw, np.uint8, h * w, at).reshape(h, w)
        plans = np.frombuffer(raw, np.float64, k * steps * 2, at + h * w).reshape(k, steps, 2)
        at += h * w + k * steps * 16
        t = i * 1_000_000_000 // HZ
        writer.write("/walkable_mask", serialize_message(mask_msg(i, mask)), t)
        writer.write("/ranked_plans", serialize_message(plans_msg(i, plans)), t + 1_000_000)
    print(f"wrote {n} frames to {dst}")


class Listener:
    def __init__(self, *args):
        rclpy.init()
        self.node = rclpy.create_node("replay_check")
        self.choices, self.paths = [], []
        self.node.create_subscription(Choice, "/plancheck/choice", self.choices.append, QOS)
        self.node.create_subscription(PathMsg, "/plancheck/path", self.paths.append, QOS)
        self.proc = subprocess.Popen([Path(__file__).resolve().with_name("checker_node"), "--ros-args", *args])  # not `ros2 run`: stopping that leaves the node alive
        self.spin(lambda: self.node.count_publishers("/plancheck/choice") > 0, 15)
        assert self.node.count_publishers("/plancheck/choice"), "the node did not start"

    def spin(self, done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def close(self):
        self.proc.terminate()
        self.proc.wait(10)
        assert self.proc.returncode == 0, f"the node exited with {self.proc.returncode}"
        self.node.destroy_node()
        rclpy.shutdown()


def index_of(msg):
    t = msg.header.stamp
    return round((t.sec - 1 + t.nanosec * 1e-9) * HZ)


def check(bag, expected, rate=8):
    want = np.load(expected)
    ear = Listener()
    play = subprocess.Popen(["ros2", "bag", "play", bag, "--rate", str(rate), "--delay", "2", "--disable-keyboard-controls"], stdout=subprocess.DEVNULL)
    try:
        ear.spin(lambda: play.poll() is not None, 600)
        n = int(subprocess.run(["ros2", "bag", "info", bag], capture_output=True, text=True).stdout.split("/ranked_plans")[1].split("Count:")[1].split()[0])
        ear.spin(lambda: len(ear.choices) >= n, 5)
    finally:
        play.kill()
        ear.close()
    got = {index_of(c): c for c in ear.choices}
    wrong = [i for i, c in got.items() if c.index != want["index"][i] or not np.allclose(c.margins, want["margins"][i], rtol=0, atol=1e-9, equal_nan=True)]
    drives = sum(c.index >= 0 for c in ear.choices)
    ms = np.array([c.check_ms for c in ear.choices])
    reasons = {name: sum(c.reason == getattr(Choice, name) for c in ear.choices) for name in ("KEPT_TOP", "PLANNED_STOP", "SWITCHED", "NO_SAFE_PATH", "NO_MASK", "BAD_INPUT")}
    print(f"{n} sets of paths played at {HZ * rate} Hz, {len(ear.choices)} choices back, {len(wrong)} different from Python")
    print("reasons:", reasons, f"| paths published: {len(ear.paths)} for {drives} choices to drive")
    print(f"check inside the node: median {np.median(ms):.2f} ms, 99th percentile {np.percentile(ms, 99):.2f} ms")
    return len(got) == len(ear.choices) == n and not wrong and len(ear.paths) == drives


def faults():
    ear = Listener()
    mask_pub = ear.node.create_publisher(Image, "/walkable_mask", QOS)
    plan_pub = ear.node.create_publisher(RankedPlans, "/ranked_plans", QOS)
    ear.spin(lambda: mask_pub.get_subscription_count() and plan_pub.get_subscription_count(), 10)
    x = np.linspace(0.05, 4, 80)
    good, ok = np.stack([np.c_[x, 0 * x]] * 2), np.ones((216, 384), np.uint8)
    broken = good.copy()
    broken[1, 5, 0] = np.nan
    cases = [
        ("good input", ok, good, "mono8", (0, Choice.KEPT_TOP)),
        ("no mask", None, good, "", (-1, Choice.NO_MASK)),
        ("mask of the wrong size", np.ones((100, 100), np.uint8), good, "mono8", (-1, Choice.BAD_INPUT)),
        ("0/255 mask", ok * 255, good, "mono8", (-1, Choice.BAD_INPUT)),
        ("wrong encoding", ok, good, "8UC1", (-1, Choice.BAD_INPUT)),
        ("path with a NaN", ok, broken, "mono8", (-1, Choice.BAD_INPUT)),
        ("no paths", ok, good[:0], "mono8", (-1, Choice.BAD_INPUT)),
        ("nothing walkable", ok * 0, good, "mono8", (-1, Choice.NO_SAFE_PATH)),
        ("good input again", ok, good, "mono8", (0, Choice.KEPT_TOP)),
    ]
    passed = True
    for i, (name, mask, plans, encoding, want) in enumerate(cases):
        before, t0 = len(ear.choices), time.monotonic()
        plan_pub.publish(plans_msg(i, plans))  # paths first, so the node has to wait for the mask
        if mask is not None:
            mask_pub.publish(mask_msg(i, mask, encoding))
        ear.spin(lambda b=before: len(ear.choices) > b, 3)
        got = [(c.index, c.reason) for c in ear.choices[before:]]
        passed &= got == [want]
        print(f"{'ok  ' if got == [want] else 'FAIL'} {name}: {got} after {1e3 * (time.monotonic() - t0):.0f} ms")
    ear.close()
    return passed


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or [""]
    if mode == "bag":
        write_bag(*args)
    elif mode in ("check", "faults"):
        sys.exit(0 if {"check": check, "faults": faults}[mode](*args) else 1)
    else:
        sys.exit(__doc__)
