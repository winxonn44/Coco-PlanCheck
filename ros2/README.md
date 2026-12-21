# plancheck_node (ROS 2 Jazzy, C++20)

Checks a policy's ranked paths against a walkable-ground mask and publishes the one to drive, or STOP.

| Topic | Type | |
|---|---|---|
| `walkable_mask` (in) | `sensor_msgs/Image`, mono8 | 0 blocked, 1 walkable, 2 unknown, at the camera's size |
| `ranked_plans` (in) | `plancheck_node/RankedPlans` | paths in the robot's frame, best first |
| `~/choice` (out) | `plancheck_node/Choice` | which path, why, and the room each path has |
| `~/path` (out) | `nav_msgs/Path` | the path to drive; nothing is published on STOP |

Masks and paths are paired by timestamp. If no mask arrives within `max_wait_ms` (200), or a message is malformed,
the answer is STOP. Nothing is sent on `~/path` then, so whatever drives the robot must also treat silence as stop.

`src/checker.cpp` has no ROS in it. It finds distances with VoroNav's C++ jump-flooding engine, pinned to a commit.
The mask comes from outside: this node doesn't run the segmentation model.

    docker build -t plancheck-ros ros2      # builds it and runs the unit tests
    ros2/test.sh                            # compares it with the Python version, then replays saved frames
