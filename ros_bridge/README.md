# Gesture commands in Gazebo

Maintained by zzy2670. The prediction bridge passes each decision to the controller in the `/gesture_drive_control` namespace. The Gazebo differential-drive plugin consumes the velocity and publishes odometry.

## Launch the simulation

Start in this directory on a ROS Noetic host with Gazebo Classic, gazebo_ros and gazebo_plugins.

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/gesture_ws/src
cp -R gesture_drive_control ~/gesture_ws/src/
cd ~/gesture_ws
catkin_make
source devel/setup.bash
roslaunch gesture_drive_control workshop.launch
```

In another terminal, replay the JSON lines written by the [predictor](../scripts/predict.py). Each record gets a fresh timestamp during replay.

```bash
source ~/gesture_ws/devel/setup.bash
rosrun gesture_drive_control prediction_bridge.py --input /path/to/commands.jsonl --replay --interval 0.4
```

For live input, pipe one JSON object per line to the same node without arguments. Supply a Unix timestamp in seconds, the integer `command`, numeric `confidence` and boolean `accepted`. The bridge forwards JSON over `/gesture_drive_control/command` as `std_msgs/String` and requests a stop at end of stream.

| ID | Action | linear.x (m/s) | angular.z (rad/s) |
|---:|---|---:|---:|
| 0 | Reject | 0 | 0 |
| 1 | Forward | +0.20 | 0 |
| 2 | Backward | −0.20 | 0 |
| 3 | Left | 0 | +0.80 |
| 4 | Right | 0 | −0.80 |
| 5 | Stop | 0 | 0 |

The controller publishes `geometry_msgs/Twist` on `/gesture_drive_control/cmd_vel`. Motion requires acceptance, confidence ≥ 0.80 and an increasing timestamp from 0.75 s behind to 0.25 s ahead of the host clock. Invalid records, rejection and stop immediately set both velocities to zero. A 20 Hz wall-clock watchdog also clears motion after 0.60 s without renewal. Inspect `~/.ros/gesture_drive_control_commands.csv` for the reason and velocity of each decision.

## Exercise the drive and watchdog

With the workshop running and the bridge closed, run `rosrun gesture_drive_control check_integration.py` after sourcing the workspace. It sends synthetic commands, checks the signs of displacement and yaw on `/gesture_drive_control/odom`, and checks stops, malformed input, message age and the watchdog. Results go to `/tmp/gesture_drive_control_integration.json`.
