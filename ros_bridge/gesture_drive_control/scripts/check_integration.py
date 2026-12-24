#!/usr/bin/env python3
"""Exercise the controller and Gazebo odometry with synthetic commands."""
import argparse
import json
import math
import threading
import time
import rospy
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def yaw(q):
    return math.atan2(2 * (q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='/tmp/gesture_drive_control_integration.json')
    args = parser.parse_args(rospy.myargv()[1:])
    rospy.init_node('gesture_drive_control_integration')
    state = {'cmd': None, 'odom': None}
    def cmd_callback(msg): state['cmd'] = (msg.linear.x, msg.angular.z)
    def odom_callback(msg): state['odom'] = msg
    subscriptions = [rospy.Subscriber('/gesture_drive_control/cmd_vel', Twist, cmd_callback),
                     rospy.Subscriber('/gesture_drive_control/odom', Odometry, odom_callback)]
    pub = rospy.Publisher('/gesture_drive_control/command', String, queue_size=1)
    results = []
    def check(name, condition, detail):
        results.append(dict(test=name, passed=bool(condition), detail=detail))
        print(('PASS ' if condition else 'FAIL ') + name + ': ' + str(detail), flush=True)
    def send(command, **extra):
        msg = dict(command=command, confidence=.99, accepted=True, timestamp=time.time(), source='SYNTHETIC_INTEGRATION_TEST')
        msg.update(extra)
        pub.publish(String(data=json.dumps(msg)))
    def zero():
        return state['cmd'] is not None and max(abs(x) for x in state['cmd']) < 1e-6
    deadline = time.monotonic()+40
    while (state['odom'] is None or pub.get_num_connections()==0) and time.monotonic()<deadline:
        time.sleep(.1)
    if state['odom'] is None:
        raise RuntimeError('No /gesture_drive_control/odom from Gazebo')
    try:
        send('STOP'); time.sleep(.3)
        check('startup_stop', zero(), state['cmd'])
        for command in ['FORWARD','BACKWARD','LEFT','RIGHT']:
            before = state['odom'].pose.pose
            started = time.monotonic()
            while time.monotonic()-started < 1.3:
                send({"FORWARD": 1, "BACKWARD": 2, "LEFT": 3, "RIGHT": 4}[command]); time.sleep(.08)
            after = state['odom'].pose.pose
            distance = math.hypot(after.position.x-before.position.x, after.position.y-before.position.y)
            angle = math.atan2(math.sin(yaw(after.orientation)-yaw(before.orientation)), math.cos(yaw(after.orientation)-yaw(before.orientation)))
            # 在初始车头方向投影位移，区分前进与后退。
            projection = ((after.position.x-before.position.x)*math.cos(yaw(before.orientation))
                          +(after.position.y-before.position.y)*math.sin(yaw(before.orientation)))
            valid = (projection > .08 if command=='FORWARD' else projection < -.08 if command=='BACKWARD'
                     else angle > .2 if command=='LEFT' else angle < -.2)
            check(command.lower()+'_physical_motion', valid, dict(distance_m=distance, signed_forward_m=projection, yaw_delta_rad=angle, velocity=state['cmd']))
            send('STOP'); time.sleep(.3)
        for halt in ['STOP', 'NO_COMMAND']:
            for _ in range(5):
                send('FORWARD'); time.sleep(.08)
            send(5 if halt == "STOP" else 0); time.sleep(.3)
            initial = state['odom'].pose.pose.position
            time.sleep(.35)
            final = state['odom'].pose.pose.position
            drift = math.hypot(final.x-initial.x, final.y-initial.y)
            check(halt.lower()+'_physical_standstill', drift < .01, dict(drift_m=drift))
        for command, extra, name in [
            ('STOP', {}, 'stop_cancels_motion'),
            ('NO_COMMAND', {}, 'no_command_cancels_motion'),
            ('FORWARD', {'confidence':.2}, 'low_confidence_stops'),
            ('FORWARD', {'accepted':False}, 'rejected_stops'),
            ('FORWARD', {'timestamp':time.time()-10}, 'stale_stops'),
            ('FORWARD', {'timestamp':time.time()+60}, 'future_stops'),
            ('UNKNOWN', {}, 'unknown_stops')]:
            send('FORWARD'); time.sleep(.12)
            send(command, **extra); time.sleep(.12)
            check(name, zero(), state['cmd'])
        send('FORWARD'); time.sleep(.12)
        pub.publish(String(data='{broken json'))
        time.sleep(.12); check('malformed_stops', zero(), state['cmd'])
        send('FORWARD'); time.sleep(.15)
        check('watchdog_motion_started', not zero(), state['cmd'])
        time.sleep(.75); check('watchdog_disconnect_stops', zero(), state['cmd'])
        # STOP should reject a delayed older movement message too.
        old_stamp = time.time()
        send('STOP'); time.sleep(.05)
        send('FORWARD', timestamp=old_stamp); time.sleep(.12)
        check('delayed_pre_stop_command_rejected', zero(), state['cmd'])
    finally:
        send('STOP'); time.sleep(.2)
        with open(args.output, 'w') as f:
            json.dump(dict(kind='synthetic_control_integration_only', results=results,
                           all_passed=bool(results) and all(x['passed'] for x in results)), f, indent=2)
    if not all(x['passed'] for x in results):
        raise SystemExit(1)

if __name__=='__main__': main()
