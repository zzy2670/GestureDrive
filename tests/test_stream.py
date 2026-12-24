"""Exercise the camera, folder and bridge contract without ROS or model weights."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gesture_control.command_adapter import details_to_record
from gesture_control.stream import capture_frames, image_frames, manifest_paths, run_stream


def results(native, wire, votes):
    return dict(prediction=native, wire=wire, thresholds=dict(detector=.3, classifier=.3),
                hands=[dict(label=label, accepted=True, detector_score=.9, confidence=score)
                       for label, score in votes])


class StreamTest(unittest.TestCase):
    def test_wire_and_confidence(self):
        for native, wire, votes, confidence in [
            (0, 0, [], 0), (0, 0, [(1, .8), (2, .9)], 0),
            (3, 5, [(3, .4), (2, .99)], .4), (4, 3, [(4, .9), (4, .7)], .9)
        ]:
            event = details_to_record(results(native, wire, votes), "camera", 10, 50)
            self.assertEqual((event["command"], event["confidence"], event["accepted"],
                              event["timestamp"]), (wire, confidence, bool(wire), 10))

    def test_reject_inconsistent_predictions(self):
        for prediction in [results(1, 1, [(2, .9)]), results(1, 1, [(1, .2)]),
                           results(3, 3, [(3, .9)]), results(1, 1, [(1, float("nan"))])]:
            with self.assertRaises(ValueError):
                details_to_record(prediction, "camera", 10, 50)

    def test_manifest_and_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            manifest = folder / "images.txt"
            manifest.write_text("# sample\n.\n", encoding="utf-8")
            for filename in ["z.png", "a.png"]:
                Image.new("L", (4, 4)).save(folder / filename)
            frames = image_frames(manifest_paths(manifest), 0)
            predictor = Mock()
            predictor.predict_details.return_value = results(2, 2, [(2, .86)])
            events = []
            run_stream(predictor, frames, events.append)
            self.assertEqual([event["source"] for event in events], ["a.png", "z.png", "vision_shutdown"])
            self.assertEqual([event["command"] for event in events], [2, 2, 5])
            self.assertEqual(predictor.predict_details.call_args.args[0].mode, "RGB")
            json.dumps(events, allow_nan=False)

    def test_capture_error_stops_and_releases(self):
        cv2 = Mock()
        capture = cv2.VideoCapture.return_value
        capture.read.return_value = False, None
        with patch.dict(sys.modules, cv2=cv2):
            events = []
            with self.assertRaises(RuntimeError):
                run_stream(Mock(), capture_frames(camera="0"), events.append)
            cv2.VideoCapture.assert_called_once_with(0)
            capture.release.assert_called_once()
            self.assertEqual(events[0]["command"], 5)

    def test_sim_threshold(self):
        launcher = ROOT / "ros_bridge/gesture_drive_control/scripts/launch_sim.py"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text('{"thresholds":{"classifier":0.30}}', encoding="utf-8")
            with patch.object(sys, "argv", [str(launcher), "--config", str(config)]), \
                    patch("shutil.which", return_value="roslaunch"), patch("os.environ", {}), \
                    patch("os.execvp") as launch:
                runpy.run_path(str(launcher), run_name="__main__")
                self.assertIn("confidence_threshold:=0.8", launch.call_args.args[1])

    def test_bridge_preserves_capture_time_and_wire_ids(self):
        from io import StringIO
        from types import SimpleNamespace

        bridge = ROOT / "ros_bridge/gesture_drive_control/scripts/prediction_bridge.py"
        event = details_to_record(results(5, 4, [(5, .91)]), "camera", 123.0, 45)
        ros = Mock()
        ros.myargv.return_value = [str(bridge)]
        ros.is_shutdown.return_value = False
        ros.Publisher.return_value.get_num_connections.return_value = 1
        modules = {"rospy": ros, "std_msgs": Mock(), "std_msgs.msg": SimpleNamespace(String=SimpleNamespace)}
        with patch.dict(sys.modules, modules), patch.object(sys, "stdin", StringIO(json.dumps(event))), \
                patch("time.sleep"):
            runpy.run_path(str(bridge), run_name="__main__")
        calls = ros.Publisher.return_value.publish.call_args_list
        self.assertEqual(json.loads(calls[0].args[0].data), event)
        self.assertEqual(json.loads(calls[-1].args[0].data)["command"], "STOP")

    def test_controller_recovers_after_stop_without_replaying_frames(self):
        script = ROOT / "ros_bridge/gesture_drive_control/scripts/controller.py"
        ros = Mock()
        modules = {"rospy": ros, "std_msgs": Mock(), "std_msgs.msg": Mock(),
                   "geometry_msgs": Mock(), "geometry_msgs.msg": Mock()}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            log = str(Path(directory) / "commands.csv")
            ros.get_param.side_effect = lambda key, default: log if key == "~log_path" else default
            controller = runpy.run_path(str(script))["Controller"]()
            controller.record = Mock()

            def receive(now, stamp, expected, command=1, confidence=.9):
                data = dict(command=command, confidence=confidence, accepted=True, timestamp=stamp)
                with patch("time.time", return_value=now):
                    controller.receive(Mock(data=json.dumps(data)))
                self.assertEqual(controller.record.call_args.args[2], expected)
                self.assertEqual(controller.velocity, (.2 if expected == "accepted" else 0, 0))

            try:
                receive(10, 9.9, "stop", command=5)
                receive(10.05, 9.95, "out_of_order")
                receive(10.10, 10.00, "out_of_order")
                receive(10.15, 10.05, "accepted")
                receive(11, 10.90, "low_confidence", confidence=.7)
                receive(11.05, 10.95, "out_of_order")
                receive(11.10, 11.01, "accepted")
                receive(12, 12.20, "accepted")
                receive(12.05, 12.20, "out_of_order")
                receive(12.10, 12.15, "out_of_order")
                receive(12.30, 12.21, "accepted")
            finally:
                controller.shutdown()
