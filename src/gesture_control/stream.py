"""RGB frame readers and inference shared by live control and batch playback."""
from queue import Empty, Queue
from threading import Event, Thread
import time

from PIL import Image

from .command_adapter import details_to_record


def image_paths(paths):
    for path in paths:
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.is_file() and
                           p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"})
            if not files:
                raise ValueError(f"No images in {path}")
            yield from files
        else:
            yield path


def manifest_paths(path):
    entries = [path.parent / line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if not entries:
        raise ValueError("Empty image manifest")
    return entries


def image_frames(paths, interval):
    for path in image_paths(paths):
        started = time.monotonic()
        stamp = time.time()
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        yield rgb, path.name, stamp
        time.sleep(max(0, interval - (time.monotonic() - started)))


def _latest_frames(capture):
    """Drain camera buffers while the model is busy. Keep one pending frame."""
    queue = Queue(maxsize=1)
    stopped = Event()

    def read():
        try:
            while not stopped.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera read failed")
                replace((frame, time.time()))
        except Exception as exc:
            replace(exc)
        finally:
            capture.release()

    def replace(item):
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(item)

    reader = Thread(target=read, daemon=True)
    reader.start()
    try:
        while True:
            try:
                item = queue.get(timeout=10)
            except Empty as exc:
                raise RuntimeError("No camera frame within ten seconds") from exc
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stopped.set()
        reader.join(timeout=2)


def capture_frames(*, camera=None, video=None):
    import cv2

    if camera is not None:
        device = int(camera) if str(camera).isdecimal() else str(camera)
        capture = cv2.VideoCapture(device)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frames = _latest_frames(capture)
        try:
            for frame, stamp in frames:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), "camera", stamp
        finally:
            frames.close()
    else:
        capture = cv2.VideoCapture(str(video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            period = 1 / fps if fps > 0 else 0
            first = True
            while True:
                started = time.monotonic()
                ok, frame = capture.read()
                stamp = time.time()
                if not ok:
                    if first:
                        raise ValueError(f"Cannot read video: {video}")
                    break
                first = False
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), video.name, stamp
                time.sleep(max(0, period - (time.monotonic() - started)))
        finally:
            capture.release()


def run_stream(predictor, frames, emit, show=False):
    """Emit one decision per frame and a stop on exit, including input errors."""
    try:
        for image, source, stamp in frames:
            started = time.perf_counter()
            details = predictor.predict_details(image)
            record = details_to_record(details, source, stamp, (time.perf_counter() - started) * 1000)
            emit(record)
            if show:
                import cv2
                import numpy as np

                preview = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                cv2.putText(preview, f"ID {record['command']}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 255), 2)
                cv2.imshow("GestureDrive", preview)
                if cv2.waitKey(1) & 255 == ord("q"):
                    break
    finally:
        try:
            emit(dict(command=5, accepted=True, confidence=1.0, timestamp=time.time(),
                      source="vision_shutdown"))
        finally:
            frames.close()
            if show:
                import cv2
                cv2.destroyAllWindows()
