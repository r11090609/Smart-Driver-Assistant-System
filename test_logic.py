"""Self-tests for SDAS PRO. Run through `python selftest.py` (or directly)."""
import io
import os
import sys
import wave

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sdas import config as C                                        # noqa: E402
from sdas.alerts import AlertManager                                # noqa: E402
from sdas.audio import AudioPlayer, synth_wav                       # noqa: E402
from sdas.driver_monitor import (DrowsinessLogic, DriverMonitor, DriverState,  # noqa: E402
                                 eye_aspect_ratio, estimate_head_pose, mouth_aspect_ratio)
from sdas.lane_detector import LaneDetector                         # noqa: E402
from sdas.obstacle_detector import (ObstacleDetector, Tracker, estimate_distance,  # noqa: E402
                                    focal_px)
from sdas.pipeline import Packet, RoadResult                        # noqa: E402
from sdas.ui import Dashboard, UIContext                            # noqa: E402

FPS = 30.0


def _step(lg, t0, dur, **kw):
    """Feed `dur` seconds of constant input at 30 FPS; return the last state."""
    st = None
    n = int(round(dur * FPS))
    for i in range(n):
        st = lg.update(t0 + i / FPS, **kw)
    return st, t0 + n / FPS


def test_ear_formula():
    pts = np.zeros((68, 2), np.float32)
    pts[36:42] = [(0, 0), (1, 1), (3, 1), (4, 0), (3, -1), (1, -1)]
    assert abs(eye_aspect_ratio(pts, 36) - 0.5) < 1e-6
    pts[60:68] = [(0, 0), (1, 1), (2, 1.5), (3, 1), (4, 0), (3, -1), (2, -1.5), (1, -1)]
    assert abs(mouth_aspect_ratio(pts) - (2 + 3 + 2) / 8.0) < 1e-6


def test_head_pose_recovery():
    from sdas.driver_monitor import _MODEL_3D, _POSE_IDX
    cam = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], np.float64)
    for pitch, yaw in ((15, 0), (0, 25), (-12, 0), (0, 0)):
        rx, ry = np.radians(pitch), np.radians(yaw)
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rvec, _ = cv2.Rodrigues(Ry @ Rx)
        img, _ = cv2.projectPoints(_MODEL_3D, rvec, np.array([0.0, 0.0, 1000.0]), cam, None)
        pts = np.zeros((68, 2), np.float32)
        pts[_POSE_IDX] = img.reshape(-1, 2)
        p, y, _ = estimate_head_pose(pts, 640, 480)
        assert abs(abs(p) - abs(pitch)) < 4.0 and abs(abs(y) - abs(yaw)) < 4.0, (pitch, yaw, p, y)


def test_drowsiness_microsleep_and_blink():
    lg = DrowsinessLogic()
    st, t = _step(lg, 0.0, 6.0, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    assert not st.calibrating and abs(st.baseline - 0.30) < 0.02, st.baseline
    st, t = _step(lg, t, 0.15, face=True, ear=0.08, mar=0.05, pitch=0, yaw=0)      # a blink
    st, t = _step(lg, t, 0.5, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    assert st.blinks_total == 1 and not st.microsleep, (st.blinks_total, st.microsleep)
    st, t = _step(lg, t, 1.0, face=True, ear=0.08, mar=0.05, pitch=0, yaw=0)
    assert st.eye_closed and not st.microsleep                                     # 1.0 s < 1.2 s
    st, t = _step(lg, t, 0.5, face=True, ear=0.08, mar=0.05, pitch=0, yaw=0)
    assert st.microsleep, "closure of 1.5 s must raise a microsleep"
    st, t = _step(lg, t, 1.0, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    assert not st.microsleep and st.perclos > 0.0
    assert st.blinks_total == 1, "a long closure must not be counted as a blink"


def test_drowsiness_perclos_warning():
    lg = DrowsinessLogic()
    st, t = _step(lg, 0.0, 5.0, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    for _ in range(12):                       # 1 s closed, 2 s open, repeated -> ~33 % closed
        st, t = _step(lg, t, 0.6, face=True, ear=0.08, mar=0.05, pitch=0, yaw=0)
        st, t = _step(lg, t, 1.2, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    assert st.drowsy and st.perclos >= C.PERCLOS_WARN, st.perclos


def test_drowsiness_yawn_nodding_away_noface():
    lg = DrowsinessLogic()
    st, t = _step(lg, 0.0, 5.0, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    st, t = _step(lg, t, 1.6, face=True, ear=0.30, mar=0.9, pitch=0, yaw=0)
    assert st.yawning and st.yawns_5min == 1
    st, t = _step(lg, t, 0.5, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    st, t = _step(lg, t, 2.0, face=True, ear=0.30, mar=0.05, pitch=25, yaw=0)
    assert st.head_off
    st, t = _step(lg, t, 0.5, face=True, ear=0.30, mar=0.05, pitch=0, yaw=0)
    st, t = _step(lg, t, 2.5, face=True, ear=0.05, mar=0.05, pitch=0, yaw=50)
    assert st.looking_away and not st.eye_closed, "eyes are not measured while the head is turned"
    st, t = _step(lg, t, 2.5, face=False)
    assert st.no_face and not st.microsleep


def test_drowsiness_bad_calibration_is_flagged():
    lg = DrowsinessLogic()
    st, t = _step(lg, 0.0, 5.0, face=True, ear=0.05, mar=0.05, pitch=0, yaw=0)
    assert st.quality and abs(st.baseline - C.DEFAULT_BASELINE) < 1e-6


def _synthetic_road(w=640, h=360):
    img = np.full((h, w, 3), (95, 95, 95), np.uint8)
    cv2.line(img, (120, h - 1), (290, int(h * 0.60)), (255, 255, 255), 6)
    cv2.line(img, (520, h - 1), (350, int(h * 0.60)), (255, 255, 255), 6)
    return img


def test_lane_detection_and_drift():
    lane = LaneDetector()
    img = _synthetic_road()
    t, res = 0.0, None
    for _ in range(30):
        res = lane.process(img, t)
        t += 1 / FPS
    assert res.valid and abs(res.offset) < 0.06 and res.status == "OK", (res.valid, res.offset, res.status)
    lane.demo_bias = 0.28
    for _ in range(45):
        res = lane.process(img, t)
        t += 1 / FPS
    assert res.status == "DRIFT" and res.direction == "RIGHT" and res.level == 1, (res.status, res.offset)
    lane.demo_bias = -0.45
    for _ in range(60):
        res = lane.process(img, t)
        t += 1 / FPS
    assert res.status == "DRIFT" and res.direction == "LEFT" and res.level == 2, (res.status, res.offset)
    lane.demo_bias = 0.0
    for _ in range(60):
        res = lane.process(img, t)
        t += 1 / FPS
    assert res.status == "OK", "drift must clear when the vehicle recentres"
    blank = np.full((360, 640, 3), 90, np.uint8)
    lane2 = LaneDetector()
    r2 = None
    for i in range(20):
        r2 = lane2.process(blank, i / FPS)
    assert not r2.valid and r2.status == "LOST" and r2.level == 0


def test_distance_and_tracker_ttc():
    f = focal_px(640)
    h_px = f * 1.5 / 20.0
    assert abs(estimate_distance("car", h_px, f) - 20.0) < 1e-6
    tracker = Tracker()
    t, tr = 0.0, None
    for i in range(36):                         # car closing from 20 m at 5 m/s, 15 Hz
        d = 20.0 - 5.0 * t
        hpx = f * 1.5 / d
        det = {"cls": "car", "conf": 0.9, "box": (300, 200, int(hpx * 1.3), int(hpx)), "dist": d}
        out = tracker.update([det], t)
        tr = out[0]
        t += 1 / 15.0
    assert len(tracker.tracks) == 1
    assert 3.5 < tr.speed < 6.5, tr.speed
    assert tr.ttc is not None and 0.5 < tr.ttc < 4.0, tr.ttc


def test_corridor_logic():
    assert ObstacleDetector._in_path((300, 220, 40, 60), None, 640, 360) is True      # centred, ahead
    assert ObstacleDetector._in_path((10, 250, 40, 60), None, 640, 360) is False
    assert ObstacleDetector._in_path((300, 250, 40, 80), None, 640, 360) is True


def test_alert_manager_cooldown():
    class FakeAudio:
        def __init__(self):
            self.n = 0

        def play(self, name):
            self.n += 1
    fa = FakeAudio()
    am = AlertManager(fa, None)
    for i in range(30):
        am.raise_alert("x", 2, "msg", i * 0.1)           # 0 .. 2.9 s: one beep
    assert fa.n == 1
    am.raise_alert("x", 2, "msg", 3.5)
    assert fa.n == 2
    assert am.top().key == "x"
    am.expire(10.0)
    assert am.top() is None


def test_audio_clips_are_valid_wav():
    data = synth_wav([(880, 0.2), (0, 0.1), (660, 0.2)])
    with wave.open(io.BytesIO(data)) as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert abs(wf.getnframes() / float(wf.getframerate()) - 0.5) < 0.01
    ap = AudioPlayer(enabled=False)
    assert set(ap.clips) == {"critical", "warning", "info", "test"}


def test_ui_renders_all_states():
    ui = Dashboard()
    out = ui.render(UIContext(now=1.0))
    assert out.shape == (C.CANVAS_H, C.CANVAS_W, 3)
    st = DriverState(face=True, calibrating=False, baseline=0.3, closed_thr=0.216, ear=0.1,
                     eye_closed=True, closure_s=1.4, microsleep=True, perclos=0.3, alertness=35,
                     ear_hist=[(i / 10.0, 0.3 - 0.02 * i) for i in range(60)])
    road = RoadResult(LaneDetector().process(_synthetic_road(), 0.0), None, _synthetic_road())
    class Obs:  # minimal stand-in
        tracks = []
        nearest = None
        level = 0
    road.obstacles = Obs()
    ctx = UIContext(now=2.0, driver=Packet(np.zeros((480, 640, 3), np.uint8), st, 2.0, 5.0, 1),
                    road=Packet(road.frame, road, 2.0, 20.0, 1), show_help=True,
                    events=[("12:00:00", 2, "Drowsiness - eyes closed 1.4 s")], demo_bias=0.1)

    class A:
        level, message = 2, "Drowsiness - eyes closed 1.4 s"
    ctx.alert = A()
    out = ui.render(ctx)
    assert out.shape == (C.CANVAS_H, C.CANVAS_W, 3) and out.std() > 10


def test_yolo_runs_on_real_road_frame():
    det = ObstacleDetector()
    assert det.available, det.error
    vids = [os.path.join(C.VIDEOS_DIR, f) for f in sorted(os.listdir(C.VIDEOS_DIR))
            if f.endswith(".mp4")] if os.path.isdir(C.VIDEOS_DIR) else []
    if not vids:
        frame = np.zeros((360, 640, 3), np.uint8)
    else:
        cap = cv2.VideoCapture(vids[0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
        ok, frame = cap.read()
        cap.release()
        assert ok
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640.0 / frame.shape[1])))
    res = det.process(frame, 0.0, None)
    assert res.size == (frame.shape[1], frame.shape[0])


def test_driver_monitor_loads_models():
    m = DriverMonitor()
    assert m.available, m.error


ALL_TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def run_all(verbose=True):
    results = []
    for fn in ALL_TESTS:
        try:
            fn()
            results.append((fn.__name__, True, ""))
        except Exception as exc:
            results.append((fn.__name__, False, "%s: %s" % (type(exc).__name__, exc)))
        if verbose:
            name, ok, msg = results[-1]
            print("  [%s] %s %s" % ("PASS" if ok else "FAIL", name, msg))
    return results


if __name__ == "__main__":
    res = run_all()
    sys.exit(0 if all(r[1] for r in res) else 1)
