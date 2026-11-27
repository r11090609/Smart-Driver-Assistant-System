"""SDAS PRO - Smart Driver Assistance System.

Driver camera  -> drowsiness (EAR, PERCLOS, microsleep, yawn, head pose)
Road video/cam -> lane departure + obstacle detection with distance and TTC

Usage:   python main.py                     (webcam = driver, videos/ folder = road)
         python main.py --road 1            (second camera as road camera)
         python main.py --road my_clip.mp4  (your own dashcam video)
"""
import argparse
import os
import sys
import time

import cv2

from sdas import config as C
from sdas.alerts import AlertManager
from sdas.audio import AudioPlayer
from sdas.driver_monitor import DriverMonitor
from sdas.lane_detector import LaneDetector
from sdas.obstacle_detector import ObstacleDetector
from sdas.pipeline import Worker, make_driver_fn, make_road_fn
from sdas.session import Session
from sdas.sources import VideoSource, find_videos
from sdas.ui import Dashboard, UIContext


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SDAS PRO driver assistance system")
    ap.add_argument("--driver", default="0", help="driver camera index or video file (default 0)")
    ap.add_argument("--road", default="auto", help="road camera index, video file, or 'auto' (videos/ folder)")
    ap.add_argument("--no-audio", action="store_true", help="start with alert sounds muted")
    ap.add_argument("--headless", action="store_true", help="no window (testing); use with --seconds")
    ap.add_argument("--seconds", type=float, default=0.0, help="headless: run this long, then exit")
    ap.add_argument("--save-dir", default="", help="headless: save dashboard snapshots here")
    ap.add_argument("--demo-bias", type=float, default=0.0, help="start with a simulated lane offset (demo aid)")
    ap.add_argument("--save-at", default="", help="headless: comma-separated seconds to snapshot")
    return ap.parse_args(argv)


def as_spec(v):
    return int(v) if str(v).isdigit() else v


def evaluate_alerts(alerts, now, dstate, road):
    """Translate module states into alerts (called every UI frame)."""
    if dstate is not None:
        if dstate.microsleep:
            alerts.raise_alert("microsleep", 2, "Drowsiness - eyes closed %.1f s" % dstate.closure_s, now)
        if dstate.drowsy:
            alerts.raise_alert("drowsy", 1, "Drowsy - eyes closed %d%% of last minute" %
                               int(round(dstate.perclos * 100)), now)
        if dstate.yawning:
            alerts.raise_alert("yawn", 1, "Yawning - fatigue sign, take a break", now)
        if dstate.head_off:
            alerts.raise_alert("head", 1, "Head nodding detected", now)
        if dstate.looking_away:
            alerts.raise_alert("away", 1, "Eyes off the road", now)
        if dstate.no_face:
            alerts.raise_alert("noface", 1, "Driver not detected", now)
    if road is not None:
        lane, obs = road.lane, road.obstacles
        if lane is not None and lane.level > 0:
            alerts.raise_alert("lane", lane.level, "Lane departure - drifting %s" % lane.direction, now)
        if obs is not None and obs.nearest is not None and obs.level > 0:
            tr = obs.nearest
            msg = "%s %.0f m ahead" % (tr.cls, tr.dist)
            if tr.ttc is not None and tr.ttc < 8:
                msg += " - TTC %.1f s" % tr.ttc
            alerts.raise_alert("obstacle", obs.level, ("Collision risk: " if obs.level >= 2 else "Vehicle close: ") + msg, now)


def main(argv=None):
    args = parse_args(argv)
    print("=" * 62)
    print("  SDAS PRO - Smart Driver Assistance System")
    print("  East Point College of Engineering & Technology | Dept. of ISE")
    print("=" * 62)
    os.makedirs(C.SHOTS_DIR, exist_ok=True)

    session = Session()
    audio = AudioPlayer(enabled=not args.no_audio)
    alerts = AlertManager(audio, session)

    # ---- modules
    monitor = DriverMonitor()
    lane = LaneDetector()
    lane.demo_bias = max(-0.6, min(0.6, args.demo_bias))
    obstacle = ObstacleDetector()
    if not monitor.available:
        print("[driver] module disabled: " + monitor.error)
    if not obstacle.available:
        print("[obstacle] module disabled: " + obstacle.error)

    # ---- sources
    drv_spec = as_spec(args.driver)
    drv_src = VideoSource(drv_spec, mirror=not isinstance(drv_spec, str), size=(640, 480))
    if not drv_src.ok:
        print("[driver] " + drv_src.error)
    videos = find_videos()
    if args.road == "auto":
        road_spec = videos[0] if videos else 0
        if not videos:
            print("[road] no videos found in videos/ - using camera 0 as road camera")
    else:
        road_spec = as_spec(args.road)
    road_src = VideoSource(road_spec, mirror=False, size=(1280, 720))
    if not road_src.ok:
        print("[road] " + road_src.error)
    vid_idx = videos.index(road_spec) if road_spec in videos else -1

    workers = []
    dw = Worker("driver", drv_src, make_driver_fn(monitor))
    rw = Worker("road", road_src, make_road_fn(lane, obstacle))
    if monitor.available:
        workers.append(dw)
    if obstacle.available:
        workers.append(rw)
    for w in workers:
        w.start()

    ui = Dashboard()
    win = C.WINDOW_NAME
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, C.CANVAS_W, C.CANVAS_H)
    save_at = sorted(float(x) for x in args.save_at.split(",") if x.strip()) if args.save_at else []
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    show_help, fullscreen, shot_n, nframes = False, False, 0, 0
    t_start = time.time()
    print("[SDAS] running. Press H for help, Q to quit.")
    try:
        while True:
            loop_t = time.time()
            dpk = dw.get() if monitor.available else None
            rpk = rw.get() if obstacle.available else None
            dstate = dpk.result if dpk is not None else None
            road = rpk.result if rpk is not None else None
            stalled_d = dpk is not None and (loop_t - dpk.t) > 2.5
            stalled_r = rpk is not None and (loop_t - rpk.t) > 2.5
            if dstate is not None and not stalled_d:
                pass
            evaluate_alerts(alerts, loop_t, None if stalled_d else dstate, None if stalled_r else road)
            alerts.expire(loop_t)

            lane_off = road.lane.offset if (road is not None and road.lane.valid) else 0.0
            near = road.obstacles.nearest.dist if (road is not None and road.obstacles.nearest) else 0.0
            session.sample(loop_t, ["%.1f" % dw.fps, "%.1f" % rw.fps,
                                    "%.3f" % (dstate.ear if dstate else 0),
                                    "%.3f" % (dstate.baseline if dstate else 0),
                                    "%.3f" % (dstate.perclos if dstate else 0),
                                    "%.3f" % (dstate.mar if dstate else 0),
                                    int(dstate.eye_closed) if dstate else 0,
                                    "%.0f" % (dstate.alertness if dstate else 0),
                                    "%.3f" % lane_off, "%.1f" % near])

            ctx = UIContext(
                now=loop_t, driver=dpk, road=rpk,
                driver_label=drv_src.label, road_label=road_src.label,
                driver_is_file=drv_src.is_file, road_is_file=road_src.is_file,
                driver_error=(monitor.error or drv_src.error or dw.error) if dpk is None else dw.error,
                road_error=(obstacle.error or road_src.error or rw.error) if rpk is None else rw.error,
                driver_fps=dw.fps, road_fps=rw.fps, alert=alerts.top(),
                events=list(session.events), audio_on=audio.enabled,
                audio_available=audio.available, demo_bias=lane.demo_bias,
                show_help=show_help, stalled_driver=stalled_d, stalled_road=stalled_r)
            canvas = ui.render(ctx)

            elapsed = loop_t - t_start
            if args.headless:
                while save_at and elapsed >= save_at[0]:
                    fn = os.path.join(args.save_dir or C.SHOTS_DIR, "dash_%05.1fs.png" % save_at.pop(0))
                    cv2.imwrite(fn, canvas)
                    print("[SDAS] saved " + fn)
                if args.seconds and elapsed >= args.seconds:
                    break
                time.sleep(0.03)
            else:
                cv2.imshow(win, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                nframes += 1
                if nframes > 45:
                    try:
                        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                            break                      # window closed with the X button
                    except cv2.error:
                        break
                if key == ord("c"):
                    monitor.recalibrate()
                    session.event(0, "calibrate", "Driver recalibration started")
                elif key == ord("n") and videos:
                    vid_idx = (vid_idx + 1) % len(videos)
                    new = VideoSource(videos[vid_idx])
                    if new.ok:
                        road_src = new
                        rw.set_source(new)
                        lane.reset()
                        obstacle.tracker.tracks = []
                        session.event(0, "video", "Road video: " + new.label)
                elif key == ord("m"):
                    audio.enabled = not audio.enabled
                elif key == ord("t"):
                    was = audio.enabled
                    audio.enabled = True
                    audio.play("test")
                    audio.enabled = was
                    print("[SDAS] test sound requested (audio available: %s)" % audio.available)
                elif key == ord("s"):
                    fn = os.path.join(C.SHOTS_DIR, "sdas_%s_%d.png" % (time.strftime("%H%M%S"), shot_n))
                    cv2.imwrite(fn, canvas)
                    shot_n += 1
                    session.event(0, "screenshot", "Saved " + os.path.basename(fn))
                elif key == ord("h"):
                    show_help = not show_help
                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                elif key == ord("["):
                    lane.demo_bias = max(-0.6, lane.demo_bias - 0.05)
                elif key == ord("]"):
                    lane.demo_bias = min(0.6, lane.demo_bias + 0.05)
                elif key == ord("0"):
                    lane.demo_bias = 0.0
                wait = 1.0 / C.TARGET_UI_FPS - (time.time() - loop_t)
                if wait > 0:
                    time.sleep(wait)
    except KeyboardInterrupt:
        pass
    finally:
        for w in workers:
            w.stop()
        time.sleep(0.2)
        print(session.summary(workers))
        session.close()
        for s in (drv_src, road_src):
            s.release()
        cv2.destroyAllWindows()
        print("[SDAS] closed. Logs saved in the logs/ folder.")


if __name__ == "__main__":
    main()
