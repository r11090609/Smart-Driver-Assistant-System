# SDAS PRO - Smart Driver Assistance System (v2)

East Point College of Engineering & Technology, Dept. of ISE, 2026-27.
Team: Sagar R, Shrodan B D, Shreyas H S, Sharan Kumar. Guide: Dr. Udayabalan B.

A computer-vision prototype with **two video inputs**, like a real vehicle:

| Input | Modules |
|---|---|
| Driver camera (webcam) | drowsiness (eye closure, PERCLOS, microsleep), yawning, head nodding / looking away |
| Road video (dashcam clip or 2nd camera) | lane departure warning, obstacle detection with distance, closing speed and time-to-collision |

## What is new compared with version 1
* **Eye detection rebuilt.** The old Haar eye cascade is trained on *open* eyes and finds nothing when the eyes close,
  so closure could not be measured. Now a 68-point facial-landmark model is fitted every frame and the true six-point
  **Eye Aspect Ratio (EAR)** is computed. A 4-second **calibration** learns each driver's own open-eye EAR, so the
  "closed" threshold is personal (72 % of the baseline) instead of a fixed number.
* **Time-based decisions** (seconds, not frame counts), so behaviour does not change with the frame rate:
  microsleep = eyes closed >= 1.2 s (CRITICAL); PERCLOS = share of the last 60 s with eyes closed >= 20 % (WARNING);
  blinks and yawns are counted; head pitch/yaw are measured relative to the calibrated pose.
* **Two real sources.** The driver is on the webcam, the road is a video file or a second camera, so lane and obstacle
  modules see a real road scene. (A single camera cannot see the driver and the road at once.)
* **Lane module:** white/yellow colour mask + Canny + Hough, length-weighted line fit, smoothing, and a **Kalman filter**
  on the lane offset. The offset is a fraction of the lane width, so it does not depend on video resolution.
* **Obstacle module:** YOLOv4-tiny (OpenCV DNN, CPU) + tracking. Distance from the pinhole model; closing speed and
  time-to-collision per object; only objects **in the ego path** can raise a collision alert.
* **Threads:** driver pipeline and road pipeline run in separate threads; audio has its own thread.
* **New dashboard** (dark card layout, gauges, live landmarks, EAR trace, event log, obstacle list, status panel).
* **Session logging:** `logs/` gets an event CSV, a 2 Hz measurement CSV and a summary with the *measured* per-module
  processing times and frame rates of the computer it ran on.

## Install (once)
1. Install Python 3.10 or newer (tick "Add Python to PATH"). Developed and tested on Python 3.12; OpenCV 4.10.0.84 is the version that already ran on your Python 3.14.
2. Double-click **install.bat** (installs OpenCV contrib + NumPy and runs the self-check).
3. Double-click **selftest.bat** any time to re-check. Everything must show PASS (webcam/audio may show WARN on other PCs).

## Run
* Double-click **run.bat** (webcam = driver, first video in `videos/` = road).
* Other options (open a terminal in this folder):
  `python main.py --road my_dashcam.mp4` | `python main.py --road 1` (second camera) | `python main.py --driver 1`
* If the webcam fails during the review: **run_backup_simulated_driver.bat** (clearly labelled "SIMULATED VIDEO" on screen).

## Keys
`C` recalibrate driver - `N` next road video - `M` mute - `T` test sound - `S` screenshot (saved in `screenshots/`) -
`H` help - `F` full screen - `[` `]` demo: simulate lane drift left/right - `0` reset demo - `Q`/`Esc` quit

## Demo script for the review (about 5 minutes)
1. Start with `run.bat`. Sit upright, look at the road, eyes open for ~4 s: the driver card shows **CALIBRATING**, then **ALERT**.
2. Say what the screen shows: left = road view (lane + obstacles), top right = driver landmarks, below = driver state,
   bottom = event log, obstacles, system status.
3. **Blink normally**: the blink counter rises and no alarm fires (blinks are short).
4. **Close your eyes for 2 seconds**: after 1.2 s a red CRITICAL "Drowsiness - eyes closed" banner and the beep.
5. **Open your mouth wide for ~1.5 s** (yawn): WARNING "Yawning".
6. **Nod your head down** (~20+ degrees for 1.5 s): WARNING "Head nodding". Turn your head far to the side for 2 s: "Eyes off the road" / "Driver not detected".
7. Road: the lane overlay follows the video. Press `]` a few times: the **simulated** offset badge appears and a lane-departure WARNING fires; press `0` to clear. (This shows the alert logic; it is labelled as a demo offset.)
8. Press `N` for the second road video. Point out the car boxes with distance, "IN PATH" tag, closing speed and TTC.
9. Press `S` to save screenshots for your report, `Q` to quit; open `logs/summary_*.txt` to show **measured** frame rates and latencies.

## Rehearse tonight (live check - not done by the developer)
Run `selftest.bat`, then `run.bat` and do steps 1-9 once. Things only your own machine can confirm:
* the webcam index (if the driver card says "cannot open camera 0" use `python main.py --driver 1`);
* audio: press `T`; if silent, check Windows volume/output device and that the app is not muted (`M`);
* that the EAR bar drops when you close your eyes (watch the cyan trace in "Driver state"); if your lighting is poor, switch on a lamp in front of you, then press `C`;
* glasses are fine; **sunglasses** hide the eyes and cannot be measured.

## How the decisions work (all values in `sdas/config.py`)
| Item | Rule |
|---|---|
| EAR | (|p2-p6| + |p3-p5|) / (2 |p1-p4|) from landmarks 36-47, median of 3 frames |
| Eye closed | EAR < 0.72 x personal baseline (re-open at 0.80 x, hysteresis) |
| Blink | closure between 0.04 s and 0.8 s |
| Microsleep (CRITICAL) | eyes closed continuously >= 1.2 s |
| Drowsy (WARNING) | PERCLOS(60 s) >= 20 % with >= 20 s of data |
| Yawn (WARNING) | MAR > max(0.50, neutral + 0.35) for >= 1.0 s |
| Head nodding / away | pitch change > 20 deg for 1.5 s / yaw change > 35 deg for 2 s |
| Alertness index | 100 - PERCLOS part (<=50) - closure part (<=30) - yawns (<=10) - head (<=10). **A heuristic display, not a validated score.** |
| Lane warning | offset > 20 % of lane width for 0.4 s (CRITICAL above 33 %); clears below 14 % |
| Distance | D = f x H_real / h_px, f from an assumed 70-degree field of view, nominal object heights |
| Obstacle risk | in path and (D < 5 m or TTC < 2 s) = CRITICAL; in path and D < 10 m = WARNING |

## Files
`main.py` application - `selftest.py` checks - `sdas/` modules (`driver_monitor`, `lane_detector`, `obstacle_detector`,
`alerts`, `audio`, `pipeline`, `sources`, `session`, `ui`, `config`) - `models/` YOLOv4-tiny + landmark model -
`videos/` sample road clips - `tests/` unit tests and a simulated driver clip - `logs/` and `screenshots/` (created on use).

## Troubleshooting
* "OpenCV contrib module missing" -> run `install.bat` (it removes plain opencv-python, which conflicts).
* Slow / low FPS -> close other programs; the road network runs on every 2nd frame (`YOLO_EVERY_N` in config).
* Wrong lane overlay on your own video -> the region of interest assumes a forward dashcam view (`LANE_ROI_TOP`).

## Limitations (please read - be ready to state them)
* **No labelled accuracy has been measured.** All thresholds are design choices, not calibrated on NTHU-DDD, TuSimple or COCO.
  The tests prove the logic and the code paths: synthetic signal sequences, a synthetic road, real road videos, and a
  *simulated* driver clip made by editing the eyelids of a photograph. They do not prove performance on real drivers.
* Distance and time-to-collision are estimates from a pinhole model with assumed focal length and object heights.
* YOLOv4-tiny is a small model: it misses far or small objects and has no auto-rickshaw class.
* Lane detection assumes visible markings, a forward-facing camera and a vehicle centred in the image.
* Sunglasses, very low light and large head turns prevent eye measurement. The system is advisory only and is not a certified safety system.
* Sample road clips come from the public Udacity CarND Lane-Lines project and are for demonstration only; replace them with your own footage if possible.
