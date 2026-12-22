# Ski-Lift Passenger Counter

Chairlift/gondola loading monitor from one fixed camera:
riders per chair-dispatch interval, with EMPTY CHAIR and
OVER CAPACITY flags. YOLOv8n person detection (OpenCV DNN)
plus centroid tracking in a loading zone; no
torch/ultralytics at run time.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-ONNX-orange)

## What it does

- **Detection** — YOLOv8n via OpenCV DNN (`yolov8n.onnx`
  shipped in this package), person class only, every 3rd
  frame (10 rounds/s). Confidence threshold `--conf`
  (default 0.25).
- **Loading zone** — one polygon in the 1280×720 working
  frame (default x 280–1220, y 340–720, drawn over the
  demo footage's terminal/unloading ramp). A person is in
  the zone when their foot point (bottom-centre of the
  person box) lies inside it. Redraw `ZONE` in the script
  for your own camera/lift.
- **Riders per chair** — dispatch intervals are a timer
  (`--chair-interval` seconds, default 5 s, chosen to
  suit the demo footage — set it to your lift's real
  chair spacing). Each interval's rider count is the
  **peak number of people simultaneously visible in the
  zone** during that interval, which is robust to track
  splits and to people passing through one after another.
- **Board** — riders counted this chair vs capacity,
  people in the zone now, countdown to the next chair,
  last chair load, chairs dispatched, total riders, mean
  riders per chair, empty/over-capacity counts, live in
  the bottom strip (960×540 video + 180 px strip).
- **EMPTY CHAIR flag** — an interval ends with 0 riders.
  **OVER CAPACITY flag** — more than `--capacity` riders
  (default 4, a typical quad chair) visible in one
  interval; flagged live on the board and logged.
- Timestamped event log and end-of-run summary written
  next to the output video.

Typical use: a fixed camera at a lift terminal giving
staff a plain-language view of how full chairs are
running and how often chairs go up empty — for staffing
and throughput decisions, not for identifying anyone.

## Demo (honest note)

The demo video is this code running in **real mode** on
fresh free-licence stock footage (Mixkit 4018, "People
getting off the ski lift",
https://mixkit.co/free-stock-video/people-getting-off-the-ski-lift-4018/
— downloaded for this build and never used by any
earlier project; Mixkit Stock Video Free License, no
attribution required). The clip is 9.8 s (1280×720,
30 fps as downloaded, so no resampling was needed), and
the demo loops it to 30 s (loops at 9.8 s, 19.6 s and
29.4 s, logged; tracks reset and the half-finished
interval is discarded — not dispatched — at each wrap).
Result: 900 frames, 300 detection rounds, **603 person
detections, 24 track segments, peak 3 people in the
zone, 3 chairs dispatched with loads [3, 3, 3], total
9 riders, mean 3.00 riders/chair, 0 empty chairs,
0 over-capacity intervals**, 3 riders in the final
undispatched interval. Frames were inspected at 3 s
and 22 s.

What the clip actually shows, plainly: the **top
terminal** of a chairlift on a sunny day — the bullwheel
and arriving chairs on the right, a lift operator by the
booth, and skiers who have just got off skiing away down
the exit ramp on the left. It is an **unloading** scene,
not a boarding close-up: nobody is seen sitting down on
a chair, and no chair is seen leaving loaded. The count
of 3 per interval is the peak of (operator + skiers
clearing the ramp) visible in the zone — it includes
staff, because anyone standing in the zone counts. The
same 9.8 s of people is counted again on each loop.
EMPTY CHAIR and OVER CAPACITY do **not** occur in this
footage; they are verified in simulation only (below).

The **simulation mode** was run as an internal logic
check only (rendered lift terminal — groups of 2, 0, 5,
3, 1 and 2 figures wait in the zone and ride out on a
5 s dispatch cycle — same tracking/counting logic judged
from rendered pixels, no ground-truth peeking): 31 s,
930 frames, 310 rounds, 726 detections, 13 tracks, peak
5 in zone, **6 chairs dispatched, loads [2, 0, 5, 3, 1,
2], total 13 riders, mean 2.17/chair, 1 EMPTY CHAIR,
1 OVER CAPACITY**. The simulation is never presented as
the demo; the real footage above demonstrates detection,
zone counting, per-interval loads and the board on real
people at a real lift terminal.

## Honest limits

- This counts **visible people in a flat image zone per
  timer interval**. It does not detect chairs, does not
  know who actually boarded, and is **not a safety
  certification**: OVER CAPACITY means "more visible
  people in the zone than the set capacity during one
  interval — check", nothing more.
- **Anyone in the zone counts**, including lift staff
  and people just passing through (the demo's count of 3
  includes the operator). A rider hidden behind another
  person, too far away, or missed by the detector is not
  counted; a group arriving in two staggered halves may
  be undercounted by the peak-simultaneous rule.
- Counts are **track segments, not distinct people**: a
  missed detection or occlusion can split one person
  into two tracks (24 segments in the demo for a handful
  of people seen three times). The same person still in
  the zone during the next interval counts again for
  that chair.
- Zone membership uses the **foot point only**, and the
  zone is a flat image polygon, not a floor plan.
- The camera should be **fixed**, with the zone drawn
  over the loading/unloading area and `--chair-interval`
  / `--capacity` matched to the lift; the defaults suit
  the demo footage, not your resort.

## Run it

```bat
pip install -r requirements.txt
python ski_lift_passenger_counter.py --source pick
python ski_lift_passenger_counter.py
python ski_lift_passenger_counter.py --source 0
python ski_lift_passenger_counter.py --source lift.mp4 --loop --out demo.mp4
python ski_lift_passenger_counter.py --source lift.mp4 --chair-interval 6 --capacity 6
python ski_lift_passenger_counter.py --simulate --duration 31 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are
written next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
