#!/usr/bin/env python3
"""
Ski-lift passenger counter -- riders per chair-dispatch
interval from one fixed camera.

What it does:
    * Detection -- YOLOv8n person class via OpenCV DNN
      (yolov8n.onnx shipped in this package, no
      torch/ultralytics at run time), every 3rd frame
      (10 rounds/s on a 30 fps working copy).
      Confidence threshold --conf (default 0.25).
    * Loading zone -- one configurable polygon in the
      1280x720 working frame (default drawn over the
      terminal / unloading ramp of the demo footage).
      A person is in the zone when their foot point
      (bottom-centre of the person box) lies inside it.
    * Centroid tracking; each dispatch interval's rider
      count is the PEAK number of people simultaneously
      visible in the zone during that interval (robust
      to track splits and to people passing through one
      after another; a group arriving in two staggered
      halves may be undercounted). Intervals are a TIMER (--chair-interval
      seconds, default 5 s, chosen to suit the demo
      footage), not detected chairs: set it to your
      lift's real chair spacing for your own camera.
    * Board -- riders counted this interval, people in
      the zone now, last chair load, chairs dispatched,
      total riders, mean riders per chair, and a
      countdown to the next dispatch.
    * EMPTY CHAIR flag when an interval ends with
      0 riders; OVER CAPACITY flag when more than
      --capacity riders (default 4, a typical quad
      chair) are counted in one interval. Both are
      logged with timestamps.
    * Live board in the bottom strip, a timestamped
      event log and an end-of-run summary next to the
      output video.

Honest limits -- read before trusting a number:
    * This counts VISIBLE people in a flat image zone
      per timer interval. It does not detect chairs,
      does not know who actually boarded, and is NOT a
      safety certification: OVER CAPACITY means "more
      visible people in the zone than the set capacity
      during one interval -- check", nothing more.
    * Anyone standing in the zone counts, including
      lift staff and people just passing through. A
      rider hidden behind another person, too far away,
      or missed by the detector is not counted.
    * IDs are track segments, not distinct people: a
      missed detection or occlusion can split one person
      into two tracks and count them twice in an
      interval. The same person still in the zone during
      the next interval counts again for that chair.
    * The camera should be FIXED, with the zone drawn
      over the loading/unloading area and the interval
      matched to the lift; the defaults suit the demo
      footage, not your resort. Redraw ZONE and set
      --chair-interval / --capacity for your own lift.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered lift: groups of
                2, 0 (empty chair), 5 (over capacity),
                3, 1 and 2 figures board on a 5 s
                dispatch cycle -- fed through the SAME
                tracking/counting logic via a colour-
                blob detection source on the rendered
                pixels; it never reads ground truth.
                Internal logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python ski_lift_passenger_counter.py --source pick
    python ski_lift_passenger_counter.py
    python ski_lift_passenger_counter.py --source 0
    python ski_lift_passenger_counter.py --source lift.mp4 --loop --out demo.mp4
    python ski_lift_passenger_counter.py --simulate --duration 31 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
PERSON = 0
# default loading/unloading zone (1280x720): the terminal
# ramp of the demo footage, from the exit slope on the
# left to the bullwheel and arriving chairs on the right
ZONE = [(280, 340), (1220, 340), (1220, 720), (280, 720)]
ZONE_NAME = "LOADING / UNLOADING ZONE"
ZONE_COLOUR = (0, 200, 120)
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0),
                 (255, 128, 0), (128, 0, 255), (0, 128, 255),
                 (255, 255, 0), (255, 0, 128)]


class YoloPerson:
    """YOLOv8n person detection through OpenCV DNN.
    Returns [(box, conf), ...]."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]          # 84 x 8400
        scores = out[4 + PERSON]
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx = out[0, j] / 640 * WORK_W
            cy = out[1, j] / 640 * WORK_H
            w = out[2, j] / 640 * WORK_W
            h = out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        dets = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, confs, self.conf, 0.45)
            for k in np.array(keep).flatten():
                dets.append((tuple(boxes[k]), confs[k]))
        return dets


# simulation colour-blob source: magenta figures, judged
# from rendered pixels only, never from ground truth
def blob_detections(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 120, 80), (160, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in cnts:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            dets.append(((float(x), float(y), float(w),
                          float(h)), 1.0))
    return dets


class Track:
    _next = 1

    def __init__(self, box, t):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.in_zone = False

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    @property
    def foot(self):
        x, y, w, h = self.box
        return (x + w / 2, y + h)

    def update(self, box, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre, self.last, self.missed = box, c, t, 0


class LiftMonitor:
    """Counts peak simultaneous people in the zone per dispatch
    interval; flags empty and over-capacity intervals."""

    def __init__(self, chair_interval=5.0, capacity=4):
        self.zone = np.array(ZONE, np.int32)
        self.chair_interval = chair_interval
        self.capacity = capacity
        self.tracks = []
        self.events = []
        self.rounds = 0
        self.detections = 0
        self.tracks_total = 0
        self.peak_in_zone = 0
        self.in_zone_now = 0
        # dispatch-interval state
        self.interval_start = 0.0
        self.next_dispatch = chair_interval
        self.interval_peak = 0         # peak simultaneous in zone
        self.over_fired = False        # OVER CAPACITY this interval
        self.chairs_dispatched = 0
        self.total_riders = 0
        self.last_load = None
        self.loads = []                # riders per dispatched chair
        self.empty_chairs = 0
        self.over_capacity = 0
        self._last_t = None

    @property
    def riders_this_interval(self):
        return self.interval_peak

    @property
    def mean_per_chair(self):
        if not self.chairs_dispatched:
            return 0.0
        return self.total_riders / self.chairs_dispatched

    def _in_zone(self, tr):
        fx, fy = tr.foot
        return cv2.pointPolygonTest(
            self.zone, (float(fx), float(fy)), False) >= 0

    def _dispatch(self, t):
        load = self.interval_peak
        self.chairs_dispatched += 1
        self.total_riders += load
        self.last_load = load
        self.loads.append(load)
        flag = ""
        if load == 0:
            self.empty_chairs += 1
            flag = " -- EMPTY CHAIR"
        elif load > self.capacity:
            self.over_capacity += 1
            flag = (f" -- OVER CAPACITY (>{self.capacity}, "
                    f"check)")
        self.events.append(
            (t, f"chair {self.chairs_dispatched} dispatched: "
                f"{load} rider(s){flag}"))
        self.interval_peak = 0
        self.over_fired = False
        self.interval_start = t
        self.next_dispatch = t + self.chair_interval

    def reset_inflight(self, t):
        """Video loop wrap: tracks and the half-finished
        interval are discarded (not dispatched)."""
        if self.interval_peak:
            self.events.append(
                (t, f"partial interval discarded at loop wrap "
                    f"(peak {self.interval_peak} rider(s) not "
                    f"dispatched)"))
        self.tracks = []
        self.interval_peak = 0
        self.over_fired = False
        self.interval_start = t
        self.next_dispatch = t + self.chair_interval

    def update(self, dets, t):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self.detections += len(dets)
        # close any interval that ended before this round,
        # so its riders are only those seen inside it
        while t >= self.next_dispatch:
            self._dispatch(self.next_dispatch)
        # greedy matching on velocity-predicted centres,
        # closest pairs first
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in dets:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                if d < 220.0:
                    pairs.append((d, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_tracks, matched_dets = set(), set()
        for d, tr, det in pairs:
            if id(tr) in matched_tracks or id(det) in matched_dets:
                continue
            matched_tracks.add(id(tr))
            matched_dets.add(id(det))
            tr.update(det[0], t, dt)
        for tr in self.tracks:
            if id(tr) not in matched_tracks:
                tr.missed += 1
        for det in dets:
            if id(det) not in matched_dets:
                tr = Track(det[0], t)
                self.tracks.append(tr)
                self.tracks_total += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 15]

        # zone membership + per-interval rider counting
        self.in_zone_now = 0
        for tr in self.tracks:
            if tr.missed == 0:
                now = self._in_zone(tr)
                if now and not tr.in_zone:
                    self.events.append(
                        (t, f"track {tr.id} entered loading zone"))
                tr.in_zone = now
            if tr.missed == 0 and tr.in_zone:
                self.in_zone_now += 1
        self.interval_peak = max(self.interval_peak,
                                 self.in_zone_now)
        self.peak_in_zone = max(self.peak_in_zone,
                                self.in_zone_now)
        if (self.riders_this_interval > self.capacity
                and not self.over_fired):
            self.over_fired = True
            self.events.append(
                (t, f"OVER CAPACITY: "
                    f"{self.riders_this_interval} riders visible "
                    f"this interval (capacity {self.capacity}) "
                    f"-- check"))


def _figure(img, x, foot_y):
    cv2.circle(img, (int(x), int(foot_y - 128)), 17,
               (255, 0, 255), -1)
    cv2.rectangle(img, (int(x - 19), int(foot_y - 112)),
                  (int(x + 19), int(foot_y)), (255, 0, 255), -1)


# simulation groups: (appear_t, board_t, count). On the
# default 5 s dispatch cycle the chair loads are
# 2, 0 (empty), 5 (over capacity 4), 3, 1, 2.
SIM_GROUPS = [(0.0, 3.0, 2), (10.5, 13.5, 5), (15.5, 18.5, 3),
              (20.5, 23.5, 1), (25.5, 28.5, 2)]


def render_sim(t):
    """Rendered chairlift terminal; judged from pixels
    only. Groups wait in the zone, then ride up and out
    of it before their dispatch interval ends."""
    img = np.full((WORK_H, WORK_W, 3), (235, 225, 205), np.uint8)
    cv2.rectangle(img, (0, 470), (WORK_W, WORK_H),
                  (245, 240, 235), -1)          # snow
    for x in range(60, WORK_W, 170):            # pine trees
        cv2.fillPoly(img, [np.array(
            [(x, 470), (x + 34, 470), (x + 17, 350)])],
            (70, 110, 60))
    # cable and chairs cycling past the loading point
    cv2.line(img, (240, 300), (1280, 60), (60, 60, 60), 3)
    for k in range(4):
        phase = ((t / 5.0) + k / 4.0) % 1.0
        cx = 300 + phase * 980
        cy = 300 - phase * 225
        cv2.line(img, (int(cx), int(cy)),
                 (int(cx), int(cy + 55)), (60, 60, 60), 3)
        cv2.rectangle(img, (int(cx - 55), int(cy + 55)),
                      (int(cx + 55), int(cy + 70)),
                      (90, 90, 90), -1)
        cv2.rectangle(img, (int(cx - 55), int(cy + 20)),
                      (int(cx - 48), int(cy + 70)),
                      (90, 90, 90), -1)
    # terminal bullwheel
    cv2.circle(img, (1080, 300), 85, (60, 110, 70), 10)
    cv2.line(img, (1080, 300), (1080, 560), (60, 110, 70), 12)
    for appear, board, count in SIM_GROUPS:
        if t < appear:
            continue
        for j in range(count):
            spot_x = 400 + j * 80
            if t < board:
                _figure(img, spot_x, 620)
            else:
                # ride diagonally up-right, foot leaves the
                # zone (y < 340) within ~1.6 s of boarding
                ride = t - board
                x = spot_x + 260 * ride + j * 10 * ride
                foot_y = 620 - 210 * ride
                if x < WORK_W + 40 and foot_y > 60:
                    _figure(img, x, foot_y)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 40, 40), 2)
    return img


def draw_canvas(frame, mon, t, title):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    pts = np.array([(int(x * sx), int(y * sy)) for x, y in ZONE],
                   np.int32)
    overlay = small.copy()
    cv2.fillPoly(overlay, [pts], ZONE_COLOUR)
    small = cv2.addWeighted(overlay, 0.13, small, 0.87, 0)
    cv2.polylines(small, [pts], True, ZONE_COLOUR, 2)
    cv2.putText(small, ZONE_NAME,
                (int(pts[0][0]) + 6, int(pts[0][1]) + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, ZONE_COLOUR, 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(tr.id - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        label = f"#{tr.id}" + (" RIDER" if tr.in_zone and tr.missed == 0 else "")
        ly = max(24, q1[1])
        cv2.rectangle(small, (q1[0], ly - 24),
                      (q1[0] + 14 + len(label) * 11, ly),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, ly - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        fx, fy = int(tr.foot[0] * sx), int(tr.foot[1] * sy)
        cv2.circle(small, (fx, fy), 5, col, -1)
    canvas[:VIDEO_H, :VIDEO_W] = small

    # bottom board strip: per-chair passenger board
    by = VIDEO_H
    over = mon.riders_this_interval > mon.capacity
    if over:
        status, head_col = "OVER CAPACITY - CHECK", (40, 40, 180)
    elif mon.last_load == 0:
        status, head_col = "LAST CHAIR EMPTY", (30, 120, 190)
    else:
        status, head_col = "LOADING", (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52),
                  head_col, -1)
    cv2.putText(canvas, status, (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    last = "-" if mon.last_load is None else str(mon.last_load)
    countdown = max(0.0, mon.next_dispatch - t)
    cv2.putText(canvas,
                f"RIDERS THIS CHAIR {mon.riders_this_interval}"
                f" / {mon.capacity}   IN ZONE NOW "
                f"{mon.in_zone_now}   NEXT CHAIR IN "
                f"{countdown:.1f} s",
                (18, by + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 200, 80) if over else (235, 235, 235), 2)
    cv2.putText(canvas,
                f"LAST CHAIR {last}   CHAIRS DISPATCHED "
                f"{mon.chairs_dispatched}   TOTAL RIDERS "
                f"{mon.total_riders}   MEAN "
                f"{mon.mean_per_chair:.2f} / CHAIR",
                (18, by + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (235, 235, 235), 2)
    cv2.putText(canvas,
                f"EMPTY CHAIRS {mon.empty_chairs}   "
                f"OVER CAPACITY {mon.over_capacity}   "
                f"PEAK IN ZONE {mon.peak_in_zone}   "
                f"TRACKS {mon.tracks_total}",
                (18, by + 146), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (235, 235, 235), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--chair-interval", type=float, default=5.0,
                    help="seconds between chair dispatches "
                         "(timer, set to your lift's spacing)")
    ap.add_argument("--capacity", type=int, default=4,
                    help="riders per chair before OVER CAPACITY")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="detection confidence threshold")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = LiftMonitor(chair_interval=args.chair_interval,
                      capacity=args.capacity)
    cap = None
    detector = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloPerson(conf=args.conf)
        title = ("Ski-lift passenger counter - "
                 f"{os.path.basename(str(src))} | visible riders "
                 f"per interval, not a safety check")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source restarted; "
                            f"tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            dets = blob_detections(frame) if args.simulate \
                else detector.detect(frame)
            mon.update(dets, t)
        canvas = draw_canvas(frame, mon, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Ski-Lift Passenger Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"person detections: {mon.detections}",
             f"track segments: {mon.tracks_total}",
             f"peak in loading zone: {mon.peak_in_zone}",
             f"chair interval (s): {mon.chair_interval:.1f}",
             f"capacity per chair: {mon.capacity}",
             f"chairs dispatched: {mon.chairs_dispatched}",
             f"chair loads: {mon.loads}",
             f"total riders (dispatched chairs): "
             f"{mon.total_riders}",
             f"mean riders per chair: "
             f"{mon.mean_per_chair:.2f}",
             f"empty chairs: {mon.empty_chairs}",
             f"over-capacity intervals: {mon.over_capacity}",
             f"riders in current (undispatched) interval: "
             f"{mon.riders_this_interval}"]
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
