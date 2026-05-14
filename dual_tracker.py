#!/usr/bin/env python3
"""
Dual-ROI people counter with stable canonical IDs (ghost + appearance gallery).

ROI drawing (same style as pc-roi.py):
  • Left-click to add polygon vertices for each region.
  • S = save current polygon (≥3 points), then draw the next region.
  • U = undo last point.
  • Q = finish after 2 regions are saved.

Semantics (order of drawing):
  • ROI 1 = first saved polygon  (green)
  • ROI 2 = second saved polygon (blue)

Counting rules:
  • IN  (+1, once per canonical person): foot was in ROI 2, later in ROI 1,
         then the track disappears (left frame).
  • OUT (+1, once per canonical person): foot was in ROI 1, then enters ROI 2.

If a pixel lies in both polygons, ROI 2 wins (second-drawn takes priority).

Identity until 6pm local:
  • Ghost merge + appearance histogram gallery (from rtsp_conn patterns).
  • At --rollover-hour (default 18), identity maps reset for a new evening block;
    IN/OUT totals and “already counted” sets reset unless --keep-counts-at-rollover.

Install: pip install ultralytics opencv-python numpy
Run:     python roi_dual_tracker.py --source rtsp://user:pass@ip/stream
         python roi_dual_tracker.py --source 0 --save-video   # + annotated.mp4 in session dir
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("pip install ultralytics")
    sys.exit(1)

try:
    import torch
except ImportError:
    torch = None  # type: ignore

# ── defaults ───────────────────────────────────────────────────────────────
CONF = 0.38
IOU = 0.45
TRACKER = "botsort.yaml"
TRAIL_LEN = 50
GHOST_FRAMES_DEFAULT = 2400
GHOST_DIST_DEFAULT = 200.0
APPEARANCE_REID_CORR_DEFAULT = 0.76
CODEC_PREF = ["mp4v", "avc1", "xvid"]

REGION_COLORS = [
    (0, 255, 0),    # ROI 1 first drawn — green
    (0, 0, 255),    # ROI 2 second drawn — blue
]


def resolve_device(req: str) -> str:
    r = (req or "auto").strip().lower()
    if torch is None:
        return "cpu"
    if r == "auto":
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if r == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        print("MPS unavailable — using CPU")
        return "cpu"
    if r == "cpu":
        return "cpu"
    return req


def foot_of(box_xyxy) -> tuple[int, int]:
    x1, y1, x2, y2 = map(int, box_xyxy)
    return ((x1 + x2) // 2, y2)


def bbox_color_hist(frame: np.ndarray, box_xyxy) -> np.ndarray | None:
    x1, y1, x2, y2 = map(int, box_xyxy)
    fh, fw = frame.shape[:2]
    x1 = max(0, min(x1, fw - 1))
    x2 = max(0, min(x2, fw))
    y1 = max(0, min(y1, fh - 1))
    y2 = max(0, min(y2, fh))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size < 3000:
        return None
    small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 12], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


class GhostBuffer:
    def __init__(self, max_age_frames: int, merge_radius_px: float):
        self.max_age_frames = int(max_age_frames)
        self.merge_radius_px = float(merge_radius_px)
        self._lost: dict[int, dict] = {}

    def clear(self) -> None:
        self._lost.clear()

    def mark_lost(self, tid: int, foot, frame_no: int):
        self._lost[tid] = {"pos": foot, "frame": frame_no}

    def resolve(self, tid: int, foot, frame_no: int) -> int:
        expired = [k for k, v in self._lost.items() if frame_no - v["frame"] > self.max_age_frames]
        for k in expired:
            del self._lost[k]
        best_id, best_dist = None, self.merge_radius_px
        for old_id, info in self._lost.items():
            ox, oy = info["pos"]
            d = ((foot[0] - ox) ** 2 + (foot[1] - oy) ** 2) ** 0.5
            if d < best_dist:
                best_id, best_dist = old_id, d
        if best_id is not None:
            del self._lost[best_id]
            return best_id
        return tid


def prune_appearance_gallery(gallery: dict[int, tuple[np.ndarray, float]], now: float, max_age_sec: float) -> None:
    if max_age_sec <= 0:
        return
    tmin = now - max_age_sec
    for cid in [c for c, (_h, ts) in gallery.items() if ts < tmin]:
        del gallery[cid]


def match_appearance_gallery(
    hist_new: np.ndarray | None,
    gallery: dict[int, tuple[np.ndarray, float]],
    now: float,
    window_sec: float,
    corr_min: float,
    exclude_ids: set[int],
) -> int | None:
    if hist_new is None or window_sec <= 0 or not gallery:
        return None
    tmin = now - window_sec
    best_id, best_c = None, -1.0
    second_c = -1.0
    for cid, (hb, ts) in gallery.items():
        if cid in exclude_ids or ts < tmin:
            continue
        c = cv2.compareHist(hist_new, hb, cv2.HISTCMP_CORREL)
        if c > best_c:
            second_c, best_c, best_id = best_c, c, cid
        elif c > second_c:
            second_c = c
    if best_id is None or best_c < corr_min:
        return None
    if second_c >= 0 and (best_c - second_c) < 0.03:
        return None
    return best_id


def open_writer(path: Path, fps: float, w: int, h: int) -> tuple[cv2.VideoWriter | None, str | None]:
    out_fps = max(5.0, min(60.0, fps if fps > 1 else 25.0))
    for codec in CODEC_PREF:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), out_fps, (w, h))
        if wr.isOpened():
            return wr, codec
        wr.release()
    return None, None


def which_roi(foot: tuple[int, int], poly_first: np.ndarray, poly_second: np.ndarray) -> Optional[str]:
    """If overlapping, second-drawn ROI wins."""
    in2 = cv2.pointPolygonTest(poly_second, foot, False) >= 0
    in1 = cv2.pointPolygonTest(poly_first, foot, False) >= 0
    if in2:
        return "second"
    if in1:
        return "first"
    return None


@dataclass
class PathState:
    saw_first: bool = False
    saw_second: bool = False
    in_chain_ok: bool = False  # ROI2 seen, then ROI1 (for IN on disappear)
    last_where: Optional[str] = None  # previous frame ROI for OUT edge detection


class ROISelector:
    NUM_REGIONS = 2

    def __init__(self, frame: np.ndarray):
        self.base_frame = frame.copy()
        self.current_pts: list = []
        self.polygons: list = []

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_pts.append((x, y))

    def _draw(self) -> np.ndarray:
        img = self.base_frame.copy()
        for i, poly in enumerate(self.polygons):
            cv2.polylines(img, [poly], True, REGION_COLORS[i], 2)
            cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
            cv2.putText(img, f"ROI {i + 1}", (cx - 28, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, REGION_COLORS[i], 2)
        for pt in self.current_pts:
            cv2.circle(img, pt, 5, (255, 255, 0), -1)
        if len(self.current_pts) > 1:
            cv2.polylines(img, [np.array(self.current_pts, np.int32)], False, (255, 255, 0), 2)
        rn = len(self.polygons) + 1
        for i, line in enumerate(
            [
                f"ROI {rn}: click vertices",
                "S = save polygon (>=3 pts), U = undo last, Q = quit when 2 ROIs saved",
                "IN = ROI2 -> ROI1 -> leave frame | OUT = ROI1 -> ROI2",
            ]
        ):
            cv2.putText(img, line, (10, 22 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
        return img

    def run(self) -> list[np.ndarray]:
        win = "ROI setup"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self._on_mouse)
        print("ROI: S=save region  U=undo point  Q=finish (after 2 regions)")
        while True:
            cv2.imshow(win, self._draw())
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if len(self.current_pts) >= 3:
                    self.polygons.append(np.array(self.current_pts, np.int32))
                    print(f"Saved ROI {len(self.polygons)}")
                    self.current_pts = []
                    if len(self.polygons) == self.NUM_REGIONS:
                        break
                else:
                    print("Need at least 3 points")
            elif key == ord("u") and self.current_pts:
                self.current_pts.pop()
            elif key == ord("q"):
                if len(self.polygons) < self.NUM_REGIONS:
                    print(f"Need {self.NUM_REGIONS} regions (have {len(self.polygons)})")
                else:
                    break
        cv2.destroyWindow(win)
        return self.polygons


@dataclass
class TrackerRuntime:
    poly_first: np.ndarray
    poly_second: np.ndarray
    infer_device: str
    ghost: GhostBuffer
    appearance_reid_sec: float
    appearance_reid_corr_min: float
    rollover_hour: int
    keep_counts_at_rollover: bool
    out_dir: Path | None
    # mutable session
    id_remap: dict[int, int] = field(default_factory=dict)
    foot_history: dict[int, deque] = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=TRAIL_LEN)))
    path_state: dict[int, PathState] = field(default_factory=dict)
    appearance_gallery: dict[int, tuple[np.ndarray, float]] = field(default_factory=dict)
    prev_active: set[int] = field(default_factory=set)
    counted_in: set[int] = field(default_factory=set)
    counted_out: set[int] = field(default_factory=set)
    count_in: int = 0
    count_out: int = 0
    frame_no: int = 0
    last_rollover_date: object | None = None
    csv_fh: object | None = field(default=None, repr=False)
    csv_w: object | None = field(default=None, repr=False)

    def maybe_rollover(self) -> None:
        if self.rollover_hour < 0:
            return
        now = datetime.now()
        if now.hour < self.rollover_hour:
            return
        d = now.date()
        if self.last_rollover_date == d:
            return
        self.last_rollover_date = d
        print(f"\n⏰ Rollover at {self.rollover_hour}:00 — resetting identity" +
              ("" if self.keep_counts_at_rollover else " and IN/OUT totals"))
        self.id_remap.clear()
        self.ghost.clear()
        self.appearance_gallery.clear()
        self.foot_history.clear()
        self.path_state.clear()
        self.prev_active.clear()
        self.counted_in.clear()
        self.counted_out.clear()
        if not self.keep_counts_at_rollover:
            self.count_in = 0
            self.count_out = 0
        if self.csv_w:
            self.csv_w.writerow(
                [time.time(), datetime.now().isoformat(timespec="seconds"), "rollover", "", "", self.count_in, self.count_out]
            )
            self.csv_fh.flush()

    def open_csv(self, path: Path) -> None:
        self.csv_fh = open(path, "w", newline="", encoding="utf-8")
        self.csv_w = csv.writer(self.csv_fh)
        self.csv_w.writerow(
            ["timestamp", "iso_time", "event", "canonical_id", "detail", "total_in", "total_out"]
        )

    def close_csv(self) -> None:
        if self.csv_fh:
            self.csv_fh.close()
            self.csv_fh = None
            self.csv_w = None

    def process_lost(self, lost_tid: int) -> None:
        """lost_tid is canonical."""
        if lost_tid in self.counted_in:
            return
        st = self.path_state.get(lost_tid)
        if st is None:
            return
        if st.in_chain_ok:
            self.count_in += 1
            self.counted_in.add(lost_tid)
            print(f"  ➡ IN  (2→1→gone)  id={lost_tid}  IN={self.count_in}  OUT={self.count_out}")
            if self.csv_w:
                self.csv_w.writerow(
                    [
                        f"{time.time():.3f}",
                        datetime.now().isoformat(timespec="seconds"),
                        "in",
                        lost_tid,
                        "roi2_then_roi1_then_lost",
                        self.count_in,
                        self.count_out,
                    ]
                )
                self.csv_fh.flush()

    def update_visible(self, canon: int, roi_label: Optional[str]) -> None:
        st = self.path_state.setdefault(canon, PathState())
        prev = st.last_where

        if roi_label == "first":
            st.saw_first = True
            if st.saw_second:
                st.in_chain_ok = True
        elif roi_label == "second":
            st.saw_second = True

        # OUT once: enter ROI 2 after having been in ROI 1 (edge into second)
        if (
            roi_label == "second"
            and prev != "second"
            and st.saw_first
            and canon not in self.counted_out
        ):
            self.count_out += 1
            self.counted_out.add(canon)
            print(f"  ⬅ OUT (1→2)  id={canon}  IN={self.count_in}  OUT={self.count_out}")
            if self.csv_w:
                self.csv_w.writerow(
                    [
                        f"{time.time():.3f}",
                        datetime.now().isoformat(timespec="seconds"),
                        "out",
                        canon,
                        "roi1_then_roi2",
                        self.count_in,
                        self.count_out,
                    ]
                )
                self.csv_fh.flush()

        st.last_where = roi_label


def run(
    source: str,
    model_path: str,
    device_req: str,
    ghost_merge_sec: float | None,
    ghost_merge_frames: int | None,
    ghost_merge_px: float | None,
    appearance_reid_sec: float,
    appearance_reid_corr_min: float,
    rollover_hour: int,
    keep_counts_at_rollover: bool,
    artifact_base: str | None,
    save_csv: bool,
    save_video: bool,
    win_w: int | None,
    win_h: int | None,
) -> None:
    infer_device = resolve_device(device_req)
    model = YOLO(model_path)
    print(f"Model {model_path}  device={infer_device}  tracker={TRACKER}")

    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Cannot open source")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ok, frame0 = cap.read()
    if not ok:
        print("Cannot read first frame")
        sys.exit(1)

    if win_w and win_h:
        frame0 = cv2.resize(frame0, (win_w, win_h))

    polys = ROISelector(frame0).run()
    if len(polys) != 2:
        print("Need exactly 2 ROIs")
        sys.exit(1)
    poly_first, poly_second = polys[0], polys[1]

    if ghost_merge_sec is not None:
        gmf = max(30, min(200000, int(ghost_merge_sec * max(fps, 1.0))))
    elif ghost_merge_frames is not None:
        gmf = max(1, min(200000, int(ghost_merge_frames)))
    else:
        gmf = GHOST_FRAMES_DEFAULT
    gmd = float(ghost_merge_px) if ghost_merge_px is not None else GHOST_DIST_DEFAULT
    print(f"Ghost: {gmf} frames (~{gmf/max(fps,1):.0f}s), radius {gmd}px")
    print(f"Appearance re-ID: {appearance_reid_sec}s  corr≥{appearance_reid_corr_min}")
    print(f"Daily identity rollover: hour={rollover_hour}  keep_counts={keep_counts_at_rollover}")

    rt = TrackerRuntime(
        poly_first=poly_first,
        poly_second=poly_second,
        infer_device=infer_device,
        ghost=GhostBuffer(max_age_frames=gmf, merge_radius_px=gmd),
        appearance_reid_sec=appearance_reid_sec,
        appearance_reid_corr_min=appearance_reid_corr_min,
        rollover_hour=rollover_hour,
        keep_counts_at_rollover=keep_counts_at_rollover,
        out_dir=Path(artifact_base) if artifact_base else None,
    )

    session_dir: Path | None = None
    writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    if artifact_base:
        session_dir = Path(artifact_base) / datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir.mkdir(parents=True, exist_ok=True)
        if save_csv:
            rt.open_csv(session_dir / "events.csv")
            print(f"CSV → {session_dir / 'events.csv'}")
        if save_video:
            fh, fw = frame0.shape[:2]
            video_path = session_dir / "annotated.mp4"
            writer, vcodec = open_writer(video_path, fps, fw, fh)
            if writer:
                vf = max(5.0, min(60.0, fps if fps > 1 else 25.0))
                print(f"Video → {video_path}  [{vcodec}  {fw}×{fh}  {vf:.1f} fps]")
            else:
                print("⚠️  VideoWriter failed — no annotated.mp4 (codec / OpenCV build)")

    win = "ROI dual tracker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    use_first = True
    while True:
        if use_first:
            frame = frame0.copy()
            use_first = False
        else:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.3)
                cap = cv2.VideoCapture(src)
                continue
            if win_w and win_h:
                frame = cv2.resize(frame, (win_w, win_h))

        rt.maybe_rollover()
        rt.frame_no += 1
        ts_wall = time.time()

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=CONF,
            iou=IOU,
            tracker=TRACKER,
            device=infer_device,
            verbose=False,
        )

        curr_active: set[int] = set()
        if appearance_reid_sec > 0:
            prune_appearance_gallery(rt.appearance_gallery, ts_wall, appearance_reid_sec)

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, raw_tid, conf in zip(boxes, ids, confs):
                foot = foot_of(box)
                if raw_tid not in rt.id_remap:
                    canonical = rt.ghost.resolve(raw_tid, foot, rt.frame_no)
                    if canonical == raw_tid and appearance_reid_sec > 0:
                        h_try = bbox_color_hist(frame, box)
                        mid = match_appearance_gallery(
                            h_try,
                            rt.appearance_gallery,
                            ts_wall,
                            appearance_reid_sec,
                            appearance_reid_corr_min,
                            curr_active,
                        )
                        if mid is not None:
                            canonical = mid
                    rt.id_remap[raw_tid] = canonical
                canon = rt.id_remap[raw_tid]
                curr_active.add(canon)

                if appearance_reid_sec > 0:
                    hv = bbox_color_hist(frame, box)
                    if hv is not None:
                        rt.appearance_gallery[canon] = (hv.copy(), ts_wall)

                roi_lbl = which_roi(foot, poly_first, poly_second)
                rt.update_visible(canon, roi_lbl)

                rt.foot_history[canon].append(foot)
                x1, y1, x2, y2 = map(int, box)
                col = REGION_COLORS[0] if roi_lbl == "first" else (REGION_COLORS[1] if roi_lbl == "second" else (140, 140, 140))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"id:{canon}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
                cv2.circle(frame, foot, 4, (255, 255, 255), -1)

        for lost in rt.prev_active - curr_active:
            hist = rt.foot_history.get(lost)
            last_pos = list(hist)[-1] if hist else (0, 0)
            rt.ghost.mark_lost(lost, last_pos, rt.frame_no)
            for rk, cv in list(rt.id_remap.items()):
                if cv == lost:
                    del rt.id_remap[rk]
            rt.foot_history.pop(lost, None)
            rt.process_lost(lost)
            rt.path_state.pop(lost, None)

        rt.prev_active = curr_active

        cv2.polylines(frame, [poly_first], True, REGION_COLORS[0], 2)
        cv2.polylines(frame, [poly_second], True, REGION_COLORS[1], 2)
        pad = 10
        cv2.rectangle(frame, (pad, pad), (pad + 260, pad + 118), (0, 0, 0), -1)
        cv2.putText(frame, f"IN  {rt.count_in:>5}", (pad + 8, pad + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT {rt.count_out:>5}", (pad + 8, pad + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 120, 255), 2)
        cv2.putText(frame, f"unique in  {len(rt.counted_in):>4}", (pad + 8, pad + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"unique out {len(rt.counted_out):>4}", (pad + 140, pad + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, "ESC quit", (pad, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

        if writer is not None:
            writer.write(frame)

        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    if writer is not None:
        writer.release()
        if video_path is not None:
            print(f"🎥  Video saved: {video_path}")

    if session_dir:
        summary = {
            "total_in": rt.count_in,
            "total_out": rt.count_out,
            "unique_in_ids": len(rt.counted_in),
            "unique_out_ids": len(rt.counted_out),
            "rollover_hour": rollover_hour,
        }
        if video_path is not None:
            summary["annotated_mp4"] = video_path.name
        (session_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Summary → {session_dir / 'summary.json'}")

    rt.close_csv()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. IN={rt.count_in} OUT={rt.count_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-ROI unique IN/OUT tracker")
    ap.add_argument("--source", default="0", help="RTSP URL, video file, or 0 for webcam")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ghost-merge-sec", type=float, default=None)
    ap.add_argument("--ghost-merge-frames", type=int, default=None)
    ap.add_argument("--ghost-merge-px", type=float, default=None)
    ap.add_argument("--appearance-reid-sec", type=float, default=28800.0, help="Histogram gallery window (sec); ~8h default")
    ap.add_argument("--appearance-reid-corr-min", type=float, default=APPEARANCE_REID_CORR_DEFAULT)
    ap.add_argument("--rollover-hour", type=int, default=18, help="Local hour (0-23) to reset identity; -1 disables")
    ap.add_argument("--keep-counts-at-rollover", action="store_true", help="Keep IN/OUT numbers when daily rollover fires")
    ap.add_argument("--out-dir", default="recordings_roi", help="Session folder for CSV / summary / optional video")
    ap.add_argument("--no-save", action="store_true", help="Do not write CSV or summary.json")
    ap.add_argument("--save-video", action="store_true", help="Write annotated.mp4 in the session folder (implies session under --out-dir)")
    ap.add_argument("--resize", default="", metavar="WxH", help="Optional resize, e.g. 960x540")
    args = ap.parse_args()

    artifact_base: str | None = None
    if not args.no_save or args.save_video:
        artifact_base = args.out_dir
    wh: tuple[int | None, int | None] = (None, None)
    if args.resize and "x" in args.resize.lower():
        a, b = args.resize.lower().split("x", 1)
        wh = (int(a), int(b))

    run(
        args.source,
        args.model,
        args.device,
        args.ghost_merge_sec,
        args.ghost_merge_frames,
        args.ghost_merge_px,
        args.appearance_reid_sec,
        args.appearance_reid_corr_min,
        args.rollover_hour,
        args.keep_counts_at_rollover,
        artifact_base,
        not args.no_save,
        args.save_video,
        wh[0],
        wh[1],
    )


if __name__ == "__main__":
    main()
