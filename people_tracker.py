"""
╔══════════════════════════════════════════════════════════════╗
║      DOOR PEOPLE COUNTER — Line Crossing  (IN / OUT)         ║
║  Detection  : YOLOv8 / YOLO11                                ║
║  Tracking   : BoT-SORT  (appearance ReID — survives turns)   ║
║  Records    : annotated .mp4  +  events .csv  +  summary.json║
╚══════════════════════════════════════════════════════════════╝

Install:
    pip install ultralytics opencv-python numpy

Usage:
    python rtsp_conn.py --source rtsp://user:pass@ip:554/stream
    python rtsp_conn.py --source 0 --model yolo11s.pt --device mps   # Apple GPU (M4)
    python rtsp_conn.py --source video.mp4 --appearance-reid-sec 28800

Controls:
  [SETUP — draw the crossing line]
    Left-click × 2   → place line start, then line end
    SPACE / C        → confirm line & start counting
    R                → reset line
    ESC              → quit

  [COUNTING]
    P                → pause / resume recording
    S                → save screenshot
    R                → redraw line (saves current session first)
    ESC              → stop & save everything

    How IN / OUT is decided:
    The line has a normal vector pointing to the LEFT side when
    looking from point-1 → point-2.  A foot crossing from the
    RIGHT side to the LEFT side  = IN.
    A foot crossing from LEFT to RIGHT               = OUT.
    Draw the line so LEFT = inside the building.

    Unique people / long gaps:
      • HUD “UNIQUE” = how many distinct canonical IDs have crossed the line
        (any direction) at least once this session — not double-counting the
        same merged identity.
      • For the same cleaner leaving for minutes and getting a new YOLO track ID,
        use --appearance-reid-sec (e.g. 21600 = 6 h) to remap new tracks to the
        same canonical ID using a body-color histogram gallery (weak ReID; tune
        --appearance-reid-corr-min). Combine with a long --ghost-merge-sec when
        they re-enter near the same spot.

    Software can only see “track IDs” and pixels — not identity. Options:
      • Trackers reuse small integers (1,2,3…). When someone leaves the frame,
        this app forgets raw→canonical bindings for that identity so a recycled
        “id 1” on a stranger does not inherit the previous person’s canonical id.
        Ghost / appearance re-ID can still merge them if they reappear like the
        same person (same spot / similar look).
      • Raise --same-track-cooldown-sec (e.g. 28800 = 8 h) when your tracker
        keeps one ID for the same person across the day (good for line wobble).
        If IDs get recycled to a new stranger, counts for that ID can be
        wrongly suppressed — then lower cooldown or enable appearance dedupe.
      • --appearance-dedupe-sec > 0 compares a small color histogram of the
        person crop to recent counted crossings; similar look within the window
        skips the count (helps when IDs reset). Tune --appearance-corr-min;
        similar uniforms can cause false “same person” skips.
      • --ghost-merge-sec / --ghost-merge-frames / --ghost-merge-px: remap a new
        tracker ID to a recently lost one when the foot reappears nearby within
        the time window (see GhostBuffer). Does not work if they re-enter far from
        where they left the frame.
      • Best for staff: avoid crossing the customer line (camera / process),
        or mute counting during cleaning hours.

    Default same-track cooldown is COUNT_COOLDOWN_SEC in code (see --help).

Output  (--out-dir  recordings/):
    recordings/20240513_143022/
        annotated.mp4
        events.csv        ← timestamp, id, direction, totals, unique_total
        summary.json
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("❌  pip install ultralytics")
    sys.exit(1)

try:
    import torch
except ImportError:
    torch = None  # type: ignore


def resolve_inference_device(requested: str) -> str:
    """
    Pick a device string for Ultralytics (YOLO) inference.
    Apple Silicon (M1/M2/M3/M4): use --device mps or --device auto for Metal GPU.
    """
    req = (requested or "auto").strip().lower()
    if torch is None:
        return "cpu"
    if req == "auto":
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        print("⚠️  MPS unavailable (install Apple Silicon arm64 PyTorch). Using CPU.")
        return "cpu"
    if req in ("cpu",):
        return "cpu"
    return requested  # e.g. 0, cuda:0


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CONF          = 0.38
IOU           = 0.45
TRACKER       = "botsort.yaml"   # ← ReID-capable; change to bytetrack.yaml if slow
TRAIL_LEN     = 50               # frames of foot history kept per track
GHOST_FRAMES  = 2400             # default frames a lost track stays in merge buffer (~80s @ 30fps)
GHOST_DIST    = 200.0          # pixel radius: new foot must be this close to last lost foot to merge IDs
MIN_CROSS_PX  = 6               # min foot movement (px) to accept a crossing
COUNT_COOLDOWN_SEC = 60.0       # default min seconds between counts for same track_id (CLI overrides)
APPEARANCE_CORR_DEFAULT = 0.78  # HISTCMP_CORREL threshold for --appearance-dedupe-sec
APPEARANCE_REID_CORR_DEFAULT = 0.76  # gallery merge (same person after long gap) (tune per scene)
CODEC_PREF    = ["mp4v", "avc1", "xvid"]

# Colours BGR
C_LINE        = (0,   220, 255)
C_LINE_SET    = (0,   255, 120)
C_IN          = (0,   255,   0)
C_OUT         = (0,   100, 255)
C_BOX         = (180, 180, 180)
C_TRAIL_IN    = (0,   220,  80)
C_TRAIL_OUT   = (50,  130, 255)
C_TRAIL_NDEF  = (50,  200, 255)
C_REC         = (0,     0, 210)
C_ARROW_IN    = (0,   255, 100)
C_ARROW_OUT   = (30,  130, 255)

# ─────────────────────────────────────────────────────────────────────────────
#  SHARED MOUSE STATE
# ─────────────────────────────────────────────────────────────────────────────
line_pts: list = []    # up to 2 points
line_done       = False
cursor          = (0, 0)


def mouse_cb(event, x, y, flags, _):
    global cursor
    cursor = (x, y)
    if line_done:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(line_pts) < 2:
            line_pts.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and line_pts:
        line_pts.pop()


# ─────────────────────────────────────────────────────────────────────────────
#  LINE CROSSING GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def line_normal(p1, p2):
    """Unit normal pointing LEFT of the p1→p2 direction."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = max((dx*dx + dy*dy) ** 0.5, 1e-9)
    return (-dy / length, dx / length)   # rotate 90° CCW


def signed_side(pt, p1, p2):
    """Positive = same side as normal (LEFT/IN side)."""
    nx, ny = line_normal(p1, p2)
    return nx * (pt[0] - p1[0]) + ny * (pt[1] - p1[1])


def segments_cross(a1, a2, b1, b2):
    """True if segment a1-a2 crosses segment b1-b2."""
    def cross2d(u, v):
        return u[0]*v[1] - u[1]*v[0]
    def sub(u, v):
        return (u[0]-v[0], u[1]-v[1])
    r = sub(a2, a1);  s = sub(b2, b1)
    denom = cross2d(r, s)
    if abs(denom) < 1e-9:
        return False
    t = cross2d(sub(b1, a1), s) / denom
    u = cross2d(sub(b1, a1), r) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
#  GHOST TRACK RE-ID  (merges re-appearing tracks near a recently-lost one)
# ─────────────────────────────────────────────────────────────────────────────

class GhostBuffer:
    """
    When a track is lost, we remember its last foot position for max_age_frames.
    If a new tracker ID appears with its foot within merge_radius_px of that spot,
    we remap the new ID to the old canonical ID so counts/cooldown stay consistent.
    """
    def __init__(
        self,
        max_age_frames: int | None = None,
        merge_radius_px: float | None = None,
    ):
        self.max_age_frames = int(max_age_frames if max_age_frames is not None else GHOST_FRAMES)
        self.merge_radius_px = float(merge_radius_px if merge_radius_px is not None else GHOST_DIST)
        self._lost: dict[int, dict] = {}   # old_id → {pos, frame, direction}

    def clear(self) -> None:
        self._lost.clear()

    def mark_lost(self, tid: int, foot, frame_no: int, direction):
        self._lost[tid] = {"pos": foot, "frame": frame_no, "direction": direction}

    def resolve(self, tid: int, foot, frame_no: int) -> int:
        """Return the canonical ID for tid (may be an old remapped ID)."""
        # Expire old entries
        expired = [k for k, v in self._lost.items()
                   if frame_no - v["frame"] > self.max_age_frames]
        for k in expired:
            del self._lost[k]

        # Check if this new tid is near a recently-lost track
        best_id, best_dist = None, self.merge_radius_px
        for old_id, info in self._lost.items():
            ox, oy = info["pos"]
            d = ((foot[0]-ox)**2 + (foot[1]-oy)**2) ** 0.5
            if d < best_dist:
                best_id, best_dist = old_id, d

        if best_id is not None:
            # Merge: remap new tid → old id
            del self._lost[best_id]
            return best_id

        return tid

    def direction_of(self, tid: int):
        info = self._lost.get(tid)
        return info["direction"] if info else None


def bbox_color_hist(frame, box_xyxy) -> np.ndarray | None:
    """Normalized 2D H-S histogram of the detection crop (for soft re-appearance dedupe)."""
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


def appearance_matches_recent(
    hist_new: np.ndarray,
    recent: list,
    corr_min: float,
) -> bool:
    for hb, _ts in recent:
        c = cv2.compareHist(hist_new, hb, cv2.HISTCMP_CORREL)
        if c >= corr_min:
            return True
    return False


def prune_appearance_gallery(
    gallery: dict[int, tuple[np.ndarray, float]],
    now: float,
    max_age_sec: float,
) -> None:
    """Drop signatures older than max_age_sec (wall clock)."""
    if max_age_sec <= 0:
        return
    tmin = now - max_age_sec
    dead = [cid for cid, (_h, ts) in gallery.items() if ts < tmin]
    for cid in dead:
        del gallery[cid]


def match_appearance_gallery(
    hist_new: np.ndarray | None,
    gallery: dict[int, tuple[np.ndarray, float]],
    now: float,
    window_sec: float,
    corr_min: float,
    exclude_ids: set[int],
) -> int | None:
    """
    Return a previously-seen canonical id whose stored histogram best matches hist_new,
    if correlation >= corr_min and the gallery entry is within window_sec of last update.
    exclude_ids: canonical ids already active this frame (avoid merging two visible people).
    """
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
    # If two identities are similarly close, do not guess (uniforms / similar lighting).
    if second_c >= 0 and (best_c - second_c) < 0.03:
        return None
    return best_id


def prune_appearance_recent(recent: list, now: float, window_sec: float) -> None:
    tmin = now - window_sec
    recent[:] = [(h, t) for h, t in recent if t >= tmin]


# ─────────────────────────────────────────────────────────────────────────────
#  DRAWING
# ─────────────────────────────────────────────────────────────────────────────

def draw_line(frame):
    pts = line_pts
    h, w = frame.shape[:2]

    if not pts:
        return frame

    p1 = pts[0]
    p2 = pts[1] if len(pts) >= 2 else cursor

    color = C_LINE_SET if line_done else C_LINE

    cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)

    # Arrow showing IN direction (left normal)
    if len(pts) >= 2:
        mx = (p1[0] + p2[0]) // 2
        my = (p1[1] + p2[1]) // 2
        nx, ny = line_normal(p1, p2)
        al = 40
        tip = (int(mx + nx * al), int(my + ny * al))
        cv2.arrowedLine(frame, (mx, my), tip, C_ARROW_IN, 2,
                        tipLength=0.35, line_type=cv2.LINE_AA)
        cv2.putText(frame, "IN", (tip[0]+6, tip[1]+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_ARROW_IN, 1, cv2.LINE_AA)

        # OUT arrow
        tip_out = (int(mx - nx * al), int(my - ny * al))
        cv2.arrowedLine(frame, (mx, my), tip_out, C_ARROW_OUT, 2,
                        tipLength=0.35, line_type=cv2.LINE_AA)
        cv2.putText(frame, "OUT", (tip_out[0]+6, tip_out[1]+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_ARROW_OUT, 1, cv2.LINE_AA)

    # Endpoints
    for p in pts:
        cv2.circle(frame, p, 6, color, -1, cv2.LINE_AA)
        cv2.circle(frame, p, 8, (255, 255, 255), 1, cv2.LINE_AA)

    return frame



def draw_hud(frame, count_in, count_out, unique_total, fps, recording, paused, out_dir):
    h, _w = frame.shape[:2]
    pad = 12

    if not line_done:
        hints = [
            ("SETUP MODE",                  (0, 220, 120)),
            ("Click × 2 : place line",      (190, 190, 190)),
            ("Right-click : undo point",    (190, 190, 190)),
            ("SPACE / C : confirm",         (190, 190, 190)),
            ("R : reset   ESC : quit",      (110, 110, 110)),
            (f"Points: {len(line_pts)}/2",  (80, 180, 255)),
        ]
        cv2.rectangle(frame, (6, 6), (280, 16 + 28 * len(hints)), (0, 0, 0), -1)
        for i, (txt, col) in enumerate(hints):
            cv2.putText(frame, txt, (14, 30 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.57, col, 1, cv2.LINE_AA)
        return frame

    # Stats box
    ov = frame.copy()
    cv2.rectangle(ov, (pad, pad), (pad + 240, pad + 142), (0, 0, 0), -1)
    frame = cv2.addWeighted(ov, 0.60, frame, 0.40, 0)

    cv2.putText(frame, f"IN    {count_in:>5}", (pad+10, pad+30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.80, C_IN,  2, cv2.LINE_AA)
    cv2.putText(frame, f"OUT   {count_out:>5}", (pad+10, pad+64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.80, C_OUT, 2, cv2.LINE_AA)
    cv2.putText(frame, f"NET   {count_in - count_out:>+5}", (pad+10, pad+96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    ucol = (180, 220, 255)
    cv2.putText(frame, f"UNIQUE {unique_total:>4}", (pad+10, pad+126),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ucol, 1, cv2.LINE_AA)
    cv2.putText(frame, f"fps {fps:>5.1f}", (pad+135, pad+142),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)

    # REC indicator
    if recording and not paused and int(time.time()*2) % 2 == 0:
        cv2.circle(frame, (pad+246, pad+18), 7, C_REC, -1, cv2.LINE_AA)
    if recording and not paused:
        cv2.putText(frame, "REC", (pad+258, pad+23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_REC, 2, cv2.LINE_AA)
    elif recording and paused:
        cv2.putText(frame, "II PAUSED", (pad+236, pad+23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 80, 255), 1, cv2.LINE_AA)

    if out_dir:
        cv2.putText(frame, f"→ {out_dir.name}/",
                    (pad, h - pad - 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (60, 60, 100), 1, cv2.LINE_AA)
    cv2.putText(frame, "P:pause  S:screenshot  R:redraw  ESC:quit",
                (pad, h - pad), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (80, 80, 80), 1, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
#  RECORDING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def foot_of(box):
    x1, y1, x2, y2 = map(int, box)
    return ((x1 + x2) // 2, y2)


def make_session_dir(base):
    d = base / datetime.now().strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def open_writer(path, fps, w, h):
    for codec in CODEC_PREF:
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if wr.isOpened():
            return wr, codec
        wr.release()
    return None, None


def open_csv(path):
    fh = open(path, "w", newline="", encoding="utf-8")
    w  = csv.writer(fh)
    w.writerow(["timestamp", "iso_time", "track_id", "direction",
                "foot_x", "foot_y", "total_in", "total_out", "net", "unique_total"])
    return fh, w


def close_session(writer, csv_fh, sdir, count_in, count_out, unique_total, session_start,
                  frame_count, fps, line_pts):
    if writer:
        writer.release()
    if csv_fh:
        csv_fh.close()
    if sdir and session_start:
        end = datetime.now()
        summary = {
            "session_start":   session_start.isoformat(timespec="seconds"),
            "session_end":     end.isoformat(timespec="seconds"),
            "duration_seconds": round((end - session_start).total_seconds(), 1),
            "total_in":        count_in,
            "total_out":       count_out,
            "net_occupancy":   count_in - count_out,
            "unique_crossers": unique_total,
            "frames_recorded": frame_count,
            "source_fps":      round(fps, 2),
            "line_p1":         line_pts[0] if len(line_pts) > 0 else None,
            "line_p2":         line_pts[1] if len(line_pts) > 1 else None,
        }
        p = sdir / "summary.json"
        p.write_text(json.dumps(summary, indent=2))
        print(f"📋  Summary  : {p}")
    if writer:
        print("🎥  Video closed.")
    if csv_fh:
        print("📝  CSV closed.")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(
    source: str,
    model_name: str,
    out_base: str,
    save_video: bool,
    same_track_cooldown_sec: float,
    appearance_dedupe_sec: float,
    appearance_corr_min: float,
    ghost_merge_sec: float | None,
    ghost_merge_frames: int | None,
    ghost_merge_px: float | None,
    appearance_reid_sec: float,
    appearance_reid_corr_min: float,
    device: str,
):
    global line_pts, line_done, cursor

    base_dir = Path(out_base)
    base_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔍  Loading  : {model_name}")
    model = YOLO(model_name)
    infer_device = resolve_inference_device(device)
    print(f"⚡  Device    : {infer_device}")
    print(f"📡  Source   : {source}")
    print(f"📁  Output   : {base_dir.resolve()}")
    print(f"⏱  Same-track cooldown: {same_track_cooldown_sec:g} s")
    if appearance_dedupe_sec > 0:
        print(f"🎨  Appearance dedupe: {appearance_dedupe_sec:g} s, correlation ≥ {appearance_corr_min:g}")
    if appearance_reid_sec > 0:
        print(f"🪪  Appearance re-ID gallery: {appearance_reid_sec:g} s, correlation ≥ {appearance_reid_corr_min:g} "
              f"(remaps new track IDs to the same canonical ID after long gaps)")

    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("❌  Cannot open source.")
        sys.exit(1)

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ret0, frame0 = cap.read()
    if not ret0:
        print("❌  Cannot read first frame.")
        sys.exit(1)
    fh_px, fw_px = frame0.shape[:2]

    if ghost_merge_sec is not None:
        gmf = max(30, min(200000, int(ghost_merge_sec * max(src_fps, 1.0))))
    elif ghost_merge_frames is not None:
        gmf = max(1, min(200000, int(ghost_merge_frames)))
    else:
        gmf = GHOST_FRAMES
    gmd = float(ghost_merge_px) if ghost_merge_px is not None else GHOST_DIST
    est_s = gmf / max(src_fps, 1.0)
    print(f"👻 Ghost merge: remember lost tracks {gmf} frames (~{est_s:.0f}s @ {src_fps:.1f} fps), within {gmd:g}px of last foot")
    print()

    WIN = "People Counter"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, mouse_cb)

    # Tracking / counting state
    count_in  = 0
    count_out = 0
    unique_ids_crossed: set[int] = set()
    # foot_history[id] = deque of recent foot positions
    foot_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    # canonical ID mapping (ghost re-id)
    id_remap: dict[int, int] = {}
    ghost = GhostBuffer(max_age_frames=gmf, merge_radius_px=gmd)
    # IDs active this frame (to detect losses)
    prev_active: set[int] = set()
    # last canonical direction per ID
    id_direction: dict[int, str] = {}
    # wall-clock time of last counted IN or OUT per canonical id (any direction)
    last_cross_ts: dict[int, float] = {}
    # (hist, timestamp) for optional appearance-based repeat suppression
    appearance_recent: list[tuple[np.ndarray, float]] = []
    # canonical_id → (hist, last_seen_wall_time) for long-gap re-ID
    appearance_gallery: dict[int, tuple[np.ndarray, float]] = {}

    # Recording
    session_dir   = None
    writer        = None
    csv_fh        = None
    csv_w         = None
    recording     = False
    rec_paused    = False
    session_start = None
    frame_count   = 0

    fps_display  = 0.0
    t_prev       = time.perf_counter()
    frame_no     = 0
    use_first    = True

    print("▶  Click two points on the doorway to draw the crossing line,")
    print("   then press  SPACE  or  C  to confirm.\n")

    while True:
        if use_first:
            frame     = frame0.copy()
            use_first = False
        else:
            ret, frame = cap.read()
            if not ret:
                if isinstance(src, str) and Path(str(src)).is_file():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.5)
                cap = cv2.VideoCapture(src)
                continue

        now = time.perf_counter()
        fps_display = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        frame_no  += 1

        # ── Inference ─────────────────────────────────────────────────────────
        if line_done and len(line_pts) == 2:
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

            p1, p2 = line_pts

            curr_active: set[int] = set()
            ts_wall = time.time()
            if appearance_reid_sec > 0:
                prune_appearance_gallery(appearance_gallery, ts_wall, appearance_reid_sec)

            if results and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids   = results[0].boxes.id.cpu().numpy().astype(int)
                confs = results[0].boxes.conf.cpu().numpy()

                for box, raw_tid, conf in zip(boxes, ids, confs):
                    foot = foot_of(box)
                    x1, y1, x2, y2 = map(int, box)

                    # ── Ghost re-ID + optional appearance gallery re-ID ───────
                    if raw_tid not in id_remap:
                        canonical = ghost.resolve(raw_tid, foot, frame_no)
                        if canonical == raw_tid and appearance_reid_sec > 0:
                            h_try = bbox_color_hist(frame, box)
                            mid = match_appearance_gallery(
                                h_try,
                                appearance_gallery,
                                ts_wall,
                                appearance_reid_sec,
                                appearance_reid_corr_min,
                                curr_active,
                            )
                            if mid is not None:
                                canonical = mid
                        id_remap[raw_tid] = canonical

                    tid = id_remap[raw_tid]

                    curr_active.add(tid)

                    if appearance_reid_sec > 0:
                        h_vis = bbox_color_hist(frame, box)
                        if h_vis is not None:
                            appearance_gallery[tid] = (h_vis.copy(), ts_wall)

                    hist = foot_history[tid]
                    hist.append(foot)

                    # ── Crossing check ────────────────────────────────────────
                    if len(hist) >= 2:
                        prev_foot = hist[-2]
                        moved = ((foot[0]-prev_foot[0])**2+(foot[1]-prev_foot[1])**2)**0.5

                        if moved >= MIN_CROSS_PX and segments_cross(prev_foot, foot, p1, p2):
                            prev_side = signed_side(prev_foot, p1, p2)
                            curr_side = signed_side(foot,      p1, p2)

                            if prev_side > 0 and curr_side <= 0:
                                direction = "out"
                            elif prev_side <= 0 and curr_side > 0:
                                direction = "in"
                            else:
                                direction = None

                            if direction:
                                ts_now = time.time()
                                accept = ts_now - last_cross_ts.get(tid, 0.0) >= same_track_cooldown_sec
                                h_feat = None
                                if accept and appearance_dedupe_sec > 0:
                                    h_feat = bbox_color_hist(frame, box)
                                    prune_appearance_recent(appearance_recent, ts_now, appearance_dedupe_sec)
                                    if h_feat is not None and appearance_matches_recent(
                                        h_feat, appearance_recent, appearance_corr_min
                                    ):
                                        accept = False
                                if accept:
                                    last_cross_ts[tid] = ts_now
                                    id_direction[tid] = direction
                                    unique_ids_crossed.add(tid)
                                    uq = len(unique_ids_crossed)
                                    if direction == "in":
                                        count_in  += 1
                                    else:
                                        count_out += 1

                                    if appearance_dedupe_sec > 0:
                                        h_store = h_feat if h_feat is not None else bbox_color_hist(frame, box)
                                        if h_store is not None:
                                            appearance_recent.append((h_store.copy(), ts_now))
                                            if len(appearance_recent) > 400:
                                                appearance_recent[:] = appearance_recent[-300:]

                                    if csv_w:
                                        csv_w.writerow([
                                            f"{ts_now:.3f}",
                                            datetime.fromtimestamp(ts_now).isoformat("T", "seconds"),
                                            tid, direction,
                                            foot[0], foot[1],
                                            count_in, count_out,
                                            count_in - count_out,
                                            uq,
                                        ])
                                        csv_fh.flush()
                                    print(f"  {'➡ IN ' if direction=='in' else '⬅ OUT'}"
                                          f"  ID:{tid}  IN={count_in}  OUT={count_out}"
                                          f"  NET={count_in-count_out}  UNIQUE={uq}")

                    # ── Draw ─────────────────────────────────────────────────
                    d = id_direction.get(tid)
                    trail_col = C_TRAIL_IN if d == "in" else (C_TRAIL_OUT if d == "out" else C_TRAIL_NDEF)

                    pts_list = list(hist)
                    for i in range(1, len(pts_list)):
                        a = i / len(pts_list)
                        c = tuple(int(ch * a) for ch in trail_col)
                        cv2.line(frame, pts_list[i-1], pts_list[i], c, 1, cv2.LINE_AA)

                    bc = C_IN if d == "in" else (C_OUT if d == "out" else C_BOX)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), bc, 2)
                    lbl = f"ID:{tid}  {conf:.0%}"
                    (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                    cv2.rectangle(frame, (x1, y1-lh-6), (x1+lw+4, y1), bc, -1)
                    cv2.putText(frame, lbl, (x1+2, y1-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 1, cv2.LINE_AA)

                    cv2.circle(frame, foot, 5, bc, -1, cv2.LINE_AA)
                    cv2.circle(frame, foot, 7, (255,255,255), 1, cv2.LINE_AA)

            # ── Mark lost tracks → ghost buffer ───────────────────────────────
            # BoT-SORT / ByteTrack reuse small integer IDs. If we keep id_remap[1]
            # forever, the next stranger who gets tracker id 1 inherits the old
            # canonical id without ghost/appearance. Drop raw→canonical bindings
            # for any raw id that pointed at this canonical when it leaves view.
            for lost_tid in prev_active - curr_active:
                hist = foot_history.get(lost_tid)
                last_pos = list(hist)[-1] if hist else (0, 0)
                ghost.mark_lost(lost_tid, last_pos, frame_no,
                                id_direction.get(lost_tid))

                stale_raw = [rk for rk, cv in id_remap.items() if cv == lost_tid]
                for rk in stale_raw:
                    del id_remap[rk]
                foot_history.pop(lost_tid, None)
                id_direction.pop(lost_tid, None)

            prev_active = curr_active

        # ── Render ────────────────────────────────────────────────────────────
        frame = draw_line(frame)
        frame = draw_hud(frame, count_in, count_out, len(unique_ids_crossed), fps_display,
                         recording, rec_paused, session_dir)

        if recording and not rec_paused and writer:
            writer.write(frame)
            frame_count += 1

        cv2.imshow(WIN, frame)

        # ── Keys ──────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        elif key in (ord('c'), ord(' ')) and not line_done:
            if len(line_pts) < 2:
                print("⚠️  Click two points first.")
                continue
            line_done     = True
            session_dir   = make_session_dir(base_dir)
            session_start = datetime.now()

            csv_path = session_dir / "events.csv"
            csv_fh, csv_w = open_csv(csv_path)
            print(f"📝  CSV     : {csv_path}")

            if save_video:
                vid_path = session_dir / "annotated.mp4"
                writer, codec = open_writer(vid_path, src_fps*5, fw_px, fh_px)
                if writer:
                    recording = True
                    print(f"🎥  Video   : {vid_path}  [{codec} {fw_px}×{fh_px} {src_fps:.1f}fps]")
                else:
                    print("⚠️  Video writer failed — CSV only.")
            print(f"✅  Line confirmed. Counting started!\n")

        elif key == ord('p') and line_done:
            rec_paused = not rec_paused
            print(f"{'⏸' if rec_paused else '▶'}  Recording {'paused' if rec_paused else 'resumed'}")

        elif key == ord('s') and line_done:
            fname = (session_dir / f"screenshot_{datetime.now():%H%M%S}.jpg"
                     if session_dir else Path(f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"))
            cv2.imwrite(str(fname), frame)
            print(f"📸  {fname}")

        elif key == ord('r'):
            close_session(writer, csv_fh, session_dir,
                          count_in, count_out, len(unique_ids_crossed), session_start,
                          frame_count, src_fps, line_pts)
            line_pts      = []
            line_done     = False
            count_in      = 0
            count_out     = 0
            unique_ids_crossed.clear()
            foot_history.clear()
            id_remap.clear()
            id_direction.clear()
            ghost.clear()
            last_cross_ts.clear()
            appearance_recent.clear()
            appearance_gallery.clear()
            prev_active   = set()
            writer        = None
            csv_fh        = None
            csv_w         = None
            session_dir   = None
            session_start = None
            frame_count   = 0
            recording     = False
            rec_paused    = False
            print("🔄  Reset — draw a new line.\n")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    close_session(writer, csv_fh, session_dir,
                  count_in, count_out, len(unique_ids_crossed), session_start,
                  frame_count, src_fps, line_pts)
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n📊  Final  IN={count_in}  OUT={count_out}  NET={count_in-count_out}  "
          f"UNIQUE={len(unique_ids_crossed)}")
    if session_dir:
        print(f"📁  Saved  : {session_dir.resolve()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Door People Counter — line crossing")
    ap.add_argument("--source",   default="0")
    ap.add_argument("--model",    default="yolo11s.pt",
                    help="Model file (default: yolo11s.pt). "
                         "Options: yolov8n/s/m.pt  yolo11n/s/m.pt")
    ap.add_argument("--out-dir",  default="recordings")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument(
        "--device",
        default="auto",
        metavar="NAME",
        help="Inference device: auto (CUDA if present else MPS on Apple Silicon else CPU), "
             "mps (Apple Metal GPU), cpu, or 0 / cuda:0 for NVIDIA.",
    )
    ap.add_argument(
        "--same-track-cooldown-sec",
        type=float,
        default=None,
        metavar="SEC",
        help=f"Min seconds between any two counted events for the same track ID "
             f"(default: {COUNT_COOLDOWN_SEC} from code). Example: 28800 = 8 h.",
    )
    ap.add_argument(
        "--appearance-dedupe-sec",
        type=float,
        default=0.0,
        metavar="SEC",
        help="If > 0, skip counts when body-color histogram matches a recent count "
             "within this window (helps when the tracker assigns a new ID to the "
             "same person). Try 21600 (6 h) with --appearance-corr-min 0.75–0.85.",
    )
    ap.add_argument(
        "--appearance-corr-min",
        type=float,
        default=APPEARANCE_CORR_DEFAULT,
        help="Histogram correlation threshold for appearance dedupe (default: %(default)s).",
    )
    ap.add_argument(
        "--appearance-reid-sec",
        type=float,
        default=0.0,
        metavar="SEC",
        help="If > 0, remap new tracker IDs to an existing canonical ID when the "
             "body-color histogram matches a recently seen person within this window "
             "(e.g. 28800 = 8 h). Use with --appearance-reid-corr-min. "
             "Weak ReID — similar outfits can merge wrongly.",
    )
    ap.add_argument(
        "--appearance-reid-corr-min",
        type=float,
        default=APPEARANCE_REID_CORR_DEFAULT,
        help="Correlation threshold for --appearance-reid-sec gallery matching (default: %(default)s).",
    )
    ap.add_argument(
        "--ghost-merge-sec",
        type=float,
        default=None,
        metavar="SEC",
        help="Remember each lost track's last foot position for this many seconds "
             "(uses source FPS to convert to frames). If set, overrides "
             "--ghost-merge-frames. Example: 120 to allow re-merge after ~2 min away.",
    )
    ap.add_argument(
        "--ghost-merge-frames",
        type=int,
        default=None,
        metavar="N",
        help=f"Max frames to keep a lost track for spatial re-ID (default: {GHOST_FRAMES} "
             f"from code if --ghost-merge-sec is not set).",
    )
    ap.add_argument(
        "--ghost-merge-px",
        type=float,
        default=None,
        metavar="PX",
        help=f"New detection foot must be within this pixel distance of the lost foot "
             f"to reuse the old id (default: {GHOST_DIST:g} from code).",
    )
    args = ap.parse_args()
    cooldown = args.same_track_cooldown_sec
    if cooldown is None:
        cooldown = COUNT_COOLDOWN_SEC
    main(
        args.source,
        args.model,
        args.out_dir,
        not args.no_video,
        cooldown,
        args.appearance_dedupe_sec,
        args.appearance_corr_min,
        args.ghost_merge_sec,
        args.ghost_merge_frames,
        args.ghost_merge_px,
        args.appearance_reid_sec,
        args.appearance_reid_corr_min,
        args.device,
    )
