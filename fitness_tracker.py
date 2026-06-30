import cv2 
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import time
from collections import deque

# ═══════════════════════════════════════════════════════════════════════════════
#  USER CONFIGURATION — Edit ONLY this section
# ═══════════════════════════════════════════════════════════════════════════════

# ── Source ────────────────────────────────────────────────────────────────────
SOURCE          = 0                                    # 0 = live webcam | "path/to/your/video.mp4"

# ── Models ────────────────────────────────────────────────────────────────────
USE_YOLO        = True                # True | False
USE_MEDIAPIPE   = False               # True | False
YOLO_MODEL      = "yolo26n-pose.pt"  # "yolov8n-pose.pt" | "yolov8s-pose.pt" | "yolov8m-pose.pt"
YOLO_CONF       = 0.5                 # YOLO keypoint confidence threshold (0.0 – 1.0)
MP_DETECT_CONF  = 0.5                 # MediaPipe detection confidence  (0.0 – 1.0)
MP_TRACK_CONF   = 0.5                 # MediaPipe tracking confidence   (0.0 – 1.0)
MP_COMPLEXITY   = 1                   # MediaPipe model complexity: 0=lite, 1=full, 2=heavy

# ── Frame & Display ───────────────────────────────────────────────────────────
FRAME_W         = 720                 # Output frame width  (pixels)
FRAME_H         = 1020                # Output frame height (pixels)
DISPLAY_TITLE   = "Fitness Tracker"   # Window title

# ── Recording ─────────────────────────────────────────────────────────────────
SAVE_OUTPUT     = True                # True = save to MP4 | False = don't save
OUTPUT_PATH     = "output_workout.mp4"# Output file path
OUTPUT_FPS      = 30                  # Frames per second for saved video

# ── Angle Smoothing ───────────────────────────────────────────────────────────
SMOOTH_WINDOW   = 6                   # Rolling average window (frames). Higher = smoother but laggier

# ── Multi-Person ──────────────────────────────────────────────────────────────
MAX_PERSONS     = 5                   # Max simultaneous people to track (1–5)

# ── Starting Workout ──────────────────────────────────────────────────────────
# 0=Deadlift  1=Romanian Deadlift  2=Squat  3=Bicep Curl  4=Shoulder Press
# 5=Lateral Raise  6=Lunge  7=Push-Up  8=Hip Thrust
DEFAULT_WORKOUT = 0

# ── Rep Counter Colours (BGR) ─────────────────────────────────────────────────
COLOR_GOOD      = (0,   210,  80)     # Joint angle is within good range
COLOR_WARN      = (0,   190, 255)     # Joint angle is borderline
COLOR_BAD       = (0,    50, 230)     # Joint angle is outside good range
COLOR_STAGE_UP  = (0,   200,  80)     # Stage badge when "up"
COLOR_STAGE_DN  = (0,   100, 220)     # Stage badge when "down"
COLOR_REP_FLASH = (0,   255, 120)     # Panel flash colour on each new rep

# ── Skeleton & Keypoint Colours (YOLO, BGR) ───────────────────────────────────
COLOR_KP_FACE   = (255,  80,  80)     # Face keypoints
COLOR_KP_ARMS   = ( 80, 255,  80)     # Arm keypoints
COLOR_KP_LEGS   = ( 80,  80, 255)     # Leg keypoints

# ── Per-person skeleton colours (BGR) ────────────────────────────────────────
PERSON_COLORS   = [
    (0,   200, 255),                  # Person 1 — cyan
    (0,   255, 120),                  # Person 2 — green
    (255, 180,   0),                  # Person 3 — orange
    (180,   0, 255),                  # Person 4 — purple
    (0,   120, 255),                  # Person 5 — blue
]

# ── MediaPipe Drawing Colours (BGR) ───────────────────────────────────────────
MP_POSE_LM_COLOR = (245, 117,  66)
MP_POSE_CN_COLOR = (245,  66, 230)
MP_HAND_LM_COLOR = (  0, 255,   0)
MP_HAND_CN_COLOR = (  0, 128,   0)
MP_FACE_LM_COLOR = (255, 224, 189)
MP_FACE_CN_COLOR = (200, 180, 150)

# ── Analytics Panel ───────────────────────────────────────────────────────────
PANEL_W         = 230                 # Width of right-side analytics panel (pixels)
PANEL_ALPHA     = 0.10                # Panel background opacity (0.0–1.0)
SPARKLINE_H     = 40                  # Height of angle trace sparkline (pixels)

# ── Workout Thresholds ────────────────────────────────────────────────────────
#    DOWN  : angle that triggers the "down" phase
#    UP    : angle that triggers the "up"   phase
#    HYST  : dead-band degrees — prevents jitter flips (larger = more stable)
#    direction "decrease" — angle goes LOW  then HIGH (deadlift, squat, lunge, push-up)
#    direction "increase" — angle goes HIGH then LOW  (curl, press, hip thrust)

DEADLIFT_DOWN   = 145 ; DEADLIFT_UP   = 150 ; DEADLIFT_HYST   = 6
RDL_DOWN        = 158 ; RDL_UP        = 165 ; RDL_HYST        = 5
SQUAT_DOWN      = 110 ; SQUAT_UP      = 155 ; SQUAT_HYST      = 8
CURL_DOWN       = 80  ; CURL_UP       = 50  ; CURL_HYST       = 6
PRESS_DOWN      = 100 ; PRESS_UP      = 60  ; PRESS_HYST      = 8
LATERAL_DOWN    = 155 ; LATERAL_UP    = 100 ; LATERAL_HYST    = 8
LUNGE_DOWN      = 105 ; LUNGE_UP      = 155 ; LUNGE_HYST      = 8
PUSHUP_DOWN     = 100 ; PUSHUP_UP     = 150 ; PUSHUP_HYST     = 8
HIPTHRUST_DOWN  = 130 ; HIPTHRUST_UP  = 80  ; HIPTHRUST_HYST  = 8

# ═══════════════════════════════════════════════════════════════════════════════
#  END OF USER CONFIGURATION — Do not edit below unless you know what you're doing
# ═══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────
# Workout Definitions
# ─────────────────────────────────────────────────────────────────
WORKOUTS = {
    "Deadlift": {
        "desc"       : "Hip hinge — back flat, drive heels",
        "joint_keys" : ["l_hip", "r_hip"],
        "direction"  : "decrease",
        "down_thresh": DEADLIFT_DOWN,
        "up_thresh"  : DEADLIFT_UP,
        "hysteresis" : DEADLIFT_HYST,
        "good_range" : (60, 180),
        "yolo_joints": {
            "l_hip":   (5,11,13), "r_hip":   (6,12,14),
            "l_knee":  (11,13,15),"r_knee":  (12,14,16),
            "l_elbow": (5,7,9),   "r_elbow": (6,8,10),
        },
        "tips": {
            "down": "Keep back FLAT — hinge at hips",
            "up"  : "Drive heels into the floor",
            "mid" : "Brace your core throughout",
        },
    },
    "Romanian Deadlift": {
        "desc"       : "Controlled hip hinge — slight knee bend",
        "joint_keys" : ["l_hip", "r_hip"],
        "direction"  : "decrease",
        "down_thresh": RDL_DOWN,
        "up_thresh"  : RDL_UP,
        "hysteresis" : RDL_HYST,
        "good_range" : (70, 180),
        "yolo_joints": {
            "l_hip":  (5,11,13), "r_hip":  (6,12,14),
            "l_knee": (11,13,15),"r_knee": (12,14,16),
        },
        "tips": {
            "down": "Push hips BACK — feel hamstrings stretch",
            "up"  : "Squeeze glutes at top",
            "mid" : "Slight bend in knees — keep bar close",
        },
    },
    "Squat": {
        "desc"       : "Knee bend — chest up, knees over toes",
        "joint_keys" : ["l_knee", "r_knee"],
        "direction"  : "decrease",
        "down_thresh": SQUAT_DOWN,
        "up_thresh"  : SQUAT_UP,
        "hysteresis" : SQUAT_HYST,
        "good_range" : (70, 180),
        "yolo_joints": {
            "l_hip":  (5,11,13), "r_hip":  (6,12,14),
            "l_knee": (11,13,15),"r_knee": (12,14,16),
        },
        "tips": {
            "down": "Knees over toes — depth is key",
            "up"  : "Drive through heels",
            "mid" : "Keep chest UP and core tight",
        },
    },
    "Bicep Curl": {
        "desc"       : "Elbow flexion — control the negative",
        "joint_keys" : ["l_elbow", "r_elbow"],
        "direction"  : "increase",
        "down_thresh": CURL_DOWN,
        "up_thresh"  : CURL_UP,
        "hysteresis" : CURL_HYST,
        "good_range" : (30, 160),
        "yolo_joints": {
            "l_elbow": (5,7,9), "r_elbow": (6,8,10),
        },
        "tips": {
            "down": "Full extension — don't swing",
            "up"  : "Squeeze bicep at top",
            "mid" : "Keep elbows pinned to sides",
        },
    },
    "Shoulder Press": {
        "desc"       : "Overhead press — full lockout",
        "joint_keys" : ["l_elbow", "r_elbow"],
        "direction"  : "increase",
        "down_thresh": PRESS_DOWN,
        "up_thresh"  : PRESS_UP,
        "hysteresis" : PRESS_HYST,
        "good_range" : (30, 180),
        "yolo_joints": {
            "l_elbow": (5,7,9), "r_elbow": (6,8,10),
        },
        "tips": {
            "down": "Elbows at 90° — brace core",
            "up"  : "Full lockout overhead",
            "mid" : "Don't arch lower back",
        },
    },
    "Lateral Raise": {
        "desc"       : "Shoulder abduction — slight elbow bend",
        "joint_keys" : ["l_elbow", "r_elbow"],
        "direction"  : "increase",
        "down_thresh": LATERAL_DOWN,
        "up_thresh"  : LATERAL_UP,
        "hysteresis" : LATERAL_HYST,
        "good_range" : (80, 180),
        "yolo_joints": {
            "l_elbow": (5,7,9), "r_elbow": (6,8,10),
        },
        "tips": {
            "down": "Arms down — control descent",
            "up"  : "Raise to shoulder height",
            "mid" : "Lead with elbows not wrists",
        },
    },
    "Lunge": {
        "desc"       : "Step lunge — knee over ankle",
        "joint_keys" : ["l_knee", "r_knee"],
        "direction"  : "decrease",
        "down_thresh": LUNGE_DOWN,
        "up_thresh"  : LUNGE_UP,
        "hysteresis" : LUNGE_HYST,
        "good_range" : (70, 180),
        "yolo_joints": {
            "l_hip":  (5,11,13), "r_hip":  (6,12,14),
            "l_knee": (11,13,15),"r_knee": (12,14,16),
        },
        "tips": {
            "down": "Back knee hovers — torso upright",
            "up"  : "Push off front heel",
            "mid" : "Front knee tracks over ankle",
        },
    },
    "Push-Up": {
        "desc"       : "Chest to floor — full lockout",
        "joint_keys" : ["l_elbow", "r_elbow"],
        "direction"  : "decrease",
        "down_thresh": PUSHUP_DOWN,
        "up_thresh"  : PUSHUP_UP,
        "hysteresis" : PUSHUP_HYST,
        "good_range" : (60, 180),
        "yolo_joints": {
            "l_elbow": (5,7,9),   "r_elbow": (6,8,10),
            "l_hip":   (5,11,13), "r_hip":   (6,12,14),
        },
        "tips": {
            "down": "Chest near floor — elbows 45°",
            "up"  : "Full arm extension",
            "mid" : "Keep hips level — no sagging",
        },
    },
    "Hip Thrust": {
        "desc"       : "Glute bridge — full hip extension",
        "joint_keys" : ["l_hip", "r_hip"],
        "direction"  : "increase",
        "down_thresh": HIPTHRUST_DOWN,
        "up_thresh"  : HIPTHRUST_UP,
        "hysteresis" : HIPTHRUST_HYST,
        "good_range" : (60, 180),
        "yolo_joints": {
            "l_hip":  (5,11,13), "r_hip":  (6,12,14),
            "l_knee": (11,13,15),"r_knee": (12,14,16),
        },
        "tips": {
            "down": "Hips drop fully — reset",
            "up"  : "Squeeze glutes at top",
            "mid" : "Drive through heels",
        },
    },
}

WORKOUT_NAMES       = list(WORKOUTS.keys())
current_workout_idx = DEFAULT_WORKOUT


# ─────────────────────────────────────────────────────────────────
# YOLO + MediaPipe Init
# ─────────────────────────────────────────────────────────────────
yolo_model = YOLO(YOLO_MODEL) if USE_YOLO else None

YOLO_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic       = mp.solutions.holistic

pose_landmark_spec   = mp_drawing.DrawingSpec(color=MP_POSE_LM_COLOR, thickness=2, circle_radius=2)
pose_connection_spec = mp_drawing.DrawingSpec(color=MP_POSE_CN_COLOR, thickness=2, circle_radius=2)
hand_landmark_spec   = mp_drawing.DrawingSpec(color=MP_HAND_LM_COLOR, thickness=2, circle_radius=3)
hand_connection_spec = mp_drawing.DrawingSpec(color=MP_HAND_CN_COLOR, thickness=2, circle_radius=2)
face_landmark_spec   = mp_drawing.DrawingSpec(color=MP_FACE_LM_COLOR, thickness=1, circle_radius=1)
face_connection_spec = mp_drawing.DrawingSpec(color=MP_FACE_CN_COLOR, thickness=1, circle_radius=1)

PANEL_X = FRAME_W - PANEL_W - 8


# ─────────────────────────────────────────────────────────────────
# Math Helpers
# ─────────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a  = np.array(a, dtype=float)
    b  = np.array(b, dtype=float)
    c  = np.array(c, dtype=float)
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return round(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), 1)

def get_landmark(landmarks, name, side="LEFT"):
    lm = landmarks[mp_holistic.PoseLandmark[f"{side}_{name}"].value]
    return [lm.x, lm.y]

def to_pixel(point, w=FRAME_W, h=FRAME_H):
    return tuple(np.multiply(point, [w, h]).astype(int))


# ─────────────────────────────────────────────────────────────────
# Fitness Tracker — per-person hysteresis state machine
# ─────────────────────────────────────────────────────────────────
class FitnessTracker:
    def __init__(self):
        self.reps          = 0
        self.stage         = None          # "up" | "down"
        self.last_rep_time = time.time()
        self.rep_times     = []
        self.angle_history = deque(maxlen=90)
        self.start_time    = time.time()
        self.smooth_buf    = {}
        self.flash_timer   = 0
        self.flash_color   = COLOR_REP_FLASH

    def smooth_angle(self, key, value, window=SMOOTH_WINDOW):
        if key not in self.smooth_buf:
            self.smooth_buf[key] = deque(maxlen=window)
        self.smooth_buf[key].append(value)
        return round(float(np.mean(self.smooth_buf[key])), 1)

    def reset(self):
        self.__init__()

    def update(self, avg_angle, workout_cfg):
        """
        Hysteresis state machine.
        'decrease': angle goes LOW (down) then HIGH (up) → rep on up transition
        'increase': angle goes HIGH (up/contracted) then LOW (down/extended) → rep on up transition
        """
        direction   = workout_cfg["direction"]
        down_thresh = workout_cfg["down_thresh"]
        up_thresh   = workout_cfg["up_thresh"]
        hyst        = workout_cfg.get("hysteresis", 6)
        self.angle_history.append(avg_angle)

        if direction == "decrease":
            if avg_angle < (down_thresh - hyst):
                new_stage = "down"
            elif avg_angle > (up_thresh + hyst):
                new_stage = "up"
            else:
                new_stage = self.stage       # inside dead-band — hold current
        else:  # "increase"
            if avg_angle < (up_thresh - hyst):
                new_stage = "down"           # arm extended / hips low
            elif avg_angle > (down_thresh - hyst):
                new_stage = "up"             # arm contracted / hips high
            else:
                new_stage = self.stage

        if new_stage != self.stage and new_stage is not None:
            if new_stage == "up" and self.stage == "down":
                self._register_rep()
            self.stage = new_stage

    def _register_rep(self):
        now = time.time()
        self.rep_times.append(now - self.last_rep_time)
        self.last_rep_time = now
        self.reps         += 1
        self.flash_timer   = 20
        self.flash_color   = COLOR_REP_FLASH

    @property
    def avg_rep_time(self):
        if not self.rep_times:
            return 0.0
        return round(float(np.mean(self.rep_times[-5:])), 1)

    @property
    def elapsed(self):
        s = int(time.time() - self.start_time)
        return f"{s//60:02d}:{s%60:02d}"


# ─────────────────────────────────────────────────────────────────
# Per-Person Tracker Registry
# ─────────────────────────────────────────────────────────────────
trackers = {i: FitnessTracker() for i in range(MAX_PERSONS)}

# ─────────────────────────────────────────────────────────────────
# Stable ID Manager — matches persons across frames by position
# ─────────────────────────────────────────────────────────────────
class StableIDManager:
    """
    Assigns a permanent ID to each person detected in frame.
    Matches detections to existing IDs using hip-centroid distance.
    If a match is within MAX_DIST pixels → same person, same ID.
    If no match found → new ID assigned.
    """
    MAX_DIST     = 120   # px — max centroid jump to still count as same person
    MAX_MISSING  = 45    # frames a person can disappear before their ID is freed

    def __init__(self):
        self.next_id   = 0
        self.active    = {}   # id → {"centroid": (x,y), "missing": int, "slot": int}
        self._slot_map = {}   # id → tracker slot index (0..MAX_PERSONS-1)
        self._free_slots = list(range(MAX_PERSONS))

    def _centroid(self, pkps):
        """Use midpoint of hips (kp 11 & 12) as the person centroid."""
        lhx, lhy = pkps[11][0], pkps[11][1]
        rhx, rhy = pkps[12][0], pkps[12][1]
        if lhx == 0 and lhy == 0 and rhx == 0 and rhy == 0:
            # fall back to nose
            return pkps[0][0], pkps[0][1]
        if lhx == 0 and lhy == 0:
            return rhx, rhy
        if rhx == 0 and rhy == 0:
            return lhx, lhy
        return (lhx + rhx) / 2, (lhy + rhy) / 2

    def update(self, all_kps):
        """
        all_kps : list of keypoint arrays (one per detected person this frame)
        Returns : list of stable IDs, one per input detection (same order)
        """
        centroids   = [self._centroid(kp) for kp in all_kps]
        assigned_ids = [None] * len(all_kps)
        used_active  = set()

        # ── Match each detection to closest existing active ID ────
        for det_idx, (cx, cy) in enumerate(centroids):
            best_id, best_d = None, self.MAX_DIST
            for pid, info in self.active.items():
                if pid in used_active:
                    continue
                px, py = info["centroid"]
                d = ((cx-px)**2 + (cy-py)**2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_id = pid
            if best_id is not None:
                assigned_ids[det_idx] = best_id
                used_active.add(best_id)
                self.active[best_id]["centroid"] = (cx, cy)
                self.active[best_id]["missing"]  = 0

        # ── New detections that didn't match → new ID ─────────────
        for det_idx, stable_id in enumerate(assigned_ids):
            if stable_id is None:
                if not self._free_slots:
                    continue                  # no tracker slots left
                new_slot = self._free_slots.pop(0)
                new_id   = self.next_id
                self.next_id += 1
                cx, cy = centroids[det_idx]
                self.active[new_id]    = {"centroid":(cx,cy), "missing":0, "slot":new_slot}
                self._slot_map[new_id] = new_slot
                assigned_ids[det_idx]  = new_id

        # ── Age out IDs that have gone missing ────────────────────
        to_remove = []
        for pid in list(self.active):
            if pid not in used_active:
                self.active[pid]["missing"] += 1
                if self.active[pid]["missing"] > self.MAX_MISSING:
                    to_remove.append(pid)
        for pid in to_remove:
            freed_slot = self.active[pid]["slot"]
            self._free_slots.append(freed_slot)
            self._free_slots.sort()
            del self.active[pid]
            del self._slot_map[pid]

        return assigned_ids

    def slot(self, stable_id):
        """Return the tracker slot (0..MAX_PERSONS-1) for a stable ID."""
        return self._slot_map.get(stable_id, 0)

    def label(self, stable_id):
        """Human-readable label, e.g. P1."""
        return f"P{self.slot(stable_id)+1}"


id_manager = StableIDManager()


def get_tracker(stable_id_or_slot):
    """Return the FitnessTracker for a given stable ID or slot index."""
    if isinstance(stable_id_or_slot, int) and stable_id_or_slot < MAX_PERSONS:
        return trackers[stable_id_or_slot]
    return trackers[0]

# ─────────────────────────────────────────────────────────────────
# UI Drawing Helpers
# ─────────────────────────────────────────────────────────────────
def alpha_rect(img, pt1, pt2, color, alpha=PANEL_ALPHA, radius=10):
    ov = img.copy()
    x1, y1, x2, y2 = *pt1, *pt2
    r = radius
    cv2.rectangle(ov, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(ov, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(ov, (cx, cy), r, color, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)


def draw_progress_bar(img, x, y, w, h, value, mn, mx, label="", good_range=None):
    pct  = float(np.clip((value - mn) / (mx - mn + 1e-6), 0, 1))
    fill = int(pct * w)
    cv2.rectangle(img, (x,   y),   (x+w, y+h), (40, 40, 45), -1)
    cv2.rectangle(img, (x,   y),   (x+w, y+h), (80, 80, 90),  1)
    if good_range:
        lo_p = np.clip((good_range[0]-mn)/(mx-mn), 0, 1)
        hi_p = np.clip((good_range[1]-mn)/(mx-mn), 0, 1)
        cv2.rectangle(img,
                      (x+int(lo_p*w), y+1),
                      (x+int(hi_p*w), y+h-1),
                      (0, 55, 0), -1)
    if good_range and good_range[0] <= value <= good_range[1]:
        fc = COLOR_GOOD
    elif good_range and (abs(value-good_range[0])<15 or abs(value-good_range[1])<15):
        fc = COLOR_WARN
    else:
        fc = COLOR_BAD
    if fill > 0:
        cv2.rectangle(img, (x, y+1), (x+fill, y+h-1), fc, -1)
    cv2.line(img, (x+fill, y-2), (x+fill, y+h+2), (255,255,255), 2)
    cv2.putText(img, label,          (x, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1, cv2.LINE_AA)
    cv2.putText(img, f"{value:.0f}", (x+w+4, y+h-1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255,255,255), 1, cv2.LINE_AA)


def draw_angle_on_joint(img, angle, joint_px, good_range=(70,160), offset_x=0):
    lo, hi = good_range
    if lo <= angle <= hi:
        color = COLOR_GOOD
    elif abs(angle-lo) < 15 or abs(angle-hi) < 15:
        color = COLOR_WARN
    else:
        color = COLOR_BAD
    for deg in range(0, int(np.clip(angle, 0, 180)), 4):
        r  = np.radians(deg - 90)
        ax = int(joint_px[0] + 26*np.cos(r))
        ay = int(joint_px[1] + 26*np.sin(r))
        cv2.circle(img, (ax, ay), 2, color, -1, cv2.LINE_AA)
    cv2.putText(img, f"{angle:.0f}",
                (joint_px[0]-16+offset_x, joint_px[1]+5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2, cv2.LINE_AA)


def draw_sparkline(img, x, y, w, h, history, lo_line, hi_line):
    cv2.rectangle(img, (x, y), (x+w, y+h), (22, 22, 32), -1)
    for thresh, tc in [(lo_line,(0,80,210)), (hi_line,(0,180,80))]:
        ty = int(y + h - np.clip(thresh/180, 0, 1)*h)
        cv2.line(img, (x, ty), (x+w, ty), tc, 1)
    pts = list(history)
    if len(pts) > 2:
        spx = [(x + int(i/max(len(pts)-1,1)*w),
                int(y + h - np.clip(v/180,0,1)*h))
               for i, v in enumerate(pts)]
        for i in range(1, len(spx)):
            cv2.line(img, spx[i-1], spx[i], (0,200,255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────
# Analytics Panel  (right sidebar — always reflects Person 1 / P0)
# ─────────────────────────────────────────────────────────────────
def draw_analytics_panel(img, angles, workout_name, workout_cfg, trk: FitnessTracker):
    alpha_rect(img, (PANEL_X-6, 8), (FRAME_W-4, FRAME_H-8), (14, 14, 20))
    yc = 30

    # workout title + description
    cv2.putText(img, workout_name.upper(), (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,220,255), 1, cv2.LINE_AA)
    yc += 16
    cv2.putText(img, workout_cfg["desc"], (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130,130,130), 1, cv2.LINE_AA)
    yc += 14
    cv2.line(img, (PANEL_X-4, yc), (FRAME_W-6, yc), (0,160,180), 1)
    yc += 14

    # big rep number
    rep_col = trk.flash_color if trk.flash_timer > 0 else (0, 255, 120)
    if trk.flash_timer > 0:
        trk.flash_timer -= 1
    cv2.putText(img, "REPS", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150,150,150), 1)
    yc += 16
    cv2.putText(img, str(trk.reps), (PANEL_X, yc+28),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, rep_col, 3, cv2.LINE_AA)
    yc += 46

    # stage badge
    stg     = (trk.stage or "---").upper()
    stg_col = (COLOR_STAGE_UP if trk.stage=="up"
               else COLOR_STAGE_DN if trk.stage=="down"
               else (80,80,80))
    cv2.rectangle(img, (PANEL_X, yc), (PANEL_X+PANEL_W-12, yc+20), stg_col, -1)
    cv2.putText(img, f"STAGE: {stg}", (PANEL_X+5, yc+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,0,0), 2, cv2.LINE_AA)
    yc += 30

    # timer + pace
    cv2.putText(img, f"TIME   {trk.elapsed}", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190,190,190), 1)
    yc += 16
    cv2.putText(img, f"PACE   {trk.avg_rep_time:.1f}s / rep", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190,190,190), 1)
    yc += 20
    cv2.line(img, (PANEL_X-4, yc), (FRAME_W-6, yc), (45,45,55), 1)
    yc += 12

    # joint angle progress bars
    bar_w = PANEL_W - 55
    for label, key, mn, mx, good in [
        ("L.HIP",   "l_hip",   0, 180, workout_cfg["good_range"]),
        ("R.HIP",   "r_hip",   0, 180, workout_cfg["good_range"]),
        ("L.KNEE",  "l_knee",  0, 180, (90, 175)),
        ("R.KNEE",  "r_knee",  0, 180, (90, 175)),
        ("L.ELBOW", "l_elbow", 0, 180, (30, 180)),
        ("R.ELBOW", "r_elbow", 0, 180, (30, 180)),
    ]:
        draw_progress_bar(img, PANEL_X, yc, bar_w, 11,
                          angles.get(key, 0), mn, mx,
                          label=label, good_range=good)
        yc += 28

    yc += 4
    cv2.line(img, (PANEL_X-4, yc), (FRAME_W-6, yc), (45,45,55), 1)
    yc += 10

    # sparkline angle trace
    cv2.putText(img, "ANGLE TRACE", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120,120,120), 1)
    yc += 10
    draw_sparkline(img, PANEL_X, yc, PANEL_W-12, SPARKLINE_H,
                   trk.angle_history,
                   workout_cfg["down_thresh"],
                   workout_cfg["up_thresh"])
    yc += SPARKLINE_H + 8
    cv2.putText(img,
                f"DOWN<{workout_cfg['down_thresh']}  UP>{workout_cfg['up_thresh']}",
                (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0,180,200), 1)
    yc += 16
    cv2.line(img, (PANEL_X-4, yc), (FRAME_W-6, yc), (45,45,55), 1)
    yc += 10

    # form tip
    tips = workout_cfg["tips"]
    if trk.stage   == "down": tip, tc = tips["down"], (0,180,255)
    elif trk.stage == "up":   tip, tc = tips["up"],   (0,200,80)
    else:                     tip, tc = tips["mid"],  (200,180,0)
    words, line, lines = tip.split(), "", []
    for w in words:
        if len(line)+len(w) < 26: line += (" " if line else "") + w
        else: lines.append(line); line = w
    lines.append(line)
    cv2.putText(img, "TIP:", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200,150,0), 1)
    yc += 14
    for ln in lines:
        cv2.putText(img, ln, (PANEL_X, yc),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, tc, 1, cv2.LINE_AA)
        yc += 13
    yc += 6

    # colour legend
    for dc, dt in [(COLOR_GOOD,"Good"),(COLOR_WARN,"Borderline"),(COLOR_BAD,"Bad form")]:
        cv2.circle(img, (PANEL_X+5, yc-3), 4, dc, -1)
        cv2.putText(img, dt, (PANEL_X+14, yc),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (160,160,160), 1)
        yc += 13

    # hotkey hints at bottom of panel
    yc = FRAME_H - 50
    cv2.line(img, (PANEL_X-4, yc), (FRAME_W-6, yc), (45,45,55), 1)
    yc += 10
    cv2.putText(img, "W = Next Workout", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0,180,200), 1)
    yc += 14
    cv2.putText(img, "R = Reset  Q = Quit", (PANEL_X, yc),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160,160,160), 1)


# ─────────────────────────────────────────────────────────────────
# Multi-Person Scoreboard
# ─────────────────────────────────────────────────────────────────
def draw_scoreboard(img, all_angles):
    """Show a small reps-per-person table when 2+ people are in frame."""
    if len(all_angles) < 2:
        return
    sb_x, sb_y = 8, 35
    cv2.rectangle(img,
                  (sb_x-4, sb_y-14),
                  (sb_x+200, sb_y + len(all_angles)*22 + 6),
                  (12,12,18), -1)
    cv2.putText(img, "REPS PER PERSON", (sb_x, sb_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1, cv2.LINE_AA)
    sb_y += 16
    for slot in sorted(all_angles.keys()):
        pt      = trackers[slot]
        p_color = PERSON_COLORS[slot % len(PERSON_COLORS)]
        stg     = (pt.stage or "--")
        cv2.putText(img,
                    f"P{slot+1}: {pt.reps} reps  [{stg}]",
                    (sb_x, sb_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, p_color, 1, cv2.LINE_AA)
        sb_y += 20


# ─────────────────────────────────────────────────────────────────
# YOLO Pose Processing — every detected person
# ─────────────────────────────────────────────────────────────────
def process_yolo_pose(image, yolo_results, workout_cfg):
    """
    Draw skeleton + angle arcs for every detected person with STABLE IDs.
    Person IDs are matched across frames by hip centroid proximity.
    Returns all_angles: {slot_idx: {joint_key: angle_value}}
    """
    all_angles = {}

    for result in yolo_results:
        if result.keypoints is None:
            continue

        kps         = result.keypoints.xy.cpu().numpy()
        confs       = (result.keypoints.conf.cpu().numpy()
                       if result.keypoints.conf is not None else None)
        num_persons = min(len(kps), MAX_PERSONS)

        if num_persons == 0:
            continue

        # ── Get stable IDs for this frame's detections ────────────
        stable_ids = id_manager.update([kps[i] for i in range(num_persons)])

        for det_idx in range(num_persons):
            pkps      = kps[det_idx]
            stable_id = stable_ids[det_idx]
            if stable_id is None:
                continue

            slot      = id_manager.slot(stable_id)
            label     = id_manager.label(stable_id)
            p_tracker = trackers[slot]
            p_color   = PERSON_COLORS[slot % len(PERSON_COLORS)]
            angles    = {}

            # ── skeleton lines ─────────────────────────────────────
            for (i, j) in YOLO_SKELETON:
                if i >= len(pkps) or j >= len(pkps):
                    continue
                x1, y1 = int(pkps[i][0]), int(pkps[i][1])
                x2, y2 = int(pkps[j][0]), int(pkps[j][1])
                if (x1==0 and y1==0) or (x2==0 and y2==0):
                    continue
                cv2.line(image, (x1,y1), (x2,y2), p_color, 2, cv2.LINE_AA)

            # ── keypoints ──────────────────────────────────────────
            for ki, (x, y) in enumerate(pkps):
                x, y = int(x), int(y)
                if x == 0 and y == 0:
                    continue
                c = confs[det_idx][ki] if confs is not None else 1.0
                if c < YOLO_CONF:
                    continue
                dot = (COLOR_KP_FACE if ki < 5
                       else COLOR_KP_ARMS if ki < 11
                       else COLOR_KP_LEGS)
                cv2.circle(image, (x, y), 5, dot,    -1, cv2.LINE_AA)
                cv2.circle(image, (x, y), 7, p_color,  1, cv2.LINE_AA)

            # ── stable ID badge above head ──────────────────────────
            nx, ny = int(pkps[0][0]), int(pkps[0][1])
            if nx > 0 or ny > 0:
                lx, ly      = nx - 16, max(ny - 22, 18)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(image, (lx-4, ly-th-4), (lx+tw+4, ly+4), p_color, -1)
                cv2.putText(image, label, (lx, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2, cv2.LINE_AA)

            # ── joint angles ────────────────────────────────────────
            if len(pkps) >= 17:
                def kp(i): return [pkps[i][0], pkps[i][1]]
                def ok(i): return not (pkps[i][0] == 0 and pkps[i][1] == 0)
                def px(i): return (int(pkps[i][0]), int(pkps[i][1]))

                for key, (a, b, c) in workout_cfg["yolo_joints"].items():
                    if ok(a) and ok(b) and ok(c):
                        raw = calculate_angle(kp(a), kp(b), kp(c))
                        ang = p_tracker.smooth_angle(key, raw, window=SMOOTH_WINDOW)
                        angles[key] = ang
                        draw_angle_on_joint(image, ang, px(b),
                                            workout_cfg["good_range"],
                                            offset_x=slot*18)

                # rep counting keyed to this person's slot tracker
                pv = [angles[k] for k in workout_cfg["joint_keys"] if k in angles]
                if pv:
                    avg = float(np.mean(pv))
                    p_tracker.update(avg, workout_cfg)
                    p_tracker.angle_history.append(avg)

            all_angles[slot] = angles

    return all_angles


# ─────────────────────────────────────────────────────────────────
# Video Source + Writer
# ─────────────────────────────────────────────────────────────────
cap       = cv2.VideoCapture(SOURCE)
is_webcam = SOURCE == 0
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

writer = None
if SAVE_OUTPUT:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, OUTPUT_FPS, (FRAME_W, FRAME_H))
    print(f"📹 Recording → {OUTPUT_PATH}")

frame_count = 0
print(f"▶  Source   : {'Webcam' if is_webcam else SOURCE}")
print(f"▶  Workout  : {WORKOUT_NAMES[current_workout_idx]}")
print(f"▶  Persons  : up to {MAX_PERSONS}")
print(f"▶  Keys     : W=NextWorkout  R=Reset  Q=Quit  Y=ToggleYOLO  M=ToggleMP")


# ─────────────────────────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────────────────────────
with mp_holistic.Holistic(
    min_detection_confidence=MP_DETECT_CONF,
    min_tracking_confidence=MP_TRACK_CONF,
    model_complexity=MP_COMPLEXITY,
    smooth_landmarks=True,
    refine_face_landmarks=True,
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if not is_webcam:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        if is_webcam:
            frame = cv2.flip(frame, 1)

        frame_count += 1
        image      = cv2.resize(frame, (FRAME_W, FRAME_H))
        all_angles = {}

        wname = WORKOUT_NAMES[current_workout_idx]
        wcfg  = WORKOUTS[wname]

        # ── YOLO inference ────────────────────────────────────────
        if USE_YOLO and yolo_model:
            yolo_res   = yolo_model.predict(image, conf=YOLO_CONF, verbose=False)
            all_angles = process_yolo_pose(image, yolo_res, wcfg)

        # ── MediaPipe inference ───────────────────────────────────
        if USE_MEDIAPIPE:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            mpr = holistic.process(rgb)
            rgb.flags.writeable = True

            # face mesh
            if mpr.face_landmarks:
                mp_drawing.draw_landmarks(
                    image, mpr.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                    landmark_drawing_spec=face_landmark_spec,
                    connection_drawing_spec=face_connection_spec)

            # hands
            for hlm in [mpr.right_hand_landmarks, mpr.left_hand_landmarks]:
                if hlm:
                    mp_drawing.draw_landmarks(
                        image, hlm, mp_holistic.HAND_CONNECTIONS,
                        landmark_drawing_spec=hand_landmark_spec,
                        connection_drawing_spec=hand_connection_spec)

            # pose skeleton
            if mpr.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, mpr.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=pose_landmark_spec,
                    connection_drawing_spec=pose_connection_spec)

            # joint angles (MediaPipe always = person 0)
            try:
                lm        = mpr.pose_landmarks.landmark
                mp_angles = {}
                for side in ["LEFT", "RIGHT"]:
                    s  = side.lower()[0]
                    sh = get_landmark(lm, "SHOULDER", side)
                    el = get_landmark(lm, "ELBOW",    side)
                    wr = get_landmark(lm, "WRIST",    side)
                    hp = get_landmark(lm, "HIP",      side)
                    kn = get_landmark(lm, "KNEE",     side)
                    an = get_landmark(lm, "ANKLE",    side)
                    he = get_landmark(lm, "HEEL",     side)

                    ea = calculate_angle(sh, el, wr)
                    ha = calculate_angle(sh, hp, kn)
                    ka = calculate_angle(hp, kn, an)
                    aa = calculate_angle(kn, an, he)

                    mp_angles[f"{s}_elbow"] = ea
                    mp_angles[f"{s}_hip"]   = ha
                    mp_angles[f"{s}_knee"]  = ka

                    draw_angle_on_joint(image, ea, to_pixel(el), (30, 180))
                    draw_angle_on_joint(image, ha, to_pixel(hp), wcfg["good_range"])
                    draw_angle_on_joint(image, ka, to_pixel(kn), (90, 175))
                    draw_angle_on_joint(image, aa, to_pixel(an), (70, 110))

                all_angles[0] = mp_angles
                pv = [mp_angles[k] for k in wcfg["joint_keys"] if k in mp_angles]
                if pv:
                    avg = float(np.mean(pv))
                    get_tracker(0).update(avg, wcfg)
                    get_tracker(0).angle_history.append(avg)

            except (AttributeError, KeyError):
                pass

        # ── Analytics panel (always Person 1 / index 0) ──────────
        draw_analytics_panel(image,
                             all_angles.get(0, {}),
                             wname, wcfg,
                             get_tracker(0))

        # ── Multi-person scoreboard ────────────────────────────────
        draw_scoreboard(image, all_angles)

        # ── Top info bar ──────────────────────────────────────────
        cv2.rectangle(image, (0, 0), (FRAME_W, 26), (8,8,12), -1)
        mode = ("YOLO+MP" if USE_YOLO and USE_MEDIAPIPE
                else "YOLO" if USE_YOLO else "MediaPipe")
        src  = "LIVE" if is_webcam else "VIDEO"
        cv2.putText(image,
                    f"MODE:{mode}  SRC:{src}  FRM:{frame_count}  {wname}",
                    (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,255), 1, cv2.LINE_AA)
        if SAVE_OUTPUT:
            cv2.circle(image, (FRAME_W-16, 13), 6, (0,0,200), -1)
            cv2.putText(image, "REC", (FRAME_W-76, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,200), 1)

        # ── Bottom hint bar ───────────────────────────────────────
        cv2.rectangle(image, (0, FRAME_H-20), (FRAME_W, FRAME_H), (8,8,12), -1)
        cv2.putText(image,
                    "Q=Quit  R=Reset  W=Workout  Y=YOLO  M=MediaPipe  "
                    "GREEN=Good  YELLOW=Warn  RED=Bad",
                    (8, FRAME_H-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (140,140,140), 1, cv2.LINE_AA)

        # ── Write frame ───────────────────────────────────────────
        if writer:
            writer.write(image)

        cv2.imshow(DISPLAY_TITLE, image)

        # ── Key controls ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            for t in trackers.values():
                t.reset()
            print(f"✔ All trackers reset — {wname}")
        elif key == ord('w'):
            current_workout_idx = (current_workout_idx + 1) % len(WORKOUT_NAMES)
            for t in trackers.values():
                t.reset()
            print(f"▶ Workout → {WORKOUT_NAMES[current_workout_idx]}")
        elif key == ord('y'):
            USE_YOLO = not USE_YOLO
            print(f"YOLO → {USE_YOLO}")
        elif key == ord('m'):
            USE_MEDIAPIPE = not USE_MEDIAPIPE
            print(f"MediaPipe → {USE_MEDIAPIPE}")


# ─────────────────────────────────────────────────────────────────
# Cleanup + Summary
# ─────────────────────────────────────────────────────────────────
cap.release()
if writer:
    writer.release()
    print(f"✅ Saved → {OUTPUT_PATH}")
cv2.destroyAllWindows()

print(f"\n── WORKOUT SUMMARY ──────────────────────────────────")
print(f"   Exercise  : {WORKOUT_NAMES[current_workout_idx]}")
for pidx, t in trackers.items():
    if t.reps > 0:
        print(f"   Person {pidx+1}  : {t.reps} reps | "
              f"Pace: {t.avg_rep_time:.1f}s/rep | "
              f"Time: {t.elapsed}")
print(f"─────────────────────────────────────────────────────")