"""
Frames -> landmark arrays. The SAME code is used to build the training set and
inside the live app/demo, so there is one implementation of:
  * running MediaPipe on the FULL-RESOLUTION frame (never on a thumbnail)
  * assigning detected hands to the person's left/right slot geometrically
  * converting coordinates to image-height units (aspect-ratio safe)
  * resampling to the fixed FPS time base using real timestamps

Uses the MediaPipe Tasks API (Pose + Hand + Face landmarkers), which exists in
all current mediapipe releases. Model files (download once):
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
"""
import numpy as np

from . import contract as C


# --------------------------------------------------------------------------
# Packing detections into the contract layout (pure numpy, unit-tested)
# --------------------------------------------------------------------------
def pack_frame(width, height, pose=None, hands=(), face=None):
    """
    pose : list of 33 (x, y, z) normalized MediaPipe pose landmarks, or None
    hands: list of (landmarks[21 x (x,y,z)], handedness_label or None)
    face : list of 478 (x, y, z) normalized face landmarks, or None
    Returns float32 [NUM_LANDMARKS, 3] in image-height units, zeros = missing.
    """
    out = np.zeros((C.NUM_LANDMARKS, 3), np.float32)
    sx = width / height  # x_norm * W / H

    def conv(pts):
        a = np.asarray(pts, np.float32).reshape(-1, 3).copy()
        a[:, 0] *= sx
        a[:, 2] *= sx  # MediaPipe z is scaled like x
        return a

    pose_wrists = None
    if pose is not None:
        p = conv(pose)
        out[C.POSE_START:C.POSE_START + C.N_POSE] = p[C.POSE_IDX]
        pose_wrists = (p[15, :2], p[16, :2])  # person's left, right wrist

    slots = assign_hands([conv(h) for h, _ in hands], [lab for _, lab in hands], pose_wrists)
    for hand, slot in slots:
        start = C.LHAND_START if slot == "left" else C.RHAND_START
        out[start:start + C.N_HAND] = hand

    if face is not None:
        f = conv(face)
        out[C.FACE_START:C.FACE_START + C.N_FACE] = f[C.FACE_IDX]

    return out


def assign_hands(hands, labels, pose_wrists):
    """Assign each detected hand to the person's 'left'/'right' slot.
    Primary rule: nearest pose wrist (geometric, consistent with the pose labels).
    Fallback (no pose): MediaPipe handedness, which assumes a mirrored (selfie)
    image, so for an unmirrored camera frame its 'Left' is the person's right."""
    if not hands:
        return []
    if pose_wrists is not None:
        lw, rw = pose_wrists
        cost = np.array([[np.linalg.norm(h[0, :2] - lw), np.linalg.norm(h[0, :2] - rw)] for h in hands])
        if len(hands) == 1:
            return [(hands[0], "left" if cost[0, 0] <= cost[0, 1] else "right")]
        # two (or more) hands: best one-to-one assignment of the first two
        a = cost[0, 0] + cost[1, 1]
        b = cost[0, 1] + cost[1, 0]
        return [(hands[0], "left"), (hands[1], "right")] if a <= b else [(hands[0], "right"), (hands[1], "left")]
    out = []
    for h, lab in zip(hands[:2], labels[:2]):
        out.append((h, "right" if (lab or "").lower() == "left" else "left"))
    if len(out) == 2 and out[0][1] == out[1][1]:  # both labelled the same: split by x
        (h0, _), (h1, _) = out
        # unmirrored frame: person's right hand has the smaller x
        out = [(h0, "right"), (h1, "left")] if h0[0, 0] < h1[0, 0] else [(h0, "left"), (h1, "right")]
    return out


class HolisticExtractor:
    """MediaPipe Tasks wrapper. Call `process(rgb_frame, timestamp_ms)` per frame,
    in VIDEO mode, for both offline extraction and the live demo."""

    def __init__(self, pose_model, hand_model, face_model, use_face=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        VIDEO = vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_model), running_mode=VIDEO,
            num_poses=1, min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_model), running_mode=VIDEO,
            num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4))
        self.face = None
        if use_face:
            self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=face_model), running_mode=VIDEO,
                num_faces=1, min_face_detection_confidence=0.5))
        self._last_ts = -1

    def process(self, rgb, timestamp_ms):
        """rgb: HxWx3 uint8 in RGB order (convert from OpenCV BGR first!)."""
        ts = int(max(timestamp_ms, self._last_ts + 1))  # MediaPipe needs strictly increasing ts
        self._last_ts = ts
        h, w = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        pr = self.pose.detect_for_video(img, ts)
        hr = self.hands.detect_for_video(img, ts)
        fr = self.face.detect_for_video(img, ts) if self.face else None
        pose = [(l.x, l.y, l.z) for l in pr.pose_landmarks[0]] if pr.pose_landmarks else None
        hands = []
        for i, lms in enumerate(hr.hand_landmarks):
            lab = hr.handedness[i][0].category_name if hr.handedness else None
            hands.append(([(l.x, l.y, l.z) for l in lms], lab))
        face = [(l.x, l.y, l.z) for l in fr.face_landmarks[0]] if (fr and fr.face_landmarks) else None
        return pack_frame(w, h, pose, hands, face)

    def close(self):
        for t in (self.pose, self.hands, self.face):
            if t is not None:
                t.close()


# --------------------------------------------------------------------------
# Fixed-rate resampling (shared by dataset building, augmentation and the app)
# --------------------------------------------------------------------------
class StreamResampler:
    """Push (time_s, frame[L,3]) as they arrive; get frames on a fixed FPS grid.
    Rule per landmark: both neighbours present -> linear interpolation,
    otherwise the temporally nearer neighbour (which may be missing = zeros)."""

    def __init__(self, fps=C.FPS):
        self.dt = 1.0 / fps
        self.t0 = None
        self.k = 0
        self.prev = None

    def push(self, t, frame):
        frame = np.asarray(frame, np.float32)
        out = []
        if self.t0 is None:
            self.t0, self.prev = t, (t, frame)
        tp, fp = self.prev
        while True:
            tk = self.t0 + self.k * self.dt
            if tk > t + 1e-9:
                break
            if t - tp < 1e-9:
                out.append(frame.copy())
            else:
                a = (tk - tp) / (t - tp)
                pa = np.abs(fp).sum(-1) > 0
                pb = np.abs(frame).sum(-1) > 0
                both = (pa & pb)[:, None]
                nearest = fp if a < 0.5 else frame
                out.append(np.where(both, fp + a * (frame - fp), nearest).astype(np.float32))
            self.k += 1
        self.prev = (t, frame)
        return out


def resample(times_s, frames, fps=C.FPS):
    """Batch version: exactly what the streaming app produces for the same input."""
    rs = StreamResampler(fps)
    out = []
    for t, f in zip(times_s, frames):
        out.extend(rs.push(float(t), f))
    if not out:
        return np.zeros((0, C.NUM_LANDMARKS, 3), np.float32)
    return np.stack(out).astype(np.float32)
