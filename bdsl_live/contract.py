"""
The input contract shared by training, export and every app.

Everything that turns camera frames into model input is defined here once.
The extractor, the dataset builder, the augmentations, the featurizer (which
lives *inside* the exported model) and the live decoder all import these
constants, so the app and the training code cannot drift apart.

Landmark array, one per frame:  float32 [L, 3]
  - x, y  in units of the IMAGE HEIGHT (x_px / H, y_px / H). This removes the
          aspect-ratio distortion of MediaPipe's normalized coordinates, so a
          portrait phone and a landscape training video give the same shapes.
  - z     MediaPipe's relative depth, converted to the same unit.
  - A landmark that was not detected is all zeros (0, 0, 0).
Frames are resampled to a fixed rate FPS using their timestamps, so camera
frame rate does not change how fast a sign looks to the model.
"""
import json

FPS = 15            # internal time base (frames per second)
WINDOW = 60         # max frames the model sees at once (4 s)
NUM_COORDS = 3

# ---- MediaPipe Pose (33-point) indices we keep; person's own left/right ----
POSE = {
    "nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13,
    "r_elbow": 14, "l_wrist": 15, "r_wrist": 16,
}
POSE_IDX = list(POSE.values())
POSE_MIRROR = {0: 0, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}

# ---- MediaPipe Face mesh (478-point) indices: symmetric pairs + midline ----
FACE_MID = [0, 17, 13, 14, 1, 152, 10]  # lips top/bottom outer+inner, nose tip, chin, forehead
FACE_PAIRS = [
    (61, 291), (146, 375), (91, 321), (181, 405), (84, 314), (37, 267),
    (39, 269), (40, 270), (185, 409),                       # outer lips
    (78, 308), (88, 318), (87, 317), (82, 312),             # inner lips
    (70, 300), (63, 293), (105, 334), (66, 296), (107, 336),  # eyebrows
    (33, 263), (133, 362), (159, 386), (145, 374),          # eyes
    (234, 454),                                             # cheeks
]
FACE_IDX = FACE_MID + [a for a, _ in FACE_PAIRS] + [b for _, b in FACE_PAIRS]

N_POSE, N_HAND, N_FACE = len(POSE_IDX), 21, len(FACE_IDX)
# Slot layout of the [L, 3] array
POSE_START = 0
LHAND_START = N_POSE
RHAND_START = LHAND_START + N_HAND
FACE_START = RHAND_START + N_HAND
NUM_LANDMARKS = FACE_START + N_FACE  # 102

# Named slots used by the featurizer
S_NOSE = POSE_START + 0
S_LSH, S_RSH = POSE_START + 1, POSE_START + 2
F_SLOT = {idx: FACE_START + i for i, idx in enumerate(FACE_IDX)}
S_MOUTH = F_SLOT[13]
S_CHIN = F_SLOT[152]
S_FOREHEAD = F_SLOT[10]
S_FNOSE = F_SLOT[1]
# 234 = cheek on the image-left side (person's right), 454 = image-right side
S_CHEEK_A, S_CHEEK_B = F_SLOT[234], F_SLOT[454]
S_BROW_A, S_BROW_B = F_SLOT[105], F_SLOT[334]
S_EYE_A, S_EYE_B = F_SLOT[159], F_SLOT[386]
S_LIP_IN_TOP, S_LIP_IN_BOT = F_SLOT[13], F_SLOT[14]

# Hand landmark indices (MediaPipe hand model)
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 8, 9, 12
FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
           [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
PALM = [0, 5, 9, 13, 17]
HAND_KEY = [0, 4, 8, 12, 16, 20]   # wrist + fingertips (for velocity)


def mirror_permutation():
    """Slot permutation for a left/right mirror: swaps hands, pose sides, face sides."""
    perm = list(range(NUM_LANDMARKS))
    for i, idx in enumerate(POSE_IDX):
        perm[POSE_START + i] = POSE_START + POSE_IDX.index(POSE_MIRROR[idx])
    for j in range(N_HAND):
        perm[LHAND_START + j] = RHAND_START + j
        perm[RHAND_START + j] = LHAND_START + j
    face_mirror = {m: m for m in FACE_MID}
    for a, b in FACE_PAIRS:
        face_mirror[a], face_mirror[b] = b, a
    for i, idx in enumerate(FACE_IDX):
        perm[FACE_START + i] = FACE_START + FACE_IDX.index(face_mirror[idx])
    return perm


MIRROR_PERM = mirror_permutation()


def to_json(classes, extra=None):
    d = {
        "fps": FPS, "window": WINDOW, "num_landmarks": NUM_LANDMARKS,
        "coords": "x_px/H, y_px/H, z*W/H ; missing landmark = 0,0,0 ; do NOT mirror frames",
        "layout": {
            "pose": {"start": POSE_START, "mediapipe_pose_indices": POSE_IDX},
            "left_hand": {"start": LHAND_START, "count": N_HAND},
            "right_hand": {"start": RHAND_START, "count": N_HAND},
            "face": {"start": FACE_START, "mediapipe_face_indices": FACE_IDX},
        },
        "classes": classes,
    }
    if extra:
        d.update(extra)
    return json.dumps(d, indent=2, ensure_ascii=False)
