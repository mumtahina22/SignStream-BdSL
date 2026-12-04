"""Download the three MediaPipe model files into mp_models/ (run once)."""
import os
import urllib.request

BASE = "https://storage.googleapis.com/mediapipe-models/"
FILES = {
    "pose_landmarker_full.task": "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "hand_landmarker.task": "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mp_models")
os.makedirs(out, exist_ok=True)
for name, path in FILES.items():
    dst = os.path.join(out, name)
    if not os.path.exists(dst) or os.path.getsize(dst) < 1_000_000:
        print("downloading", name)
        urllib.request.urlretrieve(BASE + path, dst)
    print(f"ok  {name}  {os.path.getsize(dst) / 1e6:.1f} MB")
print("models are in", out)
