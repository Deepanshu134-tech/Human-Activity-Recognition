import sys
import traceback
import os

out = []

try:
    import mediapipe
    out.append(f"mediapipe version: {mediapipe.__version__}")
    out.append("Basic import OK")
except Exception as e:
    out.append(f"ERROR basic import: {e}")

try:
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    out.append("PoseLandmarker, PoseLandmarkerOptions, RunningMode OK")
except Exception as e:
    out.append(f"ERROR: {e}")

try:
    from mediapipe.tasks.python.vision.core.image import Image
    out.append("Image import OK")
except Exception as e:
    out.append(f"Image ERROR: {e}")

try:
    # Try alternative import path
    from mediapipe.tasks.python.core import BaseOptions
    out.append("BaseOptions OK")
except Exception as e:
    out.append(f"BaseOptions ERROR: {e}")

try:
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarksConnections
    out.append("PoseLandmarksConnections OK (pose_landmarker)")
except Exception as e:
    out.append(f"PoseLandmarksConnections ERROR: {e}")

# Check what's available in vision module
try:
    import mediapipe.tasks.python.vision as vision_module
    out.append(f"vision dir: {[x for x in dir(vision_module) if not x.startswith('_')]}")
except Exception as e:
    out.append(f"vision module ERROR: {e}")

result = "\n".join(out)
print(result)
with open(os.path.join(os.path.dirname(__file__), "mp_test_result.txt"), "w") as f:
    f.write(result)

