import os
import sys

out = []
# Find Image and BaseOptions
import mediapipe
out.append(f"mp dir: {mediapipe.__file__}")

# Search for Image class
import inspect

# Check vision submodules
try:
    from mediapipe.tasks.python.vision import pose_landmarker
    out.append(f"pose_landmarker has Image: {'Image' in dir(pose_landmarker)}")
except: pass

try:
    import mediapipe.tasks.python.vision.image_utils as iu
    out.append(f"image_utils dir: {[x for x in dir(iu) if not x.startswith('_')]}")
except Exception as e:
    out.append(f"image_utils ERROR: {e}")

# Check what's in the core module
try:
    import mediapipe.tasks.python.core as core
    out.append(f"core dir: {[x for x in dir(core) if not x.startswith('_')]}")
except Exception as e:
    out.append(f"core module ERROR: {e}")

# Check what's in mediapipe.tasks.python
try:
    import mediapipe.tasks.python as mp_tasks_py
    out.append(f"mp_tasks_py dir: {[x for x in dir(mp_tasks_py) if not x.startswith('_')]}")
except Exception as e:
    out.append(f"mp_tasks_py ERROR: {e}")

# Check what's in vision directly
try:
    from mediapipe.tasks import python as _py
    out.append(f"_py dir: {[x for x in dir(_py) if not x.startswith('_')]}")
    import mediapipe.tasks.python.vision as vis
    out.append(f"vis dir: {[x for x in dir(vis) if not x.startswith('_')]}")
    # List submodules of vision
    p = os.path.dirname(vis.__file__)
    out.append(f"vision files: {[f for f in os.listdir(p) if f.endswith('.py')]}")
except Exception as e:
    out.append(f"vision module ERROR: {e}")

result = "\n".join(out)
print(result)
with open(os.path.join(os.path.dirname(__file__), "mp_test_result2.txt"), "w") as f:
    f.write(result)
