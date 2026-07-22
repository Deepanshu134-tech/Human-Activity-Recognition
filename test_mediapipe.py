"""Test script to check MediaPipe import."""
import sys
import traceback

try:
    import mediapipe
    print(f"mediapipe version: {mediapipe.__version__}")
    print("Basic import OK")
except Exception as e:
    print(f"ERROR basic import: {e}")
    traceback.print_exc()

try:
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        PoseLandmarksConnections,
        RunningMode,
    )
    from mediapipe.tasks.python.vision.core.image import Image
    from mediapipe.tasks.python.core import BaseOptions
    print("All MediaPipe Tasks API imports OK")
except Exception as e:
    print(f"ERROR Tasks API import: {e}")
    traceback.print_exc()

