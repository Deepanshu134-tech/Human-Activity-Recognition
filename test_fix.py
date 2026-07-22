import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing pose_utils imports...")
from utils.pose_utils import PoseExtractor
print("Import successful!")

print("Creating PoseExtractor...")
pe = PoseExtractor()
print(f"Image type: {type(pe.Image).__name__}")
print(f"SRGB value: {pe.Image.SRGB}")
print(f"Landmarker ready: {pe.pose_landmarker is not None}")

# Test with a blank image
import numpy as np
import cv2

img = np.zeros((480, 640, 3), dtype=np.uint8)
img[:] = (100, 100, 100)  # gray

print("Testing extract_landmarks...")
landmarks = pe.extract_landmarks_normalized(img)
print(f"Landmarks: {landmarks}")
print("Test passed!" if landmarks is None else "Pose detected! (unlikely on blank image)")

print("\n=== ALL CHECKS PASSED ===")
