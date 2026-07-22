"""
Pose landmark extraction and feature computation utilities.
Uses MediaPipe Pose (Tasks API) for real-time pose estimation.
Supports MediaPipe 0.10.x with the new Tasks API.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import cv2
import os
import tempfile
import urllib.request
import logging

from config import MEDIAPIPE_CONFIG, POSE_KEYPOINTS, POSE_CONNECTIONS

logger = logging.getLogger(__name__)

# Tracking quality/status constants
TRACKING_STATUS = {
    "TRACKING": "tracking",       # Pose actively tracked from previous frame
    "DETECTED": "detected",       # Pose re-detected (tracking lost then regained)
    "LOST": "lost",               # No pose detected
    "INIT": "initializing",       # First detection
}

# Module-level flag indicating whether MediaPipe is available
MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_ERROR = None

try:
    from mediapipe.tasks.python.vision import (
        PoseLandmarker,
        PoseLandmarkerOptions,
        PoseLandmarksConnections,
        RunningMode,
    )
    from mediapipe.tasks.python import BaseOptions
    from mediapipe import Image as MpImage, ImageFormat
    Image = MpImage
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    PoseLandmarker = None
    PoseLandmarkerOptions = None
    PoseLandmarksConnections = None
    RunningMode = None
    Image = None
    BaseOptions = None
    ImageFormat = None
    MEDIAPIPE_ERROR = str(e)
    logger.warning(
        f"MediaPipe could not be loaded: {e}. "
        "Pose estimation features will be disabled."
    )


# Model URL for PoseLandmarker (Lightning model)
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"


def _download_pose_model(model_path: str) -> bool:
    """
    Download the PoseLandmarker model if not present.

    Args:
        model_path: Path to save the model

    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Downloading pose landmarker model to {model_path}...")
        urllib.request.urlretrieve(POSE_MODEL_URL, model_path)
        print("Download complete!")
        return True
    except Exception as e:
        print(f"Failed to download pose model: {e}")
        return False


class PoseExtractor:
    """
    Extract pose landmarks from images/video frames using MediaPipe Pose (Tasks API).
    Uses PoseLandmarker for landmark detection and drawing.
    """

    def __init__(self, config: dict = None):
        self.config = config or MEDIAPIPE_CONFIG
        self.pose_landmarker = None
        self.mp_pose_connections = None
        self.Image = None
        self._initialize_pose()

    def _initialize_pose(self) -> None:
        """Initialize MediaPipe PoseLandmarker using the Tasks API."""
        if not MEDIAPIPE_AVAILABLE:
            logger.warning(
                f"MediaPipe is not available ({MEDIAPIPE_ERROR}). "
                "Pose estimation features will be disabled."
            )
            return

        try:
            self.Image = Image
            self.mp_pose_connections = PoseLandmarksConnections.POSE_LANDMARKS
            self.RunningMode = RunningMode
            self.PoseLandmarker = PoseLandmarker
            self.BaseOptions = BaseOptions
            self.PoseLandmarkerOptions = PoseLandmarkerOptions

            model_path = self._get_model_path()

            if model_path and os.path.exists(model_path):
                options = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_path),
                    running_mode=RunningMode.IMAGE,
                    min_pose_detection_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_pose_presence_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_tracking_confidence=self.config.get("min_tracking_confidence", 0.5),
                    num_poses=1,
                )
                self.pose_landmarker = PoseLandmarker.create_from_options(options)
            else:
                print("Warning: Pose landmarker model not found. Attempting download...")
                self._download_model_and_create()

        except Exception as e:
            logger.warning(f"Could not initialize PoseLandmarker: {e}")
            self.pose_landmarker = None

    def _get_model_path(self) -> Optional[str]:
        """Find the pose landmarker model file."""
        search_paths = [
            os.path.join(os.path.dirname(__file__), "..", "saved_models", "pose_landmarker.task"),
            os.path.join(os.path.dirname(__file__), "..", "pose_landmarker.task"),
        ]
        try:
            import mediapipe as mp
            mp_dir = os.path.dirname(mp.__file__)
            search_paths.append(os.path.join(mp_dir, "tasks", "vision", "pose_landmarker", "pose_landmarker.task"))
        except Exception:
            pass
        for path in search_paths:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                return normalized
        # Check temp directory
        temp_model = os.path.join(tempfile.gettempdir(), "pose_landmarker_lite.task")
        if os.path.exists(temp_model):
            return temp_model
        return None

    def _download_model_and_create(self) -> None:
        """Download the pose landmarker model and create the detector."""
        try:
            model_dir = os.path.join(os.path.dirname(__file__), "..", "saved_models")
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, "pose_landmarker.task")

            if not os.path.exists(model_path):
                _download_pose_model(model_path)

            if os.path.exists(model_path):
                options = self.PoseLandmarkerOptions(
                    base_options=self.BaseOptions(model_asset_path=model_path),
                    running_mode=self.RunningMode.IMAGE,
                    min_pose_detection_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_pose_presence_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_tracking_confidence=self.config.get("min_tracking_confidence", 0.5),
                    num_poses=1,
                )
                self.pose_landmarker = self.PoseLandmarker.create_from_options(options)
        except Exception as e:
            print(f"Warning: Could not create pose landmarker: {e}")
            self.pose_landmarker = None

    def _prepare_rgb_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Prepare image as uint8 RGB format."""
        if image is None or image.size == 0:
            return None
        if image.dtype == np.float32 or image.dtype == np.float64:
            img = (image * 255).astype(np.uint8)
        else:
            img = image.copy()
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def extract_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract pose landmarks from an image.

        Args:
            image: Input image (BGR format)

        Returns:
            Array of shape (33, 3) with [x, y, z] pixel coordinates,
            or None if no pose detected
        """
        if self.pose_landmarker is None:
            return None
        try:
            h, w = image.shape[:2]
            img_rgb = self._prepare_rgb_image(image)
            if img_rgb is None:
                return None
            mp_image = self.Image(image_format=ImageFormat.SRGB, data=img_rgb)
            detection_result = self.pose_landmarker.detect(mp_image)
            if not detection_result.pose_landmarks:
                return None
            pose_landmarks = detection_result.pose_landmarks[0]
            landmarks = []
            for landmark in pose_landmarks:
                landmarks.append([landmark.x * w, landmark.y * h, landmark.z * w])
            return np.array(landmarks, dtype=np.float32)
        except Exception as e:
            print(f"Error in extract_landmarks: {e}")
            return None

    def extract_landmarks_normalized(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract pose landmarks normalized to [0, 1] range.

        Args:
            image: Input image

        Returns:
            Array of shape (33, 3) with normalized [x, y, z] coordinates
        """
        if self.pose_landmarker is None:
            return None
        try:
            img_rgb = self._prepare_rgb_image(image)
            if img_rgb is None:
                return None
            mp_image = self.Image(image_format=ImageFormat.SRGB, data=img_rgb)
            detection_result = self.pose_landmarker.detect(mp_image)
            if not detection_result.pose_landmarks:
                return None
            pose_landmarks = detection_result.pose_landmarks[0]
            landmarks = []
            for landmark in pose_landmarks:
                landmarks.append([landmark.x, landmark.y, landmark.z])
            return np.array(landmarks, dtype=np.float32)
        except Exception as e:
            print(f"Error in extract_landmarks_normalized: {e}")
            return None

    def draw_landmarks(
        self, image: np.ndarray, landmarks: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Draw pose landmarks on image.

        Args:
            image: Input image to draw on
            landmarks: Pre-extracted landmarks (optional)

        Returns:
            Tuple of (annotated_image, landmarks)
        """
        img_copy = image.copy()
        if img_copy.dtype == np.float32 or img_copy.dtype == np.float64:
            img_copy = (img_copy * 255).astype(np.uint8)
        if len(img_copy.shape) == 3 and img_copy.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_copy
        if landmarks is None:
            landmarks = self.extract_landmarks_normalized(img_copy)
        if landmarks is not None:
            h, w = img_bgr.shape[:2]
            denorm = landmarks.copy()
            denorm[:, 0] *= w
            denorm[:, 1] *= h
            for connection in POSE_CONNECTIONS:
                s, e = connection
                if s < len(denorm) and e < len(denorm):
                    sp = (int(denorm[s][0]), int(denorm[s][1]))
                    ep = (int(denorm[e][0]), int(denorm[e][1]))
                    cv2.line(img_bgr, sp, ep, (0, 255, 0), 2)
            for lm in denorm:
                x, y = int(lm[0]), int(lm[1])
                cv2.circle(img_bgr, (x, y), 4, (255, 0, 0), -1)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb, landmarks

    def extract_sequence(self, frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract pose landmarks from a sequence of frames."""
        num_frames = len(frames)
        landmarks_sequence = np.zeros((num_frames, 33, 3), dtype=np.float32)
        detection_mask = np.zeros(num_frames, dtype=bool)
        for i, frame in enumerate(frames):
            landmarks = self.extract_landmarks_normalized(frame)
            if landmarks is not None:
                landmarks_sequence[i] = landmarks
                detection_mask[i] = True
        return landmarks_sequence, detection_mask

    def release(self) -> None:
        """Release MediaPipe resources."""
        if self.pose_landmarker is not None:
            self.pose_landmarker.close()
            self.pose_landmarker = None


class PoseTracker:
    """
    Temporal pose tracker for video sequences.
    Uses MediaPipe PoseLandmarker with VIDEO RunningMode for smooth tracking
    across consecutive frames in raw footage.
    
    Features:
    - Frame-to-frame pose tracking with temporal consistency
    - Tracking quality status (tracking, detected, lost)
    - Automatic fallback to per-frame detection if tracking lost
    - Landmark smoothing across frames
    """

    def __init__(self, config: dict = None):
        self.config = config or MEDIAPIPE_CONFIG
        self.pose_landmarker = None
        self.Image = None
        self._initialize_video_tracker()
        
        # Tracking state
        self.frame_timestamp_ms = 0
        self.last_landmarks = None
        self.tracking_status = TRACKING_STATUS["LOST"]
        self.tracked_frames = 0
        self.lost_frames = 0
        
        # Landmark smoothing buffer
        self.smoothing_buffer = []
        self.smoothing_window = 3
        
        # Fallback per-frame detector
        self._fallback_extractor = None

    def _initialize_video_tracker(self) -> None:
        """Initialize MediaPipe PoseLandmarker with VIDEO RunningMode."""
        if not MEDIAPIPE_AVAILABLE:
            logger.warning(
                f"MediaPipe is not available ({MEDIAPIPE_ERROR}). "
                "Video pose tracking will be disabled."
            )
            return

        try:
            self.Image = Image
            self.RunningMode = RunningMode
            self.PoseLandmarker = PoseLandmarker
            self.BaseOptions = BaseOptions
            self.PoseLandmarkerOptions = PoseLandmarkerOptions

            model_path = self._get_tracker_model_path()

            if model_path and os.path.exists(model_path):
                options = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_path),
                    running_mode=RunningMode.VIDEO,
                    min_pose_detection_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_pose_presence_confidence=self.config.get("min_detection_confidence", 0.5),
                    min_tracking_confidence=self.config.get("min_tracking_confidence", 0.5),
                    num_poses=1,
                )
                self.pose_landmarker = PoseLandmarker.create_from_options(options)
            else:
                logger.warning(
                    "Pose landmarker model not found for video tracking. "
                    "Will use per-frame detection fallback."
                )
                self._fallback_extractor = PoseExtractor(self.config)

        except Exception as e:
            logger.warning(f"Could not initialize video PoseLandmarker: {e}")
            self.pose_landmarker = None
            self._fallback_extractor = PoseExtractor(self.config)

    def _get_tracker_model_path(self) -> Optional[str]:
        """Find the pose landmarker model file for video tracking."""
        search_paths = [
            os.path.join(os.path.dirname(__file__), "..", "saved_models", "pose_landmarker.task"),
            os.path.join(os.path.dirname(__file__), "..", "pose_landmarker.task"),
        ]
        try:
            import mediapipe as mp
            mp_dir = os.path.dirname(mp.__file__)
            search_paths.append(os.path.join(mp_dir, "tasks", "vision", "pose_landmarker", "pose_landmarker.task"))
        except Exception:
            pass
        for path in search_paths:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                return normalized
        temp_model = os.path.join(tempfile.gettempdir(), "pose_landmarker_lite.task")
        if os.path.exists(temp_model):
            return temp_model
        return None

    def _prepare_rgb_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Prepare image as uint8 RGB format."""
        if image is None or image.size == 0:
            return None
        if image.dtype == np.float32 or image.dtype == np.float64:
            img = (image * 255).astype(np.uint8)
        else:
            img = image.copy()
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def track(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        """
        Track pose landmarks across frames using temporal tracking.
        
        Args:
            frame: Input BGR video frame
            
        Returns:
            Tuple of (normalized_landmarks (33,3) or None, tracking_status)
        """
        self.frame_timestamp_ms += 33  # ~30fps increment
        
        # Try VIDEO mode tracking
        if self.pose_landmarker is not None:
            try:
                img_rgb = self._prepare_rgb_image(frame)
                if img_rgb is None:
                    return self._handle_tracking_failure()
                
                mp_image = self.Image(image_format=ImageFormat.SRGB, data=img_rgb)
                detection_result = self.pose_landmarker.detect_for_video(
                    mp_image, int(self.frame_timestamp_ms)
                )
                
                if detection_result.pose_landmarks:
                    pose_landmarks = detection_result.pose_landmarks[0]
                    landmarks = np.array(
                        [[lm.x, lm.y, lm.z] for lm in pose_landmarks],
                        dtype=np.float32
                    )
                    
                    # Determine tracking status
                    if self.last_landmarks is not None:
                        # Check if tracking is consistent (small movement = tracked)
                        displacement = np.mean(
                            np.linalg.norm(landmarks[:, :2] - self.last_landmarks[:, :2], axis=1)
                        )
                        if displacement < 0.1:  # Small movement means tracking is working
                            self.tracking_status = TRACKING_STATUS["TRACKING"]
                        else:
                            self.tracking_status = TRACKING_STATUS["DETECTED"]
                    else:
                        self.tracking_status = TRACKING_STATUS["INIT"]
                    
                    self.last_landmarks = landmarks.copy()
                    self.tracked_frames += 1
                    self.lost_frames = 0
                    
                    # Apply temporal smoothing
                    smoothed = self._smooth_landmarks(landmarks)
                    return smoothed, self.tracking_status
                    
                else:
                    return self._handle_tracking_failure()
                    
            except Exception as e:
                logger.warning(f"Error in video pose tracking: {e}")
                return self._handle_tracking_failure()
        
        # Fallback to per-frame detection
        elif self._fallback_extractor is not None:
            landmarks = self._fallback_extractor.extract_landmarks_normalized(frame)
            if landmarks is not None:
                self.tracking_status = TRACKING_STATUS["DETECTED"]
                self.tracked_frames += 1
                self.lost_frames = 0
                self.last_landmarks = landmarks.copy()
                return landmarks, self.tracking_status
            else:
                return self._handle_tracking_failure()
        
        return None, TRACKING_STATUS["LOST"]

    def _handle_tracking_failure(self) -> Tuple[None, str]:
        """Handle case when tracking fails."""
        self.lost_frames += 1
        if self.lost_frames > 5:
            self.tracking_status = TRACKING_STATUS["LOST"]
            self.last_landmarks = None
        else:
            # Return last known landmarks during brief tracking loss
            self.tracking_status = TRACKING_STATUS["LOST"]
        return None, self.tracking_status

    def _smooth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply temporal smoothing to landmarks using a sliding window.
        
        Args:
            landmarks: Current frame landmarks (33, 3)
            
        Returns:
            Smoothed landmarks
        """
        self.smoothing_buffer.append(landmarks.copy())
        if len(self.smoothing_buffer) > self.smoothing_window:
            self.smoothing_buffer.pop(0)
        
        if len(self.smoothing_buffer) >= 2:
            # Weighted average - more weight to recent frames
            weights = np.linspace(0.5, 1.0, len(self.smoothing_buffer))
            weights = weights / weights.sum()
            
            smoothed = np.zeros_like(landmarks)
            for i, lm in enumerate(self.smoothing_buffer):
                smoothed += weights[i] * lm
            return smoothed
        
        return landmarks

    def get_tracking_quality(self) -> Dict[str, Any]:
        """
        Get tracking quality metrics.
        
        Returns:
            Dictionary with tracking statistics
        """
        total = self.tracked_frames + self.lost_frames
        tracking_rate = self.tracked_frames / max(total, 1)
        
        return {
            "status": self.tracking_status,
            "tracked_frames": self.tracked_frames,
            "lost_frames": self.lost_frames,
            "tracking_rate": tracking_rate,
            "is_tracking": self.tracking_status == TRACKING_STATUS["TRACKING"],
        }

    def reset(self) -> None:
        """Reset tracking state for a new video sequence."""
        self.frame_timestamp_ms = 0
        self.last_landmarks = None
        self.tracking_status = TRACKING_STATUS["LOST"]
        self.tracked_frames = 0
        self.lost_frames = 0
        self.smoothing_buffer.clear()

    def release(self) -> None:
        """Release MediaPipe resources."""
        if self.pose_landmarker is not None:
            self.pose_landmarker.close()
            self.pose_landmarker = None
        if self._fallback_extractor is not None:
            self._fallback_extractor.release()
            self._fallback_extractor = None


class PoseFeatures:
    """
    Compute feature vectors from pose landmarks for activity classification.
    """

    @staticmethod
    def compute_all(landmarks: np.ndarray) -> Dict[str, float]:
        features = {}
        if landmarks is None or len(landmarks) == 0:
            return features
        features.update(PoseFeatures.compute_angles(landmarks))
        features.update(PoseFeatures.compute_distances(landmarks))
        features.update(PoseFeatures.compute_ratios(landmarks))
        features.update(PoseFeatures.compute_movement(landmarks))
        return features

    @staticmethod
    def compute_angles(landmarks: np.ndarray) -> Dict[str, float]:
        angles = {}
        try:
            l_shoulder = landmarks[POSE_KEYPOINTS["left_shoulder"]]
            r_shoulder = landmarks[POSE_KEYPOINTS["right_shoulder"]]
            l_elbow = landmarks[POSE_KEYPOINTS["left_elbow"]]
            r_elbow = landmarks[POSE_KEYPOINTS["right_elbow"]]
            l_wrist = landmarks[POSE_KEYPOINTS["left_wrist"]]
            r_wrist = landmarks[POSE_KEYPOINTS["right_wrist"]]
            l_hip = landmarks[POSE_KEYPOINTS["left_hip"]]
            r_hip = landmarks[POSE_KEYPOINTS["right_hip"]]
            l_knee = landmarks[POSE_KEYPOINTS["left_knee"]]
            r_knee = landmarks[POSE_KEYPOINTS["right_knee"]]
            l_ankle = landmarks[POSE_KEYPOINTS["left_ankle"]]
            r_ankle = landmarks[POSE_KEYPOINTS["right_ankle"]]
            angles["left_elbow_angle"] = PoseFeatures._angle_between(l_shoulder, l_elbow, l_wrist)
            angles["right_elbow_angle"] = PoseFeatures._angle_between(r_shoulder, r_elbow, r_wrist)
            angles["left_shoulder_angle"] = PoseFeatures._angle_between(l_elbow, l_shoulder, l_hip)
            angles["right_shoulder_angle"] = PoseFeatures._angle_between(r_elbow, r_shoulder, r_hip)
            angles["left_hip_angle"] = PoseFeatures._angle_between(l_shoulder, l_hip, l_knee)
            angles["right_hip_angle"] = PoseFeatures._angle_between(r_shoulder, r_hip, r_knee)
            angles["left_knee_angle"] = PoseFeatures._angle_between(l_hip, l_knee, l_ankle)
            angles["right_knee_angle"] = PoseFeatures._angle_between(r_hip, r_knee, r_ankle)
            shoulder_mid = (l_shoulder + r_shoulder) / 2
            hip_mid = (l_hip + r_hip) / 2
            angles["torso_angle"] = PoseFeatures._angle_between(shoulder_mid, hip_mid, hip_mid + np.array([0, 1, 0]))
        except (IndexError, KeyError):
            pass
        return angles

    @staticmethod
    def compute_distances(landmarks: np.ndarray) -> Dict[str, float]:
        distances = {}
        try:
            l_wrist = landmarks[POSE_KEYPOINTS["left_wrist"]]
            r_wrist = landmarks[POSE_KEYPOINTS["right_wrist"]]
            l_shoulder = landmarks[POSE_KEYPOINTS["left_shoulder"]]
            r_shoulder = landmarks[POSE_KEYPOINTS["right_shoulder"]]
            l_hip = landmarks[POSE_KEYPOINTS["left_hip"]]
            r_hip = landmarks[POSE_KEYPOINTS["right_hip"]]
            l_ankle = landmarks[POSE_KEYPOINTS["left_ankle"]]
            r_ankle = landmarks[POSE_KEYPOINTS["right_ankle"]]
            nose = landmarks[POSE_KEYPOINTS["nose"]]
            distances["wrist_distance"] = np.linalg.norm(l_wrist[:2] - r_wrist[:2])
            distances["shoulder_width"] = np.linalg.norm(l_shoulder[:2] - r_shoulder[:2])
            distances["hip_width"] = np.linalg.norm(l_hip[:2] - r_hip[:2])
            distances["ankle_distance"] = np.linalg.norm(l_ankle[:2] - r_ankle[:2])
            mid_ankle = (l_ankle + r_ankle) / 2
            distances["height"] = np.linalg.norm(nose[:2] - mid_ankle[:2])
            distances["left_hand_shoulder"] = np.linalg.norm(l_wrist[:2] - l_shoulder[:2])
            distances["right_hand_shoulder"] = np.linalg.norm(r_wrist[:2] - r_shoulder[:2])
            distances["left_hand_hip"] = np.linalg.norm(l_wrist[:2] - l_hip[:2])
            distances["right_hand_hip"] = np.linalg.norm(r_wrist[:2] - r_hip[:2])
        except (IndexError, KeyError):
            pass
        return distances

    @staticmethod
    def compute_ratios(landmarks: np.ndarray) -> Dict[str, float]:
        ratios = {}
        try:
            l_shoulder = landmarks[POSE_KEYPOINTS["left_shoulder"]]
            r_shoulder = landmarks[POSE_KEYPOINTS["right_shoulder"]]
            l_hip = landmarks[POSE_KEYPOINTS["left_hip"]]
            r_hip = landmarks[POSE_KEYPOINTS["right_hip"]]
            l_knee = landmarks[POSE_KEYPOINTS["left_knee"]]
            r_knee = landmarks[POSE_KEYPOINTS["right_knee"]]
            shoulder_width = np.linalg.norm(l_shoulder[:2] - r_shoulder[:2])
            hip_width = np.linalg.norm(l_hip[:2] - r_hip[:2])
            if hip_width > 0:
                ratios["shoulder_hip_ratio"] = shoulder_width / hip_width
            shoulder_mid = (l_shoulder + r_shoulder) / 2
            hip_mid = (l_hip + r_hip) / 2
            knee_mid = (l_knee + r_knee) / 2
            torso_height = np.linalg.norm(shoulder_mid[:2] - hip_mid[:2])
            leg_height = np.linalg.norm(hip_mid[:2] - knee_mid[:2])
            if leg_height > 0:
                ratios["torso_leg_ratio"] = torso_height / leg_height
            if torso_height > 0:
                ratios["leg_torso_ratio"] = leg_height / torso_height
        except (IndexError, KeyError):
            pass
        return ratios

    @staticmethod
    def compute_movement(landmarks: np.ndarray) -> Dict[str, float]:
        movement = {}
        try:
            nose = landmarks[POSE_KEYPOINTS["nose"]]
            l_hip = landmarks[POSE_KEYPOINTS["left_hip"]]
            r_hip = landmarks[POSE_KEYPOINTS["right_hip"]]
            movement["nose_height"] = nose[1]
            hip_center = (l_hip + r_hip) / 2
            movement["hip_height"] = hip_center[1]
            movement["vertical_movement"] = 0.0
            movement["horizontal_movement"] = 0.0
        except (IndexError, KeyError):
            pass
        return movement

    @staticmethod
    def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a[:2] - b[:2]
        bc = c[:2] - b[:2]
        dot = np.dot(ba, bc)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        cos_angle = np.clip(dot / (norm_ba * norm_bc), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    @staticmethod
    def to_vector(features: Dict[str, float]) -> Tuple[float, ...]:
        feature_keys = [
            "left_elbow_angle", "right_elbow_angle",
            "left_shoulder_angle", "right_shoulder_angle",
            "left_hip_angle", "right_hip_angle",
            "left_knee_angle", "right_knee_angle",
            "torso_angle",
            "wrist_distance", "shoulder_width", "hip_width",
            "ankle_distance", "height",
            "left_hand_shoulder", "right_hand_shoulder",
            "left_hand_hip", "right_hand_hip",
            "shoulder_hip_ratio", "torso_leg_ratio", "leg_torso_ratio",
            "nose_height", "hip_height",
            "vertical_movement", "horizontal_movement",
        ]
        return tuple(features.get(key, 0.0) for key in feature_keys)
