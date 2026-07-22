"""
Video processing utilities for Human Activity Recognition.
Handles video loading, frame extraction, preprocessing, and webcam capture.
"""

import cv2
import numpy as np
from typing import Generator, List, Optional, Tuple
import tempfile
import os
from pathlib import Path

from config import VIDEO_CONFIG


class VideoProcessor:
    """
    Process video files and webcam streams for activity recognition.
    """

    def __init__(self, config: dict = None):
        self.config = config or VIDEO_CONFIG
        self.capture = None
        self.video_writer = None
        self.fps = self.config["target_fps"]
        self.frame_size = (
            self.config["frame_width"],
            self.config["frame_height"],
        )

    def load_video(self, video_path: str) -> Tuple[np.ndarray, dict]:
        """
        Load video file and extract frames.

        Args:
            video_path: Path to video file

        Returns:
            Tuple of (frames_array, video_metadata)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        metadata = self._get_video_metadata(cap)
        frames = self._extract_frames(cap)

        cap.release()
        return frames, metadata

    def _get_video_metadata(self, cap: cv2.VideoCapture) -> dict:
        """
        Extract metadata from video capture object.

        Args:
            cap: OpenCV VideoCapture object

        Returns:
            Dictionary with video metadata
        """
        return {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT)
            / max(cap.get(cv2.CAP_PROP_FPS), 1),
        }

    def _extract_frames(self, cap: cv2.VideoCapture) -> np.ndarray:
        """
        Extract frames from video capture with preprocessing.

        Args:
            cap: OpenCV VideoCapture object

        Returns:
            Array of preprocessed frames
        """
        frames = []
        frame_count = 0
        max_frames = self.config["max_frames"]
        frame_skip = self.config["frame_skip"]

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Skip frames based on frame_skip
            if frame_count % frame_skip == 0:
                # Preprocess frame
                processed = self.preprocess_frame(frame)
                frames.append(processed)

            frame_count += 1

            # Limit number of frames
            if max_frames and len(frames) >= max_frames:
                break

        return np.array(frames) if frames else np.array([])

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a single frame for model input.

        Args:
            frame: Input BGR frame

        Returns:
            Preprocessed frame (RGB, resized, normalized)
        """
        # Resize
        frame = cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA)

        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        frame = frame.astype(np.float32) / 255.0

        return frame

    def denormalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Convert normalized frame back to BGR uint8 for display.

        Args:
            frame: Normalized frame

        Returns:
            BGR frame for display
        """
        frame = (frame * 255).astype(np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def frames_to_video(
        self,
        frames: np.ndarray,
        output_path: str,
        fps: Optional[float] = None,
    ) -> str:
        """
        Save frames as video file.

        Args:
            frames: Array of frames
            output_path: Path to save video
            fps: Frames per second (optional)

        Returns:
            Path to saved video
        """
        if len(frames) == 0:
            raise ValueError("No frames to save")

        fps = fps or self.fps
        height, width = frames[0].shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame in frames:
            # Convert back to BGR for saving
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                frame = (frame * 255).astype(np.uint8)
            if frame.shape[-1] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame)

        writer.release()
        return output_path

    def start_webcam(self, camera_id: int = 0) -> bool:
        """
        Start webcam capture.

        Args:
            camera_id: Camera device ID

        Returns:
            True if webcam started successfully
        """
        self.capture = cv2.VideoCapture(camera_id)
        if not self.capture.isOpened():
            return False

        # Set resolution
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
        self.capture.set(cv2.CAP_PROP_FPS, self.fps)

        return True

    def read_webcam_frame(self) -> Optional[np.ndarray]:
        """
        Read a single frame from webcam.

        Returns:
            Frame as numpy array, or None if failed
        """
        if self.capture is None or not self.capture.isOpened():
            return None

        ret, frame = self.capture.read()
        if not ret:
            return None

        return frame

    def stop_webcam(self) -> None:
        """
        Stop webcam capture and release resources.
        """
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def get_webcam_frame_generator(
        self, camera_id: int = 0
    ) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields frames from webcam continuously.

        Args:
            camera_id: Camera device ID

        Yields:
            Video frames
        """
        if not self.start_webcam(camera_id):
            raise RuntimeError("Could not start webcam")

        try:
            while True:
                frame = self.read_webcam_frame()
                if frame is None:
                    break
                yield frame
        finally:
            self.stop_webcam()

    def extract_pose_sequence(
        self, video_path: str, max_frames: int = 30
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract frames and metadata from video for pose estimation.

        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract

        Returns:
            Tuple of (frames_array, timestamps_array)
        """
        frames = []
        timestamps = []

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % self.config["frame_skip"] == 0:
                processed = cv2.resize(frame, self.frame_size)
                frames.append(processed)
                timestamps.append(frame_count / fps)

            frame_count += 1

        cap.release()
        return np.array(frames), np.array(timestamps)

    @staticmethod
    def save_uploaded_video(uploaded_file) -> str:
        """
        Save an uploaded video file to temporary storage.

        Args:
            uploaded_file: Streamlit UploadedFile object

        Returns:
            Path to saved temporary file
        """
        # Create temp directory if it doesn't exist
        temp_dir = Path(tempfile.gettempdir()) / "har_uploads"
        temp_dir.mkdir(exist_ok=True)

        # Save file
        temp_path = str(temp_dir / uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        return temp_path

    @staticmethod
    def cleanup_temp_file(file_path: str) -> None:
        """
        Remove temporary file.

        Args:
            file_path: Path to file to remove
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass

