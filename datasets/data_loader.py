"""
Data loading utilities for Human Activity Recognition datasets.
Supports loading videos and extracting pose sequences for model training/evaluation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Generator
import os
import glob
import random
from pathlib import Path
import json

from config import VIDEO_CONFIG, ACTIVITY_CLASSES, ACTIVITY_TO_IDX
from utils.video_processor import VideoProcessor
from utils.pose_utils import PoseExtractor


class DataLoader:
    """
    Load and preprocess data from various sources for HAR model training.
    """

    def __init__(self, config: dict = None):
        self.config = config or VIDEO_CONFIG
        self.video_processor = VideoProcessor(self.config)
        self.pose_extractor = PoseExtractor()

    def load_video_frames(
        self, video_path: str, max_frames: Optional[int] = None
    ) -> np.ndarray:
        """
        Load and preprocess video frames.

        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to load

        Returns:
            Array of preprocessed frames
        """
        frames, _ = self.video_processor.load_video(video_path)
        
        if max_frames and len(frames) > max_frames:
            # Uniform sampling
            indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            frames = frames[indices]

        return frames

    def extract_pose_sequences(
        self,
        frames: np.ndarray,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract pose landmarks from video frames.

        Args:
            frames: Array of video frames
            normalize: Whether to normalize landmark coordinates

        Returns:
            Tuple of (landmarks_sequence, detection_mask)
        """
        if normalize:
            landmarks_sequence, mask = self.pose_extractor.extract_sequence(frames)
        else:
            landmarks_sequence = np.zeros((len(frames), 33, 3), dtype=np.float32)
            mask = np.zeros(len(frames), dtype=bool)

            for i, frame in enumerate(frames):
                landmarks = self.pose_extractor.extract_landmarks(frame)
                if landmarks is not None:
                    landmarks_sequence[i] = landmarks
                    mask[i] = True

        return landmarks_sequence, mask

    def create_sequences(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        sequence_length: int = 16,
        stride: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding window sequences from video data.

        Args:
            data: Array of data (frames or landmarks)
            labels: Array of labels per frame
            sequence_length: Number of frames per sequence
            stride: Stride between consecutive sequences

        Returns:
            Tuple of (sequences, sequence_labels)
        """
        sequences = []
        sequence_labels = []

        for i in range(0, len(data) - sequence_length + 1, stride):
            seq = data[i : i + sequence_length]
            seq_label = labels[i : i + sequence_length]

            # Use majority label for the sequence
            from collections import Counter
            label_counts = Counter(seq_label)
            most_common = label_counts.most_common(1)[0][0]

            sequences.append(seq)
            sequence_labels.append(most_common)

        return np.array(sequences), np.array(sequence_labels)

    def load_dataset_from_directory(
        self,
        dataset_path: str,
        classes: Optional[List[str]] = None,
        max_samples_per_class: Optional[int] = None,
        sequence_length: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """
        Load dataset from directory structure:
        dataset_path/
            class_1/
                video_1.mp4
                video_2.mp4
            class_2/
                ...

        Args:
            dataset_path: Path to dataset directory
            classes: List of class names to load (None for all)
            max_samples_per_class: Maximum samples per class
            sequence_length: Number of frames per sequence

        Returns:
            Tuple of (pose_sequences, labels, class_mapping)
        """
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

        # Discover classes
        class_dirs = sorted([
            d for d in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, d))
        ])

        if classes:
            class_dirs = [c for c in class_dirs if c in classes]

        if not class_dirs:
            raise ValueError("No class directories found")

        class_mapping = {name: idx for idx, name in enumerate(class_dirs)}

        all_sequences = []
        all_labels = []

        for class_name in class_dirs:
            class_path = os.path.join(dataset_path, class_name)
            video_files = glob.glob(os.path.join(class_path, "*.mp4")) + \
                          glob.glob(os.path.join(class_path, "*.avi")) + \
                          glob.glob(os.path.join(class_path, "*.mov"))

            if max_samples_per_class:
                video_files = video_files[:max_samples_per_class]

            label = class_mapping[class_name]

            for video_path in video_files:
                try:
                    # Load frames
                    frames = self.load_video_frames(video_path)
                    if len(frames) < sequence_length:
                        continue

                    # Extract pose landmarks
                    landmarks, mask = self.extract_pose_sequences(frames)

                    # Only use frames with pose detected
                    landmarks = landmarks[mask]
                    if len(landmarks) < sequence_length:
                        continue

                    # Create sequences
                    landmark_labels = np.full(len(landmarks), label)
                    sequences, _ = self.create_sequences(
                        landmarks, landmark_labels, sequence_length
                    )

                    all_sequences.extend(sequences)
                    all_labels.extend([label] * len(sequences))

                except Exception as e:
                    print(f"Warning: Could not process {video_path}: {e}")
                    continue

        return np.array(all_sequences), np.array(all_labels), class_mapping

    def train_val_test_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        shuffle: bool = True,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets.

        Args:
            X: Input data
            y: Labels
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            shuffle: Whether to shuffle data
            seed: Random seed

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

        if shuffle:
            rng = np.random.RandomState(seed)
            indices = rng.permutation(len(X))
            X = X[indices]
            y = y[indices]

        n = len(X)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        X_train = X[:train_end]
        y_train = y[:train_end]
        X_val = X[train_end:val_end]
        y_val = y[train_end:val_end]
        X_test = X[val_end:]
        y_test = y[val_end:]

        return X_train, y_train, X_val, y_val, X_test, y_test

    def generate_synthetic_data(
        self,
        num_samples: int = 100,
        sequence_length: int = 30,
        num_keypoints: int = 33,
        num_classes: int = 8,
        noise_level: float = 0.05,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic pose data for testing.

        Args:
            num_samples: Number of sequences to generate
            sequence_length: Frames per sequence
            num_keypoints: Number of body keypoints
            num_classes: Number of activity classes
            noise_level: Amount of noise to add

        Returns:
            Tuple of (synthetic_poses, labels)
        """
        np.random.seed(42)

        # Base poses for different activities (simplified)
        base_poses = {
            0: {"name": "Walking", "hip_y": 0.5, "knee_angle": 30, "arm_swing": 0.1},
            1: {"name": "Running", "hip_y": 0.45, "knee_angle": 60, "arm_swing": 0.3},
            2: {"name": "Sitting", "hip_y": 0.7, "knee_angle": 90, "arm_swing": 0.0},
            3: {"name": "Standing", "hip_y": 0.4, "knee_angle": 5, "arm_swing": 0.0},
            4: {"name": "Jumping", "hip_y": 0.3, "knee_angle": 45, "arm_swing": 0.2},
            5: {"name": "Waving", "hip_y": 0.4, "knee_angle": 5, "arm_swing": 0.5},
            6: {"name": "Clapping", "hip_y": 0.4, "knee_angle": 5, "arm_swing": 0.4},
            7: {"name": "Falling", "hip_y": 0.8, "knee_angle": 45, "arm_swing": 0.3},
        }

        X = []
        y = []

        for _ in range(num_samples):
            # Choose random activity
            label = np.random.randint(0, num_classes)
            base_pose = base_poses[label]

            # Generate sequence
            sequence = []
            for t in range(sequence_length):
                # Create oscillating pose
                landmarks = np.zeros((num_keypoints, 3))

                # Add temporal variation
                phase = 2 * np.pi * t / sequence_length
                variation = np.sin(phase) * base_pose["arm_swing"]

                # Set keypoints with noise
                for k in range(num_keypoints):
                    landmarks[k, 0] = 0.5 + noise_level * np.random.randn()  # x
                    landmarks[k, 1] = base_pose["hip_y"] + variation + noise_level * np.random.randn()  # y
                    landmarks[k, 2] = noise_level * np.random.randn()  # z

                sequence.append(landmarks)

            X.append(np.array(sequence))
            y.append(label)

        return np.array(X), np.array(y)

    def create_demo_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a demonstration dataset with synthetic pose data.
        Useful for testing the UI and model workflows without real data.

        Returns:
            Tuple of (pose_sequences, labels)
        """
        print("Generating synthetic demo dataset...")
        X, y = self.generate_synthetic_data(
            num_samples=200, sequence_length=30
        )
        print(f"Created {len(X)} sequences with {len(np.unique(y))} classes")
        return X, y

    @staticmethod
    def get_activity_name(label: int) -> str:
        """
        Get activity name from label index.

        Args:
            label: Class label index

        Returns:
            Activity name string
        """
        return IDX_TO_ACTIVITY.get(label, "Unknown")

