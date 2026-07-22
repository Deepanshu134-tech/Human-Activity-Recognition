"""
Abstract base class for all Human Activity Recognition models.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class BaseHARModel(ABC):
    """
    Abstract base class that defines the interface for all HAR models.
    """

    def __init__(self, model_name: str = "base_model"):
        self.model_name = model_name
        self.is_trained = False
        self.model = None

    @abstractmethod
    def predict(self, frames: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from video frames.

        Args:
            frames: numpy array of shape (num_frames, height, width, channels)

        Returns:
            Tuple of (predicted_activity, confidence_score, all_probabilities)
        """
        pass

    @abstractmethod
    def predict_from_pose(
        self, pose_sequence: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from pose landmark sequence.

        Args:
            pose_sequence: numpy array of shape (num_frames, num_landmarks, 3)

        Returns:
            Tuple of (predicted_activity, confidence_score, all_probabilities)
        """
        pass

    @abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, List[float]]:
        """
        Train the model.

        Args:
            X_train: Training data
            y_train: Training labels
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            **kwargs: Additional training parameters

        Returns:
            Dictionary containing training history
        """
        pass

    @abstractmethod
    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate the model on test data.

        Args:
            X_test: Test data
            y_test: Test labels

        Returns:
            Dictionary of evaluation metrics
        """
        pass

    def save(self, filepath: str) -> None:
        """
        Save model to disk.

        Args:
            filepath: Path to save the model
        """
        if self.model is not None:
            self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """
        Load model from disk.

        Args:
            filepath: Path to load the model from
        """
        pass

    def preprocess_frames(self, frames: np.ndarray) -> np.ndarray:
        """
        Preprocess video frames for model input.

        Args:
            frames: Raw video frames

        Returns:
            Preprocessed frames
        """
        return frames

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.

        Returns:
            Dictionary with model metadata
        """
        return {
            "name": self.model_name,
            "is_trained": self.is_trained,
            "type": self.__class__.__name__,
        }

