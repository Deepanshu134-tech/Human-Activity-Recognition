"""
MoveNet + LSTM model for Human Activity Recognition.
Uses TensorFlow MoveNet for pose estimation, then LSTM for temporal classification.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import os
from collections import deque

from models.base_model import BaseHARModel
from config import (
    ACTIVITY_CLASSES,
    ACTIVITY_TO_IDX,
    IDX_TO_ACTIVITY,
    VIDEO_CONFIG,
    PREDICTION_BUFFER_SIZE,
)


class MoveNetLSTM(BaseHARModel):
    """
    MoveNet + LSTM architecture for activity recognition.
    
    MoveNet provides fast and accurate pose estimation.
    LSTM learns temporal patterns from pose keypoint sequences.
    
    Features:
    - Lightning-fast pose estimation with MoveNet
    - Temporal modeling with stacked LSTM
    - Suitable for real-time applications
    """

    def __init__(self, sequence_length: int = 30):
        super().__init__(model_name="movenet_lstm")
        
        self.sequence_length = sequence_length
        self.num_classes = len(ACTIVITY_CLASSES)
        self.num_keypoints = 17  # MoveNet uses 17 keypoints
        self.feature_dim = self.num_keypoints * 3  # (x, y, confidence) per keypoint

        self.movenet = None
        self.prediction_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)
        self._build_model()

    def _load_movenet(self) -> None:
        """Load MoveNet pose estimation model."""
        try:
            import tensorflow as tf
            import tensorflow_hub as hub

            # Use Lightning model for speed
            model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
            self.movenet = hub.load(model_url).signatures["serving_default"]
        except ImportError:
            raise ImportError(
                "TensorFlow and TensorFlow Hub are required for MoveNet. "
                "Install with: pip install tensorflow tensorflow-hub"
            )
        except Exception as e:
            print(f"Warning: Could not load MoveNet: {e}")
            self.movenet = None

    def _build_model(self) -> None:
        """Build LSTM model for temporal classification."""
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow is required for MoveNet+LSTM model.")

        inputs = keras.layers.Input(shape=(self.sequence_length, self.feature_dim))

        # LSTM layers
        x = keras.layers.LSTM(128, return_sequences=True)(inputs)
        x = keras.layers.Dropout(0.3)(x)
        x = keras.layers.LSTM(64, return_sequences=True)(x)
        x = keras.layers.Dropout(0.3)(x)
        x = keras.layers.LSTM(32, return_sequences=False)(x)
        x = keras.layers.Dropout(0.3)(x)

        # Dense layers
        x = keras.layers.Dense(64, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dropout(0.3)(x)
        x = keras.layers.Dense(32, activation="relu")(x)

        # Output
        outputs = keras.layers.Dense(
            self.num_classes, activation="softmax"
        )(x)

        self.model = keras.Model(inputs=inputs, outputs=outputs)

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def _preprocess_for_movenet(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for MoveNet input.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Preprocessed tensor
        """
        try:
            import tensorflow as tf
        except ImportError:
            return frame

        # Convert to RGB if needed
        if frame.shape[-1] == 3 and frame.dtype == np.uint8:
            frame = tf.image.resize_with_pad(
                tf.convert_to_tensor(frame), 192, 192
            )
        elif frame.dtype != np.uint8:
            frame = tf.cast(frame * 255, tf.uint8)
            frame = tf.image.resize_with_pad(frame, 192, 192)

        # Add batch dimension
        frame = tf.expand_dims(frame, axis=0)
        frame = tf.cast(frame, tf.int32)

        return frame

    def extract_keypoints(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract MoveNet keypoints from a frame.

        Args:
            frame: Input frame

        Returns:
            Array of shape (17, 3) with (y, x, confidence) for each keypoint
        """
        if self.movenet is None:
            self._load_movenet()
            if self.movenet is None:
                return None

        try:
            import tensorflow as tf
        except ImportError:
            return None

        # Preprocess
        input_tensor = self._preprocess_for_movenet(frame)

        # Run inference
        outputs = self.movenet(input_tensor)
        keypoints = outputs["output_0"].numpy()

        # Reshape: (1, 1, 17, 3) -> (17, 3)
        keypoints = keypoints[0, 0]

        return keypoints

    def predict(
        self, frames: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from video frames.

        Args:
            frames: Array of frames (num_frames, H, W, C)

        Returns:
            Tuple of (predicted_activity, confidence, probabilities)
        """
        if self.model is None:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Extract keypoints from each frame
        keypoint_sequence = []
        for frame in frames:
            kp = self.extract_keypoints(frame)
            if kp is not None:
                keypoint_sequence.append(kp.flatten())

        if len(keypoint_sequence) == 0:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Pad or truncate to sequence length
        keypoint_sequence = np.array(keypoint_sequence)
        if len(keypoint_sequence) < self.sequence_length:
            padding = np.zeros(
                (self.sequence_length - len(keypoint_sequence), self.feature_dim)
            )
            keypoint_sequence = np.concatenate([padding, keypoint_sequence], axis=0)
        else:
            keypoint_sequence = keypoint_sequence[: self.sequence_length]

        # Add batch dimension
        input_data = np.expand_dims(keypoint_sequence, axis=0).astype(np.float32)

        # Predict
        predictions = self.model.predict(input_data, verbose=0)[0]

        # Build probabilities
        probabilities = {}
        for i, activity in enumerate(ACTIVITY_CLASSES):
            if i < len(predictions):
                probabilities[activity] = float(predictions[i])
            else:
                probabilities[activity] = 0.0

        best_idx = int(np.argmax(predictions))
        best_activity = (
            ACTIVITY_CLASSES[best_idx]
            if best_idx < len(ACTIVITY_CLASSES)
            else "Unknown"
        )
        best_confidence = float(np.max(predictions))

        return best_activity, best_confidence, probabilities

    def predict_from_pose(
        self, pose_sequence: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from keypoint sequence.

        Args:
            pose_sequence: Array of shape (num_frames, 17, 3)

        Returns:
            Tuple of (predicted_activity, confidence, probabilities)
        """
        if self.model is None:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Flatten keypoints
        num_frames = len(pose_sequence)
        features = pose_sequence.reshape(num_frames, -1)

        # Pad or truncate
        if num_frames < self.sequence_length:
            padding = np.zeros(
                (self.sequence_length - num_frames, self.feature_dim)
            )
            features = np.concatenate([padding, features], axis=0)
        else:
            features = features[: self.sequence_length]

        # Predict
        input_data = np.expand_dims(features, axis=0).astype(np.float32)
        predictions = self.model.predict(input_data, verbose=0)[0]

        probabilities = {}
        for i, activity in enumerate(ACTIVITY_CLASSES):
            if i < len(predictions):
                probabilities[activity] = float(predictions[i])
            else:
                probabilities[activity] = 0.0

        best_idx = int(np.argmax(predictions))
        best_activity = (
            ACTIVITY_CLASSES[best_idx]
            if best_idx < len(ACTIVITY_CLASSES)
            else "Unknown"
        )
        best_confidence = float(np.max(predictions))

        return best_activity, best_confidence, probabilities

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, List[float]]:
        """
        Train the LSTM model.

        Args:
            X_train: Training data (batch, seq_len, feature_dim)
            y_train: Training labels
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            **kwargs: Training parameters

        Returns:
            Training history
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow is required for training.")

        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=kwargs.get("patience", 10),
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=MODEL_PATHS["movenet_lstm"],
                monitor="val_accuracy" if X_val is not None else "accuracy",
                save_best_only=True,
            ),
        ]

        # Train
        history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=kwargs.get("epochs", 50),
            batch_size=kwargs.get("batch_size", 32),
            callbacks=callbacks,
            verbose=1,
        )

        self.is_trained = True
        return history.history

    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model on test data."""
        if self.model is None:
            return {"accuracy": 0.0, "loss": 0.0}

        try:
            loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
            return {"loss": loss, "accuracy": accuracy}
        except Exception:
            return {"accuracy": 0.0, "loss": 0.0}

    def save(self, filepath: str) -> None:
        """Save model to disk."""
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load model from disk."""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(filepath)
            self.is_trained = True
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {filepath}: {e}")

