"""
CNN + LSTM model for Human Activity Recognition.
CNN extracts spatial features from individual frames,
while LSTM captures temporal dynamics across the sequence.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import os

from models.base_model import BaseHARModel
from config import (
    ACTIVITY_CLASSES,
    ACTIVITY_TO_IDX,
    IDX_TO_ACTIVITY,
    VIDEO_CONFIG,
    MODEL_PATHS,
)


class CNNLSTM(BaseHARModel):
    """
    CNN + LSTM architecture for video-based activity recognition.
    
    Architecture:
    - TimeDistributed CNN layers for spatial feature extraction
    - LSTM layers for temporal sequence learning
    - Dense layers for classification
    
    Input shape: (batch, sequence_length, height, width, channels)
    Output shape: (batch, num_classes)
    """

    def __init__(self, input_shape: Tuple[int, ...] = None):
        super().__init__(model_name="cnn_lstm")
        
        if input_shape is None:
            self.input_shape = (
                VIDEO_CONFIG["sequence_length"],
                VIDEO_CONFIG["frame_height"],
                VIDEO_CONFIG["frame_width"],
                3,
            )
        else:
            self.input_shape = input_shape

        self.sequence_length = self.input_shape[0]
        self.num_classes = len(ACTIVITY_CLASSES)
        self._build_model()

    def _build_model(self) -> None:
        """Build the CNN + LSTM architecture."""
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError(
                "TensorFlow is required for CNN+LSTM model. "
                "Install with: pip install tensorflow"
            )

        # Define input
        inputs = keras.layers.Input(shape=self.input_shape)

        # CNN for spatial feature extraction (per frame)
        cnn = keras.layers.TimeDistributed(
            keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")
        )(inputs)
        cnn = keras.layers.TimeDistributed(
            keras.layers.MaxPooling2D((2, 2))
        )(cnn)
        cnn = keras.layers.TimeDistributed(
            keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")
        )(cnn)
        cnn = keras.layers.TimeDistributed(
            keras.layers.MaxPooling2D((2, 2))
        )(cnn)
        cnn = keras.layers.TimeDistributed(
            keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")
        )(cnn)
        cnn = keras.layers.TimeDistributed(
            keras.layers.MaxPooling2D((2, 2))
        )(cnn)

        # Flatten spatial features
        cnn = keras.layers.TimeDistributed(
            keras.layers.GlobalAveragePooling2D()
        )(cnn)

        # Add batch normalization
        cnn = keras.layers.TimeDistributed(
            keras.layers.BatchNormalization()
        )(cnn)

        # Dropout for regularization
        cnn = keras.layers.TimeDistributed(
            keras.layers.Dropout(0.3)
        )(cnn)

        # LSTM for temporal modeling
        lstm = keras.layers.LSTM(128, return_sequences=True)(cnn)
        lstm = keras.layers.Dropout(0.3)(lstm)
        lstm = keras.layers.LSTM(64, return_sequences=False)(lstm)
        lstm = keras.layers.Dropout(0.3)(lstm)

        # Dense layers for classification
        dense = keras.layers.Dense(64, activation="relu")(lstm)
        dense = keras.layers.BatchNormalization()(dense)
        dense = keras.layers.Dropout(0.3)(dense)
        dense = keras.layers.Dense(32, activation="relu")(dense)

        # Output layer
        outputs = keras.layers.Dense(
            self.num_classes, activation="softmax"
        )(dense)

        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs)

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss="categorical_crossentropy",
            metrics=["accuracy", "top_5_accuracy"],
        )

    def predict(
        self, frames: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from video frames.

        Args:
            frames: Array of frames (num_frames, height, width, channels)
                    or (batch, seq_len, height, width, channels)

        Returns:
            Tuple of (predicted_activity, confidence, probabilities)
        """
        if self.model is None:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Prepare input
        if frames.ndim == 4:
            # Single sequence: (num_frames, H, W, C)
            if len(frames) < self.sequence_length:
                # Pad by repeating first frame
                padding = np.repeat(
                    frames[:1], self.sequence_length - len(frames), axis=0
                )
                frames = np.concatenate([padding, frames], axis=0)
            else:
                frames = frames[: self.sequence_length]

            input_data = np.expand_dims(frames, axis=0).astype(np.float32)
        elif frames.ndim == 5:
            input_data = frames.astype(np.float32)
        else:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Predict
        predictions = self.model.predict(input_data, verbose=0)[0]

        # Build probabilities dict
        probabilities = {}
        for i, activity in enumerate(ACTIVITY_CLASSES):
            if i < len(predictions):
                probabilities[activity] = float(predictions[i])
            else:
                probabilities[activity] = 0.0

        # Get best prediction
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
        CNN+LSTM uses raw frames, not pose data.
        Falls back to pose-based prediction if needed.

        Args:
            pose_sequence: Array of pose landmarks

        Returns:
            Tuple of (activity, confidence, probabilities)
        """
        return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, List[float]]:
        """
        Train the CNN+LSTM model.

        Args:
            X_train: Training data (batch, seq_len, H, W, C)
            y_train: Training labels (batch,)
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            **kwargs: Training parameters

        Returns:
            Training history
        """
        if self.model is None:
            raise RuntimeError("Model not built")

        # Convert labels to categorical
        from tensorflow.keras.utils import to_categorical

        y_train_cat = to_categorical(y_train, self.num_classes)
        y_val_cat = (
            to_categorical(y_val, self.num_classes) if y_val is not None else None
        )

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
                filepath=MODEL_PATHS["cnn_lstm"],
                monitor="val_accuracy" if X_val is not None else "accuracy",
                save_best_only=True,
            ),
        ]

        # Train
        history = self.model.fit(
            X_train,
            y_train_cat,
            validation_data=(X_val, y_val_cat) if X_val is not None else None,
            epochs=kwargs.get("epochs", 50),
            batch_size=kwargs.get("batch_size", 8),
            callbacks=callbacks,
            verbose=1,
        )

        self.is_trained = True
        return history.history

    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.

        Args:
            X_test: Test data
            y_test: Test labels

        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            return {"accuracy": 0.0, "loss": 0.0}

        from tensorflow.keras.utils import to_categorical

        y_test_cat = to_categorical(y_test, self.num_classes)
        loss, accuracy, top_5 = self.model.evaluate(X_test, y_test_cat, verbose=0)

        return {"loss": loss, "accuracy": accuracy, "top_5_accuracy": top_5}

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

