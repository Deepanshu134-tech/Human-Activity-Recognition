"""
3D Convolutional Neural Network for Human Activity Recognition.
Processes spatiotemporal volumes directly using 3D convolutions.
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


class Conv3D(BaseHARModel):
    """
    3D CNN architecture for spatiotemporal activity recognition.
    
    Uses 3D convolutions to simultaneously learn spatial and temporal features
    from video clips. This is a state-of-the-art approach for action recognition.
    
    Input shape: (batch, depth/frames, height, width, channels)
    Output shape: (batch, num_classes)
    """

    def __init__(self, input_shape: Tuple[int, ...] = None):
        super().__init__(model_name="conv3d")
        
        if input_shape is None:
            self.input_shape = (
                VIDEO_CONFIG["sequence_length"],
                VIDEO_CONFIG["frame_height"],
                VIDEO_CONFIG["frame_width"],
                3,
            )
        else:
            self.input_shape = input_shape

        self.num_classes = len(ACTIVITY_CLASSES)
        self._build_model()

    def _build_model(self) -> None:
        """Build the 3D CNN architecture."""
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError(
                "TensorFlow is required for 3D CNN model. "
                "Install with: pip install tensorflow"
            )

        # Define input (depth, height, width, channels)
        inputs = keras.layers.Input(shape=self.input_shape)

        # First 3D Conv block
        x = keras.layers.Conv3D(
            32, kernel_size=(3, 3, 3), activation="relu", padding="same"
        )(inputs)
        x = keras.layers.MaxPooling3D(pool_size=(1, 2, 2))(x)
        x = keras.layers.BatchNormalization()(x)

        # Second 3D Conv block
        x = keras.layers.Conv3D(
            64, kernel_size=(3, 3, 3), activation="relu", padding="same"
        )(x)
        x = keras.layers.MaxPooling3D(pool_size=(2, 2, 2))(x)
        x = keras.layers.BatchNormalization()(x)

        # Third 3D Conv block
        x = keras.layers.Conv3D(
            128, kernel_size=(3, 3, 3), activation="relu", padding="same"
        )(x)
        x = keras.layers.MaxPooling3D(pool_size=(2, 2, 2))(x)
        x = keras.layers.BatchNormalization()(x)

        # Fourth 3D Conv block
        x = keras.layers.Conv3D(
            256, kernel_size=(3, 3, 3), activation="relu", padding="same"
        )(x)
        x = keras.layers.MaxPooling3D(pool_size=(2, 2, 2))(x)
        x = keras.layers.BatchNormalization()(x)

        # Global pooling and dense layers
        x = keras.layers.GlobalAveragePooling3D()(x)
        x = keras.layers.Dropout(0.5)(x)

        x = keras.layers.Dense(256, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dropout(0.4)(x)

        x = keras.layers.Dense(128, activation="relu")(x)
        x = keras.layers.Dropout(0.3)(x)

        # Output layer
        outputs = keras.layers.Dense(
            self.num_classes, activation="softmax"
        )(x)

        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs)

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="categorical_crossentropy",
            metrics=["accuracy", "top_5_accuracy"],
        )

    def predict(
        self, frames: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from video frames.

        Args:
            frames: Array of shape (batch, depth, H, W, C) or (depth, H, W, C)

        Returns:
            Tuple of (predicted_activity, confidence, probabilities)
        """
        if self.model is None:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Prepare input
        if frames.ndim == 4:
            if len(frames) < self.input_shape[0]:
                padding = np.repeat(
                    frames[:1], self.input_shape[0] - len(frames), axis=0
                )
                frames = np.concatenate([padding, frames], axis=0)
            else:
                frames = frames[: self.input_shape[0]]

            input_data = np.expand_dims(frames, axis=0).astype(np.float32)
        elif frames.ndim == 5:
            input_data = frames.astype(np.float32)
        else:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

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
        """3D CNN uses raw frames, not pose data."""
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
        Train the 3D CNN model.

        Args:
            X_train: Training data (batch, depth, H, W, C)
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
            from tensorflow.keras.utils import to_categorical
        except ImportError:
            raise ImportError("TensorFlow is required for training.")

        # Convert labels
        y_train_cat = to_categorical(y_train, self.num_classes)
        y_val_cat = (
            to_categorical(y_val, self.num_classes) if y_val is not None else None
        )

        # Data augmentation
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ])

        # Create dataset with augmentation
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train_cat))
        train_dataset = train_dataset.shuffle(1000).batch(
            kwargs.get("batch_size", 8)
        )
        train_dataset = train_dataset.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        ).prefetch(tf.data.AUTOTUNE)

        # Validation dataset
        val_dataset = None
        if X_val is not None:
            val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val_cat))
            val_dataset = val_dataset.batch(
                kwargs.get("batch_size", 8)
            ).prefetch(tf.data.AUTOTUNE)

        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=kwargs.get("patience", 15),
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=MODEL_PATHS["conv3d"],
                monitor="val_accuracy" if X_val is not None else "accuracy",
                save_best_only=True,
            ),
        ]

        # Train
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=kwargs.get("epochs", 50),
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
            from tensorflow.keras.utils import to_categorical
            y_test_cat = to_categorical(y_test, self.num_classes)
            loss, accuracy, top_5 = self.model.evaluate(
                X_test, y_test_cat, verbose=0
            )
            return {"loss": loss, "accuracy": accuracy, "top_5_accuracy": top_5}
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

