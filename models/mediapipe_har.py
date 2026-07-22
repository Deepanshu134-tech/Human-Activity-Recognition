"""
MediaPipe-based Human Activity Recognition model.
Combines MediaPipe Pose landmarks with rule-based classification
and optional LSTM sequence learning.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import cv2

from models.base_model import BaseHARModel
from config import (
    ACTIVITY_CLASSES,
    ACTIVITY_TO_IDX,
    IDX_TO_ACTIVITY,
    RULE_THRESHOLDS,
    PREDICTION_BUFFER_SIZE,
    CONFIDENCE_THRESHOLD,
    POSE_KEYPOINTS,
)
from utils.pose_utils import PoseExtractor, PoseTracker, PoseFeatures, MEDIAPIPE_AVAILABLE, TRACKING_STATUS


class RuleBasedClassifier:
    """
    Rule-based activity classifier using pose landmark features.
    Uses geometric heuristics to classify common activities.
    """

    def __init__(self):
        self.prev_hip_center = None
        self.prev_shoulder_center = None
        self.speed_buffer = deque(maxlen=10)
        self.vertical_buffer = deque(maxlen=10)

    def classify(
        self, landmarks: np.ndarray, features: Dict[str, float]
    ) -> Tuple[str, float]:
        """
        Classify activity based on pose landmarks and derived features.

        Args:
            landmarks: Array of shape (33, 3) with pose landmarks
            features: Dictionary of computed features

        Returns:
            Tuple of (activity_label, confidence_score)
        """
        if landmarks is None or len(landmarks) == 0:
            return "Unknown", 0.0

        # Extract key points
        try:
            left_shoulder = landmarks[POSE_KEYPOINTS["left_shoulder"]]
            right_shoulder = landmarks[POSE_KEYPOINTS["right_shoulder"]]
            left_hip = landmarks[POSE_KEYPOINTS["left_hip"]]
            right_hip = landmarks[POSE_KEYPOINTS["right_hip"]]
            left_knee = landmarks[POSE_KEYPOINTS["left_knee"]]
            right_knee = landmarks[POSE_KEYPOINTS["right_knee"]]
            left_ankle = landmarks[POSE_KEYPOINTS["left_ankle"]]
            right_ankle = landmarks[POSE_KEYPOINTS["right_ankle"]]
            left_wrist = landmarks[POSE_KEYPOINTS["left_wrist"]]
            right_wrist = landmarks[POSE_KEYPOINTS["right_wrist"]]
            left_elbow = landmarks[POSE_KEYPOINTS["left_elbow"]]
            right_elbow = landmarks[POSE_KEYPOINTS["right_elbow"]]
            nose = landmarks[POSE_KEYPOINTS["nose"]]
        except (IndexError, KeyError):
            return "Unknown", 0.0

        # Compute hip center and shoulder center
        hip_center = (left_hip + right_hip) / 2
        shoulder_center = (left_shoulder + right_shoulder) / 2

        # Update buffers
        if self.prev_hip_center is not None:
            hip_movement = np.linalg.norm(hip_center[:2] - self.prev_hip_center[:2])
            self.speed_buffer.append(hip_movement)

        vertical_movement = features.get("vertical_movement", 0)
        self.vertical_buffer.append(abs(vertical_movement))

        self.prev_hip_center = hip_center
        self.prev_shoulder_center = shoulder_center

        # Compute features
        avg_speed = np.mean(self.speed_buffer) if self.speed_buffer else 0
        avg_vertical = np.mean(self.vertical_buffer) if self.vertical_buffer else 0

        # Compute angles
        hip_angle = self._compute_angle(
            shoulder_center, hip_center, (left_knee + right_knee) / 2
        )

        # Left arm angle from vertical
        left_arm_vec = left_wrist - left_shoulder
        left_arm_angle = self._compute_angle(
            left_shoulder, left_shoulder + np.array([0, -1, 0]), left_wrist
        )

        # Right arm angle from vertical
        right_arm_vec = right_wrist - right_shoulder
        right_arm_angle = self._compute_angle(
            right_shoulder, right_shoulder + np.array([0, -1, 0]), right_wrist
        )

        # Compute wrist distance for clapping
        wrist_distance = np.linalg.norm(left_wrist[:2] - right_wrist[:2])

        # Rule-based classification with confidence scores
        scores = {}
        
        # Check Sitting
        if hip_angle < RULE_THRESHOLDS["sitting_hip_angle_max"]:
            # Also check knee bend
            left_knee_angle = self._compute_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = self._compute_angle(right_hip, right_knee, right_ankle)
            if left_knee_angle < 120 or right_knee_angle < 120:
                scores["Sitting"] = min(1.0, max(0.5, 1.0 - hip_angle / 100))
        
        # Check Standing
        if hip_angle > RULE_THRESHOLDS["standing_hip_angle_min"]:
            knee_angle = self._compute_angle(left_hip, left_knee, left_ankle)
            if knee_angle > 150 and avg_speed < 0.3:
                scores["Standing"] = min(1.0, 0.7 + 0.3 * (hip_angle - 160) / 20)

        # Check Running vs Walking
        if avg_speed > RULE_THRESHOLDS["speed_running_min"]:
            scores["Running"] = min(1.0, 0.6 + 0.4 * min(1.0, avg_speed / 5.0))
        elif avg_speed > RULE_THRESHOLDS["speed_walking_min"]:
            scores["Walking"] = min(0.9, 0.4 + 0.5 * (avg_speed - 0.8) / 1.2)

        # Check Jumping
        if avg_vertical > RULE_THRESHOLDS["jumping_height_min"]:
            scores["Jumping"] = min(1.0, 0.5 + 0.5 * min(1.0, avg_vertical / 0.5))

        # Check Waving
        if left_arm_angle > RULE_THRESHOLDS["waving_angle_min"] or \
           right_arm_angle > RULE_THRESHOLDS["waving_angle_min"]:
            scores["Waving"] = min(0.9, 0.4 + 0.5 * max(left_arm_angle, right_arm_angle) / 180)

        # Check Clapping
        if wrist_distance < RULE_THRESHOLDS["clapping_wrist_distance"]:
            scores["Clapping"] = min(0.95, 0.5 + 0.5 * (1.0 - wrist_distance / 0.15))

        # Check Falling
        if avg_speed > RULE_THRESHOLDS["falling_speed_threshold"]:
            # Check if body is horizontal (hip near ground level)
            hip_height = hip_center[1]
            if hip_height > 0.5:  # Normalized coordinate, higher means lower in image
                scores["Falling"] = min(1.0, 0.6 + 0.4 * min(1.0, avg_speed / 5.0))

        # If no rules matched, return Unknown
        if not scores:
            return "Unknown", 0.0

        # Get highest scoring activity
        best_activity = max(scores, key=scores.get)
        best_confidence = scores[best_activity]

        return best_activity, best_confidence

    def _compute_angle(
        self, a: np.ndarray, b: np.ndarray, c: np.ndarray
    ) -> float:
        """
        Compute angle between vectors BA and BC.

        Args:
            a: Point A
            b: Vertex point B
            c: Point C

        Returns:
            Angle in degrees
        """
        ba = a[:2] - b[:2]
        bc = c[:2] - b[:2]
        
        dot_product = np.dot(ba, bc)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
            
        cos_angle = dot_product / (norm_ba * norm_bc)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        return np.degrees(np.arccos(cos_angle))


class MediaPipeHAR(BaseHARModel):
    """
    Human Activity Recognition using MediaPipe Pose landmarks.
    
    Features:
    - Real-time pose landmark extraction
    - Rule-based activity classification
    - Temporal smoothing with prediction buffer
    - Optional LSTM-based sequence classification
    """

    def __init__(self, use_lstm: bool = False):
        super().__init__(model_name="mediapipe_har")
        self.use_lstm = use_lstm
        self.pose_extractor = PoseExtractor()
        self.rule_classifier = RuleBasedClassifier()
        self.prediction_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)
        self.feature_history = deque(maxlen=30)  # For temporal smoothing
        self.lstm_model = None

    def predict(
        self, frames: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from video frames using MediaPipe + rules.

        Args:
            frames: numpy array of shape (num_frames, height, width, channels)

        Returns:
            Tuple of (predicted_activity, confidence_score, all_probabilities)
        """
        activities = []
        confidences = []

        for frame in frames:
            # Extract pose landmarks
            landmarks = self.pose_extractor.extract_landmarks(frame)
            
            if landmarks is not None:
                # Compute pose features
                features = PoseFeatures.compute_all(landmarks)
                
                # Classify using rules
                activity, confidence = self.rule_classifier.classify(
                    landmarks, features
                )
                activities.append(activity)
                confidences.append(confidence)
                
                # Store features for LSTM
                if self.use_lstm:
                    self.feature_history.append(features)

        # Aggregate predictions over all frames
        if not activities:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Use voting with confidence weighting
        activity_votes = {}
        for act, conf in zip(activities, confidences):
            if act not in activity_votes:
                activity_votes[act] = {"votes": 0, "total_confidence": 0.0}
            activity_votes[act]["votes"] += 1
            activity_votes[act]["total_confidence"] += conf

        total_frames = len(activities)
        probabilities = {}

        for activity in ACTIVITY_CLASSES:
            if activity in activity_votes:
                vote_ratio = activity_votes[activity]["votes"] / total_frames
                avg_confidence = (
                    activity_votes[activity]["total_confidence"]
                    / activity_votes[activity]["votes"]
                )
                probabilities[activity] = vote_ratio * avg_confidence
            else:
                probabilities[activity] = 0.0

        # Get best prediction
        best_activity = max(probabilities, key=probabilities.get)
        best_confidence = probabilities[best_activity]

        # Apply temporal smoothing
        self.prediction_buffer.append(best_activity)
        smoothed_activity = self._smooth_prediction()

        return smoothed_activity, best_confidence, probabilities

    def predict_from_pose(
        self, pose_sequence: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict activity from pose landmark sequence.

        Args:
            pose_sequence: numpy array of shape (num_frames, 33, 3)

        Returns:
            Tuple of (predicted_activity, confidence_score, all_probabilities)
        """
        if self.use_lstm and self.lstm_model is not None:
            return self._predict_lstm(pose_sequence)

        # Fall back to frame-by-frame rule-based
        activities = []
        confidences = []

        for landmarks in pose_sequence:
            features = PoseFeatures.compute_all(landmarks)
            activity, confidence = self.rule_classifier.classify(landmarks, features)
            activities.append(activity)
            confidences.append(confidence)

        # Aggregate
        if not activities:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        activity_votes = {}
        for act, conf in zip(activities, confidences):
            if act not in activity_votes:
                activity_votes[act] = {"votes": 0, "total_confidence": 0.0}
            activity_votes[act]["votes"] += 1
            activity_votes[act]["total_confidence"] += conf

        total = len(activities)
        probabilities = {}
        for activity in ACTIVITY_CLASSES:
            if activity in activity_votes:
                vr = activity_votes[activity]["votes"] / total
                ac = (
                    activity_votes[activity]["total_confidence"]
                    / activity_votes[activity]["votes"]
                )
                probabilities[activity] = vr * ac
            else:
                probabilities[activity] = 0.0

        best = max(probabilities, key=probabilities.get)
        return best, probabilities[best], probabilities

    def _predict_lstm(
        self, pose_sequence: np.ndarray
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict using LSTM model.
        """
        if self.lstm_model is None:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Prepare input
        features = []
        for landmarks in pose_sequence:
            f = PoseFeatures.compute_all(landmarks)
            feature_vector = PoseFeatures.to_vector(f)
            features.append(feature_vector)

        if len(features) < 16:
            # Pad with zeros if not enough frames
            padding = [(0.0,) * len(features[0])] * (16 - len(features))
            features = padding + features

        features = np.array(features[-16:]).astype(np.float32)
        features = features.reshape(1, 16, -1)

        # Predict
        predictions = self.lstm_model.predict(features, verbose=0)[0]
        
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

    def _smooth_prediction(self) -> str:
        """
        Smooth predictions using majority voting over buffer.

        Returns:
            Smoothed activity label
        """
        if not self.prediction_buffer:
            return "Unknown"

        # Count occurrences in buffer
        from collections import Counter
        counter = Counter(self.prediction_buffer)
        most_common = counter.most_common(1)

        if most_common:
            # Only smooth if majority > threshold
            activity, count = most_common[0]
            if count >= len(self.prediction_buffer) * 0.4:
                return activity

        return self.prediction_buffer[-1]

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, List[float]]:
        """
        Train the LSTM model (if enabled).

        Args:
            X_train: Training data (pose sequences)
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            **kwargs: Training parameters

        Returns:
            Training history
        """
        if not self.use_lstm:
            return {"message": ["Rule-based classifier does not require training"]}

        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError(
                "TensorFlow is required for LSTM training. "
                "Install with: pip install tensorflow"
            )

        # Build LSTM model
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(ACTIVITY_CLASSES)

        self.lstm_model = keras.Sequential(
            [
                keras.layers.Input(shape=input_shape),
                keras.layers.LSTM(128, return_sequences=True),
                keras.layers.Dropout(0.3),
                keras.layers.LSTM(64, return_sequences=False),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )

        self.lstm_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        # Train
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=10,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
        ]

        history = self.lstm_model.fit(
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
        """
        Evaluate model performance.

        Args:
            X_test: Test data
            y_test: Test labels

        Returns:
            Dictionary of evaluation metrics
        """
        if self.use_lstm and self.lstm_model is not None:
            loss, accuracy = self.lstm_model.evaluate(X_test, y_test, verbose=0)
            return {"loss": loss, "accuracy": accuracy}

        # For rule-based, evaluate frame-by-frame
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        predictions = []
        for pose_seq in X_test:
            act, _, _ = self.predict_from_pose(pose_seq)
            predictions.append(ACTIVITY_TO_IDX.get(act, len(ACTIVITY_CLASSES) - 1))

        accuracy = accuracy_score(y_test, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="weighted", zero_division=0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        }

    def process_video_pipeline(
        self, frames: np.ndarray
    ) -> Tuple[str, float, Dict[str, float], List[Dict[str, Any]]]:
        """
        Process raw video footage using temporal pose tracking pipeline.
        Uses PoseTracker with VIDEO mode for smooth tracking across frames.

        Args:
            frames: numpy array of shape (num_frames, height, width, channels) - raw BGR frames

        Returns:
            Tuple of (overall_activity, overall_confidence, all_probabilities, frame_predictions)
            where frame_predictions is a list of dicts with frame-level results
        """
        pose_tracker = PoseTracker()
        frame_predictions = []
        activities = []
        confidences = []

        for frame_idx, frame in enumerate(frames):
            # Track landmarks using temporal pipeline
            landmarks, tracking_status = pose_tracker.track(frame)

            if landmarks is not None:
                # Compute features from tracked landmarks
                features = PoseFeatures.compute_all(landmarks)
                
                # Classify using rules
                activity, confidence = self.rule_classifier.classify(landmarks, features)
                
                # Apply tracking-aware confidence boost
                if tracking_status == TRACKING_STATUS["TRACKING"]:
                    confidence = min(1.0, confidence * 1.15)  # Boost confidence during active tracking
                
                activities.append(activity)
                confidences.append(confidence)
                
                # Draw landmarks on frame
                h, w = frame.shape[:2]
                annotated = frame.copy()
                denorm = landmarks.copy()
                denorm[:, 0] *= w
                denorm[:, 1] *= h
                from config import POSE_CONNECTIONS
                for connection in POSE_CONNECTIONS:
                    s, e = connection
                    if s < len(denorm) and e < len(denorm):
                        sp = (int(denorm[s][0]), int(denorm[s][1]))
                        ep = (int(denorm[e][0]), int(denorm[e][1]))
                        cv2.line(annotated, sp, ep, (0, 255, 0), 2)
                for lm in denorm:
                    x, y = int(lm[0]), int(lm[1])
                    cv2.circle(annotated, (x, y), 4, (255, 0, 0), -1)
                
                # Draw tracking status on frame
                tracking_color = {
                    TRACKING_STATUS["TRACKING"]: (0, 255, 0),
                    TRACKING_STATUS["DETECTED"]: (0, 255, 255),
                    TRACKING_STATUS["LOST"]: (0, 0, 255),
                    TRACKING_STATUS["INIT"]: (255, 255, 0),
                }.get(tracking_status, (128, 128, 128))
                
                status_display = f"Tracking: {tracking_status.upper()}"
                cv2.putText(
                    annotated, status_display, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, tracking_color, 2
                )
                
                self._draw_prediction(annotated, activity, confidence)
                
            else:
                activity = "Unknown"
                confidence = 0.0
                annotated = frame.copy()
                cv2.putText(
                    annotated, "NO POSE DETECTED", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                )

            # Build probabilities
            probabilities = {a: 0.0 for a in ACTIVITY_CLASSES}
            probabilities[activity] = confidence

            # Store per-frame prediction
            frame_predictions.append({
                "frame": frame_idx,
                "activity": activity,
                "confidence": confidence,
                "probabilities": probabilities,
                "tracking_status": tracking_status,
                "annotated_frame": annotated,
            })

            # Add to buffer and smooth
            self.prediction_buffer.append(activity)
            smoothed_activity = self._smooth_prediction()
            activities[-1] = smoothed_activity if activities else activity

        # Aggregate overall results
        if not activities:
            return "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}, []

        # Get tracking quality metrics
        tracking_quality = pose_tracker.get_tracking_quality()

        # Weighted voting for overall activity
        activity_votes = {}
        for act, conf in zip(activities, confidences):
            if act not in activity_votes:
                activity_votes[act] = {"votes": 0, "total_confidence": 0.0}
            activity_votes[act]["votes"] += 1
            activity_votes[act]["total_confidence"] += conf

        total_frames = len(activities)
        overall_probabilities = {}
        for activity in ACTIVITY_CLASSES:
            if activity in activity_votes:
                vr = activity_votes[activity]["votes"] / total_frames
                ac = activity_votes[activity]["total_confidence"] / activity_votes[activity]["votes"]
                overall_probabilities[activity] = vr * ac * (0.8 + 0.2 * tracking_quality["tracking_rate"])
            else:
                overall_probabilities[activity] = 0.0

        best_activity = max(overall_probabilities, key=overall_probabilities.get)
        best_confidence = overall_probabilities[best_activity]

        pose_tracker.release()
        
        # Store tracking quality in session for UI
        self._last_tracking_quality = tracking_quality

        return best_activity, best_confidence, overall_probabilities, frame_predictions

    def process_frame_with_tracking(
        self, frame: np.ndarray, pose_tracker: Optional['PoseTracker'] = None
    ) -> Tuple[np.ndarray, str, float, Dict[str, float], str]:
        """
        Process a single frame using tracking-aware pipeline.
        Maintains temporal consistency by optionally reusing a PoseTracker.

        Args:
            frame: Input BGR frame
            pose_tracker: Optional PoseTracker instance for temporal tracking

        Returns:
            Tuple of (annotated_frame, activity, confidence, probabilities, tracking_status)
        """
        # Create tracker if not provided
        if pose_tracker is None:
            if not hasattr(self, '_tracker'):
                self._tracker = PoseTracker()
            pose_tracker = self._tracker

        # Track landmarks
        landmarks, tracking_status = pose_tracker.track(frame)

        if landmarks is None:
            # Fallback to per-frame detection
            annotated_frame, landmarks = self.pose_extractor.draw_landmarks(frame)
            if landmarks is None:
                return annotated_frame, "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}, tracking_status
            tracking_status = TRACKING_STATUS["DETECTED"]

        # Compute features and classify
        features = PoseFeatures.compute_all(landmarks)
        activity, confidence = self.rule_classifier.classify(landmarks, features)

        # Boost confidence during active tracking
        if tracking_status == TRACKING_STATUS["TRACKING"]:
            confidence = min(1.0, confidence * 1.15)

        # Build probabilities
        probabilities = {a: 0.0 for a in ACTIVITY_CLASSES}
        probabilities[activity] = confidence

        # Draw landmarks on frame
        annotated_frame, _ = self.pose_extractor.draw_landmarks(frame, landmarks)

        # Add tracking status overlay
        tracking_color = {
            TRACKING_STATUS["TRACKING"]: (0, 255, 0),
            TRACKING_STATUS["DETECTED"]: (0, 255, 255),
            TRACKING_STATUS["LOST"]: (0, 0, 255),
            TRACKING_STATUS["INIT"]: (255, 255, 0),
        }.get(tracking_status, (128, 128, 128))
        
        cv2.putText(
            annotated_frame, f"TRK: {tracking_status.upper()}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, tracking_color, 1
        )

        # Add to buffer and smooth
        self.prediction_buffer.append(activity)
        smoothed = self._smooth_prediction()

        # Draw prediction on frame
        self._draw_prediction(annotated_frame, smoothed, confidence)

        return annotated_frame, smoothed, confidence, probabilities, tracking_status

    def get_tracking_quality(self) -> Dict[str, Any]:
        """Get tracking quality metrics from the last video pipeline run."""
        return getattr(self, '_last_tracking_quality', {
            "status": TRACKING_STATUS["LOST"],
            "tracked_frames": 0,
            "lost_frames": 0,
            "tracking_rate": 0.0,
            "is_tracking": False,
        })

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, str, float, Dict[str, float]]:
        """
        Process a single frame and return annotated frame with prediction.

        Args:
            frame: Input BGR frame

        Returns:
            Tuple of (annotated_frame, activity, confidence, probabilities)
        """
        # Extract landmarks
        annotated_frame, landmarks = self.pose_extractor.draw_landmarks(frame)

        if landmarks is None:
            return annotated_frame, "Unknown", 0.0, {a: 0.0 for a in ACTIVITY_CLASSES}

        # Compute features and classify
        features = PoseFeatures.compute_all(landmarks)
        activity, confidence = self.rule_classifier.classify(landmarks, features)

        # Build probabilities dictionary
        probabilities = {a: 0.0 for a in ACTIVITY_CLASSES}
        probabilities[activity] = confidence

        # Add to buffer and smooth
        self.prediction_buffer.append(activity)
        smoothed = self._smooth_prediction()

        # Draw prediction on frame
        self._draw_prediction(annotated_frame, smoothed, confidence)

        return annotated_frame, smoothed, confidence, probabilities

    def _draw_prediction(
        self, frame: np.ndarray, activity: str, confidence: float
    ) -> None:
        """
        Draw prediction text on frame.

        Args:
            frame: Image frame to draw on
            activity: Predicted activity label
            confidence: Confidence score
        """
        from config import ACTIVITY_COLORS

        color = ACTIVITY_COLORS.get(activity, (128, 128, 128))

        # Background for text
        text = f"{activity}: {confidence:.2%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (10, 10), (tw + 20, th + 20), (0, 0, 0), -1)

        # Draw text
        cv2.putText(
            frame,
            text,
            (15, th + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

        # Draw confidence bar
        bar_width = int(200 * confidence)
        cv2.rectangle(frame, (10, th + 30), (10 + bar_width, th + 40), color, -1)
        cv2.putText(
            frame,
            f"Confidence: {confidence:.2%}",
            (15, th + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

