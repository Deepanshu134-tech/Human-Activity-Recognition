"""
Configuration and constants for Human Activity Recognition System.
"""

# Activity classes supported by the system
ACTIVITY_CLASSES = [
    "Walking",
    "Running",
    "Sitting",
    "Standing",
    "Jumping",
    "Waving",
    "Clapping",
    "Falling",
    "Unknown",
]

# Activity class to index mapping
ACTIVITY_TO_IDX = {activity: idx for idx, activity in enumerate(ACTIVITY_CLASSES)}
IDX_TO_ACTIVITY = {idx: activity for idx, activity in enumerate(ACTIVITY_CLASSES)}

# MediaPipe Pose configuration
MEDIAPIPE_CONFIG = {
    "static_image_mode": False,
    "model_complexity": 1,  # 0=Lite, 1=Full, 2=Heavy
    "enable_segmentation": False,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}

# Video processing configuration
VIDEO_CONFIG = {
    "target_fps": 30,
    "frame_width": 224,
    "frame_height": 224,
    "sequence_length": 16,  # Number of frames per sequence for LSTM
    "frame_skip": 2,  # Process every Nth frame
    "max_frames": 300,  # Max frames to process per video
}

# Pose keypoint indices (MediaPipe Pose)
POSE_KEYPOINTS = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# Key connections for skeleton visualization
POSE_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
]

# Rule-based thresholds for activity classification
RULE_THRESHOLDS = {
    "speed_walking_min": 0.8,  # Normalized speed threshold for walking
    "speed_running_min": 2.0,  # Normalized speed threshold for running
    "jumping_height_min": 0.15,  # Minimum vertical displacement for jump
    "waving_angle_min": 45,  # Minimum arm angle for waving (degrees)
    "sitting_hip_angle_max": 100,  # Max hip angle for sitting
    "standing_hip_angle_min": 160,  # Min hip angle for standing
    "falling_speed_threshold": 3.0,  # Speed threshold for fall detection
    "clapping_wrist_distance": 0.15,  # Max wrist distance for clapping
}

# Colors for visualization (BGR format)
ACTIVITY_COLORS = {
    "Walking": (0, 255, 255),  # Yellow
    "Running": (0, 0, 255),  # Red
    "Sitting": (255, 0, 0),  # Blue
    "Standing": (0, 255, 0),  # Green
    "Jumping": (255, 0, 255),  # Purple
    "Waving": (255, 165, 0),  # Orange
    "Clapping": (0, 165, 255),  # Gold
    "Falling": (0, 0, 0),  # Black
    "Unknown": (128, 128, 128),  # Gray
}

# Model paths
MODEL_PATHS = {
    "mediapipe_rule": None,  # Rule-based, no model file
    "mediapipe_lstm": "saved_models/mediapipe_lstm.h5",
    "cnn_lstm": "saved_models/cnn_lstm.h5",
    "conv3d": "saved_models/conv3d.h5",
    "movenet_lstm": "saved_models/movenet_lstm.h5",
}

# Streamlit UI configuration
STREAMLIT_CONFIG = {
    "page_title": "Human Activity Recognition",
    "page_icon": "🏃",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Dataset configurations
DATASET_CONFIG = {
    "ucf101": {
        "name": "UCF101",
        "num_classes": 101,
        "url": "https://www.crcv.ucf.edu/data/UCF101.php",
        "description": "101 action categories, 13,320 videos",
    },
    "hmdb51": {
        "name": "HMDB51",
        "num_classes": 51,
        "url": "https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/",
        "description": "51 action categories, 6,849 videos",
    },
    "kinetics400": {
        "name": "Kinetics-400",
        "num_classes": 400,
        "url": "https://deepmind.com/research/open-source/kinetics",
        "description": "400 action categories, 300,000+ video clips",
    },
}

# Confidence threshold for displaying predictions
CONFIDENCE_THRESHOLD = 0.3

# Buffer size for webcam prediction smoothing
PREDICTION_BUFFER_SIZE = 10

