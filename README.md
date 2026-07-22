# Human Activity Recognition (HAR) System

An AI-powered system that recognizes human activities from video inputs using multiple deep learning approaches.

## Features

- **Video Upload**: Upload pre-recorded videos for activity classification
- **Live Webcam Prediction**: Real-time activity recognition using webcam
- **Multi-Model Support**: 
  - MediaPipe + Rule-based Classifier (lightweight, real-time)
  - MediaPipe + LSTM (temporal sequence learning)
  - CNN + LSTM (end-to-end deep learning)
  - 3D CNN (spatiotemporal feature learning)
- **Activity Detection**: Walking, Running, Sitting, Standing, Jumping, Waving, Clapping, Falling
- **Confidence Scores**: Per-class probability distribution
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score
- **Interactive Dashboard**: Streamlit-based UI

## Project Structure

```
human-activity-recognition/
├── app.py                    # Main Streamlit application
├── config.py                 # Configuration and constants
├── requirements.txt          # Python dependencies
├── README.md                 # Documentation
├── models/
│   ├── __init__.py
│   ├── base_model.py         # Abstract base model class
│   ├── cnn_lstm.py           # CNN + LSTM architecture
│   ├── conv3d.py             # 3D CNN architecture
│   ├── mediapipe_har.py      # MediaPipe + Rule-based + LSTM
│   └── movenet_lstm.py       # MoveNet + LSTM architecture
├── utils/
│   ├── __init__.py
│   ├── video_processor.py    # Video frame extraction & processing
│   ├── pose_utils.py         # Pose landmark extraction & feature engineering
│   └── evaluation.py         # Evaluation metrics computation
└── datasets/
    ├── __init__.py
    ├── data_loader.py         # Dataset loading utilities
    └── dataset_config.py      # Dataset configurations (UCF101, HMDB51, etc.)
```

## Installation

1. Clone the repository:
```bash
cd human-activity-recognition
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

### Modes

1. **Upload Video**: Upload a video file and get activity predictions
2. **Live Webcam**: Real-time activity recognition using your webcam
3. **Model Evaluation**: Compare model performance metrics

## AI Models

### 1. MediaPipe + Rule-Based (Default)
- Uses MediaPipe Pose for landmark extraction
- Rule-based heuristics for immediate classification
- Real-time capable, no training required
- **Accuracy**: ~70-80% for basic activities

### 2. MediaPipe + LSTM
- Extracts pose keypoints using MediaPipe
- LSTM learns temporal patterns from keypoint sequences
- Requires training on labeled pose data
- **Expected Accuracy**: ~85-90%

### 3. CNN + LSTM
- CNN extracts spatial features from video frames
- LSTM models temporal dynamics
- End-to-end deep learning approach
- **Expected Accuracy**: ~88-93%

### 4. 3D CNN
- Processes spatiotemporal volumes directly
- Captures motion features in 3D convolutions
- State-of-the-art for action recognition
- **Expected Accuracy**: ~90-95%

## Datasets

The system is designed to work with:
- **UCF101**: 101 action categories, 13,320 videos
- **HMDB51**: 51 action categories, 6,849 videos
- **Kinetics-400**: 400 action categories, 300,000+ clips
- **Custom Dataset**: Users can train on their own data

## Evaluation Metrics

- **Accuracy**: Overall prediction correctness
- **Precision**: Per-class positive prediction accuracy
- **Recall**: Per-class true positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions

## Training

To train a model on your own dataset:

```python
python train.py --model cnn_lstm --dataset ucf101 --epochs 50
```

## License

MIT License

