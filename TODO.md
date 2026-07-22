# TODO: Use MediaPipe Pipeline for Raw Footage Tracking

## Objective
Enhance MediaPipe pose pipeline to use VIDEO mode (temporal tracking) when processing raw footage, providing smoother, more consistent landmark tracking across frames.

## Steps

### [x] 1. Update `utils/pose_utils.py` - Add PoseTracker with VIDEO mode
- [x] Add `PoseTracker` class using `RunningMode.VIDEO` for temporal tracking
- [x] Add `track()` method with timestamp-based processing
- [x] Add tracking quality indicator (tracked vs re-detected vs lost)
- [x] Add landmark temporal smoothing utility

### [x] 2. Update `models/mediapipe_har.py` - Add video pipeline processing
- [x] Add `process_video_pipeline()` method for raw footage with temporal tracking
- [x] Add landmark smoothing across frames using temporal buffer
- [x] Add `process_frame_with_tracking()` for tracking-aware frame processing
- [x] Add tracking status to prediction output

### [x] 3. Update `app.py` - Use enhanced tracking pipeline
- [x] Update `analyze_video()` to use `PoseTracker` for temporal tracking
- [x] Show tracking quality metrics in completion status
- [x] Display tracking status overlay on video frames
- [x] Import POSE_CONNECTIONS for landmark visualization

### [x] 4. Update `utils/__init__.py` - Export new classes
- [x] Export `PoseTracker` from utils package

### [x] 5. Code review complete
- [x] All files verified for correctness
- [x] Graceful fallback when MediaPipe unavailable (PoseTracker uses PoseExtractor fallback)
- [x] Tracking status indicators integrated throughout
- [x] Temporal smoothing of landmarks across frames

