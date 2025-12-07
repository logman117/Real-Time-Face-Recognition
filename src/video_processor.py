"""
Video Processing Module
Real-time face detection and recognition from video sources
"""
import numpy as np
import cv2
import time
from typing import Dict, List, Tuple, Optional, Any


class VideoProcessor:
    """
    Video processor for real-time face recognition.
    Handles webcam, video files, and frame-by-frame processing.
    """

    def __init__(
        self,
        detector=None,
        aligner=None,
        encoder=None,
        matcher=None,
        target_fps: int = 30
    ):
        """
        Initialize video processor.

        Args:
            detector: FaceDetector instance
            aligner: FaceAligner instance
            encoder: FaceEncoder instance
            matcher: FaceMatcher instance
            target_fps: Target frames per second
        """
        self.detector = detector
        self.aligner = aligner
        self.encoder = encoder
        self.matcher = matcher
        self.target_fps = target_fps

        # Video capture
        self._cap = None
        self._writer = None

        # Settings
        self.frame_skip = 1
        self.detection_interval = 1
        self.tracking_enabled = False
        self.target_width = 640
        self.target_height = 480

        # Performance tracking
        self._frame_times = []
        self._last_time = None
        self._frame_count = 0

        # Caching for tracking
        self._last_detections = []

    def open(self, source) -> bool:
        """
        Open video source.

        Args:
            source: Video file path or camera index

        Returns:
            True if successful
        """
        try:
            if isinstance(source, str):
                if not os.path.exists(source):
                    return False
                self._cap = cv2.VideoCapture(source)
            else:
                self._cap = cv2.VideoCapture(source)

            return self._cap.isOpened()
        except Exception:
            return False

    def close(self) -> None:
        """Close video source."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from video source.

        Returns:
            Tuple of (success, frame)
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        return self._cap.read()

    def get_properties(self) -> Dict[str, Any]:
        """Get video properties."""
        if self._cap is None:
            return {}

        return {
            'fps': self._cap.get(cv2.CAP_PROP_FPS),
            'width': int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'frame_count': int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }

    def process_frame(
        self,
        frame: np.ndarray,
        return_detections: bool = False
    ) -> Any:
        """
        Process a single frame.

        Args:
            frame: Input frame
            return_detections: Whether to return detection info

        Returns:
            Annotated frame, optionally with detections
        """
        if frame is None:
            raise ValueError("Frame cannot be None")
        if frame.size == 0:
            raise ValueError("Frame cannot be empty")

        result_frame = frame.copy()
        detections = []

        # Detect faces
        if self.detector is not None:
            faces, scores = self.detector.detect(frame, return_scores=True)
        else:
            faces, scores = [], []

        # Process each face
        for bbox, score in zip(faces, scores):
            x, y, w, h = bbox
            identity = "Unknown"
            similarity = 0.0

            # Align and encode if components available
            if self.aligner is not None and self.encoder is not None and self.matcher is not None:
                try:
                    # Extract and align face
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        aligned = self.aligner.align(face_roi)
                        embedding = self.encoder.encode(aligned)
                        match_result = self.matcher.match(embedding, return_score=True)
                        if match_result[0]:
                            identity = match_result[0]
                            similarity = match_result[1]
                except Exception:
                    pass

            # Draw bounding box
            result_frame = self.draw_bbox(result_frame, bbox)

            # Draw label
            label = f"{identity}"
            if similarity > 0:
                label += f" ({similarity:.2f})"
            result_frame = self.draw_label(result_frame, label, (x, y - 10))

            detections.append({
                'bbox': bbox,
                'identity': identity,
                'confidence': score,
                'similarity': similarity
            })

        if return_detections:
            return result_frame, detections
        return result_frame

    def process_video(
        self,
        input_path: str,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process entire video file.

        Args:
            input_path: Input video path
            output_path: Output video path (optional)

        Returns:
            Processing statistics
        """
        if not self.open(input_path):
            return {'error': 'Failed to open video'}

        props = self.get_properties()
        fps = props.get('fps', 30)
        width = props.get('width', 640)
        height = props.get('height', 480)

        # Create writer if output specified
        writer = None
        if output_path:
            writer = self.create_writer(output_path, (width, height), fps)

        frames_processed = 0
        total_detections = 0
        start_time = time.time()

        while True:
            ret, frame = self.read()
            if not ret:
                break

            # Process frame
            result_frame, detections = self.process_frame(frame, return_detections=True)
            frames_processed += 1
            total_detections += len(detections)

            # Write frame
            if writer:
                writer.write(result_frame)

        elapsed = time.time() - start_time

        # Cleanup
        self.close()
        if writer:
            writer.release()

        return {
            'frames_processed': frames_processed,
            'total_detections': total_detections,
            'processing_fps': frames_processed / max(elapsed, 0.001),
            'elapsed_time': elapsed,
            'faces_detected': total_detections
        }

    # Settings methods
    def set_frame_skip(self, skip: int) -> None:
        """Set frame skip interval."""
        self.frame_skip = max(1, skip)

    def set_detection_interval(self, interval: int) -> None:
        """Set detection interval (run detection every N frames)."""
        self.detection_interval = max(1, interval)

    def enable_tracking(self, enabled: bool) -> None:
        """Enable/disable face tracking between detections."""
        self.tracking_enabled = enabled

    def set_resolution(self, width: int, height: int) -> None:
        """Set target resolution."""
        self.target_width = width
        self.target_height = height

    def resize_for_detection(
        self,
        frame: np.ndarray,
        max_size: int = 640
    ) -> np.ndarray:
        """
        Resize frame for faster detection.

        Args:
            frame: Input frame
            max_size: Maximum dimension

        Returns:
            Resized frame
        """
        h, w = frame.shape[:2]
        scale = max_size / max(h, w)

        if scale < 1:
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(frame, (new_w, new_h))

        return frame

    # Drawing methods
    def draw_bbox(
        self,
        frame: np.ndarray,
        bbox: List[int],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """Draw bounding box on frame."""
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame

    def draw_label(
        self,
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        font_scale: float = 0.6,
        thickness: int = 2
    ) -> np.ndarray:
        """Draw text label on frame."""
        cv2.putText(
            frame, text, position,
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness
        )
        return frame

    def draw_fps(
        self,
        frame: np.ndarray,
        fps: float,
        position: Tuple[int, int] = (10, 30)
    ) -> np.ndarray:
        """Draw FPS counter on frame."""
        return self.draw_label(frame, f"FPS: {fps:.1f}", position, (0, 255, 255))

    def draw_confidence(
        self,
        frame: np.ndarray,
        confidence: float,
        position: Tuple[int, int]
    ) -> np.ndarray:
        """Draw confidence score on frame."""
        return self.draw_label(frame, f"{confidence:.2f}", position, (255, 255, 0))

    # Video output
    def create_writer(
        self,
        path: str,
        size: Tuple[int, int],
        fps: float
    ) -> cv2.VideoWriter:
        """Create video writer."""
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        return cv2.VideoWriter(path, fourcc, fps, size)

    def write_frame(
        self,
        writer: cv2.VideoWriter,
        frame: np.ndarray
    ) -> None:
        """Write frame to video."""
        writer.write(frame)

    # Performance measurement
    def start_timer(self) -> None:
        """Start performance timer."""
        self._last_time = time.time()

    def calculate_fps(self) -> float:
        """Calculate current FPS."""
        if self._last_time is None:
            return 0.0

        elapsed = time.time() - self._last_time
        if elapsed > 0:
            return 1.0 / elapsed
        return 0.0

    def record_frame_time(self, time_sec: float) -> None:
        """Record frame processing time."""
        self._frame_times.append(time_sec)
        if len(self._frame_times) > 100:
            self._frame_times.pop(0)

    def measure_frame_time(self, frame: np.ndarray) -> float:
        """Measure time to process a frame."""
        start = time.time()
        self.process_frame(frame)
        return (time.time() - start) * 1000  # Return in milliseconds

    def get_average_fps(self) -> float:
        """Get average FPS over recent frames."""
        if not self._frame_times:
            return 0.0
        avg_time = sum(self._frame_times) / len(self._frame_times)
        if avg_time > 0:
            return 1.0 / avg_time
        return 0.0

    def reset_stats(self) -> None:
        """Reset performance statistics."""
        self._frame_times = []
        self._frame_count = 0

    # Camera utilities
    def list_cameras(self) -> List[int]:
        """List available camera indices."""
        available = []
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        return available


# Import os for path checking
import os
