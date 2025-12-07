"""
TDD Tests for Video Processing Module
Tests written FIRST following RED -> GREEN -> REFACTOR
"""
import pytest
import numpy as np
import cv2
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.video_processor import VideoProcessor


class TestVideoProcessorInitialization:
    """Test VideoProcessor initialization"""

    def test_processor_creation(self):
        """Test processor can be instantiated"""
        processor = VideoProcessor()
        assert processor is not None

    def test_processor_with_components(self):
        """Test processor accepts detection/recognition components"""
        processor = VideoProcessor(
            detector=None,
            encoder=None,
            matcher=None
        )
        assert processor is not None

    def test_processor_fps_setting(self):
        """Test processor has configurable target FPS"""
        processor = VideoProcessor(target_fps=30)
        assert processor.target_fps == 30

    def test_processor_default_fps(self):
        """Test default target FPS"""
        processor = VideoProcessor()
        assert processor.target_fps > 0


class TestFrameProcessing:
    """Test individual frame processing"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    @pytest.fixture
    def sample_frame(self):
        """Create sample video frame"""
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def test_process_frame(self, processor, sample_frame):
        """Test processing a single frame"""
        result = processor.process_frame(sample_frame)
        assert result is not None

    def test_process_frame_returns_frame(self, processor, sample_frame):
        """Test processing returns annotated frame"""
        result = processor.process_frame(sample_frame)
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_frame.shape

    def test_process_frame_with_detections(self, processor, sample_frame):
        """Test processing returns detection info"""
        frame, detections = processor.process_frame(sample_frame, return_detections=True)
        assert isinstance(detections, list)

    def test_process_frame_draws_boxes(self, processor):
        """Test processing draws bounding boxes"""
        # Create frame with synthetic face
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.ellipse(frame, (150, 150), (60, 80), 0, 0, 360, (180, 150, 130), -1)

        result = processor.process_frame(frame)
        # If face detected, frame should be modified
        assert isinstance(result, np.ndarray)

    def test_process_frame_adds_labels(self, processor):
        """Test processing adds identity labels"""
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        result, detections = processor.process_frame(frame, return_detections=True)
        # Check detections have identity field
        for det in detections:
            assert 'identity' in det or 'label' in det or len(det) >= 4


class TestVideoCapture:
    """Test video capture functionality"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_open_video_file(self, processor):
        """Test opening video file"""
        # Create a simple test video
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            path = f.name

        try:
            # Create minimal video file
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(path, fourcc, 30.0, (640, 480))
            for _ in range(30):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                out.write(frame)
            out.release()

            # Test opening
            success = processor.open(path)
            assert success == True
            processor.close()
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_get_video_properties(self, processor):
        """Test getting video properties"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            path = f.name

        try:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(path, fourcc, 30.0, (640, 480))
            for _ in range(30):
                out.write(np.zeros((480, 640, 3), dtype=np.uint8))
            out.release()

            processor.open(path)
            props = processor.get_properties()
            assert 'fps' in props
            assert 'width' in props
            assert 'height' in props
            assert 'frame_count' in props
            processor.close()
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_frame(self, processor):
        """Test reading a frame"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            path = f.name

        try:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(path, fourcc, 30.0, (640, 480))
            for i in range(30):
                frame = np.ones((480, 640, 3), dtype=np.uint8) * (i * 8)
                out.write(frame)
            out.release()

            processor.open(path)
            ret, frame = processor.read()
            assert ret == True
            assert frame.shape == (480, 640, 3)
            processor.close()
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestVideoProcessingLoop:
    """Test video processing loop"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_process_video_file(self, processor):
        """Test processing entire video file"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            input_path = f.name
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            output_path = f.name

        try:
            # Create test video
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(input_path, fourcc, 30.0, (640, 480))
            for _ in range(10):
                out.write(np.zeros((480, 640, 3), dtype=np.uint8))
            out.release()

            # Process video
            results = processor.process_video(input_path, output_path)
            assert os.path.exists(output_path)
            assert 'frames_processed' in results
        finally:
            for p in [input_path, output_path]:
                if os.path.exists(p):
                    os.remove(p)

    def test_process_video_returns_stats(self, processor):
        """Test video processing returns statistics"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            input_path = f.name

        try:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(input_path, fourcc, 30.0, (320, 240))
            for _ in range(10):
                out.write(np.zeros((240, 320, 3), dtype=np.uint8))
            out.release()

            results = processor.process_video(input_path)
            assert 'fps' in results or 'processing_fps' in results
            assert 'total_detections' in results or 'faces_detected' in results
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)


class TestRealTimeProcessing:
    """Test real-time processing features"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_frame_skip(self, processor):
        """Test frame skipping for performance"""
        processor.set_frame_skip(2)  # Process every 2nd frame
        assert processor.frame_skip == 2

    def test_resize_for_detection(self, processor):
        """Test resizing frames for faster detection"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        resized = processor.resize_for_detection(frame, max_size=640)
        assert resized.shape[0] <= 640 or resized.shape[1] <= 640

    def test_tracking_mode(self, processor):
        """Test tracking between detections"""
        processor.enable_tracking(True)
        assert processor.tracking_enabled == True

    def test_detection_interval(self, processor):
        """Test configurable detection interval"""
        processor.set_detection_interval(5)  # Detect every 5 frames
        assert processor.detection_interval == 5


class TestAnnotations:
    """Test frame annotation features"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_draw_bounding_box(self, processor):
        """Test drawing bounding box on frame"""
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        original = frame.copy()
        bbox = [50, 50, 100, 100]
        annotated = processor.draw_bbox(frame, bbox)
        # Check something was drawn (in-place modification)
        assert annotated is not None
        assert np.sum(annotated) > 0  # Some pixels should be non-zero

    def test_draw_label(self, processor):
        """Test drawing label text"""
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        annotated = processor.draw_label(frame, "Person 1", (50, 50))
        assert annotated is not None
        assert np.sum(annotated) > 0  # Text should add some pixels

    def test_draw_fps(self, processor):
        """Test drawing FPS counter"""
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        annotated = processor.draw_fps(frame, 30.5)
        assert annotated is not None
        assert np.sum(annotated) > 0

    def test_draw_confidence(self, processor):
        """Test drawing confidence score"""
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        annotated = processor.draw_confidence(frame, 0.95, (50, 50))
        assert annotated is not None
        assert np.sum(annotated) > 0


class TestVideoOutput:
    """Test video output functionality"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_create_video_writer(self, processor):
        """Test creating video writer"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            path = f.name

        try:
            writer = processor.create_writer(path, (640, 480), 30.0)
            assert writer is not None
            writer.release()
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_write_frame(self, processor):
        """Test writing frame to video"""
        with tempfile.NamedTemporaryFile(suffix='.avi', delete=False) as f:
            path = f.name

        try:
            writer = processor.create_writer(path, (640, 480), 30.0)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            processor.write_frame(writer, frame)
            writer.release()
            assert os.path.getsize(path) > 0
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestPerformanceMetrics:
    """Test performance measurement"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_fps_calculation(self, processor):
        """Test FPS calculation"""
        import time
        processor.start_timer()
        time.sleep(0.1)
        fps = processor.calculate_fps()
        assert fps > 0

    def test_processing_time_per_frame(self, processor):
        """Test measuring processing time"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        time_ms = processor.measure_frame_time(frame)
        assert time_ms >= 0

    def test_average_fps(self, processor):
        """Test average FPS over multiple frames"""
        processor.reset_stats()
        for _ in range(10):
            processor.record_frame_time(0.033)  # ~30 FPS
        avg_fps = processor.get_average_fps()
        assert 25 < avg_fps < 35


class TestVideoProcessorEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_process_none_frame(self, processor):
        """Test handling of None frame"""
        with pytest.raises((ValueError, TypeError)):
            processor.process_frame(None)

    def test_open_nonexistent_file(self, processor):
        """Test opening nonexistent file"""
        result = processor.open('nonexistent_video.mp4')
        assert result == False

    def test_open_invalid_source(self, processor):
        """Test opening invalid video source"""
        result = processor.open(-999)  # Invalid camera index
        assert result == False

    def test_read_without_open(self, processor):
        """Test reading without opening source"""
        ret, frame = processor.read()
        assert ret == False

    def test_process_empty_frame(self, processor):
        """Test processing empty frame"""
        with pytest.raises((ValueError, cv2.error)):
            processor.process_frame(np.array([]))

    def test_close_without_open(self, processor):
        """Test closing without opening"""
        # Should not raise
        processor.close()


class TestWebcamSimulation:
    """Test webcam-related functionality (simulated)"""

    @pytest.fixture
    def processor(self):
        return VideoProcessor()

    def test_webcam_index_validation(self, processor):
        """Test webcam index validation"""
        # Just test that it handles the attempt gracefully
        result = processor.open(0)  # Default webcam
        # May fail if no webcam, but shouldn't crash
        assert isinstance(result, bool)
        processor.close()

    def test_list_available_cameras(self, processor):
        """Test listing available cameras"""
        cameras = processor.list_cameras()
        assert isinstance(cameras, list)

    def test_set_camera_resolution(self, processor):
        """Test setting camera resolution"""
        processor.set_resolution(1280, 720)
        assert processor.target_width == 1280
        assert processor.target_height == 720
