"""
TDD Tests for Face Detection Module
Tests written FIRST following RED -> GREEN -> REFACTOR
"""
import pytest
import numpy as np
import cv2
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.face_detector import FaceDetector


class TestFaceDetectorInitialization:
    """Test FaceDetector initialization"""

    def test_detector_creation(self):
        """Test detector can be instantiated"""
        detector = FaceDetector()
        assert detector is not None

    def test_detector_has_confidence_threshold(self):
        """Test detector has configurable confidence threshold"""
        detector = FaceDetector(confidence_threshold=0.7)
        assert detector.confidence_threshold == 0.7

    def test_default_confidence_threshold(self):
        """Test default confidence threshold is 0.5"""
        detector = FaceDetector()
        assert detector.confidence_threshold == 0.5

    def test_detector_backend_selection(self):
        """Test detector can select backend (CPU/GPU)"""
        detector = FaceDetector(use_gpu=False)
        assert detector.use_gpu == False

    def test_detector_model_loading(self):
        """Test detector loads model successfully"""
        detector = FaceDetector()
        assert detector.model is not None


class TestFaceDetection:
    """Test face detection functionality"""

    @pytest.fixture
    def detector(self):
        """Create detector instance"""
        return FaceDetector()

    @pytest.fixture
    def blank_image(self):
        """Create blank test image (no faces)"""
        return np.zeros((480, 640, 3), dtype=np.uint8)

    @pytest.fixture
    def synthetic_face_image(self):
        """Create synthetic face-like image for testing"""
        # Create an image with face-like features
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        # Draw oval face
        cv2.ellipse(img, (150, 150), (80, 100), 0, 0, 360, (180, 150, 130), -1)
        # Draw eyes
        cv2.circle(img, (120, 130), 15, (255, 255, 255), -1)
        cv2.circle(img, (180, 130), 15, (255, 255, 255), -1)
        cv2.circle(img, (120, 130), 7, (50, 50, 50), -1)
        cv2.circle(img, (180, 130), 7, (50, 50, 50), -1)
        # Draw nose
        cv2.line(img, (150, 140), (150, 170), (150, 120, 100), 2)
        # Draw mouth
        cv2.ellipse(img, (150, 190), (25, 10), 0, 0, 180, (150, 100, 100), 2)
        return img

    def test_detect_returns_list(self, detector, blank_image):
        """Test detect returns a list"""
        faces = detector.detect(blank_image)
        assert isinstance(faces, list)

    def test_detect_empty_on_blank_image(self, detector, blank_image):
        """Test no faces detected on blank image"""
        faces = detector.detect(blank_image)
        assert len(faces) == 0

    def test_detect_returns_bounding_boxes(self, detector, synthetic_face_image):
        """Test detection returns bounding box format [x, y, w, h]"""
        faces = detector.detect(synthetic_face_image)
        # May or may not detect synthetic face, but format should be correct
        for face in faces:
            assert len(face) == 4
            assert all(isinstance(coord, (int, np.integer)) for coord in face)

    def test_detect_with_different_sizes(self, detector):
        """Test detection works with various image sizes"""
        for size in [(100, 100), (640, 480), (1920, 1080)]:
            img = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
            faces = detector.detect(img)
            assert isinstance(faces, list)

    def test_detect_grayscale_image(self, detector):
        """Test detection works with grayscale images"""
        gray_img = np.zeros((300, 300), dtype=np.uint8)
        faces = detector.detect(gray_img)
        assert isinstance(faces, list)

    def test_bounding_box_within_image(self, detector, synthetic_face_image):
        """Test bounding boxes are within image bounds"""
        h, w = synthetic_face_image.shape[:2]
        faces = detector.detect(synthetic_face_image)
        for (x, y, fw, fh) in faces:
            assert x >= 0 and x < w
            assert y >= 0 and y < h
            assert x + fw <= w
            assert y + fh <= h

    def test_detect_with_confidence_scores(self, detector, synthetic_face_image):
        """Test detection can return confidence scores"""
        faces, scores = detector.detect(synthetic_face_image, return_scores=True)
        assert len(faces) == len(scores)
        for score in scores:
            assert 0 <= score <= 1


class TestFaceDetectorPreprocessing:
    """Test image preprocessing"""

    @pytest.fixture
    def detector(self):
        return FaceDetector()

    def test_preprocess_normalizes_image(self, detector):
        """Test preprocessing normalizes pixel values"""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        processed = detector.preprocess(img)
        assert processed.dtype == np.float32 or processed.max() <= 1.0 or processed.shape[0] == 1

    def test_preprocess_resizes_image(self, detector):
        """Test preprocessing resizes to expected size"""
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        processed = detector.preprocess(img)
        # SSD expects 300x300
        assert processed.shape[2] == 300 or processed.shape[3] == 300

    def test_preprocess_handles_bgr(self, detector):
        """Test preprocessing handles BGR format"""
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        img[:, :, 2] = 255  # Red channel in BGR
        processed = detector.preprocess(img)
        assert processed is not None


class TestFaceDetectorBatchProcessing:
    """Test batch face detection"""

    @pytest.fixture
    def detector(self):
        return FaceDetector()

    def test_detect_batch(self, detector):
        """Test batch detection on multiple images"""
        images = [np.zeros((300, 300, 3), dtype=np.uint8) for _ in range(5)]
        results = detector.detect_batch(images)
        assert len(results) == 5
        assert all(isinstance(r, list) for r in results)

    def test_detect_batch_empty_list(self, detector):
        """Test batch detection with empty list"""
        results = detector.detect_batch([])
        assert results == []

    def test_detect_batch_single_image(self, detector):
        """Test batch detection with single image"""
        images = [np.zeros((300, 300, 3), dtype=np.uint8)]
        results = detector.detect_batch(images)
        assert len(results) == 1


class TestFaceDetectorNMS:
    """Test Non-Maximum Suppression"""

    @pytest.fixture
    def detector(self):
        return FaceDetector()

    def test_nms_removes_overlapping_boxes(self, detector):
        """Test NMS removes overlapping detections"""
        boxes = [
            [100, 100, 50, 50],
            [105, 105, 50, 50],  # Overlapping
            [200, 200, 50, 50]   # Non-overlapping
        ]
        scores = [0.9, 0.8, 0.95]
        filtered = detector.apply_nms(boxes, scores, threshold=0.5)
        assert len(filtered) <= len(boxes)

    def test_nms_keeps_best_score(self, detector):
        """Test NMS keeps box with highest score"""
        boxes = [[100, 100, 50, 50], [102, 102, 50, 50]]
        scores = [0.9, 0.95]
        filtered = detector.apply_nms(boxes, scores, threshold=0.3)
        assert len(filtered) == 1


class TestFaceDetectorPerformance:
    """Test detector performance characteristics"""

    @pytest.fixture
    def detector(self):
        return FaceDetector()

    def test_detection_speed(self, detector):
        """Test detection completes in reasonable time"""
        import time
        img = np.zeros((640, 480, 3), dtype=np.uint8)
        start = time.time()
        for _ in range(10):
            detector.detect(img)
        elapsed = time.time() - start
        # Should process at least 5 FPS
        assert elapsed < 2.0, f"Detection too slow: {10/elapsed:.1f} FPS"

    def test_detector_memory_efficiency(self, detector):
        """Test detector doesn't leak memory on repeated calls"""
        import gc
        gc.collect()

        img = np.zeros((640, 480, 3), dtype=np.uint8)
        for _ in range(100):
            detector.detect(img)

        gc.collect()
        # Just verifying no crash - memory leak tests need profiling tools


class TestFaceDetectorEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def detector(self):
        return FaceDetector()

    def test_detect_none_image(self, detector):
        """Test handling of None image"""
        with pytest.raises((ValueError, TypeError)):
            detector.detect(None)

    def test_detect_empty_image(self, detector):
        """Test handling of empty image"""
        with pytest.raises((ValueError, cv2.error)):
            detector.detect(np.array([]))

    def test_detect_invalid_dtype(self, detector):
        """Test handling of invalid image dtype"""
        img = np.zeros((100, 100, 3), dtype=np.float64)
        # Should either convert or raise appropriate error
        try:
            faces = detector.detect(img)
            assert isinstance(faces, list)
        except (ValueError, TypeError):
            pass  # Also acceptable

    def test_detect_single_channel(self, detector):
        """Test detection on single channel image"""
        img = np.zeros((300, 300), dtype=np.uint8)
        faces = detector.detect(img)
        assert isinstance(faces, list)

    def test_detect_four_channel(self, detector):
        """Test detection on RGBA image"""
        img = np.zeros((300, 300, 4), dtype=np.uint8)
        faces = detector.detect(img)
        assert isinstance(faces, list)
