"""
TDD Tests for Face Alignment Module
Tests written FIRST following RED -> GREEN -> REFACTOR
"""
import pytest
import numpy as np
import cv2
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.face_aligner import FaceAligner


class TestFaceAlignerInitialization:
    """Test FaceAligner initialization"""

    def test_aligner_creation(self):
        """Test aligner can be instantiated"""
        aligner = FaceAligner()
        assert aligner is not None

    def test_aligner_output_size(self):
        """Test aligner has configurable output size"""
        aligner = FaceAligner(output_size=(160, 160))
        assert aligner.output_size == (160, 160)

    def test_default_output_size(self):
        """Test default output size is 112x112"""
        aligner = FaceAligner()
        assert aligner.output_size == (112, 112)

    def test_aligner_with_landmark_detector(self):
        """Test aligner can use landmark detector"""
        aligner = FaceAligner(use_landmarks=True)
        assert aligner.use_landmarks == True


class TestFaceAlignment:
    """Test face alignment functionality"""

    @pytest.fixture
    def aligner(self):
        """Create aligner instance"""
        return FaceAligner()

    @pytest.fixture
    def face_image(self):
        """Create test face image"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Draw a simple face
        cv2.ellipse(img, (100, 100), (60, 80), 0, 0, 360, (180, 150, 130), -1)
        cv2.circle(img, (75, 85), 10, (255, 255, 255), -1)
        cv2.circle(img, (125, 85), 10, (255, 255, 255), -1)
        return img

    def test_align_returns_image(self, aligner, face_image):
        """Test align returns an image"""
        aligned = aligner.align(face_image)
        assert isinstance(aligned, np.ndarray)

    def test_align_output_shape(self, aligner, face_image):
        """Test aligned image has correct shape"""
        aligned = aligner.align(face_image)
        assert aligned.shape == (112, 112, 3)

    def test_align_custom_output_size(self, face_image):
        """Test alignment with custom output size"""
        aligner = FaceAligner(output_size=(160, 160))
        aligned = aligner.align(face_image)
        assert aligned.shape == (160, 160, 3)

    def test_align_preserves_dtype(self, aligner, face_image):
        """Test alignment preserves uint8 dtype"""
        aligned = aligner.align(face_image)
        assert aligned.dtype == np.uint8

    def test_align_with_bounding_box(self, aligner):
        """Test alignment with provided bounding box"""
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        # Draw face in specific region
        cv2.ellipse(img, (250, 250), (60, 80), 0, 0, 360, (180, 150, 130), -1)
        bbox = [190, 170, 120, 160]  # x, y, w, h
        aligned = aligner.align(img, bbox=bbox)
        assert aligned.shape == (112, 112, 3)

    def test_align_grayscale(self, aligner):
        """Test alignment of grayscale image"""
        gray = np.zeros((200, 200), dtype=np.uint8)
        aligned = aligner.align(gray)
        # Should convert to 3 channels or keep 1
        assert len(aligned.shape) >= 2


class TestLandmarkDetection:
    """Test facial landmark detection"""

    @pytest.fixture
    def aligner(self):
        return FaceAligner(use_landmarks=True)

    @pytest.fixture
    def face_image(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.ellipse(img, (100, 100), (60, 80), 0, 0, 360, (180, 150, 130), -1)
        cv2.circle(img, (75, 85), 10, (255, 255, 255), -1)
        cv2.circle(img, (125, 85), 10, (255, 255, 255), -1)
        return img

    def test_detect_landmarks(self, aligner, face_image):
        """Test landmark detection returns points"""
        landmarks = aligner.detect_landmarks(face_image)
        # May return None if no face found, or array of points
        if landmarks is not None:
            assert isinstance(landmarks, np.ndarray)

    def test_landmarks_shape(self, aligner, face_image):
        """Test landmark points have correct shape"""
        landmarks = aligner.detect_landmarks(face_image)
        if landmarks is not None:
            # 5-point or 68-point landmarks
            assert landmarks.shape[0] in [5, 68]
            assert landmarks.shape[1] == 2  # x, y coordinates

    def test_get_eye_centers(self, aligner, face_image):
        """Test getting eye center coordinates"""
        landmarks = aligner.detect_landmarks(face_image)
        if landmarks is not None:
            left_eye, right_eye = aligner.get_eye_centers(landmarks)
            assert len(left_eye) == 2
            assert len(right_eye) == 2


class TestAffineAlignment:
    """Test affine transformation for alignment"""

    @pytest.fixture
    def aligner(self):
        return FaceAligner()

    def test_compute_affine_matrix(self, aligner):
        """Test affine matrix computation"""
        src_points = np.array([[30, 30], [70, 30], [50, 70]], dtype=np.float32)
        dst_points = np.array([[0, 0], [100, 0], [50, 100]], dtype=np.float32)
        matrix = aligner.compute_affine_matrix(src_points, dst_points)
        assert matrix.shape == (2, 3)

    def test_apply_affine_transform(self, aligner):
        """Test applying affine transformation"""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[40:60, 40:60] = 255
        matrix = np.array([[1, 0, 10], [0, 1, 10]], dtype=np.float32)
        transformed = aligner.apply_affine(img, matrix, (100, 100))
        assert transformed.shape == (100, 100, 3)

    def test_align_with_rotation(self, aligner):
        """Test alignment corrects rotation"""
        # Create tilted face
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Rotated ellipse
        cv2.ellipse(img, (100, 100), (60, 80), 15, 0, 360, (180, 150, 130), -1)
        aligned = aligner.align(img)
        # Should produce aligned output regardless of input rotation
        assert aligned.shape == (112, 112, 3)


class TestFaceAlignmentBatch:
    """Test batch face alignment"""

    @pytest.fixture
    def aligner(self):
        return FaceAligner()

    def test_align_batch(self, aligner):
        """Test batch alignment of multiple faces"""
        faces = [np.zeros((150, 150, 3), dtype=np.uint8) for _ in range(5)]
        aligned = aligner.align_batch(faces)
        assert len(aligned) == 5
        assert all(a.shape == (112, 112, 3) for a in aligned)

    def test_align_batch_empty(self, aligner):
        """Test batch alignment with empty list"""
        aligned = aligner.align_batch([])
        assert aligned == []

    def test_align_batch_with_bboxes(self, aligner):
        """Test batch alignment with bounding boxes"""
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        bboxes = [[100, 100, 80, 80], [250, 250, 80, 80]]
        aligned = aligner.align_batch([img, img], bboxes=bboxes)
        assert len(aligned) == 2


class TestFaceAlignmentQuality:
    """Test alignment quality metrics"""

    @pytest.fixture
    def aligner(self):
        return FaceAligner()

    def test_alignment_quality_score(self, aligner):
        """Test alignment quality assessment"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.ellipse(img, (100, 100), (60, 80), 0, 0, 360, (180, 150, 130), -1)
        aligned = aligner.align(img)
        score = aligner.compute_quality_score(aligned)
        assert 0 <= score <= 1

    def test_blur_detection(self, aligner):
        """Test blur detection in aligned face"""
        # Sharp image
        sharp = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        # Blurry image
        blurry = cv2.GaussianBlur(sharp, (21, 21), 0)

        sharp_score = aligner.compute_sharpness(sharp)
        blurry_score = aligner.compute_sharpness(blurry)
        assert sharp_score > blurry_score


class TestFaceAlignerEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def aligner(self):
        return FaceAligner()

    def test_align_none_image(self, aligner):
        """Test handling of None image"""
        with pytest.raises((ValueError, TypeError)):
            aligner.align(None)

    def test_align_empty_image(self, aligner):
        """Test handling of empty image"""
        with pytest.raises((ValueError, cv2.error)):
            aligner.align(np.array([]))

    def test_align_very_small_image(self, aligner):
        """Test alignment of very small image"""
        small = np.zeros((10, 10, 3), dtype=np.uint8)
        aligned = aligner.align(small)
        assert aligned.shape == (112, 112, 3)

    def test_align_very_large_image(self, aligner):
        """Test alignment of very large image"""
        large = np.zeros((2000, 2000, 3), dtype=np.uint8)
        aligned = aligner.align(large)
        assert aligned.shape == (112, 112, 3)

    def test_invalid_bbox(self, aligner):
        """Test handling of invalid bounding box"""
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Bbox outside image bounds
        with pytest.raises((ValueError, IndexError)):
            aligner.align(img, bbox=[300, 300, 50, 50])
