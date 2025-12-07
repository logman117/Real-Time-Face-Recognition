"""
Face Alignment Module
Aligns detected faces for consistent encoding
"""
import numpy as np
import cv2
from typing import List, Tuple, Optional


class FaceAligner:
    """
    Face aligner that normalizes face orientation and size.
    Uses affine transformation based on eye positions or simple crop+resize.
    """

    # Standard face landmarks for alignment (5-point)
    REFERENCE_LANDMARKS = np.array([
        [38.2946, 51.6963],   # Left eye
        [73.5318, 51.5014],   # Right eye
        [56.0252, 71.7366],   # Nose tip
        [41.5493, 92.3655],   # Left mouth corner
        [70.7299, 92.2041],   # Right mouth corner
    ], dtype=np.float32)

    def __init__(
        self,
        output_size: Tuple[int, int] = (112, 112),
        use_landmarks: bool = False
    ):
        """
        Initialize face aligner.

        Args:
            output_size: Output image size (width, height)
            use_landmarks: Whether to use facial landmarks for alignment
        """
        self.output_size = output_size
        self.use_landmarks = use_landmarks
        self._landmark_detector = None

    def align(
        self,
        image: np.ndarray,
        bbox: Optional[List[int]] = None
    ) -> np.ndarray:
        """
        Align face in image.

        Args:
            image: Input image
            bbox: Optional bounding box [x, y, w, h]

        Returns:
            Aligned face image
        """
        if image is None:
            raise ValueError("Image cannot be None")
        if image.size == 0:
            raise ValueError("Image cannot be empty")

        # Handle grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        h, w = image.shape[:2]

        # Extract face region
        if bbox is not None:
            x, y, bw, bh = bbox
            # Validate bbox
            if x >= w or y >= h or x < 0 or y < 0:
                raise ValueError("Bounding box outside image bounds")
            # Clip to image bounds
            x = max(0, x)
            y = max(0, y)
            x2 = min(w, x + bw)
            y2 = min(h, y + bh)
            face = image[y:y2, x:x2]
        else:
            face = image

        if face.size == 0:
            raise ValueError("Face region is empty")

        # If using landmarks, try to align
        if self.use_landmarks:
            landmarks = self.detect_landmarks(face)
            if landmarks is not None:
                return self._align_with_landmarks(face, landmarks)

        # Simple resize alignment
        aligned = cv2.resize(face, self.output_size, interpolation=cv2.INTER_LINEAR)

        return aligned

    def detect_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect facial landmarks in image.

        Args:
            image: Input face image

        Returns:
            Array of landmark points (5 or 68 points) or None
        """
        # Simple approach: estimate landmarks based on face proportions
        # For production, would use dlib or mediapipe

        h, w = image.shape[:2]

        # Estimate 5-point landmarks based on typical face proportions
        landmarks = np.array([
            [w * 0.3, h * 0.35],   # Left eye
            [w * 0.7, h * 0.35],   # Right eye
            [w * 0.5, h * 0.55],   # Nose
            [w * 0.35, h * 0.75],  # Left mouth
            [w * 0.65, h * 0.75],  # Right mouth
        ], dtype=np.float32)

        return landmarks

    def get_eye_centers(
        self,
        landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get eye center coordinates from landmarks.

        Args:
            landmarks: Facial landmarks (5 or 68 points)

        Returns:
            Tuple of (left_eye, right_eye) coordinates
        """
        if len(landmarks) == 5:
            # 5-point landmarks: [left_eye, right_eye, nose, left_mouth, right_mouth]
            return landmarks[0], landmarks[1]
        elif len(landmarks) == 68:
            # 68-point landmarks: average eye corners
            left_eye = np.mean(landmarks[36:42], axis=0)
            right_eye = np.mean(landmarks[42:48], axis=0)
            return left_eye, right_eye
        else:
            raise ValueError(f"Unsupported landmark format: {len(landmarks)} points")

    def _align_with_landmarks(
        self,
        image: np.ndarray,
        landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Align face using landmark-based affine transformation.

        Args:
            image: Input face image
            landmarks: Detected landmarks

        Returns:
            Aligned face image
        """
        # Scale reference landmarks to output size
        scale_x = self.output_size[0] / 112.0
        scale_y = self.output_size[1] / 112.0
        dst_landmarks = self.REFERENCE_LANDMARKS.copy()
        dst_landmarks[:, 0] *= scale_x
        dst_landmarks[:, 1] *= scale_y

        # Use first 3 points for affine transform (more stable)
        src_pts = landmarks[:3].astype(np.float32)
        dst_pts = dst_landmarks[:3].astype(np.float32)

        # Compute affine matrix
        matrix = cv2.getAffineTransform(src_pts, dst_pts)

        # Apply transformation
        aligned = cv2.warpAffine(
            image,
            matrix,
            self.output_size,
            borderMode=cv2.BORDER_REPLICATE
        )

        return aligned

    def compute_affine_matrix(
        self,
        src_points: np.ndarray,
        dst_points: np.ndarray
    ) -> np.ndarray:
        """
        Compute affine transformation matrix.

        Args:
            src_points: Source points (3x2)
            dst_points: Destination points (3x2)

        Returns:
            2x3 affine transformation matrix
        """
        return cv2.getAffineTransform(
            src_points.astype(np.float32),
            dst_points.astype(np.float32)
        )

    def apply_affine(
        self,
        image: np.ndarray,
        matrix: np.ndarray,
        output_size: Tuple[int, int]
    ) -> np.ndarray:
        """
        Apply affine transformation to image.

        Args:
            image: Input image
            matrix: 2x3 affine transformation matrix
            output_size: Output size (width, height)

        Returns:
            Transformed image
        """
        return cv2.warpAffine(
            image,
            matrix,
            output_size,
            borderMode=cv2.BORDER_REPLICATE
        )

    def align_batch(
        self,
        images: List[np.ndarray],
        bboxes: Optional[List[List[int]]] = None
    ) -> List[np.ndarray]:
        """
        Align multiple face images.

        Args:
            images: List of input images
            bboxes: Optional list of bounding boxes

        Returns:
            List of aligned face images
        """
        if not images:
            return []

        if bboxes is None:
            bboxes = [None] * len(images)

        aligned = []
        for img, bbox in zip(images, bboxes):
            try:
                aligned.append(self.align(img, bbox))
            except Exception:
                # Skip failed alignments
                continue

        return aligned

    def compute_quality_score(self, aligned_face: np.ndarray) -> float:
        """
        Compute quality score for aligned face.

        Args:
            aligned_face: Aligned face image

        Returns:
            Quality score between 0 and 1
        """
        # Combine multiple quality metrics
        sharpness = self.compute_sharpness(aligned_face)
        brightness = self._compute_brightness_score(aligned_face)
        contrast = self._compute_contrast_score(aligned_face)

        # Weighted average
        score = 0.5 * sharpness + 0.25 * brightness + 0.25 * contrast

        return float(np.clip(score, 0, 1))

    def compute_sharpness(self, image: np.ndarray) -> float:
        """
        Compute sharpness score using Laplacian variance.

        Args:
            image: Input image

        Returns:
            Normalized sharpness score (0-1)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Normalize to 0-1 (typical values 0-1000)
        score = min(laplacian_var / 500.0, 1.0)

        return float(score)

    def _compute_brightness_score(self, image: np.ndarray) -> float:
        """Compute brightness score (penalize too dark or too bright)."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        mean_brightness = np.mean(gray)

        # Optimal brightness around 127
        # Score decreases as brightness deviates from optimal
        deviation = abs(mean_brightness - 127) / 127.0
        score = 1.0 - deviation

        return float(np.clip(score, 0, 1))

    def _compute_contrast_score(self, image: np.ndarray) -> float:
        """Compute contrast score."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        std = np.std(gray)

        # Normalize (typical std 30-80 for good contrast)
        score = min(std / 60.0, 1.0)

        return float(score)
