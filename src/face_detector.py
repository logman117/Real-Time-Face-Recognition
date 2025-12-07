"""
Face Detection Module
Uses OpenCV DNN with SSD for face detection
"""
import numpy as np
import cv2
import os
from typing import List, Tuple, Optional


class FaceDetector:
    """
    Face detector using OpenCV DNN module with SSD architecture.
    Supports both CPU and GPU (CUDA) backends.
    """

    # Model URLs for downloading
    PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
    CAFFEMODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        use_gpu: bool = False,
        model_path: Optional[str] = None
    ):
        """
        Initialize face detector.

        Args:
            confidence_threshold: Minimum confidence for detection (0-1)
            use_gpu: Whether to use GPU acceleration
            model_path: Path to model files directory
        """
        self.confidence_threshold = confidence_threshold
        self.use_gpu = use_gpu
        self.model_path = model_path or os.path.join(os.path.dirname(__file__), '..', 'models')

        # Ensure model directory exists
        os.makedirs(self.model_path, exist_ok=True)

        # Load model
        self.model = self._load_model()

    def _download_model(self) -> Tuple[str, str]:
        """Download model files if not present."""
        import urllib.request

        prototxt_path = os.path.join(self.model_path, 'deploy.prototxt')
        caffemodel_path = os.path.join(self.model_path, 'res10_300x300_ssd_iter_140000.caffemodel')

        if not os.path.exists(prototxt_path):
            print("Downloading deploy.prototxt...")
            urllib.request.urlretrieve(self.PROTOTXT_URL, prototxt_path)

        if not os.path.exists(caffemodel_path):
            print("Downloading caffemodel (10MB)...")
            urllib.request.urlretrieve(self.CAFFEMODEL_URL, caffemodel_path)

        return prototxt_path, caffemodel_path

    def _load_model(self):
        """Load the face detection model."""
        prototxt_path, caffemodel_path = self._download_model()

        model = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

        # Set backend
        if self.use_gpu:
            try:
                model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            except Exception:
                # Fall back to CPU if CUDA not available
                model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.use_gpu = False
        else:
            model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        return model

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for detection.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            Preprocessed blob for model input
        """
        # Handle grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        # Create blob
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False
        )

        return blob

    def detect(
        self,
        image: np.ndarray,
        return_scores: bool = False
    ) -> List[List[int]] | Tuple[List[List[int]], List[float]]:
        """
        Detect faces in image.

        Args:
            image: Input image (BGR format)
            return_scores: Whether to return confidence scores

        Returns:
            List of bounding boxes [x, y, w, h]
            If return_scores: tuple of (boxes, scores)
        """
        if image is None:
            raise ValueError("Image cannot be None")
        if image.size == 0:
            raise ValueError("Image cannot be empty")

        # Convert dtype if needed
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # Get image dimensions
        if len(image.shape) == 2:
            h, w = image.shape
        else:
            h, w = image.shape[:2]

        # Preprocess
        blob = self.preprocess(image)

        # Run inference
        self.model.setInput(blob)
        detections = self.model.forward()

        # Parse detections
        boxes = []
        scores = []

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.confidence_threshold:
                # Get bounding box
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)

                # Clip to image bounds
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))

                # Convert to [x, y, w, h] format
                box_w = x2 - x1
                box_h = y2 - y1

                if box_w > 0 and box_h > 0:
                    boxes.append([x1, y1, box_w, box_h])
                    scores.append(float(confidence))

        if return_scores:
            return boxes, scores
        return boxes

    def detect_batch(self, images: List[np.ndarray]) -> List[List[List[int]]]:
        """
        Detect faces in multiple images.

        Args:
            images: List of input images

        Returns:
            List of detection results for each image
        """
        if not images:
            return []

        return [self.detect(img) for img in images]

    def apply_nms(
        self,
        boxes: List[List[int]],
        scores: List[float],
        threshold: float = 0.5
    ) -> List[List[int]]:
        """
        Apply Non-Maximum Suppression to filter overlapping boxes.

        Args:
            boxes: List of bounding boxes [x, y, w, h]
            scores: Confidence scores for each box
            threshold: IoU threshold for suppression

        Returns:
            Filtered list of bounding boxes
        """
        if not boxes:
            return []

        # Convert to numpy arrays
        boxes_np = np.array(boxes)
        scores_np = np.array(scores)

        # Convert [x, y, w, h] to [x1, y1, x2, y2] for NMS
        boxes_xyxy = boxes_np.copy().astype(np.float32)
        boxes_xyxy[:, 2] = boxes_xyxy[:, 0] + boxes_xyxy[:, 2]
        boxes_xyxy[:, 3] = boxes_xyxy[:, 1] + boxes_xyxy[:, 3]

        # Apply OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            boxes_np.tolist(),
            scores_np.tolist(),
            self.confidence_threshold,
            threshold
        )

        # Handle different OpenCV versions
        if len(indices) > 0:
            if isinstance(indices, np.ndarray):
                indices = indices.flatten()
            else:
                indices = [i[0] if isinstance(i, (list, tuple)) else i for i in indices]

            return [boxes[i] for i in indices]

        return []


def download_models(model_path: str = None):
    """Utility function to download models."""
    detector = FaceDetector(model_path=model_path)
    print("Models downloaded successfully!")
    return detector.model_path
