"""
Face Encoding Module
Extracts face embeddings using deep learning models
"""
import numpy as np
import cv2
import os
from typing import List, Tuple, Optional


class FaceEncoder:
    """
    Face encoder that extracts embedding vectors from aligned face images.
    Uses OpenCV DNN with ONNX models for portability.
    """

    # MobileFaceNet model URL (small and fast)
    MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

    def __init__(
        self,
        model_name: str = 'sface',
        embedding_size: int = 128,
        use_gpu: bool = False,
        model_path: Optional[str] = None
    ):
        """
        Initialize face encoder.

        Args:
            model_name: Model name ('sface', 'facenet', etc.)
            embedding_size: Size of output embedding (128 for SFace)
            use_gpu: Whether to use GPU acceleration
            model_path: Path to model files directory
        """
        self.model_name = model_name
        self.embedding_size = embedding_size
        self.use_gpu = use_gpu
        self.model_path = model_path or os.path.join(os.path.dirname(__file__), '..', 'models')
        self.input_size = (112, 112)

        # Ensure model directory exists
        os.makedirs(self.model_path, exist_ok=True)

        # Load model
        self.model = self._load_model()

    def _download_model(self) -> str:
        """Download model file if not present."""
        import urllib.request

        model_file = os.path.join(self.model_path, 'face_recognition_sface.onnx')

        if not os.path.exists(model_file):
            print("Downloading SFace model...")
            urllib.request.urlretrieve(self.MODEL_URL, model_file)

        return model_file

    def _load_model(self):
        """Load the face encoding model."""
        model_file = self._download_model()

        model = cv2.dnn.readNetFromONNX(model_file)

        # Set backend
        if self.use_gpu:
            try:
                model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            except Exception:
                model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.use_gpu = False
        else:
            model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        return model

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for encoding.

        Args:
            image: Input face image (aligned)

        Returns:
            Preprocessed image blob
        """
        # Handle different input formats
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        # Handle float images
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # Resize to model input size
        if image.shape[:2] != self.input_size:
            image = cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)

        # Create blob (normalize to [0, 1])
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 255.0,
            size=self.input_size,
            mean=(0, 0, 0),
            swapRB=True,
            crop=False
        )

        return blob

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode face image to embedding vector.

        Args:
            image: Aligned face image

        Returns:
            L2-normalized embedding vector
        """
        if image is None:
            raise ValueError("Image cannot be None")
        if image.size == 0:
            raise ValueError("Image cannot be empty")

        # Preprocess
        blob = self.preprocess(image)

        # Run inference
        self.model.setInput(blob)
        embedding = self.model.forward()

        # Flatten and normalize
        embedding = embedding.flatten()
        embedding = embedding / np.linalg.norm(embedding)

        return embedding.astype(np.float32)

    def encode_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Encode multiple face images.

        Args:
            images: List of aligned face images

        Returns:
            Array of embeddings (N x embedding_size)
        """
        if not images:
            return np.array([])

        embeddings = []
        for image in images:
            embedding = self.encode(image)
            embeddings.append(embedding)

        return np.array(embeddings)

    def cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Cosine similarity (-1 to 1)
        """
        # Normalize if not already normalized
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 > 0:
            embedding1 = embedding1 / norm1
        if norm2 > 0:
            embedding2 = embedding2 / norm2

        return float(np.dot(embedding1, embedding2))

    def euclidean_distance(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute Euclidean distance between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Euclidean distance
        """
        return float(np.linalg.norm(embedding1 - embedding2))


class SimpleFaceEncoder(FaceEncoder):
    """
    Simplified face encoder using feature extraction without neural network.
    Useful for testing or when models are not available.
    """

    def __init__(self, embedding_size: int = 128, **kwargs):
        self.embedding_size = embedding_size
        self.input_size = (112, 112)
        self.model_name = 'simple'
        self.use_gpu = False
        self.model = self  # Self-reference for compatibility

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Simple encoding using histogram + HOG-like features.
        """
        if image is None:
            raise ValueError("Image cannot be None")
        if image.size == 0:
            raise ValueError("Image cannot be empty")

        # Handle different formats
        if len(image.shape) == 2:
            gray = image
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Handle float images
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:
                gray = (gray * 255).astype(np.uint8)
            else:
                gray = gray.astype(np.uint8)

        # Resize
        gray = cv2.resize(gray, self.input_size)

        # Extract features
        features = []

        # Histogram features (16 bins)
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        hist = hist.flatten() / hist.sum()
        features.extend(hist)

        # Block-based mean features (8x8 grid = 64 features)
        block_h = gray.shape[0] // 8
        block_w = gray.shape[1] // 8
        for i in range(8):
            for j in range(8):
                block = gray[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
                features.append(np.mean(block) / 255.0)

        # Gradient features (horizontal and vertical)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Gradient histogram (16 bins for magnitude, 16 for direction)
        magnitude = np.sqrt(gx**2 + gy**2)
        direction = np.arctan2(gy, gx)

        mag_hist = np.histogram(magnitude, bins=16, range=(0, 500))[0]
        mag_hist = mag_hist / (mag_hist.sum() + 1e-7)
        features.extend(mag_hist)

        dir_hist = np.histogram(direction, bins=16, range=(-np.pi, np.pi))[0]
        dir_hist = dir_hist / (dir_hist.sum() + 1e-7)
        features.extend(dir_hist)

        # Pad or truncate to embedding_size
        embedding = np.array(features[:self.embedding_size])
        if len(embedding) < self.embedding_size:
            embedding = np.pad(embedding, (0, self.embedding_size - len(embedding)))

        # Normalize
        embedding = embedding / (np.linalg.norm(embedding) + 1e-7)

        return embedding.astype(np.float32)
