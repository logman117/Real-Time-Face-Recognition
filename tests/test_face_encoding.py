"""
TDD Tests for Face Encoding Module
Tests written FIRST following RED -> GREEN -> REFACTOR
"""
import pytest
import numpy as np
import cv2
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.face_encoder import FaceEncoder


class TestFaceEncoderInitialization:
    """Test FaceEncoder initialization"""

    def test_encoder_creation(self):
        """Test encoder can be instantiated"""
        encoder = FaceEncoder()
        assert encoder is not None

    def test_encoder_embedding_size(self):
        """Test encoder has configurable embedding size"""
        encoder = FaceEncoder()
        assert encoder.embedding_size in [128, 256, 512]

    def test_encoder_model_name(self):
        """Test encoder accepts model name"""
        encoder = FaceEncoder(model_name='facenet')
        assert encoder.model_name == 'facenet'

    def test_encoder_backend_selection(self):
        """Test encoder can select backend (CPU/GPU)"""
        encoder = FaceEncoder(use_gpu=False)
        assert encoder.use_gpu == False

    def test_encoder_model_loading(self):
        """Test encoder loads model successfully"""
        encoder = FaceEncoder()
        assert encoder.model is not None


class TestFaceEncoding:
    """Test face encoding functionality"""

    @pytest.fixture
    def encoder(self):
        """Create encoder instance"""
        return FaceEncoder()

    @pytest.fixture
    def face_image(self):
        """Create test face image (aligned)"""
        # Standard aligned face size
        return np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)

    def test_encode_returns_array(self, encoder, face_image):
        """Test encode returns numpy array"""
        embedding = encoder.encode(face_image)
        assert isinstance(embedding, np.ndarray)

    def test_encode_output_shape(self, encoder, face_image):
        """Test embedding has correct shape"""
        embedding = encoder.encode(face_image)
        assert embedding.shape == (encoder.embedding_size,)

    def test_encode_output_dtype(self, encoder, face_image):
        """Test embedding is float"""
        embedding = encoder.encode(face_image)
        assert embedding.dtype in [np.float32, np.float64]

    def test_encode_normalized(self, encoder, face_image):
        """Test embedding is L2 normalized"""
        embedding = encoder.encode(face_image)
        norm = np.linalg.norm(embedding)
        assert np.isclose(norm, 1.0, atol=1e-5)

    def test_encode_deterministic(self, encoder, face_image):
        """Test encoding is deterministic"""
        emb1 = encoder.encode(face_image)
        emb2 = encoder.encode(face_image)
        assert np.allclose(emb1, emb2)

    def test_encode_different_faces_differ(self, encoder):
        """Test different faces produce different embeddings"""
        face1 = np.random.randint(0, 128, (112, 112, 3), dtype=np.uint8)
        face2 = np.random.randint(128, 255, (112, 112, 3), dtype=np.uint8)
        emb1 = encoder.encode(face1)
        emb2 = encoder.encode(face2)
        # Different faces should have different embeddings
        assert not np.allclose(emb1, emb2)


class TestBatchEncoding:
    """Test batch face encoding"""

    @pytest.fixture
    def encoder(self):
        return FaceEncoder()

    def test_encode_batch(self, encoder):
        """Test batch encoding of multiple faces"""
        faces = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(5)]
        embeddings = encoder.encode_batch(faces)
        assert embeddings.shape == (5, encoder.embedding_size)

    def test_encode_batch_empty(self, encoder):
        """Test batch encoding with empty list"""
        embeddings = encoder.encode_batch([])
        assert len(embeddings) == 0

    def test_encode_batch_single(self, encoder):
        """Test batch encoding with single face"""
        faces = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)]
        embeddings = encoder.encode_batch(faces)
        assert embeddings.shape == (1, encoder.embedding_size)

    def test_batch_equals_individual(self, encoder):
        """Test batch encoding equals individual encoding"""
        faces = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(3)]
        batch_embs = encoder.encode_batch(faces)
        individual_embs = [encoder.encode(face) for face in faces]
        for i in range(3):
            assert np.allclose(batch_embs[i], individual_embs[i])

    def test_batch_all_normalized(self, encoder):
        """Test all batch embeddings are normalized"""
        faces = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(5)]
        embeddings = encoder.encode_batch(faces)
        norms = np.linalg.norm(embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)


class TestEncoderPreprocessing:
    """Test image preprocessing for encoding"""

    @pytest.fixture
    def encoder(self):
        return FaceEncoder()

    def test_preprocess_normalizes_pixels(self, encoder):
        """Test preprocessing normalizes pixel values"""
        face = np.ones((112, 112, 3), dtype=np.uint8) * 128
        processed = encoder.preprocess(face)
        # Should be normalized (e.g., to [-1, 1] or [0, 1])
        assert processed.max() <= 1.0 or processed.min() >= -1.0

    def test_preprocess_resizes(self, encoder):
        """Test preprocessing resizes to model input size"""
        face = np.zeros((200, 200, 3), dtype=np.uint8)
        processed = encoder.preprocess(face)
        # Should match model's expected input
        expected_size = encoder.input_size
        assert processed.shape[1:3] == expected_size or processed.shape[2:4] == expected_size

    def test_preprocess_batch_shape(self, encoder):
        """Test preprocessing adds batch dimension"""
        face = np.zeros((112, 112, 3), dtype=np.uint8)
        processed = encoder.preprocess(face)
        assert len(processed.shape) == 4


class TestEmbeddingSimilarity:
    """Test embedding similarity computations"""

    @pytest.fixture
    def encoder(self):
        return FaceEncoder()

    def test_cosine_similarity(self, encoder):
        """Test cosine similarity calculation"""
        emb1 = np.array([1.0, 0.0, 0.0])
        emb2 = np.array([1.0, 0.0, 0.0])
        similarity = encoder.cosine_similarity(emb1, emb2)
        assert np.isclose(similarity, 1.0)

    def test_cosine_similarity_orthogonal(self, encoder):
        """Test cosine similarity of orthogonal vectors"""
        emb1 = np.array([1.0, 0.0, 0.0])
        emb2 = np.array([0.0, 1.0, 0.0])
        similarity = encoder.cosine_similarity(emb1, emb2)
        assert np.isclose(similarity, 0.0)

    def test_cosine_similarity_opposite(self, encoder):
        """Test cosine similarity of opposite vectors"""
        emb1 = np.array([1.0, 0.0, 0.0])
        emb2 = np.array([-1.0, 0.0, 0.0])
        similarity = encoder.cosine_similarity(emb1, emb2)
        assert np.isclose(similarity, -1.0)

    def test_euclidean_distance(self, encoder):
        """Test Euclidean distance calculation"""
        emb1 = np.array([0.0, 0.0, 0.0])
        emb2 = np.array([3.0, 4.0, 0.0])
        distance = encoder.euclidean_distance(emb1, emb2)
        assert np.isclose(distance, 5.0)

    def test_distance_same_embedding(self, encoder):
        """Test distance of same embedding is zero"""
        emb = np.random.randn(128)
        distance = encoder.euclidean_distance(emb, emb)
        assert np.isclose(distance, 0.0)


class TestEncoderPerformance:
    """Test encoder performance characteristics"""

    @pytest.fixture
    def encoder(self):
        return FaceEncoder()

    def test_encoding_speed(self, encoder):
        """Test encoding completes in reasonable time"""
        import time
        face = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        start = time.time()
        for _ in range(50):
            encoder.encode(face)
        elapsed = time.time() - start
        # Should encode at least 100 faces/second
        assert elapsed < 0.5, f"Encoding too slow: {50/elapsed:.1f} faces/sec"

    def test_batch_encoding_faster_than_individual(self, encoder):
        """Test batch encoding is faster than individual"""
        import time
        faces = [np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8) for _ in range(10)]

        # Individual encoding
        start = time.time()
        for face in faces:
            encoder.encode(face)
        individual_time = time.time() - start

        # Batch encoding
        start = time.time()
        encoder.encode_batch(faces)
        batch_time = time.time() - start

        # Batch should be faster (or at least not slower)
        assert batch_time <= individual_time * 1.5


class TestEncoderEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def encoder(self):
        return FaceEncoder()

    def test_encode_none_image(self, encoder):
        """Test handling of None image"""
        with pytest.raises((ValueError, TypeError)):
            encoder.encode(None)

    def test_encode_empty_image(self, encoder):
        """Test handling of empty image"""
        with pytest.raises((ValueError, cv2.error)):
            encoder.encode(np.array([]))

    def test_encode_wrong_size(self, encoder):
        """Test encoding handles wrong size image"""
        # Should resize automatically or raise error
        face = np.zeros((50, 50, 3), dtype=np.uint8)
        try:
            embedding = encoder.encode(face)
            assert embedding.shape == (encoder.embedding_size,)
        except ValueError:
            pass  # Also acceptable

    def test_encode_grayscale(self, encoder):
        """Test encoding of grayscale image"""
        gray = np.random.randint(0, 255, (112, 112), dtype=np.uint8)
        embedding = encoder.encode(gray)
        assert embedding.shape == (encoder.embedding_size,)

    def test_encode_rgba(self, encoder):
        """Test encoding of RGBA image"""
        rgba = np.random.randint(0, 255, (112, 112, 4), dtype=np.uint8)
        embedding = encoder.encode(rgba)
        assert embedding.shape == (encoder.embedding_size,)

    def test_encode_float_image(self, encoder):
        """Test encoding of float image"""
        face = np.random.rand(112, 112, 3).astype(np.float32)
        embedding = encoder.encode(face)
        assert embedding.shape == (encoder.embedding_size,)
