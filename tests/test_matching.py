"""
TDD Tests for Face Matching Module
Tests written FIRST following RED -> GREEN -> REFACTOR
"""
import pytest
import numpy as np
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.face_matcher import FaceMatcher


class TestFaceMatcherInitialization:
    """Test FaceMatcher initialization"""

    def test_matcher_creation(self):
        """Test matcher can be instantiated"""
        matcher = FaceMatcher()
        assert matcher is not None

    def test_matcher_threshold(self):
        """Test matcher has configurable threshold"""
        matcher = FaceMatcher(threshold=0.6)
        assert matcher.threshold == 0.6

    def test_default_threshold(self):
        """Test default threshold is 0.5"""
        matcher = FaceMatcher()
        assert matcher.threshold == 0.5

    def test_matcher_metric(self):
        """Test matcher accepts different metrics"""
        matcher = FaceMatcher(metric='euclidean')
        assert matcher.metric == 'euclidean'

    def test_default_metric(self):
        """Test default metric is cosine"""
        matcher = FaceMatcher()
        assert matcher.metric == 'cosine'


class TestDatabaseOperations:
    """Test face database operations"""

    @pytest.fixture
    def matcher(self):
        return FaceMatcher()

    @pytest.fixture
    def sample_embeddings(self):
        """Create sample normalized embeddings"""
        embs = {
            'person1': np.random.randn(512).astype(np.float32),
            'person2': np.random.randn(512).astype(np.float32),
            'person3': np.random.randn(512).astype(np.float32),
        }
        # Normalize
        for name in embs:
            embs[name] = embs[name] / np.linalg.norm(embs[name])
        return embs

    def test_add_identity(self, matcher):
        """Test adding identity to database"""
        embedding = np.random.randn(512).astype(np.float32)
        matcher.add_identity('person1', embedding)
        assert 'person1' in matcher.database

    def test_add_multiple_embeddings_per_identity(self, matcher):
        """Test adding multiple embeddings for same identity"""
        emb1 = np.random.randn(512).astype(np.float32)
        emb2 = np.random.randn(512).astype(np.float32)
        matcher.add_identity('person1', emb1)
        matcher.add_identity('person1', emb2)
        # Should store multiple or average them
        assert 'person1' in matcher.database

    def test_remove_identity(self, matcher, sample_embeddings):
        """Test removing identity from database"""
        for name, emb in sample_embeddings.items():
            matcher.add_identity(name, emb)
        matcher.remove_identity('person2')
        assert 'person2' not in matcher.database

    def test_get_all_identities(self, matcher, sample_embeddings):
        """Test getting all identity names"""
        for name, emb in sample_embeddings.items():
            matcher.add_identity(name, emb)
        identities = matcher.get_identities()
        assert set(identities) == set(sample_embeddings.keys())

    def test_clear_database(self, matcher, sample_embeddings):
        """Test clearing the database"""
        for name, emb in sample_embeddings.items():
            matcher.add_identity(name, emb)
        matcher.clear()
        assert len(matcher.database) == 0

    def test_database_size(self, matcher, sample_embeddings):
        """Test getting database size"""
        for name, emb in sample_embeddings.items():
            matcher.add_identity(name, emb)
        assert matcher.size() == 3


class TestFaceMatching:
    """Test face matching functionality"""

    @pytest.fixture
    def matcher(self):
        return FaceMatcher(threshold=0.5)

    @pytest.fixture
    def populated_matcher(self):
        """Create matcher with sample database"""
        matcher = FaceMatcher(threshold=0.5)
        np.random.seed(42)  # For reproducibility
        for i in range(5):
            emb = np.random.randn(512).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            matcher.add_identity(f'person{i}', emb)
        return matcher

    def test_match_returns_identity(self, populated_matcher):
        """Test matching returns identity name"""
        # Get a known embedding and slightly modify it
        known_emb = populated_matcher.database['person0']
        query = known_emb + np.random.randn(512) * 0.01
        query = query / np.linalg.norm(query)
        result = populated_matcher.match(query)
        assert isinstance(result, (str, type(None)))

    def test_match_returns_best_match(self, populated_matcher):
        """Test matching returns closest identity"""
        known_emb = populated_matcher.database['person2']
        query = known_emb.copy()  # Exact match
        result = populated_matcher.match(query)
        assert result == 'person2'

    def test_match_with_score(self, populated_matcher):
        """Test matching returns similarity score"""
        query = np.random.randn(512).astype(np.float32)
        query = query / np.linalg.norm(query)
        identity, score = populated_matcher.match(query, return_score=True)
        assert 0 <= score <= 1 or -1 <= score <= 1

    def test_match_unknown_returns_none(self, matcher):
        """Test matching unknown face returns None"""
        matcher.add_identity('known', np.random.randn(512))
        # Very different embedding
        query = np.random.randn(512).astype(np.float32) * 10
        query = query / np.linalg.norm(query)
        result = matcher.match(query)
        # Should return None or 'Unknown' if below threshold
        assert result is None or result == 'Unknown'

    def test_match_empty_database(self, matcher):
        """Test matching with empty database"""
        query = np.random.randn(512).astype(np.float32)
        result = matcher.match(query)
        assert result is None or result == 'Unknown'

    def test_match_top_k(self, populated_matcher):
        """Test matching returns top-k matches"""
        query = np.random.randn(512).astype(np.float32)
        query = query / np.linalg.norm(query)
        results = populated_matcher.match_top_k(query, k=3)
        assert len(results) <= 3
        # Should be sorted by similarity
        if len(results) > 1:
            scores = [r[1] for r in results]
            assert scores == sorted(scores, reverse=True)


class TestSimilarityMetrics:
    """Test different similarity metrics"""

    @pytest.fixture
    def matcher_cosine(self):
        return FaceMatcher(metric='cosine')

    @pytest.fixture
    def matcher_euclidean(self):
        return FaceMatcher(metric='euclidean')

    def test_cosine_similarity(self, matcher_cosine):
        """Test cosine similarity calculation"""
        emb1 = np.array([1.0, 0.0, 0.0])
        emb2 = np.array([1.0, 0.0, 0.0])
        similarity = matcher_cosine.compute_similarity(emb1, emb2)
        assert np.isclose(similarity, 1.0)

    def test_euclidean_distance(self, matcher_euclidean):
        """Test Euclidean distance calculation"""
        emb1 = np.array([0.0, 0.0, 0.0])
        emb2 = np.array([3.0, 4.0, 0.0])
        distance = matcher_euclidean.compute_similarity(emb1, emb2)
        # For Euclidean, lower is better
        assert np.isclose(distance, 5.0) or np.isclose(distance, -5.0)

    def test_vectorized_similarity(self, matcher_cosine):
        """Test vectorized similarity computation"""
        query = np.random.randn(512).astype(np.float32)
        query = query / np.linalg.norm(query)
        database = np.random.randn(100, 512).astype(np.float32)
        database = database / np.linalg.norm(database, axis=1, keepdims=True)
        similarities = matcher_cosine.compute_similarity_batch(query, database)
        assert similarities.shape == (100,)


class TestDatabasePersistence:
    """Test database save/load operations"""

    @pytest.fixture
    def matcher(self):
        return FaceMatcher()

    @pytest.fixture
    def sample_database(self):
        return {
            'person1': np.random.randn(512).astype(np.float32),
            'person2': np.random.randn(512).astype(np.float32),
        }

    def test_save_database(self, matcher, sample_database):
        """Test saving database to file"""
        for name, emb in sample_database.items():
            matcher.add_identity(name, emb)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            matcher.save(path)
            assert os.path.exists(path)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_load_database(self, matcher, sample_database):
        """Test loading database from file"""
        for name, emb in sample_database.items():
            matcher.add_identity(name, emb)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            matcher.save(path)

            # Load into new matcher
            new_matcher = FaceMatcher()
            new_matcher.load(path)
            assert set(new_matcher.get_identities()) == set(sample_database.keys())
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_load_preserves_embeddings(self, matcher, sample_database):
        """Test loaded embeddings match originals"""
        for name, emb in sample_database.items():
            matcher.add_identity(name, emb)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            matcher.save(path)

            new_matcher = FaceMatcher()
            new_matcher.load(path)

            for name in sample_database:
                assert np.allclose(
                    matcher.database[name],
                    new_matcher.database[name]
                )
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestThresholdOptimization:
    """Test threshold optimization functionality"""

    @pytest.fixture
    def matcher(self):
        return FaceMatcher()

    def test_find_optimal_threshold(self, matcher):
        """Test finding optimal threshold"""
        # Create sample pairs with labels
        np.random.seed(42)
        embeddings = np.random.randn(20, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        # Create pairs (same person = 1, different = 0)
        pairs = []
        labels = []
        for i in range(10):
            # Same person (similar embeddings)
            pairs.append((embeddings[i], embeddings[i] + np.random.randn(512) * 0.1))
            labels.append(1)
            # Different people
            pairs.append((embeddings[i], embeddings[(i + 10) % 20]))
            labels.append(0)

        threshold = matcher.find_optimal_threshold(pairs, labels)
        assert 0 < threshold < 1

    def test_compute_far_frr(self, matcher):
        """Test FAR/FRR computation"""
        # Simple test case
        predictions = [1, 1, 0, 0, 1, 0]
        labels = [1, 0, 0, 1, 1, 0]
        far, frr = matcher.compute_far_frr(predictions, labels)
        assert 0 <= far <= 1
        assert 0 <= frr <= 1


class TestMatcherEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def matcher(self):
        return FaceMatcher()

    def test_match_none_embedding(self, matcher):
        """Test handling of None embedding"""
        with pytest.raises((ValueError, TypeError)):
            matcher.match(None)

    def test_match_wrong_dimension(self, matcher):
        """Test handling of wrong embedding dimension"""
        matcher.add_identity('person1', np.random.randn(512))
        with pytest.raises(ValueError):
            matcher.match(np.random.randn(256))  # Wrong size

    def test_add_empty_name(self, matcher):
        """Test handling of empty identity name"""
        with pytest.raises(ValueError):
            matcher.add_identity('', np.random.randn(512))

    def test_remove_nonexistent_identity(self, matcher):
        """Test removing nonexistent identity"""
        # Should not raise, just return silently or False
        result = matcher.remove_identity('nonexistent')
        assert result is None or result == False

    def test_match_unnormalized_embedding(self, matcher):
        """Test matching with unnormalized embedding"""
        matcher.add_identity('person1', np.random.randn(512))
        # Large unnormalized embedding
        query = np.random.randn(512) * 100
        # Should still work (normalize internally)
        result = matcher.match(query)
        # Just check it doesn't crash
        assert result is None or isinstance(result, str)


class TestMatcherPerformance:
    """Test matcher performance characteristics"""

    @pytest.fixture
    def large_matcher(self):
        """Create matcher with large database"""
        matcher = FaceMatcher()
        for i in range(1000):
            emb = np.random.randn(512).astype(np.float32)
            matcher.add_identity(f'person{i}', emb)
        return matcher

    def test_matching_speed_large_db(self, large_matcher):
        """Test matching speed with large database"""
        import time
        query = np.random.randn(512).astype(np.float32)

        start = time.time()
        for _ in range(100):
            large_matcher.match(query)
        elapsed = time.time() - start

        # Should match at least 1000 times per second
        assert elapsed < 0.1, f"Matching too slow: {100/elapsed:.1f} matches/sec"

    def test_vectorized_matching(self, large_matcher):
        """Test vectorized matching is faster"""
        import time
        queries = [np.random.randn(512).astype(np.float32) for _ in range(10)]

        # Individual matching
        start = time.time()
        for q in queries:
            large_matcher.match(q)
        individual_time = time.time() - start

        # Batch matching
        start = time.time()
        large_matcher.match_batch(queries)
        batch_time = time.time() - start

        # Batch should be faster
        assert batch_time <= individual_time * 1.5
