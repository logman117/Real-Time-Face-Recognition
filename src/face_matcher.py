"""
Face Matching Module
Matches face embeddings against a database of known identities
"""
import numpy as np
import pickle
import os
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import accuracy_score


class FaceMatcher:
    """
    Face matcher that compares embeddings against a database of known identities.
    Supports cosine similarity and Euclidean distance metrics.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        metric: str = 'cosine'
    ):
        """
        Initialize face matcher.

        Args:
            threshold: Similarity threshold for matching (0-1 for cosine)
            metric: Distance metric ('cosine' or 'euclidean')
        """
        self.threshold = threshold
        self.metric = metric
        self.database: Dict[str, np.ndarray] = {}
        self._embedding_dim = None

    def add_identity(
        self,
        name: str,
        embedding: np.ndarray
    ) -> None:
        """
        Add identity to database.

        Args:
            name: Identity name
            embedding: Face embedding vector
        """
        if not name:
            raise ValueError("Identity name cannot be empty")

        # Normalize embedding
        embedding = np.array(embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        # Set embedding dimension
        if self._embedding_dim is None:
            self._embedding_dim = len(embedding)

        # If identity exists, average embeddings
        if name in self.database:
            existing = self.database[name]
            # Running average
            self.database[name] = (existing + embedding) / 2
            # Re-normalize
            self.database[name] = self.database[name] / np.linalg.norm(self.database[name])
        else:
            self.database[name] = embedding

    def remove_identity(self, name: str) -> Optional[bool]:
        """
        Remove identity from database.

        Args:
            name: Identity name

        Returns:
            True if removed, False if not found
        """
        if name in self.database:
            del self.database[name]
            return True
        return False

    def get_identities(self) -> List[str]:
        """Get list of all identity names."""
        return list(self.database.keys())

    def clear(self) -> None:
        """Clear the database."""
        self.database = {}
        self._embedding_dim = None

    def size(self) -> int:
        """Get number of identities in database."""
        return len(self.database)

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score
        """
        if self.metric == 'cosine':
            # Normalize
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 > 0:
                embedding1 = embedding1 / norm1
            if norm2 > 0:
                embedding2 = embedding2 / norm2
            return float(np.dot(embedding1, embedding2))
        else:  # euclidean
            return float(np.linalg.norm(embedding1 - embedding2))

    def compute_similarity_batch(
        self,
        query: np.ndarray,
        database: np.ndarray
    ) -> np.ndarray:
        """
        Compute similarity between query and all database embeddings.

        Args:
            query: Query embedding
            database: Database embeddings (N x D)

        Returns:
            Array of similarity scores
        """
        # Normalize query
        query = query / (np.linalg.norm(query) + 1e-7)

        if self.metric == 'cosine':
            return np.dot(database, query)
        else:  # euclidean
            return np.linalg.norm(database - query, axis=1)

    def match(
        self,
        query: np.ndarray,
        return_score: bool = False
    ) -> Union[Optional[str], Tuple[Optional[str], float]]:
        """
        Match query embedding against database.

        Args:
            query: Query embedding
            return_score: Whether to return similarity score

        Returns:
            Identity name or None if no match
            If return_score: tuple of (identity, score)
        """
        if query is None:
            raise ValueError("Query embedding cannot be None")

        if not self.database:
            if return_score:
                return None, 0.0
            return None

        # Check dimension
        if self._embedding_dim and len(query) != self._embedding_dim:
            raise ValueError(f"Expected embedding dimension {self._embedding_dim}, got {len(query)}")

        # Normalize query
        query = np.array(query, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        # Stack database embeddings
        names = list(self.database.keys())
        embeddings = np.array([self.database[name] for name in names])

        # Compute similarities
        if self.metric == 'cosine':
            similarities = np.dot(embeddings, query)
            best_idx = np.argmax(similarities)
            best_score = similarities[best_idx]

            if best_score >= self.threshold:
                if return_score:
                    return names[best_idx], float(best_score)
                return names[best_idx]
        else:  # euclidean
            distances = np.linalg.norm(embeddings - query, axis=1)
            best_idx = np.argmin(distances)
            best_dist = distances[best_idx]

            # For Euclidean, lower is better
            if best_dist <= self.threshold:
                if return_score:
                    return names[best_idx], float(best_dist)
                return names[best_idx]

        if return_score:
            if self.metric == 'cosine':
                return None, float(similarities[best_idx])
            else:
                return None, float(distances[best_idx])
        return None

    def match_top_k(
        self,
        query: np.ndarray,
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Get top-k matches for query.

        Args:
            query: Query embedding
            k: Number of top matches

        Returns:
            List of (identity, score) tuples
        """
        if not self.database:
            return []

        # Normalize query
        query = np.array(query, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        names = list(self.database.keys())
        embeddings = np.array([self.database[name] for name in names])

        if self.metric == 'cosine':
            similarities = np.dot(embeddings, query)
            indices = np.argsort(similarities)[::-1][:k]
            return [(names[i], float(similarities[i])) for i in indices]
        else:
            distances = np.linalg.norm(embeddings - query, axis=1)
            indices = np.argsort(distances)[:k]
            return [(names[i], float(distances[i])) for i in indices]

    def match_batch(
        self,
        queries: List[np.ndarray]
    ) -> List[Optional[str]]:
        """
        Match multiple query embeddings.

        Args:
            queries: List of query embeddings

        Returns:
            List of matched identities
        """
        return [self.match(q) for q in queries]

    def save(self, path: str) -> None:
        """
        Save database to file.

        Args:
            path: File path
        """
        with open(path, 'wb') as f:
            pickle.dump({
                'database': self.database,
                'threshold': self.threshold,
                'metric': self.metric,
                'embedding_dim': self._embedding_dim
            }, f)

    def load(self, path: str) -> None:
        """
        Load database from file.

        Args:
            path: File path
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.database = data['database']
            self.threshold = data.get('threshold', self.threshold)
            self.metric = data.get('metric', self.metric)
            self._embedding_dim = data.get('embedding_dim')

    def find_optimal_threshold(
        self,
        pairs: List[Tuple[np.ndarray, np.ndarray]],
        labels: List[int],
        thresholds: Optional[np.ndarray] = None
    ) -> float:
        """
        Find optimal threshold for given pairs.

        Args:
            pairs: List of (embedding1, embedding2) tuples
            labels: List of labels (1 = same person, 0 = different)
            thresholds: Thresholds to try

        Returns:
            Optimal threshold
        """
        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.05)

        best_acc = 0
        best_thresh = 0.5

        for thresh in thresholds:
            predictions = []
            for emb1, emb2 in pairs:
                sim = self.compute_similarity(emb1, emb2)
                if self.metric == 'cosine':
                    predictions.append(1 if sim >= thresh else 0)
                else:
                    predictions.append(1 if sim <= thresh else 0)

            acc = accuracy_score(labels, predictions)
            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh

        return float(best_thresh)

    def compute_far_frr(
        self,
        predictions: List[int],
        labels: List[int]
    ) -> Tuple[float, float]:
        """
        Compute False Accept Rate and False Reject Rate.

        Args:
            predictions: Predicted labels
            labels: True labels

        Returns:
            Tuple of (FAR, FRR)
        """
        predictions = np.array(predictions)
        labels = np.array(labels)

        # Positive = same person (1), Negative = different person (0)
        genuine_mask = labels == 1
        imposter_mask = labels == 0

        # False Accept: predicted same when actually different
        false_accepts = np.sum((predictions == 1) & imposter_mask)
        total_imposters = np.sum(imposter_mask)

        # False Reject: predicted different when actually same
        false_rejects = np.sum((predictions == 0) & genuine_mask)
        total_genuine = np.sum(genuine_mask)

        far = false_accepts / max(total_imposters, 1)
        frr = false_rejects / max(total_genuine, 1)

        return float(far), float(frr)
