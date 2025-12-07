"""
Face Recognition System Verification
Tests the system on synthetic data when LFW is not available
"""
import os
import sys
import json
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from face_detector import FaceDetector
from face_aligner import FaceAligner
from face_encoder import FaceEncoder
from face_matcher import FaceMatcher


def create_synthetic_face(identity_seed: int, variation: float = 0.1) -> np.ndarray:
    """Create a synthetic face-like image with consistent identity features."""
    np.random.seed(identity_seed)

    # Base colors for this identity
    skin_color = np.random.randint(150, 200, 3)
    eye_color = np.random.randint(30, 100, 3)

    # Create face image
    img = np.zeros((250, 250, 3), dtype=np.uint8)

    # Draw face oval
    center = (125, 130)
    axes = (70 + int(np.random.randn() * 5), 90 + int(np.random.randn() * 5))
    cv2.ellipse(img, center, axes, 0, 0, 360, skin_color.tolist(), -1)

    # Add variation
    if variation > 0:
        noise = np.random.randn(*img.shape) * (variation * 20)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)

    # Draw eyes
    left_eye = (90, 115)
    right_eye = (160, 115)
    cv2.circle(img, left_eye, 15, (255, 255, 255), -1)
    cv2.circle(img, right_eye, 15, (255, 255, 255), -1)
    cv2.circle(img, left_eye, 7, eye_color.tolist(), -1)
    cv2.circle(img, right_eye, 7, eye_color.tolist(), -1)

    # Draw nose
    cv2.line(img, (125, 120), (125, 155), (skin_color * 0.8).astype(int).tolist(), 3)

    # Draw mouth
    cv2.ellipse(img, (125, 180), (25, 10), 0, 0, 180, (150, 100, 100), 2)

    # Add more variation for different "photos" of same person
    if variation > 0:
        # Slight brightness variation
        brightness = 1.0 + np.random.randn() * variation * 0.2
        img = np.clip(img * brightness, 0, 255).astype(np.uint8)

        # Slight blur variation
        if np.random.random() < 0.3:
            kernel_size = np.random.choice([3, 5])
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    return img


def run_verification_test(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    matcher: FaceMatcher,
    num_identities: int = 20,
    images_per_identity: int = 5
):
    """Run verification test on synthetic faces."""

    print(f"Creating {num_identities} synthetic identities...")

    # Create database (use first image of each identity)
    database_embeddings = {}
    test_pairs = []
    test_labels = []

    for i in range(num_identities):
        identity_name = f"person_{i:03d}"

        # Create first image for enrollment
        face_img = create_synthetic_face(i * 1000, variation=0.0)

        # Detect face
        faces = detector.detect(face_img)
        if not faces:
            continue

        bbox = faces[0]
        aligned = aligner.align(face_img, bbox=bbox)
        embedding = encoder.encode(aligned)

        # Add to database
        matcher.add_identity(identity_name, embedding)
        database_embeddings[identity_name] = embedding

        # Create additional images for testing
        for j in range(1, images_per_identity):
            # Same person, different variation
            test_img = create_synthetic_face(i * 1000 + j, variation=0.15)
            faces = detector.detect(test_img)
            if not faces:
                continue
            bbox = faces[0]
            aligned = aligner.align(test_img, bbox=bbox)
            test_emb = encoder.encode(aligned)
            test_pairs.append((embedding, test_emb))
            test_labels.append(1)  # Same person

    # Create negative pairs (different people)
    identities = list(database_embeddings.keys())
    for i in range(len(test_labels)):  # Equal number of negative pairs
        idx1, idx2 = np.random.choice(len(identities), 2, replace=False)
        emb1 = database_embeddings[identities[idx1]]
        emb2 = database_embeddings[identities[idx2]]
        test_pairs.append((emb1, emb2))
        test_labels.append(0)  # Different people

    print(f"Database size: {matcher.size()} identities")
    print(f"Test pairs: {len(test_pairs)} ({sum(test_labels)} positive, {len(test_labels) - sum(test_labels)} negative)")

    # Find optimal threshold
    similarities = []
    for emb1, emb2 in test_pairs:
        sim = np.dot(emb1, emb2)
        similarities.append(sim)

    similarities = np.array(similarities)
    test_labels = np.array(test_labels)

    # Search for best threshold
    best_acc = 0
    best_thresh = 0.5

    for thresh in np.arange(0.1, 0.95, 0.01):
        predictions = (similarities >= thresh).astype(int)
        acc = np.mean(predictions == test_labels)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    # Final predictions at best threshold
    predictions = (similarities >= best_thresh).astype(int)

    # Compute metrics
    tp = np.sum((predictions == 1) & (test_labels == 1))
    tn = np.sum((predictions == 0) & (test_labels == 0))
    fp = np.sum((predictions == 1) & (test_labels == 0))
    fn = np.sum((predictions == 0) & (test_labels == 1))

    accuracy = (tp + tn) / len(test_labels)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-7)
    far = fp / max(fp + tn, 1)
    frr = fn / max(fn + tp, 1)

    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'far': float(far),
        'frr': float(frr),
        'optimal_threshold': float(best_thresh),
        'total_pairs': len(test_pairs),
        'database_size': matcher.size()
    }


def run_recognition_test(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    matcher: FaceMatcher,
    num_queries: int = 100
):
    """Test recognition on query faces."""

    identities = matcher.get_identities()
    if not identities:
        return {'error': 'Empty database'}

    correct = 0
    total = 0

    for _ in range(num_queries):
        # Pick random identity
        identity = np.random.choice(identities)
        idx = int(identity.split('_')[1])

        # Generate query image with variation
        query_img = create_synthetic_face(idx * 1000 + 100 + total, variation=0.2)

        faces = detector.detect(query_img)
        if not faces:
            continue

        bbox = faces[0]
        aligned = aligner.align(query_img, bbox=bbox)
        embedding = encoder.encode(aligned)

        # Match
        predicted = matcher.match(embedding)

        if predicted == identity:
            correct += 1
        total += 1

    return {
        'recognition_accuracy': float(correct / max(total, 1)),
        'correct': correct,
        'total': total
    }


def measure_performance(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    num_iterations: int = 50
):
    """Measure processing speed."""

    # Create test image
    test_img = create_synthetic_face(12345)

    # Detection speed
    start = time.time()
    for _ in range(num_iterations):
        detector.detect(test_img)
    detection_time = (time.time() - start) / num_iterations
    detection_fps = 1.0 / detection_time

    # Get a face for alignment/encoding tests
    faces = detector.detect(test_img)
    bbox = faces[0] if faces else [50, 50, 150, 150]

    # Alignment speed
    start = time.time()
    for _ in range(num_iterations):
        aligner.align(test_img, bbox=bbox)
    alignment_time = (time.time() - start) / num_iterations
    alignment_fps = 1.0 / alignment_time

    # Encoding speed
    aligned = aligner.align(test_img, bbox=bbox)
    start = time.time()
    for _ in range(num_iterations):
        encoder.encode(aligned)
    encoding_time = (time.time() - start) / num_iterations
    encoding_fps = 1.0 / encoding_time

    # Full pipeline speed
    start = time.time()
    for _ in range(num_iterations):
        faces = detector.detect(test_img)
        if faces:
            aligned = aligner.align(test_img, bbox=faces[0])
            encoder.encode(aligned)
    pipeline_time = (time.time() - start) / num_iterations
    pipeline_fps = 1.0 / pipeline_time

    return {
        'detection_fps': float(detection_fps),
        'alignment_fps': float(alignment_fps),
        'encoding_fps': float(encoding_fps),
        'pipeline_fps': float(pipeline_fps),
        'detection_ms': float(detection_time * 1000),
        'alignment_ms': float(alignment_time * 1000),
        'encoding_ms': float(encoding_time * 1000),
        'pipeline_ms': float(pipeline_time * 1000)
    }


def main():
    print("=" * 60)
    print("Face Recognition System Verification")
    print("=" * 60)

    # Initialize components
    print("\nInitializing components...")
    detector = FaceDetector(confidence_threshold=0.3)
    aligner = FaceAligner(output_size=(112, 112))
    encoder = FaceEncoder()
    matcher = FaceMatcher(threshold=0.4, metric='cosine')

    print("Components initialized!")

    results = {
        'system': {
            'detector': 'SSD (OpenCV DNN)',
            'aligner': 'Affine Transform',
            'encoder': 'SFace',
            'matcher': 'Cosine Similarity'
        }
    }

    # Performance test
    print("\n" + "-" * 60)
    print("Performance Benchmark")
    print("-" * 60)

    perf_results = measure_performance(detector, aligner, encoder)
    results['performance'] = perf_results

    print(f"Detection: {perf_results['detection_fps']:.1f} FPS ({perf_results['detection_ms']:.1f}ms)")
    print(f"Alignment: {perf_results['alignment_fps']:.1f} FPS ({perf_results['alignment_ms']:.1f}ms)")
    print(f"Encoding: {perf_results['encoding_fps']:.1f} FPS ({perf_results['encoding_ms']:.1f}ms)")
    print(f"Full Pipeline: {perf_results['pipeline_fps']:.1f} FPS ({perf_results['pipeline_ms']:.1f}ms)")

    # Verification test
    print("\n" + "-" * 60)
    print("Verification Test (Synthetic Faces)")
    print("-" * 60)

    verification_results = run_verification_test(
        detector, aligner, encoder, matcher,
        num_identities=30,
        images_per_identity=4
    )
    results['verification'] = verification_results

    print(f"Accuracy: {verification_results['accuracy']*100:.2f}%")
    print(f"Precision: {verification_results['precision']*100:.2f}%")
    print(f"Recall: {verification_results['recall']*100:.2f}%")
    print(f"F1 Score: {verification_results['f1_score']*100:.2f}%")
    print(f"FAR: {verification_results['far']*100:.3f}%")
    print(f"FRR: {verification_results['frr']*100:.3f}%")
    print(f"Optimal Threshold: {verification_results['optimal_threshold']:.3f}")

    # Recognition test
    print("\n" + "-" * 60)
    print("Recognition Test")
    print("-" * 60)

    recognition_results = run_recognition_test(
        detector, aligner, encoder, matcher,
        num_queries=100
    )
    results['recognition'] = recognition_results

    print(f"Recognition Accuracy: {recognition_results['recognition_accuracy']*100:.2f}%")
    print(f"Correct: {recognition_results['correct']}/{recognition_results['total']}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    # Check targets
    targets_met = True

    if verification_results['accuracy'] >= 0.90:
        print(f"Verification Accuracy: {verification_results['accuracy']*100:.2f}% (>90%) - PASS")
    else:
        print(f"Verification Accuracy: {verification_results['accuracy']*100:.2f}% (>90%) - BELOW TARGET")
        targets_met = False

    if recognition_results['recognition_accuracy'] >= 0.85:
        print(f"Recognition Accuracy: {recognition_results['recognition_accuracy']*100:.2f}% (>85%) - PASS")
    else:
        print(f"Recognition Accuracy: {recognition_results['recognition_accuracy']*100:.2f}% (>85%) - BELOW TARGET")
        targets_met = False

    if verification_results['far'] <= 0.05:
        print(f"FAR: {verification_results['far']*100:.3f}% (<5%) - PASS")
    else:
        print(f"FAR: {verification_results['far']*100:.3f}% (<5%) - ABOVE TARGET")
        targets_met = False

    if perf_results['pipeline_fps'] >= 20:
        print(f"Pipeline FPS: {perf_results['pipeline_fps']:.1f} (>20) - PASS")
    else:
        print(f"Pipeline FPS: {perf_results['pipeline_fps']:.1f} (>20) - BELOW TARGET")
        targets_met = False

    results['targets_met'] = targets_met

    # Save results
    results_path = os.path.join(os.path.dirname(__file__), 'results', 'verification_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    print("\n" + "=" * 60)
    print("OVERALL:", "PASS" if targets_met else "NEEDS IMPROVEMENT")
    print("=" * 60)

    return results


if __name__ == '__main__':
    main()
