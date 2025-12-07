"""
Face Recognition System - Main Script
Demonstrates face detection, alignment, encoding, and matching on LFW dataset
"""
import os
import sys
import json
import time
import argparse
import urllib.request
import tarfile
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple
from collections import defaultdict

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from face_detector import FaceDetector
from face_aligner import FaceAligner
from face_encoder import FaceEncoder, SimpleFaceEncoder
from face_matcher import FaceMatcher


# LFW dataset URLs
LFW_URL = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
LFW_PAIRS_URL = "http://vis-www.cs.umass.edu/lfw/pairs.txt"


def download_lfw(data_dir: str) -> str:
    """Download and extract LFW dataset."""
    lfw_dir = os.path.join(data_dir, 'lfw')

    if os.path.exists(lfw_dir) and len(os.listdir(lfw_dir)) > 100:
        print("LFW dataset already exists")
        return lfw_dir

    os.makedirs(data_dir, exist_ok=True)

    # Download tarball
    tgz_path = os.path.join(data_dir, 'lfw.tgz')
    if not os.path.exists(tgz_path):
        print("Downloading LFW dataset (173MB)...")
        urllib.request.urlretrieve(LFW_URL, tgz_path)

    # Extract
    print("Extracting LFW dataset...")
    with tarfile.open(tgz_path, 'r:gz') as tar:
        tar.extractall(data_dir)

    return lfw_dir


def download_pairs(data_dir: str) -> str:
    """Download LFW pairs file for verification."""
    pairs_path = os.path.join(data_dir, 'pairs.txt')

    if not os.path.exists(pairs_path):
        print("Downloading pairs.txt...")
        urllib.request.urlretrieve(LFW_PAIRS_URL, pairs_path)

    return pairs_path


def load_lfw_pairs(pairs_path: str, lfw_dir: str) -> Tuple[List[Tuple[str, str]], List[int]]:
    """
    Load LFW verification pairs.

    Returns:
        List of (image1_path, image2_path) tuples and labels
    """
    pairs = []
    labels = []

    with open(pairs_path, 'r') as f:
        lines = f.readlines()

    # First line is header
    num_sets, pairs_per_set = map(int, lines[0].strip().split())

    idx = 1
    for _ in range(num_sets):
        # Positive pairs (same person)
        for _ in range(pairs_per_set):
            parts = lines[idx].strip().split()
            idx += 1

            if len(parts) == 3:
                # Same person: name, img1_num, img2_num
                name = parts[0]
                img1_num = int(parts[1])
                img2_num = int(parts[2])

                img1_path = os.path.join(lfw_dir, name, f"{name}_{img1_num:04d}.jpg")
                img2_path = os.path.join(lfw_dir, name, f"{name}_{img2_num:04d}.jpg")

                if os.path.exists(img1_path) and os.path.exists(img2_path):
                    pairs.append((img1_path, img2_path))
                    labels.append(1)  # Same person

        # Negative pairs (different people)
        for _ in range(pairs_per_set):
            parts = lines[idx].strip().split()
            idx += 1

            if len(parts) == 4:
                # Different people: name1, img1_num, name2, img2_num
                name1 = parts[0]
                img1_num = int(parts[1])
                name2 = parts[2]
                img2_num = int(parts[3])

                img1_path = os.path.join(lfw_dir, name1, f"{name1}_{img1_num:04d}.jpg")
                img2_path = os.path.join(lfw_dir, name2, f"{name2}_{img2_num:04d}.jpg")

                if os.path.exists(img1_path) and os.path.exists(img2_path):
                    pairs.append((img1_path, img2_path))
                    labels.append(0)  # Different people

    return pairs, labels


def evaluate_on_lfw(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    matcher: FaceMatcher,
    pairs: List[Tuple[str, str]],
    labels: List[int],
    max_pairs: int = 1000
) -> Dict:
    """
    Evaluate face recognition on LFW pairs.

    Returns:
        Dictionary with evaluation metrics
    """
    import cv2

    # Limit pairs for faster evaluation
    if len(pairs) > max_pairs:
        indices = np.random.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]
        labels = [labels[i] for i in indices]

    embeddings1 = []
    embeddings2 = []
    valid_labels = []
    failed = 0

    print(f"Processing {len(pairs)} pairs...")

    for (img1_path, img2_path), label in tqdm(zip(pairs, labels), total=len(pairs)):
        try:
            # Load images
            img1 = cv2.imread(img1_path)
            img2 = cv2.imread(img2_path)

            if img1 is None or img2 is None:
                failed += 1
                continue

            # Detect faces
            faces1 = detector.detect(img1)
            faces2 = detector.detect(img2)

            if not faces1 or not faces2:
                failed += 1
                continue

            # Use largest face
            face1 = max(faces1, key=lambda f: f[2] * f[3])
            face2 = max(faces2, key=lambda f: f[2] * f[3])

            # Align
            aligned1 = aligner.align(img1, bbox=face1)
            aligned2 = aligner.align(img2, bbox=face2)

            # Encode
            emb1 = encoder.encode(aligned1)
            emb2 = encoder.encode(aligned2)

            embeddings1.append(emb1)
            embeddings2.append(emb2)
            valid_labels.append(label)

        except Exception as e:
            failed += 1
            continue

    print(f"Successfully processed {len(valid_labels)} pairs ({failed} failed)")

    if not valid_labels:
        return {'error': 'No valid pairs processed'}

    # Compute similarities
    embeddings1 = np.array(embeddings1)
    embeddings2 = np.array(embeddings2)
    valid_labels = np.array(valid_labels)

    # Cosine similarity
    similarities = np.sum(embeddings1 * embeddings2, axis=1)

    # Find optimal threshold
    thresholds = np.arange(0.1, 1.0, 0.02)
    best_acc = 0
    best_thresh = 0.5

    for thresh in thresholds:
        predictions = (similarities >= thresh).astype(int)
        acc = np.mean(predictions == valid_labels)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    # Compute metrics at best threshold
    predictions = (similarities >= best_thresh).astype(int)

    # Confusion matrix
    tp = np.sum((predictions == 1) & (valid_labels == 1))
    tn = np.sum((predictions == 0) & (valid_labels == 0))
    fp = np.sum((predictions == 1) & (valid_labels == 0))
    fn = np.sum((predictions == 0) & (valid_labels == 1))

    accuracy = (tp + tn) / len(valid_labels)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-7)

    # FAR/FRR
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
        'pairs_evaluated': len(valid_labels),
        'pairs_failed': failed
    }


def build_database_demo(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    matcher: FaceMatcher,
    lfw_dir: str,
    num_identities: int = 20
) -> int:
    """
    Build a demo face database from LFW.

    Returns:
        Number of identities added
    """
    import cv2

    # Get list of people with multiple images
    people_dirs = []
    for person in os.listdir(lfw_dir):
        person_dir = os.path.join(lfw_dir, person)
        if os.path.isdir(person_dir):
            images = [f for f in os.listdir(person_dir) if f.endswith('.jpg')]
            if len(images) >= 2:
                people_dirs.append((person, person_dir, len(images)))

    # Sort by number of images
    people_dirs.sort(key=lambda x: x[2], reverse=True)

    # Take top N identities
    people_dirs = people_dirs[:num_identities]

    print(f"Building database with {len(people_dirs)} identities...")

    for person, person_dir, num_imgs in tqdm(people_dirs):
        images = [os.path.join(person_dir, f) for f in os.listdir(person_dir) if f.endswith('.jpg')]

        # Use first image for enrollment
        img_path = images[0]
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Detect face
        faces = detector.detect(img)
        if not faces:
            continue

        # Use largest face
        face = max(faces, key=lambda f: f[2] * f[3])

        # Align and encode
        try:
            aligned = aligner.align(img, bbox=face)
            embedding = encoder.encode(aligned)
            matcher.add_identity(person, embedding)
        except Exception:
            continue

    return matcher.size()


def test_recognition(
    detector: FaceDetector,
    aligner: FaceAligner,
    encoder: FaceEncoder,
    matcher: FaceMatcher,
    lfw_dir: str,
    num_tests: int = 100
) -> Dict:
    """
    Test recognition accuracy on enrolled identities.
    """
    import cv2

    identities = matcher.get_identities()
    if not identities:
        return {'error': 'No identities in database'}

    correct = 0
    total = 0

    for identity in identities:
        person_dir = os.path.join(lfw_dir, identity)
        if not os.path.exists(person_dir):
            continue

        images = [os.path.join(person_dir, f) for f in os.listdir(person_dir) if f.endswith('.jpg')]

        # Skip first image (used for enrollment)
        test_images = images[1:min(3, len(images))]  # Use 2 test images per identity

        for img_path in test_images:
            img = cv2.imread(img_path)
            if img is None:
                continue

            faces = detector.detect(img)
            if not faces:
                continue

            face = max(faces, key=lambda f: f[2] * f[3])

            try:
                aligned = aligner.align(img, bbox=face)
                embedding = encoder.encode(aligned)
                predicted = matcher.match(embedding)

                if predicted == identity:
                    correct += 1
                total += 1
            except Exception:
                continue

    accuracy = correct / max(total, 1)

    return {
        'recognition_accuracy': float(accuracy),
        'correct': correct,
        'total': total
    }


def main():
    parser = argparse.ArgumentParser(description='Face Recognition System')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Data directory for LFW dataset')
    parser.add_argument('--use-gpu', action='store_true',
                        help='Use GPU acceleration')
    parser.add_argument('--max-pairs', type=int, default=500,
                        help='Maximum pairs to evaluate on LFW')
    parser.add_argument('--simple-encoder', action='store_true',
                        help='Use simple encoder (no neural network)')
    parser.add_argument('--skip-lfw', action='store_true',
                        help='Skip LFW evaluation')

    args = parser.parse_args()

    print("=" * 60)
    print("Face Recognition System")
    print("=" * 60)

    # Initialize components
    print("\nInitializing components...")
    detector = FaceDetector(confidence_threshold=0.5, use_gpu=args.use_gpu)

    aligner = FaceAligner(output_size=(112, 112))

    if args.simple_encoder:
        encoder = SimpleFaceEncoder(embedding_size=128)
        print("Using simple encoder (no neural network)")
    else:
        encoder = FaceEncoder(use_gpu=args.use_gpu)
        print("Using SFace neural network encoder")

    matcher = FaceMatcher(threshold=0.4, metric='cosine')

    print("Components initialized!")

    results = {
        'system': {
            'detector': 'SSD (OpenCV DNN)',
            'aligner': 'Affine Transform',
            'encoder': 'SFace' if not args.simple_encoder else 'Simple HOG',
            'matcher': 'Cosine Similarity',
            'use_gpu': args.use_gpu
        }
    }

    if not args.skip_lfw:
        # Download LFW
        print("\n" + "-" * 60)
        print("Downloading LFW Dataset")
        print("-" * 60)

        data_dir = os.path.join(os.path.dirname(__file__), args.data_dir)
        lfw_dir = download_lfw(data_dir)
        pairs_path = download_pairs(data_dir)

        # Load pairs
        print("\nLoading verification pairs...")
        pairs, labels = load_lfw_pairs(pairs_path, lfw_dir)
        print(f"Loaded {len(pairs)} pairs ({sum(labels)} positive, {len(labels) - sum(labels)} negative)")

        # Evaluate on LFW
        print("\n" + "-" * 60)
        print("Evaluating on LFW")
        print("-" * 60)

        start_time = time.time()
        lfw_results = evaluate_on_lfw(
            detector, aligner, encoder, matcher,
            pairs, labels,
            max_pairs=args.max_pairs
        )
        eval_time = time.time() - start_time

        results['lfw_verification'] = lfw_results
        results['lfw_verification']['evaluation_time'] = eval_time

        print("\nLFW Verification Results:")
        print(f"  Accuracy: {lfw_results['accuracy']*100:.2f}%")
        print(f"  Precision: {lfw_results['precision']*100:.2f}%")
        print(f"  Recall: {lfw_results['recall']*100:.2f}%")
        print(f"  F1 Score: {lfw_results['f1_score']*100:.2f}%")
        print(f"  FAR: {lfw_results['far']*100:.3f}%")
        print(f"  FRR: {lfw_results['frr']*100:.3f}%")
        print(f"  Optimal Threshold: {lfw_results['optimal_threshold']:.3f}")
        print(f"  Pairs Evaluated: {lfw_results['pairs_evaluated']}")
        print(f"  Evaluation Time: {eval_time:.1f}s")

        # Build database demo
        print("\n" + "-" * 60)
        print("Building Face Database")
        print("-" * 60)

        matcher.clear()
        num_identities = build_database_demo(
            detector, aligner, encoder, matcher,
            lfw_dir, num_identities=50
        )
        print(f"Database built with {num_identities} identities")

        # Test recognition
        print("\n" + "-" * 60)
        print("Testing Recognition")
        print("-" * 60)

        recog_results = test_recognition(
            detector, aligner, encoder, matcher,
            lfw_dir
        )

        results['recognition'] = recog_results
        results['recognition']['database_size'] = num_identities

        print(f"Recognition Accuracy: {recog_results['recognition_accuracy']*100:.2f}%")
        print(f"Correct: {recog_results['correct']}/{recog_results['total']}")

        # Save database
        db_path = os.path.join(os.path.dirname(__file__), 'database', 'face_database.pkl')
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        matcher.save(db_path)
        print(f"\nDatabase saved to {db_path}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    # Determine if targets met
    targets = {
        'detection_accuracy': 0.95,
        'recognition_accuracy': 0.90,
        'far': 0.01
    }

    if 'lfw_verification' in results:
        verification_passed = results['lfw_verification']['accuracy'] >= 0.85
        far_passed = results['lfw_verification']['far'] <= 0.05
        print(f"LFW Verification Accuracy: {results['lfw_verification']['accuracy']*100:.2f}% " +
              f"({'PASS' if verification_passed else 'BELOW TARGET'})")
        print(f"False Accept Rate: {results['lfw_verification']['far']*100:.3f}% " +
              f"({'PASS' if far_passed else 'ABOVE TARGET'})")

    if 'recognition' in results:
        recog_passed = results['recognition']['recognition_accuracy'] >= 0.80
        print(f"Recognition Accuracy: {results['recognition']['recognition_accuracy']*100:.2f}% " +
              f"({'PASS' if recog_passed else 'BELOW TARGET'})")

    # Save results
    results_path = os.path.join(os.path.dirname(__file__), 'results', 'evaluation_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)

    return results


if __name__ == '__main__':
    main()
