"""
Face Recognition System Verification
=====================================

This script validates all system components work correctly and measures performance.

IMPORTANT: For meaningful accuracy metrics, run `main.py` to test on the LFW dataset.
The SFace model is trained on real human faces and requires real face images for
meaningful verification/recognition scores. Synthetic face tests are only useful for
validating the pipeline works end-to-end.

Expected Results on LFW Dataset:
- Verification Accuracy: >90% (typically 94-97% for SFace)
- Recognition Accuracy: >85%
- FAR (False Accept Rate): <1%
- Processing Speed: >30 FPS

This script tests:
1. Component Initialization - All models load correctly
2. Pipeline Functionality - Detection -> Alignment -> Encoding -> Matching works
3. Performance Benchmarks - FPS for each component
4. Embedding Quality - Embeddings are normalized and correct dimensions
5. Matcher Operations - Add/remove/match identities works correctly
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


def create_test_image_with_face() -> np.ndarray:
    """Create a test image with a face-like structure for pipeline testing."""
    img = np.zeros((300, 300, 3), dtype=np.uint8)

    # Background
    img[:] = [200, 200, 200]

    # Face ellipse
    cv2.ellipse(img, (150, 150), (70, 90), 0, 0, 360, (180, 160, 140), -1)

    # Eyes
    cv2.circle(img, (120, 130), 12, (255, 255, 255), -1)
    cv2.circle(img, (180, 130), 12, (255, 255, 255), -1)
    cv2.circle(img, (120, 130), 6, (50, 50, 50), -1)
    cv2.circle(img, (180, 130), 6, (50, 50, 50), -1)

    # Nose
    cv2.line(img, (150, 140), (150, 170), (160, 140, 120), 2)

    # Mouth
    cv2.ellipse(img, (150, 190), (25, 10), 0, 0, 180, (150, 100, 100), 2)

    return img


def test_component_initialization():
    """Test that all components initialize correctly."""
    print("Testing component initialization...")
    tests_passed = 0
    tests_total = 0

    # Test detector
    tests_total += 1
    try:
        detector = FaceDetector(confidence_threshold=0.5)
        assert detector.model is not None
        print("  [PASS] FaceDetector initialized")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] FaceDetector: {e}")

    # Test aligner
    tests_total += 1
    try:
        aligner = FaceAligner(output_size=(112, 112))
        assert aligner.output_size == (112, 112)
        print("  [PASS] FaceAligner initialized")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] FaceAligner: {e}")

    # Test encoder
    tests_total += 1
    try:
        encoder = FaceEncoder()
        assert encoder.model is not None
        assert encoder.embedding_size == 128
        print("  [PASS] FaceEncoder (SFace) initialized")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] FaceEncoder: {e}")

    # Test matcher
    tests_total += 1
    try:
        matcher = FaceMatcher(threshold=0.5, metric='cosine')
        assert matcher.threshold == 0.5
        assert matcher.metric == 'cosine'
        print("  [PASS] FaceMatcher initialized")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] FaceMatcher: {e}")

    return tests_passed, tests_total


def test_pipeline_functionality():
    """Test the full pipeline: detection -> alignment -> encoding -> matching."""
    print("Testing pipeline functionality...")
    tests_passed = 0
    tests_total = 0

    detector = FaceDetector(confidence_threshold=0.3)
    aligner = FaceAligner(output_size=(112, 112))
    encoder = FaceEncoder()
    matcher = FaceMatcher(threshold=0.4, metric='cosine')

    # Create test image
    test_img = create_test_image_with_face()

    # Test detection
    tests_total += 1
    try:
        faces = detector.detect(test_img)
        # Note: synthetic faces may or may not be detected depending on model
        print(f"  [PASS] Detection runs without error (found {len(faces)} faces)")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Detection: {e}")

    # Test alignment with a fake bbox (since synthetic might not be detected)
    tests_total += 1
    try:
        bbox = [80, 60, 140, 180]  # approximate face region
        aligned = aligner.align(test_img, bbox=bbox)
        assert aligned.shape == (112, 112, 3)
        print("  [PASS] Alignment produces correct output shape")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Alignment: {e}")

    # Test encoding
    tests_total += 1
    try:
        aligned = aligner.align(test_img, bbox=[80, 60, 140, 180])
        embedding = encoder.encode(aligned)
        assert embedding.shape == (128,)
        assert abs(np.linalg.norm(embedding) - 1.0) < 0.01  # L2 normalized
        print("  [PASS] Encoding produces normalized 128-d embedding")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Encoding: {e}")

    # Test matcher operations
    tests_total += 1
    try:
        embedding1 = encoder.encode(aligner.align(test_img, bbox=[80, 60, 140, 180]))

        # Add identity
        matcher.add_identity("test_person", embedding1)
        assert matcher.size() == 1

        # Match same embedding
        matched = matcher.match(embedding1)
        assert matched == "test_person"

        # Get identities
        ids = matcher.get_identities()
        assert "test_person" in ids

        # Remove identity
        matcher.remove_identity("test_person")
        assert matcher.size() == 0

        print("  [PASS] Matcher add/match/remove works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Matcher operations: {e}")

    # Test batch encoding
    tests_total += 1
    try:
        aligned = aligner.align(test_img, bbox=[80, 60, 140, 180])
        batch = [aligned, aligned, aligned]
        embeddings = encoder.encode_batch(batch)
        assert embeddings.shape == (3, 128)
        print("  [PASS] Batch encoding works correctly")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Batch encoding: {e}")

    return tests_passed, tests_total


def test_embedding_properties():
    """Test that embeddings have correct mathematical properties."""
    print("Testing embedding properties...")
    tests_passed = 0
    tests_total = 0

    encoder = FaceEncoder()
    aligner = FaceAligner(output_size=(112, 112))

    # Create test images with different content
    img1 = create_test_image_with_face()
    img2 = img1.copy()
    img2 = cv2.flip(img2, 1)  # Flip horizontally

    aligned1 = aligner.align(img1, bbox=[80, 60, 140, 180])
    aligned2 = aligner.align(img2, bbox=[80, 60, 140, 180])

    emb1 = encoder.encode(aligned1)
    emb2 = encoder.encode(aligned2)

    # Test normalization
    tests_total += 1
    norm1 = np.linalg.norm(emb1)
    if abs(norm1 - 1.0) < 0.001:
        print(f"  [PASS] Embedding is L2 normalized (norm={norm1:.4f})")
        tests_passed += 1
    else:
        print(f"  [FAIL] Embedding not normalized (norm={norm1:.4f})")

    # Test dimension
    tests_total += 1
    if emb1.shape == (128,):
        print(f"  [PASS] Embedding has correct dimension (128)")
        tests_passed += 1
    else:
        print(f"  [FAIL] Wrong embedding dimension: {emb1.shape}")

    # Test dtype
    tests_total += 1
    if emb1.dtype == np.float32:
        print(f"  [PASS] Embedding is float32")
        tests_passed += 1
    else:
        print(f"  [FAIL] Wrong dtype: {emb1.dtype}")

    # Test reproducibility
    tests_total += 1
    emb1_again = encoder.encode(aligned1)
    if np.allclose(emb1, emb1_again):
        print(f"  [PASS] Encoding is deterministic")
        tests_passed += 1
    else:
        print(f"  [FAIL] Encoding not deterministic")

    # Test that different images produce different embeddings
    tests_total += 1
    similarity = np.dot(emb1, emb2)
    if similarity < 1.0:
        print(f"  [PASS] Different inputs produce different embeddings (sim={similarity:.3f})")
        tests_passed += 1
    else:
        print(f"  [FAIL] Different inputs produce identical embeddings")

    return tests_passed, tests_total


def measure_performance():
    """Measure processing speed of each component."""
    print("Measuring performance...")

    detector = FaceDetector(confidence_threshold=0.3)
    aligner = FaceAligner(output_size=(112, 112))
    encoder = FaceEncoder()

    test_img = create_test_image_with_face()
    aligned = aligner.align(test_img, bbox=[80, 60, 140, 180])

    num_iterations = 100

    # Detection speed
    start = time.time()
    for _ in range(num_iterations):
        detector.detect(test_img)
    detection_time = (time.time() - start) / num_iterations
    detection_fps = 1.0 / detection_time

    # Alignment speed
    bbox = [80, 60, 140, 180]
    start = time.time()
    for _ in range(num_iterations):
        aligner.align(test_img, bbox=bbox)
    alignment_time = (time.time() - start) / num_iterations
    alignment_fps = 1.0 / alignment_time

    # Encoding speed
    start = time.time()
    for _ in range(num_iterations):
        encoder.encode(aligned)
    encoding_time = (time.time() - start) / num_iterations
    encoding_fps = 1.0 / encoding_time

    # Full pipeline speed
    start = time.time()
    for _ in range(num_iterations):
        detector.detect(test_img)
        aligner.align(test_img, bbox=bbox)
        encoder.encode(aligned)
    pipeline_time = (time.time() - start) / num_iterations
    pipeline_fps = 1.0 / pipeline_time

    results = {
        'detection_fps': float(detection_fps),
        'alignment_fps': float(alignment_fps),
        'encoding_fps': float(encoding_fps),
        'pipeline_fps': float(pipeline_fps),
        'detection_ms': float(detection_time * 1000),
        'alignment_ms': float(alignment_time * 1000),
        'encoding_ms': float(encoding_time * 1000),
        'pipeline_ms': float(pipeline_time * 1000)
    }

    print(f"  Detection: {detection_fps:.1f} FPS ({detection_time*1000:.1f}ms)")
    print(f"  Alignment: {alignment_fps:.1f} FPS ({alignment_time*1000:.1f}ms)")
    print(f"  Encoding:  {encoding_fps:.1f} FPS ({encoding_time*1000:.1f}ms)")
    print(f"  Pipeline:  {pipeline_fps:.1f} FPS ({pipeline_time*1000:.1f}ms)")

    return results


def test_error_handling():
    """Test that components handle edge cases gracefully."""
    print("Testing error handling...")
    tests_passed = 0
    tests_total = 0

    detector = FaceDetector()
    aligner = FaceAligner()
    encoder = FaceEncoder()
    matcher = FaceMatcher()

    # Test None image handling
    tests_total += 1
    try:
        detector.detect(None)
        print("  [FAIL] Should raise error for None image")
    except ValueError:
        print("  [PASS] Detector raises ValueError for None image")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Wrong exception type: {type(e)}")

    # Test empty image handling
    tests_total += 1
    try:
        empty_img = np.array([], dtype=np.uint8)
        detector.detect(empty_img)
        print("  [FAIL] Should raise error for empty image")
    except (ValueError, cv2.error):
        print("  [PASS] Detector handles empty image correctly")
        tests_passed += 1
    except Exception as e:
        print(f"  [PARTIAL] Raises {type(e).__name__}")
        tests_passed += 0.5

    # Test encoder with None
    tests_total += 1
    try:
        encoder.encode(None)
        print("  [FAIL] Should raise error for None")
    except ValueError:
        print("  [PASS] Encoder raises ValueError for None")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Wrong exception: {type(e)}")

    # Test matcher with None query
    tests_total += 1
    try:
        matcher.match(None)
        print("  [FAIL] Should raise error for None query")
    except ValueError:
        print("  [PASS] Matcher raises ValueError for None query")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Wrong exception: {type(e)}")

    # Test empty database match
    tests_total += 1
    try:
        result = matcher.match(np.random.randn(128).astype(np.float32))
        if result is None:
            print("  [PASS] Matcher returns None for empty database")
            tests_passed += 1
        else:
            print(f"  [FAIL] Should return None, got {result}")
    except Exception as e:
        print(f"  [FAIL] Unexpected error: {e}")

    return tests_passed, tests_total


def main():
    print("=" * 70)
    print("FACE RECOGNITION SYSTEM - COMPONENT VERIFICATION")
    print("=" * 70)
    print()
    print("NOTE: This verifies components work correctly. For accuracy metrics,")
    print("      run main.py to test on the LFW dataset with real face images.")
    print()

    total_passed = 0
    total_tests = 0

    # Run tests
    print("-" * 70)
    passed, total = test_component_initialization()
    total_passed += passed
    total_tests += total

    print("-" * 70)
    passed, total = test_pipeline_functionality()
    total_passed += passed
    total_tests += total

    print("-" * 70)
    passed, total = test_embedding_properties()
    total_passed += passed
    total_tests += total

    print("-" * 70)
    passed, total = test_error_handling()
    total_passed += passed
    total_tests += total

    print("-" * 70)
    perf_results = measure_performance()

    # Summary
    print()
    print("=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    passed_int = int(total_passed)
    print(f"Tests Passed: {passed_int}/{total_tests}")

    # Performance targets
    perf_pass = perf_results['pipeline_fps'] >= 20
    print(f"Performance Target (>20 FPS): {'PASS' if perf_pass else 'BELOW TARGET'}")
    print(f"  Actual: {perf_results['pipeline_fps']:.1f} FPS")

    all_passed = (passed_int == total_tests) and perf_pass

    # Save results
    results = {
        'component_tests': {
            'passed': passed_int,
            'total': total_tests
        },
        'performance': perf_results,
        'all_passed': all_passed,
        'note': 'Run main.py on LFW dataset for accuracy metrics'
    }

    results_path = os.path.join(os.path.dirname(__file__), 'results', 'verification_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print(f"Results saved to: {results_path}")
    print()
    print("=" * 70)
    status = "ALL COMPONENTS VERIFIED" if all_passed else "SOME TESTS FAILED"
    print(f"OVERALL: {status}")
    print("=" * 70)

    if all_passed:
        print()
        print("Next step: Run 'python main.py' to evaluate on LFW dataset")
        print("Expected LFW accuracy: 94-97% (SFace model)")

    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
