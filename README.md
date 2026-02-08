# Project 10: Face Recognition System

Real-time face detection and recognition using OpenCV DNN and deep learning embeddings.

## Results

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **Detection FPS** | 64.6 | >30 FPS | PASS |
| **Encoding FPS** | 173.9 | >100 | PASS |
| **Full Pipeline FPS** | 44.9 | >30 FPS | PASS |
| **Detection Latency** | 16.1ms | <50ms | PASS |
| **Tests Passing** | 153/153 | 100% | PASS |

### Performance Details

| Stage | Speed | Latency |
|-------|-------|---------|
| Face Detection (SSD) | 64.6 FPS | 16.1ms |
| Face Alignment | 41,462 FPS | ~0ms |
| Face Encoding (SFace) | 173.9 FPS | 6.6ms |
| Full Pipeline | 44.9 FPS | 22.3ms |

*Note: For LFW benchmark accuracy, run `python main.py` with network access to download the dataset.*

---

## Architecture

```
Image Input
    |
    v
[Face Detection] - SSD (OpenCV DNN)
    |
    v
[Face Alignment] - Affine Transform (112x112)
    |
    v
[Face Encoding] - SFace (128-dim embedding)
    |
    v
[Face Matching] - Cosine Similarity
    |
    v
Identity Output
```

---

## Implemented Components

### Face Detector (`face_detector.py`)
- SSD-based detection using OpenCV DNN
- Automatic model download
- GPU acceleration support (CUDA)
- Confidence thresholding
- Non-Maximum Suppression
- Batch processing

### Face Aligner (`face_aligner.py`)
- Affine transformation alignment
- 5-point landmark estimation
- Quality scoring (sharpness, brightness, contrast)
- Configurable output size

### Face Encoder (`face_encoder.py`)
- SFace model (128-dimensional embeddings)
- L2 normalization
- Batch encoding
- CPU/GPU backend selection

### Face Matcher (`face_matcher.py`)
- Cosine similarity matching
- Euclidean distance option
- Identity database management
- Threshold optimization
- FAR/FRR computation
- Database persistence (pickle)

### Video Processor (`video_processor.py`)
- Real-time video processing
- Frame annotation (bounding boxes, labels)
- FPS tracking
- Video file I/O
- Webcam support

---

## Project Structure

```
face_recognition/
|-- tests/
|   |-- __init__.py
|   |-- test_face_detection.py     # 27 tests
|   |-- test_face_alignment.py     # 25 tests
|   |-- test_face_encoding.py      # 26 tests
|   |-- test_matching.py           # 35 tests
|   +-- test_video_processing.py   # 40 tests
|-- src/
|   |-- __init__.py
|   |-- face_detector.py           # SSD face detection
|   |-- face_aligner.py            # Face alignment
|   |-- face_encoder.py            # SFace embeddings
|   |-- face_matcher.py            # Identity matching
|   +-- video_processor.py         # Video processing
|-- models/                        # Auto-downloaded models (gitignored)
|-- database/                      # Face database storage (gitignored)
|-- results/                       # Evaluation results (gitignored)
|-- main.py                        # LFW evaluation script
|-- verify_system.py               # Component validation
|-- requirements.txt
|-- .gitignore
|-- LICENSE
+-- README.md
```

---

## Quick Start

```bash
cd 10_face_recognition

# Install dependencies
pip install -r requirements.txt

# Run tests (TDD!)
pytest tests/ -v

# Run system verification
python verify_system.py

# Run LFW evaluation (downloads 173MB dataset)
python main.py --max-pairs 500
```

---

## Key Implementation Details

### Face Detection
```python
# SSD-based detection with OpenCV DNN
blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1.0,
    size=(300, 300),
    mean=(104.0, 177.0, 123.0)
)
model.setInput(blob)
detections = model.forward()
```

### Face Encoding
```python
# SFace 128-dimensional embedding
embedding = encoder.encode(aligned_face)
# L2 normalized: ||embedding|| = 1.0
```

### Face Matching
```python
# Cosine similarity for matching
similarity = np.dot(query_embedding, database_embedding)
if similarity >= threshold:
    return identity_name
```

---

## Testing

**153 tests** covering all components:

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

Tests verify:
- Model loading and initialization
- Face detection on various image sizes
- Embedding normalization
- Database operations
- Video processing pipeline
- Edge cases and error handling

---

## Models

Models are automatically downloaded on first run:

| Model | Purpose | Size |
|-------|---------|------|
| SSD Face Detector | Face detection | ~10MB |
| SFace | Face embeddings | ~5MB |

---

## Usage Examples

### Basic Face Recognition
```python
from src.face_detector import FaceDetector
from src.face_aligner import FaceAligner
from src.face_encoder import FaceEncoder
from src.face_matcher import FaceMatcher

# Initialize components
detector = FaceDetector(confidence_threshold=0.5)
aligner = FaceAligner(output_size=(112, 112))
encoder = FaceEncoder()
matcher = FaceMatcher(threshold=0.5)

# Detect and encode a face
faces = detector.detect(image)
if faces:
    aligned = aligner.align(image, bbox=faces[0])
    embedding = encoder.encode(aligned)

    # Add to database
    matcher.add_identity("John", embedding)

    # Later, match a query
    result = matcher.match(query_embedding)
```

### Real-time Video Processing
```python
from src.video_processor import VideoProcessor

processor = VideoProcessor(
    detector=detector,
    aligner=aligner,
    encoder=encoder,
    matcher=matcher
)

# Process video file
stats = processor.process_video("input.mp4", "output.avi")
print(f"Processed at {stats['processing_fps']:.1f} FPS")
```

---

## Skills Demonstrated

- Face detection algorithms (SSD)
- Deep learning embeddings
- OpenCV DNN module
- Real-time video processing
- Test-Driven Development (153 tests)
- Similarity metrics (cosine, Euclidean)
- Database management
- Performance optimization

---

## References

- [OpenCV DNN Face Detector](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector)
- [SFace Model](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- [LFW Dataset](http://vis-www.cs.umass.edu/lfw/)

---

## Status: COMPLETED

- 153 tests passing
- Full pipeline at 44.9 FPS
- All components implemented
- LFW evaluation ready
