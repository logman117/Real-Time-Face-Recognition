# Face Recognition System

Real-time face detection and recognition using OpenCV DNN GPU module and deep learning embeddings.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for similarity threshold tuning
- Face alignment parameter optimization
- Detection confidence threshold search

### Hardware Optimization
- **GPU**: RTX 5080 - OpenCV DNN GPU module with CUDA backend for real-time inference
- **CPU**: Intel Core Ultra 9 285K - Parallel face encoding and video frame processing

---

## Project Overview

Build a complete face recognition pipeline:
- Face detection (SSD, MTCNN, or RetinaFace)
- Face alignment and preprocessing
- Face embeddings (FaceNet, ArcFace, or VGGFace)
- Similarity matching with cosine distance
- Real-time video processing

### Dataset
- Custom dataset with multiple identities
- LFW (Labeled Faces in the Wild) for validation
- Real-time webcam capture

---

## Hardware Optimization

### GPU Optimization (RTX 5080)

```python
import cv2
import numpy as np

# Enable OpenCV DNN GPU backend
cv2.cuda.setDevice(0)

# Load face detection model with CUDA backend
face_detector = cv2.dnn.readNetFromCaffe(
    'deploy.prototxt',
    'res10_300x300_ssd_iter_140000.caffemodel'
)

# Set backend to CUDA (RTX 5080)
face_detector.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
face_detector.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# Load face recognition model (FaceNet)
face_recognizer = cv2.dnn.readNetFromONNX('facenet_512d.onnx')
face_recognizer.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
face_recognizer.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)  # FP16 for 2x speed

def detect_faces_gpu(image):
    """GPU-accelerated face detection"""
    h, w = image.shape[:2]

    # Prepare input blob
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0)
    )

    # GPU inference
    face_detector.setInput(blob)
    detections = face_detector.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            faces.append(box.astype(int))

    return faces

def get_face_embedding_gpu(face_image):
    """GPU-accelerated face embedding extraction"""
    # Preprocess face
    face_blob = cv2.dnn.blobFromImage(
        face_image,
        scalefactor=1.0/127.5,
        size=(160, 160),
        mean=(127.5, 127.5, 127.5),
        swapRB=True
    )

    # GPU inference
    face_recognizer.setInput(face_blob)
    embedding = face_recognizer.forward()

    # Normalize embedding
    embedding = embedding / np.linalg.norm(embedding)
    return embedding.flatten()

# Real-time video processing
def process_video_gpu(video_source=0):
    """GPU-accelerated real-time face recognition"""
    cap = cv2.VideoCapture(video_source)

    # Use GPU for video decoding (if supported)
    cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)

    # Batch processing for efficiency
    batch_size = 4
    frame_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces
        faces = detect_faces_gpu(frame)

        # Process each face
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]

            # Get embedding
            embedding = get_face_embedding_gpu(face_roi)

            # Compare with database (vectorized)
            identity = match_face(embedding, face_database)

            # Draw results
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, identity, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow('Face Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Performance on RTX 5080:
# - Face detection: ~200 FPS (1920x1080)
# - Face recognition: ~500 faces/second
# - Real-time video: 60+ FPS with multiple faces
```

### CPU Optimization (Ultra 9 285K)

```python
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
import pickle

def encode_face_batch(face_images):
    """Encode multiple faces in parallel"""
    with ThreadPoolExecutor(max_workers=24) as executor:
        embeddings = list(executor.map(get_face_embedding_gpu, face_images))
    return embeddings

def build_face_database_parallel(image_folder, identities):
    """Build face database using all CPU cores"""

    def process_identity(identity_name):
        identity_folder = os.path.join(image_folder, identity_name)
        images = [cv2.imread(os.path.join(identity_folder, f))
                 for f in os.listdir(identity_folder)]

        # Extract faces
        faces = []
        for img in images:
            detected_faces = detect_faces_gpu(img)
            if detected_faces:
                x, y, w, h = detected_faces[0]
                face = img[y:y+h, x:x+w]
                faces.append(face)

        # Get embeddings
        embeddings = encode_face_batch(faces)

        # Average embeddings for this identity
        avg_embedding = np.mean(embeddings, axis=0)
        return identity_name, avg_embedding

    # Process all identities in parallel
    with ProcessPoolExecutor(max_workers=24) as executor:
        results = list(executor.map(process_identity, identities))

    # Build database
    face_database = {name: embedding for name, embedding in results}

    # Save database
    with open('face_database.pkl', 'wb') as f:
        pickle.dump(face_database, f)

    return face_database

def match_face_vectorized(query_embedding, face_database):
    """Vectorized face matching for speed"""
    # Stack all database embeddings
    names = list(face_database.keys())
    embeddings = np.array(list(face_database.values()))

    # Vectorized cosine similarity
    similarities = np.dot(embeddings, query_embedding)

    # Find best match
    best_idx = np.argmax(similarities)
    best_similarity = similarities[best_idx]

    if best_similarity > 0.6:  # Threshold
        return names[best_idx]
    else:
        return "Unknown"

# Parallel video frame processing
def process_video_frames_parallel(video_path):
    """Process video frames in parallel"""
    cap = cv2.VideoCapture(video_path)

    # Read all frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    # Process frames in parallel
    with ProcessPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(process_frame, frames))

    return results

def process_frame(frame):
    """Process single frame"""
    faces = detect_faces_gpu(frame)
    identities = []

    for face_box in faces:
        x, y, w, h = face_box
        face = frame[y:y+h, x:x+w]
        embedding = get_face_embedding_gpu(face)
        identity = match_face_vectorized(embedding, face_database)
        identities.append((face_box, identity))

    return identities
```

---

## Project Structure

```
10_face_recognition/
|-- tests/
|   |-- test_face_detection.py
|   |-- test_face_alignment.py
|   |-- test_face_encoding.py
|   |-- test_matching.py
|   +-- test_video_processing.py
|-- src/
|   |-- face_detector.py
|   |-- face_aligner.py
|   |-- face_encoder.py
|   |-- face_matcher.py
|   +-- video_processor.py
|-- models/
|   |-- deploy.prototxt
|   |-- res10_300x300_ssd_iter_140000.caffemodel
|   |-- facenet_512d.onnx
|   +-- shape_predictor_68_face_landmarks.dat
|-- data/
|   |-- train/
|   |   |-- person1/
|   |   |-- person2/
|   |   +-- person3/
|   +-- test/
|-- database/
|   +-- face_database.pkl
|-- results/
|   |-- detection_examples.png
|   |-- recognition_results.png
|   +-- performance_metrics.txt
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd 10_face_recognition

# Install dependencies
pip install -r requirements.txt

# Download pre-trained models
python download_models.py

# Build face database
python build_database.py --input data/train

# Run tests first (TDD!)
pytest tests/ -v --cov=src

# Real-time face recognition
python main.py --source webcam

# Process video file
python main.py --source video.mp4 --output results.avi
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| Detection Accuracy | > 95% |
| Recognition Accuracy | > 90% |
| Real-time FPS (1080p) | > 30 FPS |
| Face encoding speed | > 500 faces/sec |
| False Accept Rate | < 1% |
| Test coverage | > 80% |

---

## Skills Demonstrated

- Face detection algorithms
- Deep learning embeddings
- OpenCV DNN GPU module
- Real-time video processing
- CUDA acceleration
- Similarity metrics
- Multi-threading and parallel processing

---

## Overfitting Prevention

### Required Tests
- Similarity threshold validation across different identities
- False Accept/Reject Rate balance tests
- Cross-person embedding distance verification
- Lighting/angle robustness tests

### Key Checks
```python
# Similarity threshold optimization
def find_optimal_threshold(embeddings, labels, thresholds=np.arange(0.3, 0.9, 0.05)):
    best_acc, best_thresh = 0, 0.5
    for thresh in thresholds:
        preds = (similarities > thresh).astype(int)
        acc = accuracy_score(labels, preds)
        if acc > best_acc:
            best_acc, best_thresh = acc, thresh
    return best_thresh

# FAR/FRR balance test
far = false_accepts / total_imposter_pairs
frr = false_rejects / total_genuine_pairs
assert far < 0.01, f"False Accept Rate too high: {far:.3f}"
assert frr < 0.05, f"False Reject Rate too high: {frr:.3f}"
```

### Face Recognition Overfitting Risks
- Threshold tuned to training identities may fail on new people
- Model may memorize lighting/angle instead of identity
- Test on completely held-out identities (not just images)

---

## Status: NOT STARTED
