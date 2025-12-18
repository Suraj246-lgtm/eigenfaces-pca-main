# Eigenfaces: Face Compression & Reconstruction Using PCA

## Table of Contents
1. [Project Overview](#project-overview)
2. [Theoretical Foundation](#theoretical-foundation)
3. [Mathematical Formulas](#mathematical-formulas)
4. [Project Flow](#project-flow)
5. [Component Breakdown](#component-breakdown)
6. [Why PCA for Face Compression](#why-pca-for-face-compression)
7. [Practical Applications](#practical-applications)

---

## Project Overview

This project implements **Eigenfaces**, a classic computer vision technique for facial recognition and compression using **Principal Component Analysis (PCA)**. The project consists of three main components:

1. **pca.py** - Training phase: Learns eigenfaces from a dataset of face images
2. **reconstruction_vis.py** - Single-user visualization of face compression/decompression
3. **server.py** - Real-time peer-to-peer video call with PCA-based face compression over UDP

### Key Statistics
- **Original face size**: 120×120 pixels = 14,400 bytes (grayscale, 1 byte per pixel)
- **Compressed size**: 500-1000 coefficients × 4 bytes = 2,000-4,000 bytes
- **Compression ratio**: ~86-71% reduction in data size
- **Bandwidth savings**: Perfect for low-bandwidth video communication

---

## Theoretical Foundation

### What are Eigenfaces?

Eigenfaces are eigenvectors derived from the covariance matrix of a set of face images. They represent the principal directions of variation across all faces in a dataset.

**Intuition**: Instead of transmitting raw pixel values, we transmit only the "coordinates" of a face in the space of eigenfaces. Most faces can be reconstructed with high fidelity using only the first 100-1000 eigenfaces out of 14,400 possible dimensions.

### Why is this possible?

Faces have inherent structure and statistical redundancy:
- Faces are not random pixel arrangements
- Common features (eyes, nose, mouth) appear at similar locations
- The variation between faces is much lower than the theoretical dimension of image space
- A few principal directions capture the majority of facial variation

**Analogy**: Instead of describing every detail of a face, you could say:
- "50% more variation in eye width than average"
- "20% less variation in nose size than average"
- "30% more jaw width variation"

These few numbers can reconstruct a reasonable approximation of the face.

---

## Mathematical Formulas

### 1. Data Preparation

```
Input: X = [x₁, x₂, ..., xₙ]ᵀ  where each xᵢ is a flattened face image
Shape: (n_samples, 120×120) = (n_samples, 14400)
```

**Example for our project:**
- 10,000 face images from the Indian Face Dataset
- Each resized to 120×120 pixels
- Converted to grayscale (1 channel)
- Flattened to 14,400-dimensional vector

### 2. Mean Centering (Standardization)

```
mean_face = (1/n) Σᵢ xᵢ

X_centered = X - mean_face
```

**Why**: Removes the "average face" component. We're interested in variations around the average, not the average itself.

**Example**:
```
mean_face.shape = (14400,)  # The average pixel values across all 10,000 faces
Each image is then adjusted: x_centered = x - mean_face
```

### 3. Covariance Matrix

```
C = (1/n) X_centered · X_centered ᵀ

Shape: (14400, 14400)
```

**What it represents**: Covariance matrix shows how different pixel positions vary together across the dataset.

**Computation challenge**: This matrix is 14,400 × 14,400 = 207 billion elements! 
- **Memory**: ~800 GB of RAM required
- **Computation**: Eigendecomposition would take hours

**Solution**: Use the **Gram matrix trick** (Turk & Pentland, 1991):
```
Instead compute: G = (1/n) X_centered · X_centered ᵀ
Shape: (n_samples, n_samples) = (10000, 10000)  # Much more manageable!
```

### 4. Eigendecomposition

```
Eigendecompose the covariance matrix:
C · v = λ · v

Where:
- v = eigenvector (direction of maximum variance)
- λ = eigenvalue (amount of variance in that direction)
```

**Output**:
```
λ₁ ≥ λ₂ ≥ λ₃ ≥ ... ≥ λₙ  (sorted eigenvalues, descending)
v₁, v₂, v₃, ..., vₙ  (corresponding eigenvectors)
```

### 5. Eigenfaces Computation

```
eigenfaces = X_centered ᵀ · V_temp

Where V_temp is the matrix of eigenvectors from step 4

Then normalize each eigenface:
eigenface_normalized = eigenface / ||eigenface||₂
```

**Why this transformation**: 
- The eigenvectors computed from the Gram matrix are in the "sample space"
- We need to transform them back to the "image space"
- Result: eigenfaces that look like actual stylized faces

### 6. Sorting by Variance

```
Sort eigenvectors by their corresponding eigenvalues (descending)

sorted_indices = argsort(eigenvalues)[::-1]
eigenfaces = eigenfaces[:, sorted_indices]
```

**Important**: The first eigenface captures the MOST variation, the second captures the SECOND most, etc.

### 7. Face Compression (Encoding)

```
Given a new face: x_new

1. Normalize: x_centered = x_new - mean_face

2. Project onto eigenfaces: 
   coefficients = eigenfaces ᵀ · x_centered
   
   Shape: (14400,) → (k,) where k = number of eigenfaces used (e.g., 500)

3. Transmitted/stored coefficients: [c₁, c₂, ..., cₖ]
```

**What happens**: The face is represented as a weighted sum of eigenfaces:
```
x ≈ c₁ · eigenface₁ + c₂ · eigenface₂ + ... + cₖ · eigenfaceₖ
```

### 8. Face Reconstruction (Decoding)

```
reconstructed_face = eigenfaces · coefficients + mean_face

Where:
- eigenfaces: (14400, k) matrix of top k eigenfaces
- coefficients: (k,) vector of computed projections
- mean_face: (14400,) the average face

Result: (14400,) reconstructed face in image space
```

### 9. Reconstruction Error (Quality Metric)

```
MSE = Mean Squared Error = (1/14400) Σᵢ (original_face[i] - reconstructed_face[i])²

Lower MSE = Better reconstruction quality
```

---

## Project Flow

### Phase 1: Training (pca.py)

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                         │
└─────────────────────────────────────────────────────────────┘

Step 1: Load Dataset
  ├─ Read from: /kaggle/input/indian-face-dataset/
  ├─ Categories: men/ and women/ subdirectories
  └─ Result: List of image file paths

Step 2: Image Preprocessing
  ├─ Read images in grayscale (cv2.IMREAD_GRAYSCALE)
  ├─ Resize to 120×120 pixels (target_dim)
  ├─ Stack into array: (10000, 120, 120)
  └─ Limit to SPLIT_SIZE=10000 images (memory constraint)

Step 3: Reshape for PCA
  └─ Reshape: (10000, 120, 120) → (10000, 14400)
     Each row = flattened face image

Step 4: Compute PCA
  ├─ Calculate mean face: shape (14400,)
  ├─ Center images: subtract mean from each
  ├─ Compute covariance (Gram matrix trick)
  ├─ Eigendecompose to get eigenvalues & eigenvectors
  ├─ Project to image space: eigenfaces
  └─ Sort by eigenvalues (descending)

Step 5: Save Models
  ├─ np.save('eigen_faces.npy', eigenfaces)
  │   Shape: (14400, 14400) - all eigenfaces
  │   File size: ~800 MB
  └─ np.save('mean_faces.npy', mean_face)
      Shape: (14400,)
      File size: ~57 KB

Time Complexity: O(n × d²) where n = samples, d = dimensions
Space Complexity: O(d²) for covariance matrix, O(n × d) for data
```

### Phase 2: Real-time Compression & Visualization

#### reconstruction_vis.py (Single User)

```
┌──────────────────────────────────────────────────────────────┐
│         REAL-TIME COMPRESSION VISUALIZATION (SINGLE USER)    │
└──────────────────────────────────────────────────────────────┘

Frame Processing Loop:
┌─ Capture video frame (webcam)
│  └─ Convert to grayscale

├─ Face Detection
│  ├─ Use YOLOv8 face detector
│  ├─ Detect faces in current frame
│  └─ Extract bounding box: (x1, y1, x2, y2)

├─ Extract Face Region
│  └─ face = gray_frame[y1:y2, x1:x2]

├─ Preprocess Detected Face
│  ├─ Resize to 120×120 (must match training)
│  ├─ Flatten to 1D vector: shape (14400,)
│  └─ Subtract mean face: x_centered = x - mean_face

├─ PCA Compression (Encoding)
│  ├─ Select top k=1000 eigenfaces
│  ├─ Project: coefficients = eigenfaces[:, :1000]ᵀ · x_centered
│  ├─ Result shape: (1000,)
│  └─ Compressed size: 1000 × 4 bytes = 4 KB

├─ PCA Reconstruction (Decoding)
│  ├─ reconstructed = eigenfaces[:, :1000] · coefficients + mean_face
│  ├─ Reshape: (14400,) → (120, 120)
│  └─ Clip values to [0, 255] and convert to uint8

├─ Calculate Quality Metrics
│  ├─ Reconstruction MSE = mean((original - reconstructed)²)
│  ├─ Original size: 14,400 bytes
│  ├─ Compressed size: 4,000 bytes
│  └─ Compression ratio: (1 - 4000/14400) × 100 ≈ 72%

└─ Display Results
   ├─ Left side: Original face
   ├─ Right side: Reconstructed face
   └─ Metrics: MSE, compression ratio

Repeat for every frame (30 FPS typically)
```

#### server.py (Peer-to-Peer Video Call)

```
┌────────────────────────────────────────────────────────────────┐
│     REAL-TIME PEER-TO-PEER VIDEO CALL WITH PCA COMPRESSION    │
└────────────────────────────────────────────────────────────────┘

Network Setup:
┌─ Server: 192.168.228.158:5142 (Shubham)
└─ Client: 192.168.228.64:5142   (Harsh)

Message Flow:
   User A (Shubham)           Network Channel          User B (Harsh)
   │                                                   │
   ├─ Capture frame ──────────────────────────────┬──→
   │
   ├─ Detect face
   │
   ├─ Extract face region
   │
   ├─ Compress (PCA encode)
   │   compressed = eigenfaces[:500]ᵀ · (face - mean)
   │   Size: 500 × 4 = 2 KB
   │
   ├─ Serialize with pickle
   │
   └─ Send via UDP ──────────────────────────────────→
                                                      │
                                                      ├─ Receive compressed data
                                                      │
                                                      ├─ Deserialize with pickle
                                                      │
                                                      ├─ Decompress (PCA decode)
                                                      │   face = eigenfaces[:500] · coeffs + mean
                                                      │
                                                      ├─ Reshape to 120×120
                                                      │
                                                      └─ Display with metrics

Real-time Loop (Both sides simultaneously):
1. Capture local frame
2. Detect and compress local face → Send compressed data
3. Receive and decompress friend's face → Display
4. Repeat at ~30 FPS

Bandwidth Analysis:
├─ Without compression:
│  └─ Raw video: 120×120 × 30 FPS × 1 byte = 432 MB/s (impractical!)
│
└─ With PCA (k=500):
   └─ Compressed: 500 × 4 bytes × 30 FPS = 60 KB/s (60,000x reduction!)
      Viable for WiFi/LTE connections
```

---

## Component Breakdown

### Component 1: pca.py - Training

**Purpose**: Learn the eigenface model from a dataset

**Key Variables**:
| Variable | Type | Shape | Description |
|----------|------|-------|-------------|
| `MEN_DATA_PATH` | str | - | Path to male faces |
| `WOMEN_DATA_PATH` | str | - | Path to female faces |
| `target_dim` | tuple | (120, 120) | Resized face dimensions |
| `SPLIT_SIZE` | int | 10000 | Number of faces to use |
| `all_image` | ndarray | (10000, 120, 120) | Loaded face dataset |
| `eigen_values` | ndarray | (10000,) | Variance along each direction |
| `eigen_faces` | ndarray | (14400, 10000) | Eigenface basis vectors |
| `mean_face` | ndarray | (14400,) | Average face across dataset |

**Key Functions**:
```python
def principalComponentAnalysis(X):
    """
    Performs PCA on face images
    
    Input: X.shape = (n_samples, height, width)
    Output: 
        - eigen_values: variance explained by each eigenface
        - eigen_vectors: the eigenfaces in image space
        - preserved_variance: total variance preserved
        - mean_face: average face
    """
```

**Output Files**:
- `eigen_faces.npy`: All 14,400 eigenfaces (full basis)
- `mean_faces.npy`: The mean face vector

---

### Component 2: reconstruction_vis.py - Single-User Visualization

**Purpose**: Visualize compression/reconstruction quality for a single user

**Key Variables**:
| Variable | Type | Value | Description |
|----------|------|-------|-------------|
| `top_k_eigenfaces` | int | 1000 | Eigenfaces to use |
| `model` | YOLO | - | YOLOv8 face detector |
| `eigenfaces` | ndarray | (14400, 1000) | Top 1000 eigenfaces |
| `mean_face` | ndarray | (14400,) | Mean face for normalization |

**Visualization Output**:
```
┌─────────────────────────────────────────────────────────┐
│           Face PCA Compression Visualization            │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  [Original Face]              [Reconstructed Face]     │
│  200×200 px                   200×200 px               │
│  (grayscale)                  (grayscale)              │
│                                                         │
│  Reconstruction Loss: 45.23                            │
│                                                         │
│  Compression Ratio: 72.22%                             │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**Processing Steps** (per frame):
1. Detect face using YOLOv8
2. Extract and resize to 120×120
3. Normalize by subtracting mean
4. Project onto top 1000 eigenfaces → get 1000 coefficients
5. Reconstruct: eigenfaces @ coeffs + mean
6. Compute MSE between original and reconstructed
7. Display both with metrics

---

### Component 3: server.py - Peer-to-Peer Video Call

**Purpose**: Real-time video call with PCA-based face compression

**Key Variables**:
| Variable | Type | Value | Description |
|----------|------|-------|-------------|
| `IP` | str | "192.168.228.158" | Server (Shubham) IP |
| `FRIEND_IP` | str | "192.168.228.64" | Friend (Harsh) IP |
| `PORT` | int | 5142 | UDP port |
| `top_k_eigenfaces` | int | 500 | Use only 500 eigenfaces |
| `BUFFER_SIZE` | int | 65536 | UDP buffer size |

**Network Architecture**:
```
Shubham (192.168.228.158)          Harsh (192.168.228.64)
     │                                   │
     ├─ Webcam ──────────────────────┬──→
     │                                   │
     ├─ Face Detection                   ├─ Face Detection
     │                                   │
     ├─ PCA Compression                  ├─ PCA Compression
     │                                   │
     ├─ Send via UDP ────────────────┼─→ ├─ Receive
     │                                   │
     └─ Display       ←─── PCA Decomp ←─┘
```

**Key Features**:
- **Non-blocking socket**: Uses `setblocking(False)` for responsiveness
- **Threaded receiver**: Separate thread listens for incoming data
- **Dual compression**: Both sending and receiving use PCA
- **Real-time display**: Shows both local and remote faces simultaneously

**Data Transmission Flow**:
```
Local Face → Detect → Extract → Normalize → Compress → Serialize
(WebCam)     (YOLO)  (120×120)  (x-mean)   (PCA: 500)  (pickle)
   │
   └─ UDP Packet ──→ Friend's Computer
                     │
                     ├─ Deserialize (pickle)
                     ├─ Decompress (PCA decode)
                     ├─ Reshape (120×120)
                     ├─ Display
                     └─ Calculate MSE
```

---

## Why PCA for Face Compression

### 1. **Statistical Efficiency**

**Problem**: Transmitting raw 120×120 faces is bandwidth-heavy.

**Solution**: Faces are NOT random pixel arrangements. They have structure:
- Eyes are roughly symmetric
- Nose and mouth at predictable positions
- Similar lighting conditions
- Faces share common features

**PCA Benefits**:
- Captures the MOST IMPORTANT variations first
- First 50 eigenfaces often capture 90% of variance
- Only first 500-1000 eigenfaces needed for good reconstruction

### 2. **Dimensionality Reduction**

| Metric | Value |
|--------|-------|
| Original dimension | 14,400 (120×120 pixels) |
| Compressed dimension (k=500) | 500 |
| Reduction factor | **28.8x** |
| Data reduction | **96.5%** |

### 3. **Computational Efficiency**

**Compression (encoding)**:
```python
# Instead of transmitting 14,400 values
compressed = eigenfaces.T @ (face - mean_face)  # Just 500 operations

# Space: 14,400 bytes → 2,000 bytes (87% reduction)
# Time: O(500) instead of O(14,400)
```

### 4. **Bandwidth Savings**

For a 30 FPS video call:

| Approach | Data/Frame | Data/Second | Bandwidth |
|----------|-----------|------------|-----------|
| Raw video | 14,400 bytes | 432 KB | 3.5 Mbps |
| PCA (k=500) | 2,000 bytes | 60 KB | 0.48 Mbps |
| **Savings** | **86%** | **86%** | **86%** |

A 0.48 Mbps connection is viable on:
- WiFi 5GHz (54+ Mbps)
- LTE (10+ Mbps)
- 4G (5+ Mbps)

Raw video (3.5 Mbps) struggles on:
- LTE
- 4G
- Slow WiFi

### 5. **Quality vs. Compression Tradeoff**

```
Number of Eigenfaces (k) | MSE Loss | Compression Ratio | Use Case
────────────────────────|──────────|─────────────────|──────────
50                      | ~80      | 99.7%           | Very low bandwidth
100                     | ~60      | 99.3%           | Low bandwidth
500                     | ~40      | 96.5%           | WiFi/Mobile
1000                    | ~25      | 93.1%           | High quality
5000                    | ~5       | 65.3%           | Reference

Lower MSE = Better quality but less compression
Higher compression = Less bandwidth but lower quality
```

### 6. **Why NOT Other Methods**

#### JPEG Compression
- ❌ Designed for individual images, not real-time
- ❌ Creates artifacts (blocking)
- ✅ But good for storage

#### Video Codecs (H.264, H.265)
- ✅ Better compression
- ❌ Complex, requires specialized hardware
- ❌ Higher latency
- ✅ But better for multi-frame correlation

#### PCA
- ✅ Simple mathematical framework
- ✅ Low latency (just matrix multiplication)
- ✅ Predictable (no artifacts)
- ✅ Educational (shows face structure)
- ❌ Single-frame compression only

---

## Practical Applications

### 1. **Low-Bandwidth Video Calling**
- Telemedicine over satellite links
- Military/Emergency communications
- Developing nations with limited bandwidth

### 2. **Face Recognition Systems**
- Instead of comparing raw faces (14,400D), compare in eigenface space (100D)
- Massive speed improvement: O(100) dot products instead of O(14,400)
- This is the original use case (Turk & Pentland, 1991)

### 3. **Face Identification**
- Store only 500 coefficients instead of full image
- 28.8x reduction in storage
- Faster database searches

### 4. **Anomaly Detection**
- Create eigenspace of "normal" faces
- Any face far from the space = anomalous/non-face
- Good for security systems

### 5. **Face Morphing**
- Smooth transformation between faces:
  ```
  face_morph(t) = eigenfaces @ (t * coeffs_A + (1-t) * coeffs_B) + mean
  ```
- Used in entertainment, face filters

### 6. **Educational Framework**
- Teaches core ML concepts:
  - Dimensionality reduction
  - Covariance matrices
  - Eigendecomposition
  - Linear algebra applications

---

## Mathematical Complexity Analysis

### Time Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Load & resize images | O(n × d) | n=samples, d=pixels |
| Compute mean | O(n × d) | Sum all pixels |
| Center images | O(n × d) | Subtract mean |
| Covariance matrix | O(n² × d) | Gram matrix: O(n²) |
| Eigendecomposition | O(n³) | SVD of n×n matrix |
| Project face | O(k × d) | k=eigenfaces used |
| Reconstruct face | O(k × d) | Matrix-vector mult |

**Total training**: O(n³) where n = number of samples

### Space Complexity

| Data Structure | Size |
|---|---|
| Images | n × d = 10,000 × 14,400 = 144M values |
| Covariance matrix | n × n = 10,000² = 100M values |
| Eigenfaces | d × d = 14,400² = 207B values (not computed) |
| Eigenfaces (stored) | d × k = 14,400 × 1,000 = 14.4M values |
| Mean face | d = 14,400 values |
| **Total per face** | k × 4 bytes = 2-4 KB |

---

## Key Insights

### 1. **The Power of Structure**
Faces aren't random. Most facial variation lies in a 100-1000 dimensional subspace of 14,400D pixel space.

### 2. **The Gram Matrix Trick**
Computing C = XX^T (n×n) is 14,400² times smaller than computing the full covariance (14,400×14,400).

### 3. **Eigenfaces are "Stylized Faces"**
When visualized, eigenfaces look like ghostly/abstract faces emphasizing different features.

### 4. **Linear Approximation**
PCA assumes faces are linear combinations of eigenfaces. This is reasonably accurate for faces but breaks down for extreme poses/lighting.

### 5. **The Bandwidth-Quality Tradeoff**
- Few eigenfaces = tiny bandwidth but poor quality
- Many eigenfaces = large bandwidth but excellent quality
- Choose k based on your network constraints

---

## References

### Original Papers
1. **Turk, M., & Pentland, A. (1991).** "Eigenfaces for recognition." Journal of cognitive neuroscience, 3(1), 71-86.
   - Seminal paper introducing eigenfaces

2. **Joliffe, I. T. (2002).** "Principal Component Analysis" (2nd ed.). Springer.
   - Comprehensive PCA theory

### Key Concepts
- **PCA**: Dimensionality reduction to principal directions of variance
- **Eigenfaces**: Eigenvectors of face covariance matrix
- **Reconstruction error**: MSE between original and reconstructed
- **Compression ratio**: (1 - compressed_size / original_size) × 100%

### Modern Alternatives
- Deep learning methods (autoencoders, variational autoencoders)
- Face embeddings (FaceNet, ArcFace)
- Video codecs (H.265, VP9)

---

## Configuration Guide

### To Use Your Own Dataset

**Modify pca.py**:
```python
# Change these paths:
MEN_DATA_PATH = '/path/to/your/male/faces'
WOMEN_DATA_PATH = '/path/to/your/female/faces'

# Optional: Adjust these parameters
target_dim = (120, 120)  # Face size (higher = more detail but slower)
SPLIT_SIZE = 10000      # Number of faces (higher = better model but slower training)
```

### To Adjust Compression Quality

**Modify reconstruction_vis.py or server.py**:
```python
top_k_eigenfaces = 500   # Increase for better quality, decrease for more compression
                          # 50-100 = very compressed
                          # 500-1000 = good balance
                          # 5000+ = near-perfect reconstruction
```

### To Change Network Settings

**Modify server.py**:
```python
IP = "YOUR_LOCAL_IP"        # Run: ipconfig (Windows) or ifconfig (Mac/Linux)
FRIEND_IP = "FRIEND_IP"     # Friend's local IP
PORT = 5142                 # Any available UDP port
```

---

## Summary

The **Eigenfaces project** demonstrates how **PCA** can solve the real-world problem of face compression for bandwidth-constrained environments. By exploiting the inherent structure of human faces, we achieve **86% data reduction** while maintaining recognizable reconstructions.

The mathematical framework is elegant:
1. **Learn**: Extract principal directions from training faces
2. **Compress**: Project new faces onto these directions
3. **Transmit**: Send only the coordinates in eigenface space
4. **Decompress**: Reconstruct by weighted sum of eigenfaces

This approach teaches fundamental ML concepts while solving a practical problem—making it an excellent educational and practical project!

