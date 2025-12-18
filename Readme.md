# Eigenfaces: Real-Time Video Compression using PCA

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Linear%20Algebra-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)

A computer vision project implementing **Principal Component Analysis (PCA)** for facial recognition and low-bandwidth video communication. This project applies the **Eigenfaces** technique to reduce the dimensionality of facial data by **96.5%**, enabling real-time video streaming over UDP by transmitting only the principal components (eigen-coefficients) rather than raw pixels.

## 📌 Overview

Traditional video streaming transmits raw or encoded pixel data. This project demonstrates a mathematical approach to compression:
1.  **Training:** Computes the "Eigenfaces" (principal components) of a large facial dataset using the Gram Matrix trick for computational efficiency.
2.  **Compression:** Projects live webcam frames onto the eigenspace (120x120 pixels $\rightarrow$ vector of $k$ coefficients).
3.  **Transmission:** Streams *only* the coefficients over a UDP socket.
4.  **Reconstruction:** The receiver reconstructs the face using the shared basis vectors (Eigenfaces).

## 🚀 Key Features

* **Dimensionality Reduction:** Compresses a 14,400-dimensional image vector (120x120) to just 500 dimensions while retaining ~95% of variance.
* **Custom PCA Implementation:** Implemented PCA from scratch using `numpy.linalg` to handle covariance matrix computation and eigendecomposition.
* **Real-Time Reconstruction:** Capable of compressing and reconstructing video at 30+ FPS.
* **P2P Video Call:** A proof-of-concept UDP video chat that operates on extremely low bandwidth (~60 KB/s).
* **YOLOv8 Integration:** Uses YOLO for robust face detection and alignment before processing.

## 🧮 Mathematical Foundation

The core of the project relies on solving the eigenvalue problem:

$$C \cdot v_i = \lambda_i \cdot v_i$$

Where $C$ is the covariance matrix of the normalized face vectors. 

**The Gram Matrix Trick:**
Directly computing the covariance matrix $C = AA^T$ for 14,400 pixels results in a massive $14400 \times 14400$ matrix. Instead, we compute $L = A^TA$ ($N \times N$, where $N$ is the number of images), find its eigenvectors, and map them back to the original space.

## 📂 Project Structure

* `pca.py`: Training script. Loads dataset, computes the Mean Face and Eigenfaces, and saves them as `.npy` binaries.
* `reconstruction_vis.py`: Local visualization tool. Shows side-by-side comparison of original vs. reconstructed video stream with live MSE (Mean Squared Error) calculation.
* `server.py`: The P2P video calling application. Handles face detection, PCA projection, serialization, and UDP network transmission.

## 🛠️ Installation & Usage

### Prerequisites
* Python 3.x
* `ultralytics` (YOLO)
* `opencv-python`
* `numpy`

```bash
pip install numpy opencv-python ultralytics tqdm
