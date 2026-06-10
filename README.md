# Signal Classification using KNN and CNN

This project explores two approaches for classifying signal images into 5 categories:

- **K-Nearest Neighbors (KNN)** using intensity histogram features.
- **Convolutional Neural Networks (CNN)** with a custom architecture designed for signal pattern recognition.

## Project Structure

- `main_knn.py`, `knn.py`, `citire_knn.py` – KNN implementation and data processing.
- `main_cnn.py`, `cnn.py`, `citire.py` – CNN training, preprocessing, and evaluation.
- `ensemble.py` – Majority voting ensemble for combining multiple CNN predictions.

## Methods

### KNN
- Converts images to grayscale.
- Extracts normalized 32-bin intensity histograms.
- Tests multiple values of **K** using both Manhattan (L1) and Euclidean (L2) distances.
- Best validation accuracy: ~31%.

### CNN
- Uses only the **green channel** to remove background noise.
- Applies normalization and data augmentation (flips, shifts, Gaussian noise).
- Custom CNN with directional convolution filters and residual blocks.
- Trained with **AdamW**, weighted cross-entropy loss, and cosine annealing scheduling.
- Uses **Test-Time Augmentation (TTA)** for improved predictions.

### Ensemble
- Combines predictions from the best CNN models using **majority voting**.
- Improves robustness and leaderboard performance.

## Results

- KNN provides a simple baseline solution.
- The custom CNN significantly outperforms KNN.
- Final ensemble achieved a competitive ranking (**37th place**) on the competition leaderboard.

## Technologies

- Python
- NumPy
- PyTorch
- Matplotlib
- Scikit-learn
