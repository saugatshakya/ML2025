# Chaklam Sir Notebooks — Glossary of Topics

This glossary maps the notebooks in `chaklam_sir_notebooks/` to the main topics and subtopics they cover. Use it as a quick index to find lecture/demo material.

NOTE: entries reference notebook filenames found in `chaklam_sir_notebooks/` (exact names). Open the corresponding notebook to see examples, code, and exercises.

## Table of Contents

- Supervised Learning
- Computer Vision / CNNs
- Unsupervised Learning & Clustering
- Dimensionality Reduction
- PyTorch Fundamentals
- Sequence Models (RNN / LSTM / Time Series)
- Generative / Digit Case Studies
- Reinforcement Learning
- Case Studies & Applications
- Misc / Further Study

---

## Supervised Learning

- Feedforward / Fully-connected networks

  - `01 - Feedforward Network.ipynb`
  - Concepts: network architecture, forward/backward passes, simple classification/regression examples

- Linear Regression (PyTorch)

  - `1. PyTorch - LinearRegression.ipynb`
  - `2. Workshop PyTorch Regression.ipynb`

- Logistic Regression (further study)

  - `Further Study - PyTorch - Logistic Regression.ipynb`

- Classic classification examples
  - `iris_classification.ipynb` — Iris dataset classification
  - `fares_classification.ipynb` — tabular classification example

## Computer Vision / Convolutional Neural Networks (CNNs)

- Intro to CNNs

  - `01 - Convolutional Neural Network.ipynb`
  - `1. CNN.ipynb`

- Dataset-specific CNN examples

  - `cifar_cnn.ipynb` — CIFAR dataset
  - `fashion_cnn.ipynb` — Fashion-MNIST
  - `mnist_classification.ipynb` — MNIST

- Cats / Dogs examples and preprocessing
  - `cats_dogs_cnn.ipynb`
  - `cats_dogs_preprocessing.ipynb`
  - `2. CatDog.ipynb`
  - `custom_dataset.ipynb` (creating/loading custom image datasets)

## Unsupervised Learning & Clustering

- K-Means

  - `01 - K-Means.ipynb`
  - `01 - K-Means (1).ipynb`
  - `Extended - Minibatch K-Means.ipynb` (mini-batch variant)

- Gaussian Mixture Models (GMM)

  - `02 - GMM.ipynb`
  - `02 - GMM (1).ipynb`
  - `Extended - Gaussian Mixture.ipynb`

- Application: Customer segmentation
  - `Case Study - Customer Segmentation.ipynb`

## Dimensionality Reduction

- Principal Component Analysis (PCA)

  - `01 - Principal Component Analysis.ipynb`
  - `01 - Principal Component Analysis (1).ipynb`

- Singular Value Decomposition (SVD)

  - `Further Study - SVD.ipynb`

- Eigenfaces (PCA applied to faces)
  - `Case Study - Eigenfaces.ipynb`

## PyTorch Fundamentals

- Tensors & basics

  - `04 - PyTorch - Tensor Basics.ipynb`

- Autograd / Gradients

  - `03 - PyTorch - Gradients.ipynb`

- Datasets & DataLoaders

  - `02 - PyTorch - Datasets.ipynb`

- CUDA (GPU support)

  - `01 - PyTorch - CUDA.ipynb`

- Example-focused PyTorch notebooks
  - `1. PyTorch - LinearRegression.ipynb`
  - `2. Workshop PyTorch Regression.ipynb`

## Sequence Models (RNN / LSTM / Time Series)

- Recurrent Neural Networks

  - `01 - Recurrent Neural Network.ipynb`

- LSTM / Time-series examples
  - `alcohol_lstm.ipynb`
  - `energy_lstm.ipynb`
  - `sine_wave.ipynb` (toy time-series / function approximation)

## Generative / Digit Case Studies

- Handwritten digits and generation
  - `Case Study - Generating Digits.ipynb`
  - `Case Study - HandWritten Digits.ipynb`
  - `mnist_classification.ipynb` (also listed under CNNs)

## Reinforcement Learning

- Proximal Policy Optimization (PPO)
  - `1. PPO.ipynb`

## Case Studies & Applications

- Handwritten digits, Eigenfaces, Customer segmentation (see above case study notebooks)
  - `Case Study - HandWritten Digits.ipynb`
  - `Case Study - Generating Digits.ipynb`
  - `Case Study - Eigenfaces.ipynb`

## Misc / Extended / Further Study

- Extended / deep dives

  - `Extended - Gaussian Mixture.ipynb`
  - `Extended - Minibatch K-Means.ipynb`

- Further study notebooks

  - `Further Study - PyTorch - Logistic Regression.ipynb`
  - `Further Study - SVD.ipynb`

- Other standalone examples
  - `custom_dataset.ipynb` — building custom datasets
  - `fares_classification.ipynb`
  - `iris_classification.ipynb`
  - `sine_wave.ipynb`

---

How to use this glossary

- Open the notebook name shown for a topic to jump to the notebook's content.
- I created this index from the notebook filenames. If you'd like, I can also open each notebook and extract a short 1–2 line description or notable subheadings (e.g., specific algorithms, loss functions, key code cells) for each file.

If you want me to expand any section (for example, list per-notebook subheadings or code examples), tell me which notebooks to prioritize and I'll extract details.

Generated on: 25-Nov-2025
