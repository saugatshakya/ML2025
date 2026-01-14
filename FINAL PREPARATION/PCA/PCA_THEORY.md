# Principal Component Analysis (PCA) — Theory Guide

This document is a concise, exam-focused reference covering PCA intuition, essential formulas, algorithms, implementation tips, and an exam checklist. It is intended to help you understand, implement, and explain PCA in a practical setting.

---

## 1. What is PCA? (High-level)

- PCA (Principal Component Analysis) is a linear dimensionality reduction technique.
- Goal: find an orthogonal linear subspace of lower dimension that captures the most variance in the data.
- Uses: visualization (2D/3D projections), compression, noise reduction, preprocessing for clustering/classification.

Intuition: PCA finds directions (principal components) along which the data vary the most. Projecting onto the top-k directions retains the most signal (variance) while discarding lower-variance directions (often noise).

## 2. Notation

## 2. Notation and shapes

- Data matrix: X \in \mathbb{R}^{n\times d}, where n is the number of samples and d is the number of features. Row i is x_i^T (a 1×d row vector).
- Sample mean (feature-wise):

  \mu = \frac{1}{n} \sum\_{i=1}^n x_i \in \mathbb{R}^d.

- Centered data (subtract the mean from each row):

  X_c = X - \mathbf{1}\_n \mu^T \in \mathbb{R}^{n\times d},

  where \mathbf{1}\_n \in \mathbb{R}^n is the column vector of ones.

Include shapes when helpful: X_c has shape (n, d); feature directions will live in R^d.

## 3. Core formulas (exam-ready) — corrected notation

These are the formulas you should memorize; shapes are shown in parentheses.

- Centering: (n×d)

  X_c = X - \mathbf{1}\_n \mu^T

- Sample covariance matrix (d×d):

  \[ C = \frac{1}{n-1} X_c^T X_c. \]

  (This is the sample covariance; some texts use 1/n instead of 1/(n-1).)

- SVD of the centered data (numerically preferred):

  \[ X_c = U \Sigma V^T,\qquad U\in\mathbb{R}^{n\times r},\; \Sigma\in\mathbb{R}^{r\times r},\; V\in\mathbb{R}^{d\times r}, \]

  where r = rank(X_c). The columns of V (right singular vectors) are the principal directions in feature space.

- Relationship between SVD and covariance (d×d):

  \[ C = \frac{1}{n-1} X_c^T X_c = \frac{1}{n-1} V \Sigma^2 V^T. \]

- Eigenvalues of C from singular values:

  \[ \lambda_j = \frac{\sigma_j^2}{n-1},\qquad j=1,\dots,r. \]

- Projection onto the top-k principal components (n×k):

  \[ Y = X_c V_k,\quad V_k\in\mathbb{R}^{d\times k},\; Y\in\mathbb{R}^{n\times k}. \]

  Equivalently, using SVD: Y = U_k \Sigma_k (n×k).

- Reconstruction from top-k components (approximation) (n×d):

  \[ \hat{X} = Y V_k^T + \mathbf{1}\_n \mu^T = X_c V_k V_k^T + \mathbf{1}\_n \mu^T. \]

These are presented without derivations — focus on applying these formulas and understanding shapes.

## 4. PCA and SVD (notes)

- Use SVD in practice for numerical stability: compute X_c = U \Sigma V^T and take principal directions from V.
- If d is large but n is small (n \ll d), it can be more efficient to compute eigen-decomposition of the n×n matrix X_c X_c^T and then map to feature space via V = X_c^T U \Sigma^{-1} (standard trick). Libraries (scikit-learn) handle these cases automatically.
  C = (1/(n-1)) V Sigma^2 V^T

## 5. Variance explained and choosing k

- Total variance (scalar):

  \[ \mathrm{Var}_{\mathrm{total}} = \mathrm{trace}(C) = \sum_{j=1}^d \lambda_j. \]

- Explained variance ratio of top-k components:

  \[ \mathrm{ExplainedVariance}(k) = \frac{\sum*{j=1}^k \lambda_j}{\sum*{j=1}^d \lambda_j}. \]

- Heuristics to choose k: smallest k with explained variance ≥ 90% (or 95%), scree plot elbow, or downstream task validation.
- Reconstruction from top-k components: X_hat = Y V_k^T + 1 mu^T.

## 7. Practical algorithm summary (implementation hints)

1. Load X (shape n×d).
2. Compute feature mean: mu = X.mean(axis=0) (shape d,). Center: X_c = X - 1_n mu^T.
3. Compute SVD: U, S, Vt = svd(X_c, full_matrices=False). Here S is a 1-D array of singular values (length r).
4. Form V = Vt.T and take V_k = V[:, :k] (d×k).
5. Project: Y = X_c.dot(V_k) (n×k).
6. (Optional) Reconstruct: X_hat = Y.dot(V_k.T) + 1_n mu^T.

Pseudocode (NumPy-style):

```python
X = load_data()                 # shape (n, d)
mu = X.mean(axis=0)             # shape (d,)
Xc = X - mu                     # broadcasting -> (n, d)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
V = Vt.T                        # shape (d, r)
k = 2
Y = Xc.dot(V[:, :k])            # shape (n, k)
```

Heuristics: choose smallest k with explained variance >= 90% (or 95%), or use a scree plot elbow.

## 13. Minimal commands (cheat for numerical questions / quick runs)

NumPy/Python snippets you can paste into a cell (remember to import numpy as np):

```python
# Center data
mu = X.mean(axis=0)        # shape (d,)
Xc = X - mu                # shape (n, d)

# SVD
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
V = Vt.T                   # shape (d, r)

# Project onto k components
k = 2
Y = Xc.dot(V[:, :k])       # shape (n, k)

# Explained variance from singular values
lambda_vals = (S**2) / (n - 1)
cumulative = np.cumsum(lambda_vals) / np.sum(lambda_vals)

# Reconstruct (approx)
X_hat = Y.dot(V[:, :k].T) + mu
```

```
X = load_data()
mu = X.mean(axis=0)
Xc = X - mu
U, S, Vt = svd(Xc, full_matrices=False)
Y = Xc.dot(Vt.T[:, :k])
```

## 8. Feature scaling

- If features have different units/scales, standardize to zero mean and unit variance before PCA (Z-score) so no single feature dominates.

## 9. Common pitfalls (exam checklist)

- Forgetting to center the data.
- Not standardizing when needed.
- Mixing up left and right singular vectors (right singular vectors = directions in feature space).
- Expectation: know the formulas above, know when to standardize, and how to compute explained variance.

## 10. Quick exam checklist

- Center the data.
- Prefer SVD for computation and compute explained variance from squared singular values.
- Project and (optionally) reconstruct using top-k components.

---

## 11. Short numeric example (step-by-step)

Use this small example to practice the numerical steps you may be asked to perform in short numerical questions.

Data (n=3 samples, d=2 features):

X = [[1, 0],
     [0, 1],
     [1, 1]]

1. Mean:

mu = [ (1+0+1)/3, (0+1+1)/3 ] = [2/3, 2/3]

2. Center the data (Xc = X - mu):

Xc = [[1/3, -2/3],
      [-2/3, 1/3],
      [1/3, 1/3]]

3. Covariance numerator: Xc^T Xc =

[[2/3, -1/3],
 [-1/3, 2/3]]

Covariance (divide by n-1 = 2):

C = [[1/3, -1/6],
     [-1/6, 1/3]]

4. Eigenvalues (for a symmetric matrix [[a,b],[b,a]]):

lambda1 = a - b = 1/3 - (-1/6) = 1/2 = 0.5

lambda2 = a + b = 1/3 + (-1/6) = 1/6 ≈ 0.1667

Explained variance:

total variance = lambda1 + lambda2 = 2/3 ≈ 0.6667

fraction top-1 = 0.5 / 0.6667 = 75%

fraction top-2 = 100%

Principal directions (normalized):

- For lambda1 (0.5): v1 ≈ [1, -1] / sqrt(2)
- For lambda2 (1/6): v2 ≈ [1, 1] / sqrt(2)

This example is quick to compute by hand (or with a calculator) and is a good template for short numerical exam questions.

## 12. Quick facts & multiple-choice checklist

Memorize these short facts — they frequently appear in MCQs.

- PCA is a linear method: it finds linear combinations of original features.
- PCA components are orthonormal (unit length, mutually perpendicular).
- Eigenvalues are non-negative and equal to variances along components.
- SVD on centered data yields principal directions in V (right singular vectors).
- Centering the data is required unless the question explicitly says otherwise.
- Standardization (divide by std) is recommended when features have different units; otherwise larger-scale features dominate.
- Whitening rescales components to unit variance and may amplify noise.
- PCA maximizes variance captured by each successive component (subject to orthogonality).
- PCA does not use label information — it is unsupervised.

## 13. Minimal commands (cheat for numerical questions / quick runs)

These single-line commands are enough to compute PCA in Python (NumPy / SciPy / scikit-learn style). You do not need to open other files — just remember these core commands.

- Center data (NumPy):

  mu = X.mean(axis=0)
  Xc = X - mu

- SVD (NumPy):

  U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
  V = Vt.T

- Project onto k components:

  Y = Xc.dot(V[:, :k])

- Explained variance from singular values:

  lambdas = (S\*\*2) / (n - 1)
  cumulative = np.cumsum(lambdas) / np.sum(lambdas)

- Reconstruct (approx):

  X_hat = Y.dot(V[:, :k].T) + mu

## 14. Typical short numerical questions and how to answer them

- "Compute the mean and the covariance matrix" — center then compute C = (1/(n-1)) Xc^T Xc.
- "What fraction of variance is explained by the first component?" — compute eigenvalues (or SVD singular values), then ratio lambda1 / sum(lambda).
- "Should you standardize before PCA?" — answer: yes if features are in different units or scales; otherwise optional.
- "Which matrix's eigenvectors give principal directions?" — the covariance matrix C or equivalently V from SVD of centered data.

## 15. Final exam tips (one page summary)

- For MCQs, memorize: centering required, PCA linear, eigenvalues = variances, SVD relation, standardization rule, whitening definition.
- For short numericals, practice the small worked example above and be prepared to compute means, covariance entries, and simple eigenpairs for 2×2 matrices (these often have closed-form solutions).
- If given data with clear symmetry or simple integers, look for patterns (e.g., equal diagonal entries and equal off-diagonals → eigenvalues = a±b).

---

You can use only this file to study PCA theory for the exam — it contains the formulas, a numeric worked example, the minimal commands, and an MCQ checklist. If you want, I can now paste the three runnable snippets (NumPy PCA, NumPy K-Means, PyTorch FNN) into a single `exam_practice.ipynb` in the root so you can run them quickly. Say "snippets into notebook" to proceed.
