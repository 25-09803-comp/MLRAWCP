# Draft answers (edit before submitting)

**Q3.** n = 768 samples and p = 8 features (n_train = 614, n_test = 154).

**Q5.** n = 768, p = 8. Each row of X is one simulated building design; each column is one design feature (Relative_Compactness, Surface_Area, Wall_Area, Roof_Area, Overall_Height, Orientation, Glazing_Area, Glazing_Area_Distribution).

**Q6.** X^T X is 8 x 8 (features x features), symmetric. This shape is independent of n and is the matrix we later invert/solve/eigen-decompose.

**Q7.** (X^T X)[2,3] = 34,326,496.8 sums Wall_Area x Roof_Area over 614 training buildings (raw, uncentred second moment, area^2); the Pearson correlation of the two features is -0.282.

**Q8.** A new sample adds one row to X. X^T X keeps its p x p shape and changes by the rank-one matrix x x^T (verified numerically). Use the standardised z for the update after preprocessing.

**Q9.** The raw feature space is R^8.

**Q10.** rank(X_train) = 7 vs p = 8 (tolerance 2.60e-09). Rank deficient by 1: the features are exactly linearly dependent (e.g. Surface_Area = Wall_Area + 2*Roof_Area; residual 0.0e+00).

**Q13.** Standardisation z = (x - mu) M, with M = diag(1/sigma) (8 x 8); mu and sigma computed from the training set only (ddof=1).

**Q14.** See outputs/before_after_sample.csv for the raw vector x and the transformed vector z for the first test sample.

**Q15.** M is invertible (det = 1.362e-04, no zero-variance feature); inverse M^-1 = diag(sigma), so a prediction in standardised units can be mapped back (x = z M^-1 + mu).

**Q17.** det(G) = 2.5351e+02; log|det| = 5.535 (sign +1). NOTE: G is numerically singular, so this value is round-off noise (smallest eigenvalue -2.3e-13), not evidence of invertibility.

**Q18.** rank(X_std) = 7/8, cond(G) = 2.204e+16. NUMERICALLY SINGULAR (rank-deficient): do NOT use an explicit inverse; use SVD-based lstsq / pinv or Ridge.

**Q20.** cond(G) = 2.204e+16 (= cond(X)^2). A large condition number means tiny perturbations in y/X can be amplified by up to ~that factor in beta (see outputs/stability_demo.csv); the determinant alone cannot tell you this.

**Q21.** I decomposed C = cov(X_train_std), a 8 x 8 symmetric matrix (here the training correlation matrix). Symmetry guarantees real eigenvalues and orthonormal eigenvectors (spectral theorem) and lets us use np.linalg.eigh.

**Q22.** Eigenvalues (desc.): [3.7127 1.2342 1.217  0.9994 0.78   0.0524 0.0043 0.    ]. The largest explains 46.41% of the total variance.

**Q23.** max ||Cv - lambda v||_2 over all 8 eigenpairs = 1.43e-15 (floating-point round-off).

**Q24.** PC1 top loadings: Roof_Area (+0.50), Surface_Area (+0.50), Relative_Compactness (-0.50). [Interpret physically.]

**Q25.** C = V Lambda V^T with V: (8, 8), Lambda: (8, 8); V is orthogonal (V^-1 = V^T).

**Q26.** ||C - V Lambda V^T||_F = 2.49e-15; ||V^T V - I||_F = 1.53e-15.

**Q27.** k = 5 components keep 99.29% of training variance (95% threshold; k = 5 at 90%, 5 at 99%).

**Q28.** Dropping 3 directions removes 0.71% of the variance; relative reconstruction error 0.084 (train) / 0.086 (test). The map is not invertible. [Check whether discarded PCs correlate with y: see pc_vs_target_train.csv.]

**Q29.** beta_hat = (X_b^T X_b)^-1 X_b^T y, the least-squares projection of y onto col(X_b); the core operation is solving a linear system (computed here with an SVD-based least-squares solver for stability).

**Q30.** Test set: Full OLS RMSE = 2.789, R2 = 0.927; PCA OLS (k=5) RMSE = 3.278, R2 = 0.8992; mean baseline RMSE = 10.34.

**Q31.** Full standardised OLS had the lower test RMSE; the paired-bootstrap 95% CI of RMSE(full) - RMSE(PCA) is [-0.844, -0.127] (excludes 0).Connect to: rank 7/8, cond(G) = 2.20e+16, k = 5/8.

**Q32.** Trace (first test sample): x (1x8) -> x - mu -> (x - mu)M -> [optional] zV_k (1x5) -> prepend 1 -> times beta -> y_hat = 22.593 (full) / 26.838 (PCA); actual 15.550.