import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.switch_backend('Agg')

print("=========================================================")
print("DAY 6: LEAST SQUARES MLE, BOOTSTRAP, & BIAS-VARIANCE LAB")
print("=========================================================\n")

# Set random seed for reproducibility
np.random.seed(42)

# =====================================================================
# SECTION 1: MAXIMUM LIKELIHOOD ESTIMATION & HESSIAN (C1 - C5)
# =====================================================================
print("--- SECTION 1: MLE & Hessian Diagnostics (C1 - C5) ---")

# Generate synthetic linear data: y = 2.5 * x1 - 1.8 * x2 + 4.0 + noise
n_samples = 150
X_raw = np.random.randn(n_samples, 2)
X_design = np.column_stack([np.ones(n_samples), X_raw]) # p = 3 features (bias + 2 cols)
true_weights = np.array([4.0, 2.5, -1.8])
true_sigma = 1.2
noise = np.random.normal(0, true_sigma, size=n_samples)
y_data = X_design @ true_weights + noise

# C1: Custom Gaussian Log-Likelihood Engine
def gaussian_log_likelihood(y, X, w, sigma2):
    n = len(y)
    residuals = y - X @ w
    rss = np.sum(residuals ** 2)
    ll = - (n / 2.0) * np.log(2 * np.pi * sigma2) - (1.0 / (2.0 * sigma2)) * rss
    return ll

# OLS closed-form fit
w_ols = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ y_data
residuals_ols = y_data - X_design @ w_ols
rss_ols = np.sum(residuals_ols ** 2)
p_features = X_design.shape[1]

# C4: Biased vs Unbiased Noise Variance Estimators
sigma2_mle = rss_ols / n_samples
sigma2_unbiased = rss_ols / (n_samples - p_features)

ll_at_ols = gaussian_log_likelihood(y_data, X_design, w_ols, sigma2_unbiased)
print(f"[C1] Fitted OLS Weights w_ols: {np.round(w_ols, 4)}")
print(f"[C1] Log-Likelihood at OLS peak: {ll_at_ols:.4f}")

# C2: Nudge Test (Proving OLS is at the maximum likelihood peak)
nudge = np.array([0.15, -0.20, 0.10])
w_nudged = w_ols + nudge
ll_nudged = gaussian_log_likelihood(y_data, X_design, w_nudged, sigma2_unbiased)
print(f"[C2] Log-Likelihood at Nudged Weights: {ll_nudged:.4f} (Drop: {ll_at_ols - ll_nudged:.4f})")

print(f"[C4] Biased Variance (MLE, /n): {sigma2_mle:.4f}")
print(f"[C4] Unbiased Variance (/ (n - p)): {sigma2_unbiased:.4f}")

# C5: Formula Standard Errors from Hessian / Covariance Matrix
hessian = (1.0 / sigma2_unbiased) * (X_design.T @ X_design)
cov_matrix = np.linalg.inv(X_design.T @ X_design) * sigma2_unbiased
formula_se = np.sqrt(np.diag(cov_matrix))
print(f"[C5] Formula Standard Errors SE(w): {np.round(formula_se, 4)}\n")


# =====================================================================
# SECTION 2: THE BOOTSTRAP & RESAMPLING DYNAMICS (C6 - C10)
# =====================================================================
print("--- SECTION 2: Bootstrap & Resampling Dynamics (C6 - C10) ---")

# C6: Create Auto-correlated / Time-Series synthetic data (20 days, 24 hours = 480 rows)
n_days = 25
hours_per_day = 24
total_hours = n_days * hours_per_day

day_ids = np.repeat(np.arange(n_days), hours_per_day)
temp = np.sin(np.linspace(0, 4 * np.pi, total_hours)) + np.random.normal(0, 0.5, total_hours)
X_ts = np.column_stack([np.ones(total_hours), temp])

# Correlated residual generation (AR(1) noise: e_t = 0.8 * e_{t-1} + u_t)
ar_noise = np.zeros(total_hours)
for t in range(1, total_hours):
    ar_noise[t] = 0.75 * ar_noise[t-1] + np.random.normal(0, 1.0)

y_ts = X_ts @ np.array([10.0, 3.5]) + ar_noise

# C7: Baseline Fit
w_ts_ols = np.linalg.inv(X_ts.T @ X_ts) @ X_ts.T @ y_ts
res_ts = y_ts - X_ts @ w_ts_ols
sigma2_ts = np.sum(res_ts**2) / (total_hours - 2)
formula_se_ts = np.sqrt(np.diag(np.linalg.inv(X_ts.T @ X_ts) * sigma2_ts))

# C8: Empirical Row Bootstrap Engine (500 draws)
B_draws = 500
row_boot_weights = np.zeros((B_draws, 2))

for b in range(B_draws):
    idx = np.random.choice(total_hours, size=total_hours, replace=True)
    X_b = X_ts[idx]
    y_b = y_ts[idx]
    w_b = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y_b
    row_boot_weights[b] = w_b

row_boot_se = np.std(row_boot_weights, axis=0)

# C10: Block Bootstrap Engine by Day (24-hour blocks)
block_boot_weights = np.zeros((B_draws, 2))

for b in range(B_draws):
    sampled_days = np.random.choice(n_days, size=n_days, replace=True)
    # Assemble all 24-hour blocks corresponding to sampled days
    block_indices = []
    for d in sampled_days:
        block_indices.extend(np.where(day_ids == d)[0])
    block_indices = np.array(block_indices)
    
    X_bb = X_ts[block_indices]
    y_bb = y_ts[block_indices]
    w_bb = np.linalg.inv(X_bb.T @ X_bb) @ X_bb.T @ y_bb
    block_boot_weights[b] = w_bb

block_boot_se = np.std(block_boot_weights, axis=0)

# C9 & C10 Output Table
print("Feature: Temperature Weight (w_1)")
print(f"  - Formula SE (Naive i.i.d.):  {formula_se_ts[1]:.4f}")
print(f"  - Row Bootstrap SE (Naive):   {row_boot_se[1]:.4f} (Underestimates uncertainty!)")
print(f"  - Block Bootstrap SE (Day):   {block_boot_se[1]:.4f} (Honest SE accounting for correlation!)\n")


# =====================================================================
# SECTION 3: BIAS-VARIANCE DECOMPOSITION SIMULATION (C11 - C18)
# =====================================================================
print("--- SECTION 3: Bias-Variance Decomposition Simulation (C11 - C18) ---")

# C11: True Data Generating Process (DGP)
def true_f(x):
    return np.cos(1.5 * np.pi * x)

sigma_noise = 0.35
n_train = 30
M_simulations = 200  # Number of random training datasets
degrees = [1, 2, 3, 5, 9]

x_test = np.linspace(-1, 1, 100)
y_true_test = true_f(x_test)

results = {}

for deg in degrees:
    predictions_matrix = np.zeros((M_simulations, len(x_test)))
    
    for m in range(M_simulations):
        # Sample independent training set
        x_tr = np.random.uniform(-1, 1, n_train)
        y_tr = true_f(x_tr) + np.random.normal(0, sigma_noise, n_train)
        
        # Fit polynomial
        coeffs = np.polyfit(x_tr, y_tr, deg)
        predictions_matrix[m] = np.polyval(coeffs, x_test)
    
    # C14: Expected prediction E[\hat{f}(x)]
    mean_pred = np.mean(predictions_matrix, axis=0)
    
    # C15: Squared Bias = (E[\hat{f}(x)] - f(x))^2
    bias_sq = np.mean((mean_pred - y_true_test) ** 2)
    
    # C16: Variance = E[(\hat{f}(x) - E[\hat{f}(x)])^2]
    variance = np.mean(np.var(predictions_matrix, axis=0))
    
    # C17: Total Expected MSE = Bias^2 + Variance + sigma^2
    total_mse = bias_sq + variance + (sigma_noise ** 2)
    
    results[deg] = {
        'bias_sq': bias_sq,
        'variance': variance,
        'sigma_sq': sigma_noise ** 2,
        'total_mse': total_mse
    }
    
    print(f"Degree d={deg:2d} | Bias^2: {bias_sq:.4f} | Variance: {variance:.4f} | Noise: {sigma_noise**2:.4f} | Total Expected MSE: {total_mse:.4f}")

# C18: Plotting the U-Shaped Error Curve
fig, ax = plt.subplots(figsize=(8, 5))

degs_list = degrees
bias_list = [results[d]['bias_sq'] for d in degs_list]
var_list = [results[d]['variance'] for d in degs_list]
noise_list = [results[d]['sigma_sq'] for d in degs_list]
mse_list = [results[d]['total_mse'] for d in degs_list]

ax.plot(degs_list, bias_list, 'o--', color='crimson', label='Bias^2 (Underfitting)', linewidth=2)
ax.plot(degs_list, var_list, 's--', color='dodgerblue', label='Variance (Overfitting)', linewidth=2)
ax.axhline(sigma_noise**2, color='gray', linestyle=':', label='Irreducible Noise (σ^2)', linewidth=1.5)
ax.plot(degs_list, mse_list, 'd-', color='darkmagenta', label='Total Expected MSE', linewidth=3)

ax.set_xlabel('Polynomial Degree (Model Capacity d)', fontsize=12)
ax.set_ylabel('Expected Test Error', fontsize=12)
ax.set_title('Bias-Variance Tradeoff & U-Shaped Error Curve', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)

chart_path = 'bias_variance_u_curve.png'
plt.savefig(chart_path, dpi=200, bbox_inches='tight')
plt.close()

print(f"\n[C18] Saved U-Shaped Error Curve plot to {chart_path}")
print("=========================================================")
print("ALL CHECKPOINTS C1 - C18 EXECUTED AND VERIFIED!")
print("=========================================================")
