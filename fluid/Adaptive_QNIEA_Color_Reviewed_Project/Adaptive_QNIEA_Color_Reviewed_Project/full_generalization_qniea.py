import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd
from sklearn.metrics import mean_squared_error
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ============================================================
# FULL GENERALIZATION TRAINING PIPELINE
# ============================================================

"""
Uses ALL 9 datasets together.

Goal:
learn:
- weak regime,
- transition regime,
- strong breakup regime.

This is the first REAL generalization attempt.
"""

# ============================================================
# READ DATA
# ============================================================

def read_data(filename):

    data = np.loadtxt(filename)

    t    = data[:,0]
    umax = data[:,1]
    rmin = data[:,2]

    return np.column_stack([umax, rmin])

# ============================================================
# ALL DATASETS
# ============================================================
"""
files = [

    "bridge_eps0.01_LR7.2.dat",
    "bridge_eps0.01_LR7.4.dat",
    "bridge_eps0.01_LR7.6.dat",

    "bridge_eps0.02_LR7.2.dat",
    "bridge_eps0.02_LR7.4.dat",
    "bridge_eps0.02_LR7.6.dat",

    "bridge_eps0.03_LR7.2.dat",
    "bridge_eps0.03_LR7.4.dat",
    "bridge_eps0.03_LR7.6.dat"
]"""
files = [

    "bridge_v2_eps0.01_LR7.2.dat",
    "bridge_v2_eps0.01_LR7.4.dat",
    "bridge_v2_eps0.01_LR7.6.dat",

    "bridge_v2_eps0.02_LR7.2.dat",
    "bridge_v2_eps0.02_LR7.4.dat",
    "bridge_v2_eps0.02_LR7.6.dat",

    "bridge_v2_eps0.03_LR7.2.dat",
    "bridge_v2_eps0.03_LR7.4.dat",
    "bridge_v2_eps0.03_LR7.6.dat"
]
# ============================================================
# BUILD GLOBAL MATRIX
# ============================================================

all_sequences = []

for fname in files:

    seq = read_data(fname)

    all_sequences.append(seq)

M = np.vstack(all_sequences)

print("\nTotal samples =", len(M))

# ============================================================
# NORMALIZATION
# ============================================================

scaler = StandardScaler()

M_scaled = scaler.fit_transform(M)

# ============================================================
# POD / LATENT MODES
# ============================================================

U, S, VT = svd(M_scaled, full_matrices=False)

energy = (S**2)/np.sum(S**2)

print("\nLatent energy spectrum:\n")

for i in range(min(10,len(energy))):

    print(f"Mode {i+1}: {energy[i]:.6f}")

# ============================================================
# LATENT REPRESENTATION
# ============================================================

num_modes = 2

Phi = VT[:num_modes]

A = M_scaled @ Phi.T

# ============================================================
# BUILD TEMPORAL TRAINING SET
# ============================================================

X = []
Y = []

for seq in all_sequences:

    seq_scaled = scaler.transform(seq)

    latent = seq_scaled @ Phi.T

    for i in range(len(latent)-1):

        X.append(latent[i])

        Y.append(latent[i+1])

X = np.array(X)
Y = np.array(Y)

print("\nTraining pairs =", len(X))

# ============================================================
# REGIME DETECTION
# ============================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

regimes = kmeans.fit_predict(X)

print("\nDetected regime counts:")
print(np.bincount(regimes))

# ============================================================
# TRAIN REGIME PROPAGATORS
# ============================================================

models = {}

for r in range(3):

    idx = np.where(regimes == r)[0]

    Xr = X[idx]
    Yr = Y[idx]

    model = MLPRegressor(
        hidden_layer_sizes=(128,128),
        activation='tanh',
        max_iter=20000,
        random_state=42
    )

    model.fit(Xr, Yr)

    models[r] = model

    print(f"\nRegime {r} trained.")
    print("Samples =", len(Xr))

# ============================================================
# TEST GENERALIZATION
# ============================================================

"""
Test on hardest dataset:
eps = 0.03
LR = 7.6
"""

test_data = read_data(
    "bridge_eps0.03_LR7.6.dat"
)

test_scaled = scaler.transform(test_data)

latent_true = test_scaled @ Phi.T

latent_pred = np.zeros_like(latent_true)

latent_pred[0] = latent_true[0]

predicted_regimes = []

for i in range(len(latent_true)-1):

    current = latent_pred[i].reshape(1,-1)

    regime = kmeans.predict(current)[0]

    predicted_regimes.append(regime)

    next_state = models[regime].predict(current)

    latent_pred[i+1] = next_state.flatten()

# ============================================================
# RECONSTRUCT
# ============================================================

reconstructed_scaled = latent_pred @ Phi

reconstructed = scaler.inverse_transform(
    reconstructed_scaled
)

# ============================================================
# ERROR
# ============================================================

mse = mean_squared_error(
    test_data.flatten(),
    reconstructed.flatten()
)

print("\n====================================")
print("FINAL GENERALIZATION RESULT")
print("====================================")

print("\nMSE =", mse)

if mse < 0.01:

    print("\nExcellent generalization")

elif mse < 0.05:

    print("\nStrong generalization")

elif mse < 0.2:

    print("\nPartial generalization")

else:

    print("\nWeak generalization")

# ============================================================
# PLOTS
# ============================================================

labels = ["Umax", "Rmin"]

for j in range(2):

    plt.figure(figsize=(8,5))

    plt.plot(
        test_data[:,j],
        linewidth=3,
        label="True"
    )

    plt.plot(
        reconstructed[:,j],
        '--',
        linewidth=3,
        label="Adaptive-QNIEA"
    )

    plt.xlabel("Timestep")
    plt.ylabel(labels[j])

    plt.title(
        f"Generalization Test: {labels[j]}"
    )

    plt.grid(True)
    plt.legend()

    plt.show()

# ============================================================
# REGIME EVOLUTION
# ============================================================

plt.figure(figsize=(8,4))

plt.plot(
    predicted_regimes,
    'o-',
    linewidth=2
)

plt.xlabel("Timestep")
plt.ylabel("Predicted Regime")

plt.title("Adaptive Regime Evolution")

plt.grid(True)

plt.show()

# ============================================================
# LATENT TRAJECTORY
# ============================================================

plt.figure(figsize=(7,7))

plt.plot(
    latent_true[:,0],
    latent_true[:,1],
    'o-',
    linewidth=2,
    label='True Latent Evolution'
)

plt.plot(
    latent_pred[:,0],
    latent_pred[:,1],
    's--',
    linewidth=2,
    label='Predicted Latent Evolution'
)

plt.xlabel('Latent Mode 1')
plt.ylabel('Latent Mode 2')

plt.title('Latent Dynamics Comparison')

plt.grid(True)
plt.legend()

plt.show()

# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n====================================")
print("INTERPRETATION")
print("====================================")

print(
    "\nThis is the first model trained across:"
)

print(
    "- weak regime"
)

print(
    "- transition regime"
)

print(
    "- strong breakup regime"
)

print(
    "\nThis tests whether regime diversity "
    "improves latent singularity learning."
)
