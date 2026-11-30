import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

# ============================================================
# QISKIT ADAPTIVE REGIME-QNIEA
# ============================================================

"""
This version converts the successful adaptive latent
framework into a quantum latent propagator.

Pipeline:

Diagnostics ->
Latent modes ->
Regime detection ->
Quantum latent evolution ->
Reconstruction
"""

# ============================================================
# LOAD DATA
# ============================================================

def read_data(filename):

    data = np.loadtxt(filename)

    t    = data[:,0]
    umax = data[:,1]
    rmin = data[:,2]

    return np.column_stack([umax, rmin])

# ============================================================
# DATASETS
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
]
"""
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
# BUILD GLOBAL DATASET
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
# LATENT MODES
# ============================================================

U, S, VT = np.linalg.svd(M_scaled, full_matrices=False)

energy = (S**2)/np.sum(S**2)

print("\nLatent energy spectrum:\n")

for i in range(len(energy)):

    print(f"Mode {i+1}: {energy[i]:.6f}")

num_modes = 2

Phi = VT[:num_modes]

# ============================================================
# BUILD LATENT TRAJECTORIES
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

# ============================================================
# REGIME DETECTION
# ============================================================

kmeans = KMeans(
    n_clusters=2,
    random_state=42
)

regimes = kmeans.fit_predict(X)

print("\nDetected regimes:")
print(np.bincount(regimes))

# ============================================================
# QUANTUM LATENT PROPAGATOR
# ============================================================

"""
Encode 2 latent modes into 2 qubits.

Then evolve using:
- entanglement,
- trainable rotations,
- variational evolution.
"""

def normalize(v):

    n = np.linalg.norm(v)

    if n < 1e-10:
        return v

    return v/n

# ============================================================
# QUANTUM STEP
# ============================================================

def quantum_step(z, theta):

    z = normalize(z)

    qc = QuantumCircuit(2)

    # ========================================================
    # LATENT ENCODING
    # ========================================================

    qc.ry(z[0], 0)
    qc.ry(0, 1)

    # ========================================================
    # VARIATIONAL EVOLUTION
    # ========================================================

    qc.cx(0,1)

    qc.ry(theta[0], 0)
    qc.rz(theta[1], 0)

    qc.ry(theta[2], 1)
    qc.rz(theta[3], 1)

    qc.cx(1,0)

    qc.ry(theta[4], 0)
    qc.ry(theta[5], 1)

    # ========================================================
    # STATEVECTOR
    # ========================================================

    state = Statevector.from_instruction(qc)

    probs = state.probabilities()

    # ========================================================
    # MAP BACK TO LATENT SPACE
    # ========================================================

    pred = np.zeros(1)

    pred[0] = probs[1] - probs[0]
    #pred[1] = probs[3] - probs[2]

    return pred

# ============================================================
# TRAIN SEPARATE QUANTUM PROPAGATORS
# ============================================================

quantum_models = {}

for regime in range(2):

    idx = np.where(regimes == regime)[0]

    Xr = X[idx]
    Yr = Y[idx]

    # ========================================================
    # COST FUNCTION
    # ========================================================

    def cost(theta):

        total = 0

        for i in range(len(Xr)):

            pred = quantum_step(
                Xr[i],
                theta
            )

            total += np.mean(
                (pred - Yr[i])**2
            )

        return total/len(Xr)

    print(f"\nTraining quantum regime {regime}...")

    initial_theta = np.random.uniform(
        -1,
        1,
        6
    )

    result = minimize(
        cost,
        initial_theta,
        method='COBYLA',
        options={'maxiter':40}
    )

    quantum_models[regime] = result.x

    print(
        "Final loss =",
        result.fun
    )

# ============================================================
# TEST GENERALIZATION
# ============================================================

"""
Hardest test:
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

    theta = quantum_models[regime]

    next_state = quantum_step(
        latent_pred[i],
        theta
    )

    latent_pred[i+1] = next_state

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
print("QISKIT ADAPTIVE-QNIEA RESULT")
print("====================================")

print("\nMSE =", mse)

if mse < 0.01:

    print("\nExcellent quantum generalization")

elif mse < 0.05:

    print("\nStrong quantum generalization")

elif mse < 0.2:

    print("\nPartial quantum generalization")

else:

    print("\nWeak quantum generalization")

# ============================================================
# PLOTS
# ============================================================

labels = ["Umax", "Rmin"]

for j in range(2):

    plt.figure(figsize=(8,5))

    plt.plot(
        test_data[:,j],
        linewidth=3,
        label='True'
    )

    plt.plot(
        reconstructed[:,j],
        '--',
        linewidth=3,
        label='Qiskit Adaptive-QNIEA'
    )

    plt.xlabel("Timestep")
    plt.ylabel(labels[j])

    plt.title(
        f'Quantum Generalization: {labels[j]}'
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

plt.title("Quantum Regime Evolution")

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
    label='True'
)

plt.plot(
    latent_pred[:,0],
    latent_pred[:,1],
    's--',
    linewidth=2,
    label='Quantum Prediction'
)

plt.xlabel('Latent Mode 1')
plt.ylabel('Latent Mode 2')

plt.title('Quantum Latent Dynamics')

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
    "\nThis is the first fully integrated "
    "Qiskit Adaptive Regime-QNIEA."
)

print(
    "\nIt combines:"
)

print("- latent reduced-order evolution")
print("- regime-aware propagation")
print("- variational quantum dynamics")
print("- cross-regime instability learning")
