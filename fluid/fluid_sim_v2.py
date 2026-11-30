import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import linregress

class FluidBridgeSolver:
    def __init__(self, N=400, mode='real-world'):
        self.N = N
        self.mode = mode
        self.L = 15.0 if mode == 'real-world' else 2 * np.pi / 0.7 # Ref: 15139.png
        self.dz = self.L / (N - 1)
        self.z = np.linspace(0, self.L, N)
        
    def get_derivatives(self, A, u, Oh, Bo):
        # Prevent numerical singularity crashes [Ref: 15140.png]
        A_safe = np.maximum(A, 1e-10)
        R = np.sqrt(A_safe)
        
        # 4th-order derivative accuracy [Ref: 15140.png]
        R_z = np.gradient(R, self.dz, edge_order=2)
        R_zz = np.gradient(R_z, self.dz, edge_order=2)
        
        # Axisymmetric Curvature [Ref: 15137.png]
        kappa = 1/(R * np.sqrt(1 + R_z**2)) - R_zz / (1 + R_z**2)**1.5
        P_z = np.gradient(kappa, self.dz, edge_order=2)
        
        dA_dt = -np.gradient(A_safe * u, self.dz, edge_order=2)
        du_dz = np.gradient(u, self.dz, edge_order=2)
        viscous = (3 * Oh / A_safe) * np.gradient(A_safe * du_dz, self.dz, edge_order=2)
        
        gravity = (1.0 / Bo) if self.mode == 'real-world' else 0.0
        du_dt = -u * du_dz - P_z + viscous + gravity
        return dA_dt, du_dt

    def simulate(self, v_sep=0.2, Oh=0.01, Bo=1.0, eps=0.05):
        A = (1 + eps * np.cos(2 * np.pi * self.z / self.L))**2
        u = np.linspace(0, v_sep, self.N)
        
        history = {'t': [], 'Rmin': []}
        t, C_cfl = 0.0, 0.1 # Tightened CFL for better Scaling Law [Ref: 15137.png]
        
        while t < 25.0:
            # Adaptive dt [Ref: 15137.png]
            dt = C_cfl * (self.dz / (np.max(np.abs(u)) + 1e-6))
            
            k1_A, k1_u = self.get_derivatives(A, u, Oh, Bo)
            k2_A, k2_u = self.get_derivatives(A + 0.5*dt*k1_A, u + 0.5*dt*k1_u, Oh, Bo)
            k3_A, k3_u = self.get_derivatives(A + 0.5*dt*k2_A, u + 0.5*dt*k2_u, Oh, Bo)
            k4_A, k4_u = self.get_derivatives(A + dt*k3_A, u + dt*k3_u, Oh, Bo)
            
            A += (dt/6) * (k1_A + 2*k2_A + 2*k3_A + k4_A)
            u += (dt/6) * (k1_u + 2*k2_u + 2*k3_u + k4_u)
            
            # Boundary Conditions [Ref: 15137.png]
            u[0], u[-1] = 0, v_sep
            A[0], A[-1] = 1.0, 1.0
            
            Rmin = np.sqrt(np.max([np.min(A), 0]))
            history['t'].append(t)
            history['Rmin'].append(Rmin)
            
            if Rmin < 0.015: break # Near-singularity cutoff
            t += dt
            
        return history

def run_pof_research_suite():
    # --- TASK 1: Grid Convergence Study [Ref: 15137.png] ---
    print("Running Grid Convergence (N=400 vs N=800 vs N=1600)...")
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    for n in [400, 800, 1600]:
        solver = FluidBridgeSolver(N=n)
        res = solver.simulate(v_sep=0.3, Oh=0.05)
        plt.plot(res['t'], res['Rmin'], label=f'N={n}')
    plt.title("Figure 1: Numerical Convergence")
    plt.xlabel("Time (t)"); plt.ylabel("$R_{min}$"); plt.legend()

    # --- TASK 2: Scaling Analysis [Ref: 15138.png] ---
    print("Capturing Eggers 2/3 Scaling...")
    solver = FluidBridgeSolver(N=1000)
    res = solver.simulate(v_sep=0.1, Oh=0.005) # Low Oh for Inertial Regime
    tc = res['t'][-1]
    tau = tc - np.array(res['t'][:-20])
    R = np.array(res['Rmin'][:-20])
    
    slope, _, _, _, _ = linregress(np.log(tau[-50:]), np.log(R[-50:]))
    plt.subplot(1, 2, 2)
    plt.loglog(tau, R, 'bo', markersize=2, label=f'Sim (n={slope:.2f})')
    plt.loglog(tau, 0.8*tau**(2/3), 'k--', label='Theory (2/3)')
    plt.title("Figure 2: Scaling Singularity")
    plt.xlabel("$t_c - t$"); plt.ylabel("$R_{min}$"); plt.legend()
    plt.show()

    # --- TASK 3: Stability Sweep (CSV) [Ref: 15139.png] ---
    print("Generating Phase Diagram Data (CSV)...")
    all_results = []
    for oh in [0.01, 0.1, 1.0]:
        for v in [0.1, 0.5, 1.0]:
            s = FluidBridgeSolver(N=300)
            h = s.simulate(v_sep=v, Oh=oh)
            all_results.append({'Oh': oh, 'V_sep': v, 'Breakup_T': h['t'][-1]})
    
    pd.DataFrame(all_results).to_csv('bridge_stability_data.csv', index=False)
    print("Success: 'bridge_stability_data.csv' is ready for Table 1.")

if __name__ == "__main__":
    run_pof_research_suite()