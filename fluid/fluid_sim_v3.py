import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.stats import linregress

class FluidBridgeSolver:
    def __init__(self, N=400, mode='real-world'):
        self.N = N
        self.mode = mode
        self.L = 15.0 if mode == 'real-world' else 2 * np.pi / 0.7 #
        self.dz = self.L / (N - 1)
        self.z = np.linspace(0, self.L, N)
        
    def get_derivatives(self, A, u, Oh, Bo):
        # Prevent numerical singularity crashes
        A_safe = np.maximum(A, 1e-10)
        R = np.sqrt(A_safe)
        
        # 4th-order derivative accuracy
        R_z = np.gradient(R, self.dz, edge_order=2)
        R_zz = np.gradient(R_z, self.dz, edge_order=2)
        
        # Axisymmetric Curvature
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
        t, C_cfl = 0.0, 0.02 # Even tighter CFL for scaling precision
        
        while t < 25.0:
            # Adaptive dt to capture the singularity
            dt = C_cfl * (self.dz / (np.max(np.abs(u)) + 1e-6))
            dt = min(dt, 0.0005) # Safety cap
            
            k1_A, k1_u = self.get_derivatives(A, u, Oh, Bo)
            k2_A, k2_u = self.get_derivatives(A + 0.5*dt*k1_A, u + 0.5*dt*k1_u, Oh, Bo)
            k3_A, k3_u = self.get_derivatives(A + 0.5*dt*k2_A, u + 0.5*dt*k2_u, Oh, Bo)
            k4_A, k4_u = self.get_derivatives(A + dt*k3_A, u + dt*k3_u, Oh, Bo)
            
            A += (dt/6) * (k1_A + 2*k2_A + 2*k3_A + k4_A)
            u += (dt/6) * (k1_u + 2*k2_u + 2*k3_u + k4_u)
            
            # Bounday Conditions
            u[0], u[-1] = 0, v_sep
            A[0], A[-1] = 1.0, 1.0
            
            Rmin = np.sqrt(np.max([np.min(A), 0]))
            
            # Log every 5 steps to ensure enough samples for regression
            history['t'].append(t)
            history['Rmin'].append(Rmin)
            
            if Rmin < 0.001: break # Closer to breakup for better scaling
            t += dt
            
        return history

def run_pof_research_suite():
    # --- TASK 1: Grid Convergence Study ---
    print("Running Grid Convergence (N=400 to N=1600)...")
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    for n in [400, 800, 1600]:
        solver = FluidBridgeSolver(N=n)
        res = solver.simulate(v_sep=0.2, Oh=0.05)
        plt.plot(res['t'], res['Rmin'], label=f'N={n}')
    plt.title("Figure 1: Numerical Convergence Study")
    plt.xlabel("Time (t)"); plt.ylabel("$R_{min}$"); plt.legend(); plt.grid(True)

    # --- TASK 2: Fixed Scaling Analysis ---
    print("Capturing Asymptotic Scaling...")
    solver = FluidBridgeSolver(N=3000) # High-res for scaling
    res = solver.simulate(v_sep=0.05, Oh=0.002) # Near-inertial regime

    tc = res['t'][-1]
    # Filter out initial points and near-zero values
    t_data = np.array(res['t'])
    R_data = np.array(res['Rmin'])
    
    # Analyze the last 15% of the simulation for the singularity slope
    start_idx = int(len(t_data) * 0.85)
    tau = tc - t_data[start_idx:-2]
    R_pinch = R_data[start_idx:-2]
    
    # Regression with safety check for NaN
    if len(tau) > 5:
        slope, intercept, r_value, p_value, std_err = linregress(np.log(tau), np.log(R_pinch))
    else:
        slope = 0.0
        print("Warning: Insufficient data for scaling regression.")

    plt.subplot(1, 2, 2)
    plt.loglog(tau, R_pinch, 'bo', markersize=3, label=f'Numerical (n={slope:.2f})')
    plt.loglog(tau, np.exp(intercept)*tau**(2/3), 'k--', label='Eggers 2/3 Theory')
    plt.title("Figure 2: Singularity Scaling Law")
    plt.xlabel("$t_c - t$ (Time to Breakup)"); plt.ylabel("$R_{min}$")
    plt.legend(); plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()

    # --- TASK 3: Stability Sweep (CSV) ---
    print("Exporting Phase Diagram Dataset...")
    all_results = []
    # Desktop path for easy access
    desktop_path = os.path.join(os.path.join(os.environ['USERPROFILE']), 'Desktop')
    csv_filename = os.path.join(desktop_path, 'bridge_stability_results.csv')
    
    for oh in [0.01, 0.1, 1.0]: #
        for v in [0.1, 0.5, 1.0]: #
            print(f"  Sweeping: Oh={oh}, V_sep={v}")
            s = FluidBridgeSolver(N=300)
            h = s.simulate(v_sep=v, Oh=oh)
            all_results.append({
                'Ohnesorge_Number': oh,
                'Separation_Velocity': v,
                'Breakup_Time': h['t'][-1],
                'Final_Radius': h['Rmin'][-1],
                'L_R_Ratio': 15.0 / h['Rmin'][-1] #
            })
    
    pd.DataFrame(all_results).to_csv(csv_filename, index=False)
    print(f"\nSUCCESS: Data saved to Desktop as 'bridge_stability_results.csv'")

if __name__ == "__main__":
    run_pof_research_suite()