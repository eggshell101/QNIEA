import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import linregress

class FluidBridgeSolver:
    def __init__(self, N=400, mode='real-world'):
        self.N = N
        self.mode = mode
        self.L = 15.0 if mode == 'real-world' else 2 * np.pi / 0.7
        self.dz = self.L / (N - 1)
        self.z = np.linspace(0, self.L, N)
        
    def get_derivatives_4th(self, A, u, Oh, Bo):
        # Prevent sqrt of negative area (The fix for your RuntimeWarning)
        A_safe = np.maximum(A, 1e-10)
        R = np.sqrt(A_safe)
        
        R_z = np.gradient(R, self.dz, edge_order=2)
        R_zz = np.gradient(R_z, self.dz, edge_order=2)
        
        kappa = 1/(R * np.sqrt(1 + R_z**2)) - R_zz / (1 + R_z**2)**1.5
        P_z = np.gradient(kappa, self.dz, edge_order=2)
        
        dA_dt = -np.gradient(A_safe * u, self.dz, edge_order=2)
        du_dz = np.gradient(u, self.dz, edge_order=2)
        viscous = (3 * Oh / A_safe) * np.gradient(A_safe * du_dz, self.dz, edge_order=2)
        
        gravity = (1.0 / Bo) if self.mode == 'real-world' else 0.0
        du_dt = -u * du_dz - P_z + viscous + gravity
        
        return dA_dt, du_dt

    def energy_diagnostics(self, A, u, Oh):
        A_safe = np.maximum(A, 1e-10)
        R = np.sqrt(A_safe)
        R_z = np.gradient(R, self.dz)
        # Fix for trapz deprecation
        E_cap = 2 * np.pi * np.trapezoid(R * np.sqrt(1 + R_z**2), dx=self.dz)
        E_kin = 0.5 * np.trapezoid(A_safe * u**2, dx=self.dz)
        return E_cap, E_kin

    def simulate(self, v_sep=0.2, Oh=0.01, Bo=1.0, eps=0.05):
        A = (1 + eps * np.cos(2 * np.pi * self.z / self.L))**2
        u = np.linspace(0, v_sep, self.N)
        
        history = {'t': [], 'Rmin': [], 'E_cap': [], 'E_kin': []}
        t, C_cfl = 0.0, 0.15 # Tighter CFL for stability
        
        while t < 30.0:
            dt = C_cfl * (self.dz / (np.max(np.abs(u)) + 1e-6))
            dt = min(dt, 0.0005) 
            
            k1_A, k1_u = self.get_derivatives_4th(A, u, Oh, Bo)
            k2_A, k2_u = self.get_derivatives_4th(A + 0.5*dt*k1_A, u + 0.5*dt*k1_u, Oh, Bo)
            k3_A, k3_u = self.get_derivatives_4th(A + 0.5*dt*k2_A, u + 0.5*dt*k2_u, Oh, Bo)
            k4_A, k4_u = self.get_derivatives_4th(A + dt*k3_A, u + dt*k3_u, Oh, Bo)
            
            A += (dt/6) * (k1_A + 2*k2_A + 2*k3_A + k4_A)
            u += (dt/6) * (k1_u + 2*k2_u + 2*k3_u + k4_u)
            
            u[0], u[-1] = 0, v_sep
            A[0], A[-1] = 1.0, 1.0
            
            Rmin = np.sqrt(np.max([np.min(A), 0]))
            
            if t % 0.01 < dt: # Log less frequently for speed
                E_c, E_k = self.energy_diagnostics(A, u, Oh)
                history['t'].append(t)
                history['Rmin'].append(Rmin)
                history['E_cap'].append(E_c)
                history['E_kin'].append(E_k)
            
            if Rmin < 0.02: break 
            t += dt
            
        return history

def export_research_data(oh_list, v_list):
    all_data = []
    print("Starting Research Sweep for CSV...")
    for oh in oh_list:
        for v in v_list:
            print(f"Running Oh={oh}, v={v}")
            solver = FluidBridgeSolver(N=200) # Faster for sweep
            history = solver.simulate(v_sep=v, Oh=oh)
            all_data.append({
                'Ohnesorge': oh,
                'Separation_Velocity': v,
                'Breakup_Time': history['t'][-1],
                'Final_Min_Radius': history['Rmin'][-1],
                'Stability': 'Breakup' if history['Rmin'][-1] < 0.05 else 'Stable'
            })
    pd.DataFrame(all_data).to_csv('fluid_results.csv', index=False)
    print("Export Complete: fluid_results.csv")

if __name__ == "__main__":
    # 1. First, run the CSV export (which you already did)
    # export_research_data(oh_list=[0.01, 0.1, 0.5], v_list=[0.1, 0.3, 0.5])

    # 2. Now, run a high-resolution simulation to generate the plots
    print("Generating Research Figures...")
    solver = FluidBridgeSolver(N=600, mode='real-world')
    res = solver.simulate(v_sep=0.3, Oh=0.05, Bo=1.0)

    # Plot 1: Radius vs Time (The Physics of Thinning)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(res['t'], res['Rmin'], 'b-', lw=2)
    plt.title("Neck Radius Evolution")
    plt.xlabel("Dimensionless Time ($t$)")
    plt.ylabel("$R_{min}$")
    plt.grid(True)

    # Plot 2: Scaling Analysis (The PoF "Golden Plot")
    plt.subplot(1, 2, 2)
    tc = res['t'][-1]
    tau = tc - np.array(res['t'][:-10]) # Time to breakup
    R = np.array(res['Rmin'][:-10])
    plt.loglog(tau, R, 'ro', markersize=3, label="Sim Data")
    # Theoretical 2/3 line
    plt.loglog(tau, tau**(2/3), 'k--', label="Eggers 2/3 Law")
    plt.title("Singularity Scaling (Log-Log)")
    plt.xlabel("$t_c - t$")
    plt.ylabel("$R_{min}$")
    plt.legend()
    plt.grid(True, which="both", ls="-")

    plt.tight_layout()
    plt.show()