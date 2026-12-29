"""3-D capillary breakup: incompressible Navier-Stokes + Cahn-Hilliard (model H),
pseudo-spectral on a periodic box, capillary units (rho = sigma = R0 = 1).
  phi_t + u.grad phi = M lap mu,        mu = phi^3 - phi - eps^2 lap phi
  u_t + (u.grad)u = -grad p + Oh lap u + (3/(2 sqrt2)) / eps * mu grad phi
Density- and viscosity-matched phases (a jet in an outer liquid of the same
properties).  Semi-implicit: CH with linear stabilisation (S), viscosity implicit,
advection explicit (AB1), projection in Fourier space, 2/3 dealiasing.
"""
import sys, time, json, numpy as np
import scipy.fft as sfft
W = int(__import__("os").environ.get("FFTW", "1"))

class ModelH:
    def __init__(self, n, L, Oh=0.1, eps=None, M=None, dt=2e-3, S=2.0):
        self.n, self.L = n, L
        self.x = [np.arange(n[i]) * L[i] / n[i] for i in range(3)]
        self.dx = [L[i] / n[i] for i in range(3)]
        self.eps = eps if eps else 1.2 * max(self.dx)
        self.M = M if M is not None else 0.5 * self.eps**2
        self.Oh, self.dt, self.S = Oh, dt, S
        k = [2*np.pi*sfft.fftfreq(n[i], L[i]/n[i]) for i in range(2)]
        k.append(2*np.pi*sfft.rfftfreq(n[2], L[2]/n[2]))
        self.K = np.meshgrid(*k, indexing='ij')
        self.k2 = sum(K**2 for K in self.K)
        self.k2i = np.where(self.k2 == 0, 1, self.k2)
        cut = [2/3 * np.abs(kk).max() for kk in k]
        self.mask = ((np.abs(self.K[0]) < cut[0]) & (np.abs(self.K[1]) < cut[1]) & (np.abs(self.K[2]) < cut[2]))
        self.cs = 3 / (2*np.sqrt(2)) / self.eps

    def f(self, a): return sfft.rfftn(a, workers=W)
    def fi(self, a): return sfft.irfftn(a, s=self.n, workers=W)
    def grad(self, ah): return [self.fi(1j*K*ah) for K in self.K]

    def init_jets(self, jets, eps_pert, seed=0, modes=12):
        """jets: list of (x0, y0, R). Random multi-mode non-axisymmetric perturbation."""
        rng = np.random.default_rng(seed)
        X, Y, Z = np.meshgrid(*self.x, indexing='ij')
        phi = -np.ones(self.n)
        for (x0, y0, R) in jets:
            dxp = (X - x0 + self.L[0]/2) % self.L[0] - self.L[0]/2
            dyp = (Y - y0 + self.L[1]/2) % self.L[1] - self.L[1]/2
            r = np.sqrt(dxp**2 + dyp**2); th = np.arctan2(dyp, dxp)
            pert = np.zeros_like(r)
            for _ in range(modes):
                m = rng.integers(1, 6); a = rng.integers(0, 3)
                pert += rng.normal() * np.cos(2*np.pi*m*Z/self.L[2] + rng.uniform(0, 2*np.pi)) * (np.cos(a*th + rng.uniform(0, 2*np.pi)) if a else 1)
            pert *= eps_pert / np.sqrt(np.mean(pert**2) + 1e-30)
            Rloc = R * (1 + pert)
            phi = np.maximum(phi, np.tanh((Rloc - r) / (np.sqrt(2) * self.eps)))
        self.phi = phi
        self.u = [np.zeros(self.n) for _ in range(3)]

    def project(self, uh):
        div = sum(K*u for K, u in zip(self.K, uh))
        return [u - K*div/self.k2i for K, u in zip(self.K, uh)]

    def step(self):
        dt, eps, M, S = self.dt, self.eps, self.M, self.S
        phih = self.f(self.phi)
        gphi = self.grad(phih)
        mu = self.phi**3 - self.phi + eps**2 * self.fi(self.k2 * phih)
        # NS
        uh = [self.f(u) for u in self.u]
        rhs = []
        for i in range(3):
            gu = self.grad(uh[i])
            adv = sum(self.u[j]*gu[j] for j in range(3))
            fst = self.cs * mu * gphi[i]
            rhs.append(self.f(-adv + fst) * self.mask)
        uh = [(uh[i] + dt*rhs[i]) / (1 + dt*self.Oh*self.k2) for i in range(3)]
        uh = self.project(uh)
        self.u = [self.fi(u) for u in uh]
        # CH (stabilised semi-implicit)
        adv = sum(self.u[j]*gphi[j] for j in range(3))
        nl = self.f(self.phi**3 - self.phi - S*self.phi)
        num = phih - dt*self.f(adv)*self.mask - dt*M*self.k2*nl*self.mask
        den = 1 + dt*M*self.k2*(S + eps**2*self.k2)
        self.phi = self.fi(num / den)

    def neck(self):
        """minimum over z of the cross-sectional liquid area -> equivalent radius"""
        area = (self.phi > 0).sum(axis=(0, 1)) * self.dx[0]*self.dx[1]
        return np.sqrt(area.min()/np.pi), area

if __name__ == '__main__':
    case = sys.argv[1]; nz = int(sys.argv[2]); tend = float(sys.argv[3])
    lam = 2*np.pi/0.7
    if case == 'single':
        L = (4.5, 4.5, 2*lam); jets = [(2.25, 2.25, 1.0)]
    elif case == 'twin':
        L = (6.0, 4.5, 2*lam); jets = [(1.5, 2.25, 0.8), (4.5, 2.25, 0.8)]
    elif case == 'quad':
        L = (6.0, 6.0, 2*lam); jets = [(1.5, 1.5, 0.7), (4.5, 1.5, 0.7), (1.5, 4.5, 0.7), (4.5, 4.5, 0.7)]
    nxy = nz // 2 if case == 'single' else int(nz*0.75) if case=='twin' else int(nz*0.75)
    # grid: powers of two in each direction
    nx = 2**int(round(np.log2(nz*L[0]/L[2]))); ny = 2**int(round(np.log2(nz*L[1]/L[2])))
    n = (nx, ny, nz)
    import os
    EPSF = os.environ.get('EPS_FIXED'); TAG = os.environ.get('TAG', ''); CKPT = os.environ.get('CKPT') == '1'
    OUTDIR = os.environ.get('OUTDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'qcb_3d'))
    sim = ModelH(n, L, Oh=0.1, dt=float(sys.argv[4]) if len(sys.argv) > 4 else 2e-3, eps=float(EPSF) if EPSF else None)
    sim.init_jets(jets, 0.04, seed=1)
    print(case, n, 'dx', sim.dx, 'eps', sim.eps, flush=True)
    t, it, snaps, hist = 0.0, 0, [], []
    t0 = time.time(); next_save = 0.0
    while t < tend:
        if t >= next_save - 1e-12:
            rn, _ = sim.neck(); hist.append((t, rn))
            snaps.append(sim.phi.astype(np.float32)); next_save += 1.0
            print(f't={t:.2f} neck={rn:.3f} phi[{sim.phi.min():.2f},{sim.phi.max():.2f}] wall={time.time()-t0:.0f}s', flush=True)
            if CKPT and len(snaps) % 2 == 0:   # checkpoint: snapshots so far
                np.savez(os.path.join(OUTDIR, f'{case}_{nz}{TAG}_partial.npz'), snaps=np.array(snaps), hist=np.array(hist),
                         L=np.array(L), n=np.array(n), eps=sim.eps)
        sim.step(); t += sim.dt; it += 1
        if not np.isfinite(sim.phi).all(): print('blowup'); break
    rn, _ = sim.neck(); hist.append((t, rn)); snaps.append(sim.phi.astype(np.float32))
    np.savez_compressed(os.path.join(OUTDIR, f'{case}_{nz}{TAG}.npz'), snaps=np.array(snaps), hist=np.array(hist),
                        L=np.array(L), n=np.array(n), eps=sim.eps)
    print('done', time.time()-t0)
