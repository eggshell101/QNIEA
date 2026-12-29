"""Core tools for the quantum compressed breakup (QCB) experiments.

- slender-jet (Eggers-Dupont) solver on a periodic grid of N = 2^n points
- tensor-train / matrix-product-state (QTT) compression of a grid function,
  which is exactly the state family a sequential n-qubit circuit with bond
  dimension chi prepares (amplitude encoding)
"""
import numpy as np

# ---------------- QTT / MPS -------------------------------------------------

def tt_svd(f, chi=None, tol=0.0):
    """Quantised tensor-train decomposition of a length-2^n vector.
    Returns list of cores (r_{k-1}, 2, r_k). Truncation by max rank chi and/or
    relative Frobenius tolerance tol (split evenly over the n-1 cuts)."""
    f = np.asarray(f, float)
    N = f.size
    n = int(round(np.log2(N)))
    assert 2**n == N
    nrm = np.linalg.norm(f)
    delta = tol * nrm / np.sqrt(max(n - 1, 1))
    cores = []
    r = 1
    C = f.reshape(1, N)
    for k in range(n - 1):
        C = C.reshape(r * 2, -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        # rank from tolerance
        keep = len(s)
        if delta > 0:
            tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]  # tail[i] = ||s[i:]||
            ok = np.where(tail <= delta)[0]
            if len(ok):
                keep = max(1, ok[0])
        if chi is not None:
            keep = min(keep, chi)
        U, s, Vt = U[:, :keep], s[:keep], Vt[:keep]
        cores.append(U.reshape(r, 2, keep))
        C = s[:, None] * Vt
        r = keep
    cores.append(C.reshape(r, 2, 1))
    return cores


def tt_full(cores):
    v = cores[0]
    for G in cores[1:]:
        v = np.tensordot(v, G, axes=([-1], [0]))
    return v.reshape(-1)


def tt_params(cores):
    return int(sum(G.size for G in cores))


def tt_ranks(cores):
    return [G.shape[2] for G in cores[:-1]]


def qtt_project(f, chi, tol=0.0):
    return tt_full(tt_svd(f, chi=chi, tol=tol))

# ---------------- slender-jet solver ---------------------------------------

class SlenderJet:
    """Eggers-Dupont equations, capillary units, periodic, one wavelength.
    A_t + (A v)_z = 0, v_t + v v_z = -kappa_z + 3 Oh (A v_z)_z / A."""

    def __init__(self, N, Oh=0.1, xk=0.7, eps=0.05, filt=0.02):
        self.N, self.Oh, self.xk, self.eps, self.s = N, Oh, xk, eps, filt
        self.L = 2 * np.pi / xk
        self.dz = self.L / N
        self.z = np.arange(N) * self.dz

    def ddz(self, f):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * self.dz)

    def d2z(self, f):
        return (np.roll(f, -1) - 2 * f + np.roll(f, 1)) / self.dz**2

    def rhs(self, A, v):
        h = np.sqrt(np.maximum(A, 1e-12))
        hz, hzz = self.ddz(h), self.d2z(h)
        g = 1 + hz**2
        kappa = 1 / (h * np.sqrt(g)) - hzz / g**1.5
        dA = -self.ddz(A * v)
        vz = self.ddz(v)
        dv = -v * vz - self.ddz(kappa) + 3 * self.Oh * self.ddz(A * vz) / A
        return dA, dv

    def filt(self, f):
        d4 = np.roll(f, -2) - 4*np.roll(f, -1) + 6*f - 4*np.roll(f, 1) + np.roll(f, 2)
        return f - self.s * d4

    def init(self):
        h = 1 - self.eps * np.cos(self.xk * self.z)
        return h**2, np.zeros(self.N)

    def dt(self, A, v):
        dz, Oh = self.dz, self.Oh
        hmin = np.sqrt(A.min())
        return 0.25 * min(dz / (np.abs(v).max() + 1e-9), dz**2 / (6*Oh + 1e-12),
                          dz**1.5 * np.sqrt(hmin) * 0.8, dz**2 / np.sqrt(np.sqrt(A.max())))

    def run(self, h_stop=0.02, t_save=None, project=None, t_max=60.0, dt_fixed=None):
        """project: callable(A, v) -> (A, v) applied after every step (e.g. QTT
        rank-chi projection). Returns dict with history and snapshots."""
        A, v = self.init()
        if project is not None:
            A, v = project(A, v)
        t, hist, snaps = 0.0, [], []
        save_i = 0
        nsteps = 0
        while t < t_max:
            dt = dt_fixed if dt_fixed else self.dt(A, v)
            k1 = self.rhs(A, v)
            k2 = self.rhs(A + .5*dt*k1[0], v + .5*dt*k1[1])
            k3 = self.rhs(A + .5*dt*k2[0], v + .5*dt*k2[1])
            k4 = self.rhs(A + dt*k3[0], v + dt*k3[1])
            A = A + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            v = v + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            A, v = self.filt(A), self.filt(v)
            if project is not None:
                A, v = project(A, v)
            t += dt
            nsteps += 1
            hmin = np.sqrt(max(A.min(), 0))
            if nsteps % 20 == 0:
                hist.append((t, hmin))
            if t_save is not None and save_i < len(t_save) and t >= t_save[save_i]:
                snaps.append((t, np.sqrt(np.maximum(A, 0)), v.copy())); save_i += 1
            if hmin < h_stop or not np.isfinite(hmin) or A.min() <= 0:
                break
        hist.append((t, hmin))
        return dict(t_end=t, hist=np.array(hist), snaps=snaps, A=A, v=v, steps=nsteps)
