"""Feasibility test: Carleman linearisation of the slender-jet equations.

Even (symmetric) Galerkin model on one wavelength L = 2*pi/k0:
  eta = sum_{m=0}^{M-1} a_m cos(m k0 z),  v = sum_{m=1}^{M} b_m sin(m k0 z).
Three models are compared:
  full   : slender-jet equations with the exact curvature and 1/h (reference)
  cubic  : the same with 1/h, sqrt(1+h_z^2) Taylor-expanded to cubic order (a polynomial ODE)
  carl_K : Carleman linearisation of the cubic model truncated at level K
"""
import numpy as np, json, sys, time, os
from scipy.integrate import solve_ivp
from scipy.sparse import kron, identity, csr_matrix, bmat
from scipy.sparse.linalg import expm_multiply

k0, Oh, amp = 0.7, 0.1, float(os.environ.get('AMP', 0.05))
L = 2*np.pi/k0

def make_model(M, Ng=None):
    Ng = Ng or 4*M
    z = np.arange(Ng)*L/Ng
    k = 2*np.pi*np.fft.rfftfreq(Ng, L/Ng)
    C = np.array([np.cos(m*k0*z) for m in range(M)])          # eta basis
    S = np.array([np.sin(m*k0*z) for m in range(1, M+1)])     # v basis
    wC = np.array([1.0/Ng] + [2.0/Ng]*(M-1)); wS = np.full(M, 2.0/Ng)
    def d(f, n=1):
        return np.fft.irfft(((1j*k)**n)*np.fft.rfft(f), Ng)
    def rhs(u, model):
        a, b = u[:M], u[M:]
        eta = a@C; v = b@S
        ez, ezz, vz, vzz = d(eta), d(eta, 2), d(v), d(v, 2)
        h = 1+eta
        if model == 'full':
            kap = 1/(h*np.sqrt(1+ez**2)) - ezz/(1+ez**2)**1.5
            visc = 3*Oh*(vzz + 2*ez*vz/h)
            eta_t = -v*ez - 0.5*h*vz
        else:
            kap = (1-eta+eta**2-eta**3) - 0.5*ez**2 + 0.5*eta*ez**2 - ezz + 1.5*ezz*ez**2
            visc = 3*Oh*(vzz + 2*ez*vz*(1-eta))
            eta_t = -v*ez - 0.5*h*vz
        v_t = -v*vz - d(kap) + visc
        return np.concatenate([wC*(C@eta_t), wS*(S@v_t)])
    return rhs, C, S

def neck(u, C, S, M):
    return (1+u[:M]@C).min()

def taylor_tensors(f, d):
    """Exact tensors of a cubic polynomial map f: R^d -> R^d (central differences are exact)."""
    e = np.eye(d); s = 0.1
    # fourth-order central difference: exact for a cubic map
    F1 = np.array([(8*(f(s*e[j]) - f(-s*e[j])) - (f(2*s*e[j]) - f(-2*s*e[j])))/(12*s) for j in range(d)]).T
    F2 = np.zeros((d, d, d)); F3 = np.zeros((d, d, d, d))
    f0 = f(np.zeros(d))
    # second derivatives
    for j in range(d):
        for l in range(j, d):
            pp = f(s*(e[j]+e[l])); pm = f(s*(e[j]-e[l])); mp = f(s*(-e[j]+e[l])); mm = f(-s*(e[j]+e[l]))
            H = (pp-pm-mp+mm)/(4*s*s)
            F2[:, j, l] = H/2 if j != l else H/2
            F2[:, l, j] = F2[:, j, l]
    # cubic part: g(x) = f(x) - f0 - F1 x - x^T F2 x ; g is homogeneous cubic -> polarisation
    def g(x):
        return f(x) - f0 - F1@x - np.einsum('ijk,j,k->i', F2, x, x)
    for j in range(d):
        for l in range(j, d):
            for m in range(l, d):
                # polarisation identity for symmetric trilinear form
                vals = 0
                for sj in (1, -1):
                    for sl in (1, -1):
                        for sm in (1, -1):
                            vals = vals + sj*sl*sm*g(s*(sj*e[j]+sl*e[l]+sm*e[m]))
                T = vals/(48*s**3)  # = T(e_j,e_l,e_m) for symmetric cubic form x->T(x,x,x)
                for p in set([(j,l,m),(j,m,l),(l,j,m),(l,m,j),(m,j,l),(m,l,j)]):
                    F3[(slice(None),)+p] = T
    return f0, F1, F2.reshape(d, d*d), F3.reshape(d, d**3)

def carleman_matrix(F1, F2, F3, d, K):
    I = identity(d, format='csr')
    def A(j, Fp, p):  # maps level j+p-1 ... transfer operator from level j+p-1 to level j: sum_i I x..x Fp x..x I
        out = None
        for i in range(j):
            left = identity(d**i, format='csr'); right = identity(d**(j-1-i), format='csr')
            term = kron(kron(left, csr_matrix(Fp)), right, format='csr')
            out = term if out is None else out + term
        return out
    blocks = [[None]*K for _ in range(K)]
    for j in range(1, K+1):
        blocks[j-1][j-1] = A(j, F1, 1)
        if j+1 <= K: blocks[j-1][j] = A(j, F2, 2)
        if j+2 <= K: blocks[j-1][j+1] = A(j, F3, 3)
    return bmat(blocks, format='csr')

if __name__ == '__main__':
    M = int(os.environ.get('M', 6)); Kmax = int(os.environ.get('KMAX', 4))
    T = float(os.environ.get('T', 12.0)); ts = np.linspace(0, T, 121)
    rhs, C, S = make_model(M)
    rhsF, CF, SF = make_model(32)
    u0 = np.zeros(2*M); u0[1] = -amp
    u0F = np.zeros(64); u0F[1] = -amp
    out = {'M': M, 'amp': amp, 't': ts.tolist()}
    def integ(fun, y0, CC, SS, MM):
        stop = lambda t, y: (1+y[:MM]@CC).min() - 0.02
        stop.terminal = True
        sol = solve_ivp(fun, (0, T), y0, t_eval=ts, rtol=1e-10, atol=1e-12, method='LSODA', events=stop)
        return sol
    ref = integ(lambda t, y: rhsF(y, 'full'), u0F, CF, SF, 32)
    out['ref_neck'] = [neck(y, CF, SF, 32) for y in ref.y.T]
    out['ref_tb'] = float(ref.t_events[0][0]) if len(ref.t_events[0]) else None
    gal = integ(lambda t, y: rhs(y, 'full'), u0, C, S, M); out['gal_full_neck'] = [neck(y, C, S, M) for y in gal.y.T]
    cub = integ(lambda t, y: rhs(y, 'cubic'), u0, C, S, M); out['cubic_neck'] = [neck(y, C, S, M) for y in cub.y.T]
    f = lambda x: rhs(x, 'cubic'); d = 2*M
    f0, F1, F2, F3 = taylor_tensors(f, d)
    out['f0_norm'] = float(np.abs(f0).max())
    ev = np.linalg.eigvals(F1); out['lin_eigs_max_re'] = float(ev.real.max()); out['lin_eigs_min_re'] = float(ev.real.min())
    # Liu et al. R number (needs Re(lambda_1) < 0, here it is > 0)
    out['R_liu'] = float(np.linalg.norm(F2, 2)*np.linalg.norm(u0)/abs(ev.real.max()))
    for K in range(1, Kmax+1):
        t0 = time.time()
        A = carleman_matrix(F1, F2, F3, d, K)

        ys = [u0]; y = u0
        for j in range(2, K+1):
            y = np.kron(y, u0); ys.append(y)
        Y0 = np.concatenate(ys)
        Y = expm_multiply(A, Y0, start=0, stop=T, num=len(ts), endpoint=True)
        U = Y[:, :d]
        nk = [neck(u, C, S, M) for u in U]
        out[f'carl{K}_neck'] = nk; out[f'carl{K}_dim'] = int(A.shape[0]); out[f'carl{K}_secs'] = time.time()-t0
        print('K', K, 'dim', A.shape[0], 'nnz', A.nnz, '%.1fs' % (time.time()-t0), flush=True)
    json.dump(out, open(os.environ.get('OUT', 'carleman_test.json'), 'w'))
