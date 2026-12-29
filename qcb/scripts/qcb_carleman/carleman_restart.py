"""Restarted Carleman: re-expand the full slender-jet Galerkin model about the current state
every interval tau (Taylor tensors to cubic order, by finite differences), integrate the level-K
Carleman system over the interval, read out the state, repeat. Compared with the same Galerkin
model integrated directly and with the 32-mode reference."""
import numpy as np, json, os, time
from scipy.integrate import solve_ivp
from scipy.sparse import kron, identity, csr_matrix, bmat
from scipy.sparse.linalg import expm_multiply
import carleman_test as C0

def tensors_at(f, x0, d, s=1e-2):
    e = np.eye(d); f0 = f(x0)
    F1 = np.array([(8*(f(x0+s*e[j]) - f(x0-s*e[j])) - (f(x0+2*s*e[j]) - f(x0-2*s*e[j])))/(12*s) for j in range(d)]).T
    F2 = np.zeros((d, d, d))
    for j in range(d):
        for l in range(j, d):
            H = (f(x0+s*(e[j]+e[l])) - f(x0+s*(e[j]-e[l])) - f(x0+s*(-e[j]+e[l])) + f(x0-s*(e[j]+e[l])))/(4*s*s)
            F2[:, j, l] = F2[:, l, j] = H/2
    F3 = np.zeros((d, d, d, d))
    for j in range(d):
        for l in range(j, d):
            for m in range(l, d):
                acc = 0
                for a in (1, -1):
                    for b in (1, -1):
                        for c in (1, -1):
                            acc = acc + a*b*c*f(x0+s*(a*e[j]+b*e[l]+c*e[m]))
                T = acc/(48*s**3)
                for p in {(j,l,m),(j,m,l),(l,j,m),(l,m,j),(m,j,l),(m,l,j)}:
                    F3[(slice(None),)+p] = T
    return f0, F1, F2.reshape(d, d*d), F3.reshape(d, d**3)

def fd_step(h_min):
    """Finite-difference step: well inside the distance h_min to the 1/h singularity."""
    return min(1e-2, 0.02*max(h_min, 1e-3))

def carleman_affine(f0, F1, F2, F3, d, K):
    """Levels 0..K; level 0 is the constant 1."""
    Fs = {0: f0.reshape(d, 1), 1: F1, 2: F2, 3: F3}
    dims = [1] + [d**j for j in range(1, K+1)]
    blocks = [[None]*(K+1) for _ in range(K+1)]
    for j in range(1, K+1):
        for p, Fp in Fs.items():
            src = j+p-1
            if src < 0 or src > K: continue
            out = None
            for i in range(j):
                t = kron(kron(identity(d**i, format='csr'), csr_matrix(Fp)), identity(d**(j-1-i), format='csr'), format='csr')
                out = t if out is None else out + t
            blocks[j][src] = out
    for j in range(K+1):
        if blocks[j][j] is None: blocks[j][j] = csr_matrix((dims[j], dims[j]))
    return bmat(blocks, format='csr')

if __name__ == '__main__':
    M = int(os.environ.get('M', 8)); K = int(os.environ.get('K', 2)); amp = float(os.environ.get('AMP', 0.05))
    C0.Oh = float(os.environ.get('OH', 0.1)); mode = os.environ.get('TAU', 'fixed:0.5')
    rhs, C, S = C0.make_model(M); d = 2*M
    f = lambda x: rhs(x, 'full')
    u = np.zeros(d); u[1] = -amp; t = 0.0
    neck = lambda y: (1+y[:M]@C).min()
    hist = [(t, neck(u))]; nrest = 0; t0 = time.time()
    kind, val = mode.split(':'); val = float(val)
    while neck(u) > 0.02 and t < 200 and nrest < 4000:
        tau = val if kind == 'fixed' else val*neck(u)
        f0, F1, F2, F3 = tensors_at(f, u, d, s=fd_step(neck(u)))
        A = carleman_affine(f0, F1, F2, F3, d, K)
        Y0 = [np.ones(1)]; dl = np.zeros(d); y = None
        for j in range(1, K+1):
            y = dl if j == 1 else np.kron(y, dl); Y0.append(y)
        Ys = expm_multiply(A, np.concatenate(Y0), start=0, stop=tau, num=6, endpoint=True)
        for Yi, ti in zip(Ys[1:], np.linspace(0, tau, 6)[1:]):
            hist.append((t+ti, neck(u+Yi[1:1+d])))
        u = u + Ys[-1][1:1+d]; t += tau; nrest += 1
        if not np.isfinite(u).all(): break
    # same Galerkin model, direct
    stop = lambda tt, y: neck(y) - 0.02; stop.terminal = True
    gal = solve_ivp(lambda tt, y: f(y), (0, 200), np.r_[np.zeros(1), -amp, np.zeros(d-2)], rtol=1e-10, atol=1e-12, method='LSODA', events=stop, dense_output=True)
    th = np.array([h[0] for h in hist]); nh = np.array([h[1] for h in hist])
    ok = th <= gal.t[-1]
    gn = np.array([neck(gal.sol(x)) for x in th[ok]])
    err = np.abs(nh[ok]-gn)
    i = np.where(nh <= 0.02)[0]
    tb_c = float(th[i[0]-1] + (th[i[0]]-th[i[0]-1])*(nh[i[0]-1]-0.02)/(nh[i[0]-1]-nh[i[0]])) if len(i) else None
    res = {'tb_carleman': tb_c, 'M': M, 'K': K, 'amp': amp, 'Oh': C0.Oh, 'tau': mode, 'restarts': nrest, 't_end': t, 'neck_end': float(neck(u)),
           'tb_gal': float(gal.t_events[0][0]) if len(gal.t_events[0]) else None, 'max_abs_err_neck': float(err.max()),
           'secs': time.time()-t0, 't': th.tolist(), 'neck': nh.tolist()}
    print({k: v for k, v in res.items() if k not in ('t', 'neck')}, flush=True)
    json.dump(res, open(os.environ.get('OUT', 'restart.json'), 'w'))
