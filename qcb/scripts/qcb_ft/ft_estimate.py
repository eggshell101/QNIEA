"""Fault-tolerant cost of the linear readout, the 3-D evaluation and the breakup statistics.
Physical numbers from the Azure Quantum resource estimator (qsharp/qdk package, runs locally),
surface code, gate-based qubit models with 1e-3 and 1e-4 error rates."""
import os
os.environ['QSHARP_PYTHON_TELEMETRY'] = 'none'
import sys, json, time, numpy as np
from qsharp.estimator import LogicalCounts
from scipy.integrate import quad
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '..', '..', 'data'); sys.path.insert(0, H)
from theorem_check import fractions, K, KAP, km, L, response, initial_perturbation
MODELS = {'1e-3': 'qubit_gate_ns_e3', '1e-4': 'qubit_gate_ns_e4'}; KA = 18.0
def est(counts, model, budget=0.01):
    r = LogicalCounts(counts).estimate({'qubitParams': {'name': MODELS[model]}, 'errorBudget': budget}); p = r['physicalCounts']; b = p['breakdown']
    return dict(phys_qubits=p['physicalQubits'], runtime_s=p['runtime']*1e-9, d=r['logicalQubit']['codeDistance'], T=b['numTstates'], T_per_rot=b.get('numTsPerRotation'), logical_qubits=b['algorithmicLogicalQubits'])
out = {'linear': {}, 'three_d': [], 'statistics': {}}
# ---- linear readout: MLAE schedule m=0,1,2,4,..,2^(k-1), 100 shots each; A = 63 rotations; S0 on 6 qubits = 4 CCZ
R = 2**(KAP+1)-1; p = json.load(open(f'{D}/qcb_ft/theorem_check.json'))['summary']['p'][1]
for dl in [1e-2, 1e-3, 1e-4]:
    need = KA/2*np.sqrt((1-p)/p)/dl; k = 1
    while 100*(2**(k+1)+k-1) < need: k += 1
    ms = [0]+[2**j for j in range(k)]; tot = 100*sum(2*m+1 for m in ms); m = ms[-1]
    row = dict(calls_needed=need, calls=tot, deepest_calls=2*m+1)
    for mod in MODELS:
        e = est(dict(numQubits=2*KAP+1, tCount=0, rotationCount=R*(2*m+1), rotationDepth=R*(2*m+1), cczCount=4*m+1, measurementCount=4*m+1), mod)
        e['total_runtime_s'] = e['runtime_s']*tot/(2*m+1); row[mod] = e
    out['linear'][f'{dl:g}'] = row
w = fractions(initial_perturbation(256, seed=1)); f = lambda: np.sqrt(w@response(km, 10.0, 0.1)**2)
G2 = response(km, 10.0, 0.1)**2; n = 100000; t0 = time.perf_counter()
for _ in range(n): np.sqrt(w@G2)
out['linear']['classical_s_per_g'] = (time.perf_counter()-t0)/n
t0 = time.perf_counter(); [f() for _ in range(2000)]; out['linear']['classical_s_per_g_with_G'] = (time.perf_counter()-t0)/2000
# ---- 3-D: rotations = free parameters of the real staircase (a lower bound), one T state per microsecond
for r in json.load(open(f'{D}/qcb_3d/cost_rule.json')):
    P = r['params_real']; ev = 3*P*KA*np.sqrt(.999*.001)/1e-3; full = 10*P*r['M_per_circuit']*3*P
    T = lambda x: x*np.ceil(0.53*np.log2(x/0.0033)+5.3)
    out['three_d'].append(dict(case=r['case'], T_eval=T(ev), T_full=T(full), hours_eval_1MHz=T(ev)/1e6/3600, years_full_1MHz=T(full)/1e6/3.156e7, T_rate_to_match_dense=T(ev)/(0.74*r['N']/2**20)))
# ---- statistics: Pr[t_lin < T], amplitudes N(0,1), normalised to rms eps
Oh, eps = 0.1, 0.01; m = np.arange(1, K+1); km1 = 2*np.pi*m/L; out['statistics']['check'] = []
rng = np.random.default_rng(1); A = rng.normal(size=(400000, K))**2
def cdf(T):
    c = 2*eps**2*response(km1, T, Oh)**2 - 1
    s = lambda x: np.sin(0.5*np.sum(np.arctan(c*x)))/(x*np.prod((1+(c*x)**2)**0.25))
    a, e1 = quad(s, 0, 5, epsabs=1e-13, limit=400); b, e2 = quad(s, 5, np.inf, epsabs=1e-13, limit=400)
    return 0.5 + (a+b)/np.pi, (e1+e2)/np.pi
for T in [17., 18., 19., 20., 22.]:
    c = 2*eps**2*response(km1, T, Oh)**2 - 1; mc = float(np.mean(A@c > 0)); t0 = time.perf_counter(); F, er = cdf(T); dt = time.perf_counter()-t0
    out['statistics']['check'].append(dict(T=T, exact=F, quad_err=er, seconds=dt, mc=mc, z=float((mc-F)/np.sqrt(F*(1-F)/len(A)))))
X = rng.normal(size=(1000000, K)); t0 = time.perf_counter()
for _ in range(3): X = rng.normal(size=(1000000, K)); (X**2@c > 0).mean()
rate = 3e6/(time.perf_counter()-t0); out['statistics']['mc_samples_per_s_core'] = rate
# oracle, chosen in the quantum computer's favour: loading the K random 10-bit energies is free
bx, bs = 10, 16; tof = 2*(K*(bx//2)*bs + bs) + K*bx            # compute+uncompute weighted sum and comparison; reflection
out['statistics']['toffoli_per_iterate'] = tof; F = 0.5
for mod in MODELS:
    nit = 10**5; e = est(dict(numQubits=K*bx+3*bs, tCount=0, rotationCount=0, rotationDepth=0, cczCount=tof*nit, measurementCount=tof*nit), mod)
    tau = e['runtime_s']/(2*nit)                                # seconds per oracle call (an iterate holds two)
    ec = F*(1-F)/(KA*np.sqrt(F*(1-F))*tau*rate)
    out['statistics'][mod] = dict(sec_per_call=tau, phys_qubits=e['phys_qubits'], eps_cross_1core=ec, time_at_cross_h=KA*.5*tau/ec/3600, eps_cross_1000cores=ec/1000, time_at_cross_1000cores_h=KA*.5*tau/ec*1000/3600)
json.dump(out, open(f'{D}/qcb_ft/ft_estimate.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
