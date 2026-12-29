# Pre-registered protocol (written 2026-12-19T04:01:22Z, before any 3-D bond-dimension or timing result was seen)

Fields: phase field phi of the 3-D model-H breakup runs (single, twin, quad; 64x64x256, plus 128-grid runs),
snapshots every 1 capillary time up to and past first pinch-off.

Bond dimension: QTT with interleaved (Morton) bit order and with separated (x|y|z) order; report the smaller.
Tolerance: max pointwise error 1e-2 on phi (phi in [-1,1]) and relative Frobenius 1e-3.

Costs per time step, same grid, same field:
 (C1) dense classical spectral step: measured wall time of ModelH.step and the FFT op count ~ c N log2 N.
 (C2) classical tensor-network step: measured wall time of the bottleneck kernel (Hadamard product of two
      rank-chi QTTs followed by rounding back to chi), our implementation; also the O(n chi^3) lower bound
      of the best known rounding schemes.
 (Q)  quantum step: verified CNOT count of the MPS loader at bond chi (transpiled for small chi, fitted
      formula for large chi), times 3 (copies for a cubic term), times repetitions R.
      R = 1/delta (amplitude estimation, theoretical) with delta = 1e-3; also R = 1/delta^2 (sampling).

Rule: "the quantum version wins on a metric" if Q (gate count, AE repetitions) is below C2 AND below C1
(expressed as elementary operations) at the measured chi of at least two of the three 3-D cases.
Gate counts vs floating-point operations is not a like-for-like time comparison; this is stated with the result.
