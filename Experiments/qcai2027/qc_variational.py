#!/usr/bin/env python3
"""Variational quantum classifier (VQC) of the QCAI 2027 experiment (plan section 19, FW2; decided with the user
2026-12-07 on the advice of Thilanka).

Question: the kernels need O(n^2) kernel values, so stage 2 was run with n <= 2,000 samples, and QJ2 measured that the
number of training samples is the largest part of the gap to the probe trained on all S1-train (0.07-0.12 AP).  A VQC
costs O(n) circuit evaluations per training iteration: can it use many more samples and close part of that gap?

FW2.1 - Model.  ``vqc_states``: the encoding of a QI2 map (QK-A: R_Y(theta_i), real product state; QK-Z: the
``zz_states`` of ``qc_kernels``, r repetitions) on the angles theta = c x of the d standardised PCA components (QI1),
then the Qiskit ``real_amplitudes`` ansatz with linear entanglement: L + 1 layers of R_Y on every qubit with a CX chain
(0 -> 1 -> ... -> d - 1) between them, d (L + 1) trainable angles.  Output: <Z> of the last qubit (``z_last``, a local
observable in the light cone of every qubit), P(crater) = sigmoid(a <Z> + b) with 2 trainable classical parameters;
the Qiskit default (parity of all qubits, ``parity``) only in the diagnostics of FW2.5.  Batched statevector simulator
in PyTorch (complex64; QK-A + real ansatz in float32), the CX chain as one permutation of the basis (``cx_chain_index``),
gradients by automatic differentiation (equal to the parameter-shift rule, selftest).  Checked against the same
circuits built in Qiskit (``qiskit_vqc_circuit``, ``Statevector``) in ``--selftest``.

FW2.2 - Training (``fit_vqc``).  ``variational.iterations`` = 300 optimiser iterations, each on the **whole** training
set (full batch, as Qiskit ``VQC(maxiter=300)``; the gradient is accumulated over chunks of rows that fit the GPU
memory budget, so it is the exact full-batch gradient), class-balanced binary cross-entropy (weights n / (2 n_class)),
initial angles uniform in [-pi, pi] (seeded), a = 1, b = 0; no early stopping, the model after the last iteration is
kept.  Optimisers: Adam (main) and, at n = 2,000 only, COBYLA (scipy, ``maxiter`` = 300 function evaluations, as
Qiskit's ``COBYLA``).  Shot noise: at evaluation every <Z> estimated from N = ``diagnostics.shots_reference`` shots
(``shot_estimate``: 2 Binomial(N, (1 + <Z>) / 2) / N - 1, as QI3.3); in training (n = 2,000 only) every expectation of
the parameter-shift rule estimated so (``param_shift_grad``), as on hardware.

FW2.3 - Regime (a), n = 2,000, d = 16 (``run_cv``): per seed the spatial 5-fold CV of QI4.2 (``spatial_folds``, PCA
refitted per fold) over encoding x L x learning rate (``variational``), c and r from the QSVC chosen by QI4.3 for the
same map and seed (``qsvc_choice``); criterion = mean fold AP of the logit, ties -> the simpler model (smaller L, QK-A
before QK-Z, smaller learning rate); refit on the whole sample, test on the 2,000 test candidates (QH5), exact and with
shots.  ``run_cobyla``, ``run_shot_training``: the chosen configuration of each seed with COBYLA / with shot-noise
gradients (same initial angles as the Adam refit).

FW2.4 - Regime (b), learning curve (``run_data``, ``run_scaling``).  ``run_data``: the vectors of all the labelled
QK-pool candidates of the variant (``qk/fw2_pool_features.npz``) and the class-balanced samples of
``variational.scaling_sizes`` drawn with the rules of QH4 (same seeds and per-stratum orders: nested with the QH4
samples and equal to them at n = 2,000, checked; ``stratum_sizes(cap=True)``: at 32k the 4-8 km band has fewer
positives than its 10 % floor, all are taken and the rest spread over the other bands) plus all the labelled candidates
(``stage1/fw2_samples.npz``; the QH4 file is unchanged).  ``run_scaling``: at every size and seed the VQC, the exact
QK-P kernel (QI2.3, SVM of QI4.1, no approximation), LIN (16 PCA components), LIN-full (full vectors, QJ2) and, since
FW2.7, the RBF of QJ1 on the same 16 PCA components (exact kernel, gamma = s x the median gamma), each with the
configuration its CV chose at n = 2,000 for the same seed (refit only); the all-candidates point for the
methods of ``variational.scaling_all_methods``.
Time and peak memory of every run; QK-P runs as long as the job allows (the n where it stops is a result).

FW2.5 - Barren plateaus (``run_barren``): variance over random angles of the gradient of the cost (mean <O> over 32
training samples) for every d, L, encoding and observable (local <Z_last>, global parity), and its decay with d.  The
training curves (loss and gradient norm per iteration, validation AP in the CV folds) are in ``stage2/fw2_curves.npz``;
``run_summary`` flags stalled runs.

FW2.6 - Device noise (``run_noise``): VQC trained exactly at d in ``variational.noise.dims`` on the n = 2,000 sample of
the first seed (configuration chosen at d = 16 for that seed), its Qiskit circuit (encoding + bound ansatz, all qubits
measured) transpiled on the fake devices of QK1 and run with their noise model (Aer density matrix, N shots) on the 100
class-balanced test candidates of QK1: AP / F1 against the exact and the shots-only evaluation.

Outputs (skill output-artefatti-parsimoniosi): ``results/fw2_runs.csv`` (one row per run), ``results/fw2_cv.csv`` (CV
table), ``<output>/stage2/fw2_test_scores.npz`` (logit / probability of every run on the test candidates),
``<output>/stage2/fw2_curves.npz`` (training curves), report ``results/fw_future_work.json`` sections FW2.3, FW2.4,
FW2.4-data, FW2.5, FW2.5-training, FW2.6; raw noisy expectations in ``<output>/noise/fw2_noise.npz``.

Commands
--------
data         FW2.4 pool vectors + scaling samples.  Reads the token caches: CPU job (run_qcai_cpu.sh), minutes.
pilot        time of one full-batch iteration per L at n = 2,000 and of the shot-noise gradient (no files): GPU, minutes.
cv           FW2.3 CV + refit at n = 2,000 (``--seeds`` to split the work): GPU job, hours; resumes.
cobyla       FW2.3 COBYLA refit at n = 2,000: GPU job.
shot-training  FW2.3 Adam with shot-noise parameter-shift gradients at n = 2,000: GPU job.
scaling      FW2.4 (``--methods``, ``--sizes``): VQC on GPU; QK-P / LIN / LIN-full / RBF (FW2.7) on CPU (or the same GPU
             job); resumes.
barren       FW2.5 gradient variance: GPU job.
noise        FW2.6: GPU (training) + CPU (Aer density matrix).
summary      report sections FW2.3, FW2.4, FW2.5-training (and FW2.7 when the RBF runs exist) from the saved runs.  Seconds.

Usage
-----
    python Experiments/qcai2027/qc_variational.py --selftest
    python Experiments/qcai2027/qc_variational.py data                       (CPU job: run_qcai_cpu.sh)
    python Experiments/qcai2027/qc_variational.py cv --device cuda           (GPU job: run_qcai_gpu.sh)
    python Experiments/qcai2027/qc_variational.py scaling --methods VQC --device cuda
"""

from __future__ import annotations

import argparse
import datetime
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_data import load_config, load_report, save_npz_atomic, save_report, written  # noqa: E402
from qc_kernels import STRATA, feature_angles, features_path, load_qk, qk_dir, reduce_features, z_signs, zz_states  # noqa: E402
from qc_probes import average_precision  # noqa: E402

RUN_COLS = ["step", "script", "run_id", "role", "variant", "map", "encoding", "optimizer", "d", "n", "seed", "c", "r",
            "s", "C", "L", "lr", "cv_ap", "cv_ap_std", "cv_f1", "test_ap", "test_f1", "test_ap_shots", "final_loss",
            "grad_norm_first", "grad_norm_last", "iterations", "support_vectors", "hw_circuits_train", "train_seconds", "seconds",
            "peak_rss_gb", "peak_gpu_gb", "timestamp"]


# ---------------------------------------------------------------------------
# Files and inputs
# ---------------------------------------------------------------------------


def fw2_paths(cfg: dict) -> dict:
    out, res = cfg["paths"]["output"], cfg["paths"]["results"]
    return {"pool": qk_dir(cfg) / "fw2_pool_features.npz", "samples": out / "stage1" / "fw2_samples.npz",
            "runs": res / "fw2_runs.csv", "cv": res / "fw2_cv.csv", "scores": out / "stage2" / "fw2_test_scores.npz",
            "curves": out / "stage2" / "fw2_curves.npz", "noise": out / "noise" / "fw2_noise.npz"}


def vcfg(cfg: dict) -> dict:
    return cfg["variational"]


def seeds_of(cfg: dict, only=None) -> list[int]:
    s = [int(v) for v in cfg["qk_samples"]["seeds"]]
    return [v for v in s if only is None or v in only]


def test_set(cfg: dict, z=None) -> tuple[np.ndarray, dict, np.ndarray]:
    """The 2,000 test candidates (QH5) of the variant: (x float32, strata, index)."""
    vid = vcfg(cfg)["variant"]
    z = np.load(features_path(cfg)) if z is None else z
    return z[f"{vid}_test_x"].astype(np.float32), {k: z[f"{vid}_test_{k}"] for k in STRATA}, z[f"{vid}_test_index"]


def load_sample(cfg: dict, n, seed: int, z=None, pool=None) -> tuple:
    """Training sample of size ``n`` (int, or "all") and seed, with the test candidates: (x_tr, strata, x_te, strata).
    n <= ``n_cv``: the QH4 sample (``load_qk``); larger: ``fw2_samples.npz`` with the vectors of ``fw2_pool_features.npz``."""
    vid = vcfg(cfg)["variant"]
    if n != "all" and int(n) <= int(vcfg(cfg)["n_cv"]):
        return load_qk(cfg, vid, int(n), seed, z)
    p = fw2_paths(cfg)
    pool = np.load(p["pool"]) if pool is None else pool
    sel = np.load(p["samples"])[f"{vid}_all" if n == "all" else f"{vid}_n{int(n)}_s{seed}"]
    pos = np.searchsorted(pool["index"], sel)
    if not np.array_equal(pool["index"][pos], sel):
        raise ValueError("sample not in fw2_pool_features.npz: run qc_variational.py data")
    x_te, i_te, _ = test_set(cfg, z)
    return pool["x"][pos].astype(np.float32), {k: pool[k][pos] for k in STRATA}, x_te, i_te


def qsvc_choice(cfg: dict, name: str, seed: int, d: int | None = None) -> dict:
    """Configuration {c, r, s, C} of the QSVC chosen by QI4.3 for map ``name``, d, n = ``n_cv``, ``seed``."""
    import pandas as pd

    from qc_experiments import config_rs, qi4_paths

    v = vcfg(cfg)
    d = int(v["d"]) if d is None else d
    r = pd.read_csv(qi4_paths(cfg)["runs"])
    row = r[(r["role"] == "chosen") & (r["map"] == name) & (r["d"] == d) & (r["n"] == int(v["n_cv"])) & (r["seed"] == seed)]
    if len(row) != 1:
        raise ValueError(f"no unique QI4.3 run for {name} d{d} n{v['n_cv']} s{seed}")
    row = row.iloc[0]
    reps, s = config_rs(row["r"], row["s"])
    return {"c": float(row["c"]), "r": reps, "s": s, "C": float(row["C"])}


def classical_choice(cfg: dict, method: str, seed: int) -> dict:
    """Configuration chosen by the CV at n = ``n_cv`` for ``seed``: {C} of LIN (QJ1, d) or LIN-full (QJ2), {C, s} of
    the RBF (QJ1, d)."""
    import pandas as pd

    from qc_experiments import stage2_paths

    v = vcfg(cfg)
    tag = "qj2" if method == "LIN-full" else "qj1"
    r = pd.read_csv(stage2_paths(cfg, tag)["runs"])
    m = (r["map"] == method) & (r["variant"] == v["variant"]) & (r["n"] == int(v["n_cv"])) & (r["seed"] == seed)
    if method != "LIN-full":
        m &= r["d"] == int(v["d"])
    if m.sum() != 1:
        raise ValueError(f"no unique {tag} run for {method} s{seed}")
    row = r.loc[m].iloc[0]
    return {"C": float(row["C"])} if method != "RBF" else {"C": float(row["C"]), "s": float(row["s"])}


# ---------------------------------------------------------------------------
# FW2.4 data - pool vectors and scaling samples
# ---------------------------------------------------------------------------


def draw_samples(strata: dict, sizes: list[int], seed: int, pf: float, floor: float) -> tuple[dict, dict]:
    """QH4 sampling of ``run_qk_samples`` (one random order per stratum from ``default_rng(seed)``, prefixes) for
    ``sizes``, with the band cap of ``stratum_sizes(cap=True)``: ({n: sorted indices}, {n: capped})."""
    from qc_stage1 import stratum_sizes

    rng = np.random.default_rng(seed)
    order = {k: rng.permutation(v) for k, v in strata.items()}
    out, capped = {}, {}
    for n in sizes:
        alloc = stratum_sizes(n, strata, pf, floor, cap=True)
        capped[n] = alloc != stratum_sizes(n, strata, pf, floor)
        if any(alloc[k] > len(order[k]) for k in order):
            raise ValueError(f"not enough candidates for n = {n}")
        out[n] = np.sort(np.concatenate([order[k][:alloc[k]] for k in order]))
    return out, capped


def run_data(cfg: dict) -> dict:
    """FW2.4 data (see the module docstring); report section FW2.4-data."""
    from qc_fusion import TokenStore
    from qc_kernels import candidate_vectors
    from qc_stage1 import load_candidates, qk_strata, stage1_dir

    v, q = vcfg(cfg), cfg["qk_samples"]
    vid, n0 = v["variant"], int(v["n_cv"])
    pf, floor = float(q["positive_fraction"]), float(q["min_band_share"])
    _, cand, idx = load_candidates(cfg, "qk_pool", vid)
    lab = cand & (idx["cls"] >= 0)
    sel = np.flatnonzero(lab)
    t0 = time.time()
    x = candidate_vectors(TokenStore(cfg), vid, idx, sel)
    p = fw2_paths(cfg)
    p["pool"].parent.mkdir(parents=True, exist_ok=True)
    np.savez(p["pool"], index=sel.astype(np.int32), x=x, **{k: idx[k][sel] for k in STRATA})
    written(p["pool"])
    print(f"FW2.4 pool {vid}: {sel.size} labelled candidates x {x.shape[1]}, {time.time() - t0:.0f} s", flush=True)
    strata = qk_strata(idx["cls"], idx["band"], idx["tercile"], lab)
    sizes = sorted({int(s) for s in q["sizes"]} | {int(s) for s in v["scaling_sizes"]})
    qh4 = np.load(stage1_dir(cfg) / "qk_samples.npz")
    qkf = np.load(features_path(cfg))
    arrays = {f"{vid}_all": sel.astype(np.int32)}
    checks = {"equal_to_qh4_up_to_n_cv": True, "nested": True, "balanced": True, "unique": True, "candidates_only": True,
              "vectors_equal_to_qk_features": True, "finite": bool(np.isfinite(x.astype(np.float32)).all())}
    comp, cap_info = {}, {}
    for seed in seeds_of(cfg):
        samples, capped = draw_samples(strata, sizes, seed, pf, floor)
        prev = None
        for n in sizes:
            s_idx = samples[n]
            if n <= n0:
                checks["equal_to_qh4_up_to_n_cv"] &= bool(np.array_equal(s_idx, qh4[f"{vid}_n{n}_s{seed}"]))
                continue
            arrays[f"{vid}_n{n}_s{seed}"] = s_idx.astype(np.int32)
            checks["balanced"] &= bool((idx["cls"][s_idx] == 1).sum() == round(n * pf))
            checks["unique"] &= bool(np.unique(s_idx).size == n)
            checks["candidates_only"] &= bool(lab[s_idx].all())
            if prev is not None:
                checks["nested"] &= bool(np.isin(prev, s_idx).all())
            prev = s_idx
            cap_info[n] = bool(capped[n])
            if seed == seeds_of(cfg)[0]:
                c, b = idx["cls"][s_idx], idx["band"][s_idx]
                comp[f"n{n}"] = {"positives_per_band_1_2_4_8_km": [int(((c == 1) & (b == k)).sum()) for k in range(3)],
                                 "negatives": int((c == 0).sum())}
        checks["nested"] &= bool(np.isin(qh4[f"{vid}_n{n0}_s{seed}"], samples[min(s for s in sizes if s > n0)]).all())
        ref = qh4[f"{vid}_n{n0}_s{seed}"]
        pos = np.searchsorted(sel, ref)
        kpos = np.searchsorted(qkf[f"{vid}_qk_index"], ref)
        checks["vectors_equal_to_qk_features"] &= bool(np.array_equal(x[pos], qkf[f"{vid}_qk_x"][kpos]))
    big = max(int(s) for s in v["scaling_sizes"])
    sets = [set(arrays[f"{vid}_n{big}_s{s}"]) for s in seeds_of(cfg)]
    overlap = np.mean([len(sets[a] & sets[b]) / big for a in range(len(sets)) for b in range(a + 1, len(sets))])
    save_npz_atomic(p["samples"], arrays)
    written(p["samples"])
    c_all = idx["cls"][sel]
    report = {"variant": vid, "pool": {"labelled_candidates": int(sel.size), "positives": int((c_all == 1).sum()),
                                       "positives_per_band_1_2_4_8_km": [int(((c_all == 1) & (idx["band"][sel] == k)).sum()) for k in range(3)],
                                       "dim": int(x.shape[1])},
              "sizes": [s for s in sizes if s > n0], "band_cap_applied": {f"n{k}": val for k, val in cap_info.items()},
              "composition_first_seed": comp, f"mean_overlap_between_seeds_n{big}": round(float(overlap), 4),
              "checks": checks,
              "note": "QH4 rules (balanced, positives per band with a 10 % floor x tercile, negatives per tercile, one order "
                      "per stratum and seed, nested prefixes); where a band has fewer positives than its floor it gives all "
                      "of them and the rest goes to the other bands (stratum_sizes cap); key <variant>_all = every labelled "
                      "QK-pool candidate (natural ratio); QH4 file unchanged"}
    print(f"FW2.4 samples: sizes {report['sizes']}, cap {cap_info}, checks {checks}", flush=True)
    save_report(cfg, "FW2.4-data", report)
    return report


# ---------------------------------------------------------------------------
# FW2.1 - Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """One VQC configuration: encoding (QK-A / QK-Z), its bandwidth c and repetitions r, layers L, learning rate."""
    encoding: str
    c: float
    r: int
    L: int
    lr: float


def cx_chain_index(d: int, device="cpu"):
    """Index i such that psi[:, i] applies CX(0, 1), CX(1, 2), ..., CX(d - 2, d - 1) (in this order) to psi
    (qubit k = bit k of the basis index, Qiskit order): the inverse permutation of the chain, CX being an involution."""
    import torch

    v = torch.arange(2 ** d, device=device)
    for k in reversed(range(d - 1)):
        v = v ^ (((v >> k) & 1) << (k + 1))
    return v


def encode(spec: Spec, th):
    """Encoded states (B, 2^d) of the angles ``th`` (B, d) float64 torch: QK-A = product of R_Y(theta_i)|0> (float32),
    QK-Z = ``zz_states`` (complex64)."""
    import torch

    if spec.encoding == "QK-A":
        c, s = torch.cos(th / 2).float(), torch.sin(th / 2).float()
        d = th.shape[1]
        psi = torch.stack((c[:, d - 1], s[:, d - 1]), 1)
        for i in range(d - 2, -1, -1):                                      # bit i below the bits of the higher qubits
            psi = torch.stack((psi * c[:, i:i + 1], psi * s[:, i:i + 1]), 2).reshape(th.shape[0], -1)
        return psi
    if spec.encoding == "QK-Z":
        return zz_states(th, spec.r, "product", dtype=torch.complex64)
    raise ValueError(spec.encoding)


def ry_all(psi, ang):
    """R_Y(ang[k]) on every qubit k of the states ``psi`` (B, 2^d)."""
    import torch

    b, n = psi.shape
    cos, sin = torch.cos(ang / 2).to(psi.dtype), torch.sin(ang / 2).to(psi.dtype)
    for k in range(ang.shape[0]):
        v = psi.view(b, n >> (k + 1), 2, 1 << k)
        a0, a1 = v[:, :, 0], v[:, :, 1]
        psi = torch.stack((cos[k] * a0 - sin[k] * a1, sin[k] * a0 + cos[k] * a1), 2).reshape(b, n)
    return psi


def vqc_states(spec: Spec, th, theta, cx):
    """States of the VQC: encoding of ``th`` then ``real_amplitudes`` with angles ``theta`` (L + 1, d), CX chain ``cx``."""
    psi = encode(spec, th)
    for layer in range(theta.shape[0]):
        psi = ry_all(psi, theta[layer])
        if layer < theta.shape[0] - 1:
            psi = psi[:, cx]
    return psi


def z_last(psi):
    """<Z> of the last qubit (the most significant bit)."""
    p = psi.abs() ** 2 if psi.is_complex() else psi ** 2
    h = p.shape[1] // 2
    return p[:, :h].sum(1) - p[:, h:].sum(1)


def parity(psi, sign):
    """<Z x ... x Z> of all qubits (``sign`` = product of the ``z_signs``, float32)."""
    p = psi.abs() ** 2 if psi.is_complex() else psi ** 2
    return p @ sign


def chunk_rows(d: int, L: int, memory_gb: float, grad: bool = True) -> int:
    """Rows per chunk so that the states kept by autograd (one per gate layer) fit ``memory_gb``."""
    ops = ((L + 1) * d + L + 6) if grad else 4
    return int(max(1, min(65536, memory_gb * 1e9 / (2 ** d * 8 * ops))))


class Model:
    """A VQC: ``spec``, angles theta (L + 1, d) and the output (a, b), torch float64 on ``device``."""

    def __init__(self, spec: Spec, d: int, seed, device: str):
        import torch

        self.spec, self.d, self.device = spec, d, device
        g = torch.Generator().manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
        self.theta = ((torch.rand((spec.L + 1, d), generator=g, dtype=torch.float64) * 2 - 1) * np.pi).to(device).requires_grad_()
        self.ab = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device).requires_grad_()
        self.cx = cx_chain_index(d, device)

    def params(self) -> np.ndarray:
        return np.concatenate([self.theta.detach().cpu().numpy().ravel(), self.ab.detach().cpu().numpy()])

    def set_params(self, x: np.ndarray) -> None:
        import torch

        with torch.no_grad():
            self.theta.copy_(torch.as_tensor(x[:-2].reshape(self.theta.shape)))
            self.ab.copy_(torch.as_tensor(x[-2:]))

    def expectations(self, th: np.ndarray, memory_gb: float, theta=None) -> np.ndarray:
        """<Z_last> of the angle rows ``th`` (no gradient), float64 numpy."""
        import torch

        theta = self.theta if theta is None else theta
        k = chunk_rows(self.d, self.spec.L, memory_gb, grad=False)
        out = []
        with torch.no_grad():
            for s in range(0, len(th), k):
                t = torch.as_tensor(th[s:s + k], dtype=torch.float64, device=self.device)
                out.append(z_last(vqc_states(self.spec, t, theta, self.cx)).double().cpu().numpy())
        return np.concatenate(out)

    def logits(self, e: np.ndarray) -> np.ndarray:
        a, b = self.ab.detach().cpu().numpy()
        return a * e + b


def class_weights(y: np.ndarray) -> np.ndarray:
    """Class-balanced weights n / (2 n_class) (1 for balanced samples)."""
    n1 = max(int(y.sum()), 1)
    n0 = max(int(y.size - y.sum()), 1)
    return np.where(y == 1, y.size / (2 * n1), y.size / (2 * n0))


def full_batch_loss(model: Model, th, y, w, memory_gb: float, backward: bool) -> float:
    """Class-balanced BCE of the whole training set (weights ``w`` summing to W), accumulated over row chunks; with
    ``backward`` the exact full-batch gradient is accumulated in the parameters."""
    import torch
    import torch.nn.functional as F

    k = chunk_rows(model.d, model.spec.L, memory_gb, grad=backward)
    total, wsum = 0.0, float(w.sum())
    for s in range(0, len(y), k):
        t = th[s:s + k]
        with torch.set_grad_enabled(backward):
            e = z_last(vqc_states(model.spec, t, model.theta, model.cx)).double()
            loss = F.binary_cross_entropy_with_logits(model.ab[0] * e + model.ab[1], y[s:s + k], weight=w[s:s + k],
                                                      reduction="sum") / wsum
            if backward:
                loss.backward()
        total += float(loss.detach())
    return total


def shot_estimate(e: np.ndarray, shots: int, rng) -> np.ndarray:
    """<Z> estimated from ``shots`` measurements: 2 Binomial(N, (1 + <Z>) / 2) / N - 1 (QI3.3)."""
    return 2 * rng.binomial(shots, np.clip((1 + e) / 2, 0, 1)) / shots - 1


def param_shift_grad(model: Model, th: np.ndarray, y: np.ndarray, w: np.ndarray, shots: int, rng,
                     memory_gb: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Shot-noise gradient as on hardware: every <Z> (the forward pass and the two shifted circuits of the
    parameter-shift rule, d<Z>/dtheta_j = (<Z>(theta + pi/2 e_j) - <Z>(theta - pi/2 e_j)) / 2) from N shots; chain rule
    through the BCE and (a, b).  Returns (loss of the noisy forward, grad theta (L + 1, d), grad (a, b))."""
    import torch

    a, b = model.ab.detach().cpu().numpy()
    e0 = shot_estimate(model.expectations(th, memory_gb), shots, rng)
    z = a * e0 + b
    p = 1 / (1 + np.exp(-z))
    wsum = w.sum()
    loss = float(np.sum(w * (np.logaddexp(0, z) - y * z)) / wsum)
    gz = w * (p - y) / wsum
    g_theta = np.zeros(model.theta.shape)
    base = model.theta.detach()
    for j in range(base.numel()):
        sh = torch.zeros_like(base).view(-1)
        sh[j] = np.pi / 2
        sh = sh.view(base.shape)
        ep = shot_estimate(model.expectations(th, memory_gb, base + sh), shots, rng)
        em = shot_estimate(model.expectations(th, memory_gb, base - sh), shots, rng)
        g_theta.flat[j] = a * np.sum(gz * (ep - em) / 2)
    return loss, g_theta, np.array([np.sum(gz * e0), np.sum(gz)])


def fit_vqc(spec: Spec, a_tr: np.ndarray, y_tr: np.ndarray, seed, cfg: dict, device: str, optimizer: str = "adam",
            shots: int | None = None, a_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> tuple:
    """FW2.2 training (see the module docstring) on the standardised components ``a_tr``.  Returns (model, curves:
    {loss (per iteration / evaluation), grad_norm (Adam), val_iter, val_ap (if ``a_val``)}, seconds)."""
    import torch

    v = vcfg(cfg)
    iters, every, mem = int(v["iterations"]), int(v["curve_every"]), float(v["memory_gb"])
    d = a_tr.shape[1]
    model = Model(spec, d, seed, device)
    th_np = feature_angles(a_tr, spec.c)
    th = torch.as_tensor(th_np, dtype=torch.float64, device=device)
    y = torch.as_tensor(y_tr, dtype=torch.float64, device=device)
    w_np = class_weights(y_tr)
    w = torch.as_tensor(w_np, dtype=torch.float64, device=device)
    th_val = None if a_val is None else feature_angles(a_val, spec.c)
    curves = {"loss": [], "grad_norm": [], "val_iter": [], "val_ap": []}
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

    def record_val(it):
        if th_val is not None and (it % every == 0 or it == iters):
            curves["val_iter"].append(it)
            curves["val_ap"].append(average_precision(model.logits(model.expectations(th_val, mem)), y_val))

    t0 = time.time()
    if optimizer == "cobyla":
        from scipy.optimize import minimize

        def fun(x):
            model.set_params(x)
            val = full_batch_loss(model, th, y, w, mem, backward=False)
            curves["loss"].append(val)
            return val

        res = minimize(fun, model.params(), method="COBYLA", options={"maxiter": iters, "rhobeg": 1.0})
        model.set_params(res.x)                                             # the optimal point, as Qiskit returns
        curves["loss"].append(float(res.fun))                               # last entry = loss at the returned point
        record_val(iters)
    else:
        opt = torch.optim.Adam([model.theta, model.ab], lr=spec.lr)
        for it in range(iters):
            record_val(it)
            opt.zero_grad()
            if shots is None:
                loss = full_batch_loss(model, th, y, w, mem, backward=True)
            else:
                loss, g_th, g_ab = param_shift_grad(model, th_np, y_tr, w_np, shots, rng, mem)
                model.theta.grad = torch.as_tensor(g_th, device=device)
                model.ab.grad = torch.as_tensor(g_ab, device=device)
            curves["loss"].append(loss)
            curves["grad_norm"].append(float(model.theta.grad.norm()))
            opt.step()
        record_val(iters)
    return model, curves, time.time() - t0


def score_test(model: Model, a_te: np.ndarray, y_te: np.ndarray, cfg: dict, seed) -> dict:
    """Test logits / probabilities, exact and with N shots per <Z> (``diagnostics.shots_reference``)."""
    mem = float(vcfg(cfg)["memory_gb"])
    e = model.expectations(feature_angles(a_te, model.spec.c), mem)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    e_sh = shot_estimate(e, int(cfg["diagnostics"]["shots_reference"]), rng)
    lg, lg_sh = model.logits(e), model.logits(e_sh)
    pr = 1 / (1 + np.exp(-lg))
    from qc_experiments import f1

    return {"logit": lg, "proba": pr, "logit_shots": lg_sh, "test_ap": average_precision(lg, y_te),
            "test_ap_shots": average_precision(lg_sh, y_te), "test_f1": f1((pr >= 0.5).astype(int), y_te)}


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def peak_memory(device: str) -> tuple[float, float | None]:
    """(peak resident memory of the process in GB, peak GPU memory in GB since the last reset)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    if device.startswith("cuda"):
        import torch

        return round(rss, 2), round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return round(rss, 2), None


def done_ids(cfg: dict) -> set:
    import pandas as pd

    p = fw2_paths(cfg)["runs"]
    return set(pd.read_csv(p)["run_id"]) if p.exists() else set()


def save_runs(cfg: dict, runs: list[dict], scores: dict, curves: dict, cv_rows: list[dict] | None = None,
              unit: str | None = None) -> None:
    """Append the runs (CSV, ``RUN_COLS``, replacing the same run ids), their test scores and curves (npz rewritten
    atomically) and the CV rows of ``unit`` (replaced)."""
    import pandas as pd

    from qc_experiments import upsert_runs

    p = fw2_paths(cfg)
    if cv_rows:
        cv = pd.DataFrame(cv_rows).assign(unit=unit)
        if p["cv"].exists():
            old = pd.read_csv(p["cv"])
            cv = pd.concat([old[old["unit"] != unit], cv], ignore_index=True)
        cv.to_csv(p["cv"], index=False, float_format="%.5g")
        written(p["cv"])
    for key, new in (("scores", scores), ("curves", curves)):
        if new:
            old = dict(np.load(p[key])) if p[key].exists() else {}
            save_npz_atomic(p[key], {**old, **new})
            written(p[key])
    df = pd.DataFrame(runs)
    for c in RUN_COLS:
        if c not in df:
            df[c] = None
    p["runs"].parent.mkdir(parents=True, exist_ok=True)
    upsert_runs(p["runs"], df[RUN_COLS])
    written(p["runs"])


def curve_arrays(prefix: str, curves: dict) -> dict:
    return {f"{prefix}__{k}": np.asarray(v, dtype=np.float32) for k, v in curves.items() if len(v)}


def hw_circuits(n: int, spec: Spec, d: int, iterations: int, optimizer: str) -> int:
    """Circuits a QPU would run to train: Adam with parameter-shift gradients n (2 P + 1) per iteration (P = d (L + 1)),
    COBYLA n per evaluation."""
    per = 1 if optimizer == "cobyla" else 2 * d * (spec.L + 1) + 1
    return int(n * per * iterations)


def vqc_run_row(cfg, rid, role, spec, optimizer, d, n, seed, met, curves, secs, t0, device, pick=None) -> dict:
    rss, gpu = peak_memory(device)
    gn = curves.get("grad_norm") or [None]
    return {"step": "FW2.4" if role == "scaling" else "FW2.3", "script": "qc_variational.py", "run_id": rid, "role": role,
            "variant": vcfg(cfg)["variant"], "map": "VQC", "encoding": spec.encoding, "optimizer": optimizer, "d": d,
            "n": n, "seed": seed, "c": spec.c, "r": spec.r, "L": spec.L, "lr": spec.lr,
            "cv_ap": (pick or {}).get("cv_ap"), "cv_ap_std": (pick or {}).get("cv_ap_std"), "cv_f1": (pick or {}).get("cv_f1"),
            "test_ap": met["test_ap"], "test_f1": met["test_f1"], "test_ap_shots": met["test_ap_shots"],
            "final_loss": curves["loss"][-1], "grad_norm_first": gn[0], "grad_norm_last": gn[-1],
            "iterations": len(curves["loss"]), "hw_circuits_train": hw_circuits(n, spec, d, len(curves["loss"]), optimizer),
            "train_seconds": round(secs, 1), "seconds": round(time.time() - t0, 1), "peak_rss_gb": rss, "peak_gpu_gb": gpu,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}


def test_identity(i_te: dict, te_index) -> dict:
    return {**{f"test_{k}": np.asarray(v) for k, v in i_te.items()}, "test_index": np.asarray(te_index)}


# ---------------------------------------------------------------------------
# FW2.3 - Regime (a): CV and refit at n = n_cv
# ---------------------------------------------------------------------------


def grid_specs(cfg: dict, seed: int) -> list[Spec]:
    """The CV grid of ``seed``: encoding (c, r of the chosen QSVC) x L x learning rate, simplest first."""
    v = vcfg(cfg)
    out = []
    for L in v["layers"]:
        for enc in v["encodings"]:
            ch = qsvc_choice(cfg, enc, seed)
            for lr in v["learning_rates"]:
                out.append(Spec(enc, ch["c"], ch["r"] if enc == "QK-Z" else 1, int(L), float(lr)))
    return out


def spec_key(s: Spec) -> str:
    return f"{s.encoding}_L{s.L}_lr{s.lr:g}"


def chosen_spec(cfg: dict, seed: int) -> tuple[Spec, dict]:
    """The configuration chosen by the CV of ``seed`` (role chosen in ``fw2_runs.csv``) and its CV metrics."""
    import pandas as pd

    r = pd.read_csv(fw2_paths(cfg)["runs"])
    row = r[(r["role"] == "chosen") & (r["seed"] == seed) & (r["n"] == int(vcfg(cfg)["n_cv"]))]
    if len(row) != 1:
        raise ValueError(f"no chosen VQC for seed {seed}: run qc_variational.py cv")
    row = row.iloc[0]
    spec = Spec(row["encoding"], float(row["c"]), int(row["r"]), int(row["L"]), float(row["lr"]))
    return spec, {k: row[k] for k in ("cv_ap", "cv_ap_std", "cv_f1")}


def run_cv(cfg: dict, device: str, seeds=None) -> None:
    """FW2.3 CV + Adam refit per seed (skipped when its chosen run exists)."""
    import pandas as pd

    from qc_experiments import f1, spatial_folds

    v = vcfg(cfg)
    d, n = int(v["d"]), int(v["n_cv"])
    z = np.load(features_path(cfg))
    for seed in seeds_of(cfg, seeds):
        rid = f"VQC_d{d}_n{n}_s{seed}"
        if rid in done_ids(cfg):
            continue
        t0 = time.time()
        x_tr, i_tr, x_te, i_te = load_qk(cfg, v["variant"], n, seed, z)
        y_tr, y_te = i_tr["cls"].astype(int), i_te["cls"].astype(int)
        specs = grid_specs(cfg, seed)
        rows, curves = [], {}
        for f, (tr, va) in enumerate(spatial_folds(y_tr, i_tr["block"], int(cfg["stage2"]["cv_folds"]), seed)):
            a_tr, a_va = reduce_features(x_tr[tr], d, x_tr[va])
            for spec in specs:
                model, cur, secs = fit_vqc(spec, a_tr, y_tr[tr], [seed, f, spec.L], cfg, device, a_val=a_va, y_val=y_tr[va])
                lg = model.logits(model.expectations(feature_angles(a_va, spec.c), float(v["memory_gb"])))
                rows.append({"variant": v["variant"], "d": d, "n": n, "seed": seed, "map": "VQC", "encoding": spec.encoding,
                             "c": spec.c, "r": spec.r, "L": spec.L, "lr": spec.lr, "fold": f,
                             "ap": average_precision(lg, y_tr[va]), "f1": f1((lg >= 0).astype(int), y_tr[va]),
                             "final_loss": cur["loss"][-1], "seconds": round(secs, 1)})
                curves.update(curve_arrays(f"cv_s{seed}_{spec_key(spec)}_f{f}", cur))
                print(f"FW2.3 s{seed} fold {f} {spec_key(spec)}: val AP {rows[-1]['ap']:.3f}, loss {cur['loss'][0]:.3f} -> "
                      f"{cur['loss'][-1]:.3f}, {secs:.0f} s", flush=True)
        cv = pd.DataFrame(rows)
        table = (cv.groupby(["encoding", "c", "r", "L", "lr"], as_index=False)
                 .agg(cv_ap=("ap", "mean"), cv_ap_std=("ap", "std"), cv_f1=("f1", "mean")))
        table["enc_rank"] = (table["encoding"] != "QK-A").astype(int)
        best = table.assign(key=-table["cv_ap"].round(9)).sort_values(["key", "L", "enc_rank", "lr"]).iloc[0]
        spec = Spec(best["encoding"], float(best["c"]), int(best["r"]), int(best["L"]), float(best["lr"]))
        a_tr, a_te = reduce_features(x_tr, d, x_te)
        model, cur, secs = fit_vqc(spec, a_tr, y_tr, [seed, 99, spec.L], cfg, device)
        met = score_test(model, a_te, y_te, cfg, [seed, 1])
        pick = {k: float(best[k]) for k in ("cv_ap", "cv_ap_std", "cv_f1")}
        run = vqc_run_row(cfg, rid, "chosen", spec, "adam", d, n, seed, met, cur, secs, t0, device, pick)
        scores = {**test_identity(i_te, z[f"{v['variant']}_test_index"]), f"{rid}__proba": met["proba"].astype(np.float32),
                  f"{rid}__margin": met["logit"].astype(np.float32), f"{rid}__margin_shots": met["logit_shots"].astype(np.float32)}
        curves.update(curve_arrays(rid, cur))
        save_runs(cfg, [run], scores, curves, cv.to_dict("records"), f"d{d}_n{n}_s{seed}")
        print(f"FW2.3 {rid}: chosen {spec_key(spec)} (c {spec.c}, r {spec.r}), CV AP {pick['cv_ap']:.3f}, test AP "
              f"{met['test_ap']:.3f} (shots {met['test_ap_shots']:.3f}), unit {time.time() - t0:.0f} s", flush=True)


def run_variant_refit(cfg: dict, device: str, role: str, seeds=None) -> None:
    """FW2.3 refits of the chosen configuration at n = n_cv with the same initial angles as the Adam refit:
    ``role`` = "cobyla" (COBYLA) or "shot_training" (Adam with shot-noise parameter-shift gradients)."""
    if role not in ("cobyla", "shot_training"):
        raise ValueError(f"unknown refit role {role!r}")
    v = vcfg(cfg)
    d, n = int(v["d"]), int(v["n_cv"])
    z = np.load(features_path(cfg))
    for seed in seeds_of(cfg, seeds):
        rid = f"VQC_d{d}_n{n}_s{seed}_{role}"
        if rid in done_ids(cfg):
            continue
        t0 = time.time()
        spec, pick = chosen_spec(cfg, seed)
        x_tr, i_tr, x_te, i_te = load_qk(cfg, v["variant"], n, seed, z)
        a_tr, a_te = reduce_features(x_tr, d, x_te)
        opt = "cobyla" if role == "cobyla" else "adam"
        shots = int(cfg["diagnostics"]["shots_reference"]) if role == "shot_training" else None
        model, cur, secs = fit_vqc(spec, a_tr, i_tr["cls"].astype(int), [seed, 99, spec.L], cfg, device, opt, shots)
        met = score_test(model, a_te, i_te["cls"].astype(int), cfg, [seed, 1])
        run = vqc_run_row(cfg, rid, role, spec, opt, d, n, seed, met, cur, secs, t0, device, pick)
        save_runs(cfg, [run], {f"{rid}__proba": met["proba"].astype(np.float32), f"{rid}__margin": met["logit"].astype(np.float32),
                               f"{rid}__margin_shots": met["logit_shots"].astype(np.float32)}, curve_arrays(rid, cur))
        print(f"FW2.3 {rid}: test AP {met['test_ap']:.3f} (shots {met['test_ap_shots']:.3f}), loss {cur['loss'][0]:.3f} -> "
              f"{cur['loss'][-1]:.3f}, {secs:.0f} s", flush=True)


# ---------------------------------------------------------------------------
# FW2.4 - Regime (b): learning curve
# ---------------------------------------------------------------------------


def scaling_units(cfg: dict, methods, sizes=None) -> list[tuple]:
    """(method, n) in the order of execution: every size ascending, the all-candidates point last."""
    v = vcfg(cfg)
    sizes = [int(s) for s in (sizes or v["scaling_sizes"])]
    units = [(m, n) for n in sorted(sizes) for m in methods]
    if v.get("scaling_all") and sizes == sorted(int(s) for s in v["scaling_sizes"]):
        units += [(m, "all") for m in methods if m in v.get("scaling_all_methods", ["VQC"])]
    return units


def run_scaling(cfg: dict, methods, device: str, sizes=None, seeds=None) -> None:
    """FW2.4 runs (see the module docstring), skipped when done; one row per (method, n, seed)."""
    from qc_experiments import classical_scores, f1, fit_svc, fitted_svc, reduce_inputs, stage2_kernels, svc_scores

    v = vcfg(cfg)
    d, vid = int(v["d"]), v["variant"]
    z = np.load(features_path(cfg))
    pool = np.load(fw2_paths(cfg)["pool"])
    te_index = z[f"{vid}_test_index"]
    for m, n in scaling_units(cfg, methods, sizes):
        for seed in seeds_of(cfg, seeds):
            dim = d if m in ("VQC", "QK-P", "LIN", "RBF") else int(pool["x"].shape[1])
            rid = f"{m}_d{dim}_n{n}_s{seed}"
            if rid in done_ids(cfg):
                continue
            t0 = time.time()
            if device.startswith("cuda"):
                import torch

                torch.cuda.reset_peak_memory_stats()
            x_tr, i_tr, x_te, i_te = load_sample(cfg, n, seed, z, pool)
            y_tr, y_te = i_tr["cls"].astype(int), i_te["cls"].astype(int)
            n_eff = int(y_tr.size)
            scores, curves = {}, {}
            if m == "VQC":
                spec, pick = chosen_spec(cfg, seed)
                a_tr, a_te = reduce_features(x_tr, d, x_te)
                model, cur, secs = fit_vqc(spec, a_tr, y_tr, [seed, 99, spec.L], cfg, device)
                met = score_test(model, a_te, y_te, cfg, [seed, 1])
                run = vqc_run_row(cfg, rid, "scaling", spec, "adam", d, n_eff, seed, met, cur, secs, t0, device, pick)
                scores = {f"{rid}__margin_shots": met["logit_shots"].astype(np.float32)}
                curves = curve_arrays(rid, cur)
                lg, pr = met["logit"], met["proba"]
            else:
                if m == "QK-P":
                    ch = qsvc_choice(cfg, "QK-P", seed)
                    a_tr, a_te = reduce_features(x_tr, d, x_te)
                    k_tr, k_te = stage2_kernels("QK-P", a_tr, a_te, ch["c"], ch["r"], ch["s"], device=device)
                    t1 = time.time()
                    model = fit_svc(k_tr, y_tr, ch["C"])
                    sc = svc_scores(model, k_te)
                    del k_tr, k_te
                    sv, conf = int(fitted_svc(model).n_support_.sum()), {"c": ch["c"], "r": ch["r"], "s": ch["s"], "C": ch["C"]}
                else:
                    conf = classical_choice(cfg, m, seed)
                    a_tr, a_te = reduce_inputs(x_tr, None if m == "LIN-full" else d, x_te,
                                               ref_dim=cfg["classical"].get("full_reference_dim"))
                    t1 = time.time()
                    sc = classical_scores(cfg, m, conf, a_tr, y_tr, a_te, seed)
                    sv = sc["support_vectors"]
                lg, pr = sc["margin"], sc["proba"]
                rss, gpu = peak_memory(device)
                run = {"step": "FW2.7" if m == "RBF" else "FW2.4", "script": "qc_variational.py", "run_id": rid, "role": "scaling", "variant": vid,
                       "map": m, "d": dim, "n": n_eff, "seed": seed, **conf, "test_ap": average_precision(pr, y_te),
                       "test_f1": f1(sc["pred"], y_te), "train_seconds": round(time.time() - t1, 1),
                       "seconds": round(time.time() - t0, 1), "peak_rss_gb": rss, "peak_gpu_gb": gpu,
                       "support_vectors": sv, "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
            scores.update({**test_identity(i_te, te_index), f"{rid}__proba": np.asarray(pr, np.float32),
                           f"{rid}__margin": np.asarray(lg, np.float32)})
            save_runs(cfg, [run], scores, curves)
            print(f"{run['step']} {rid}: test AP {run['test_ap']:.3f}, {run['seconds']:.0f} s, peak RSS {run['peak_rss_gb']} GB"
                  + (f", GPU {run['peak_gpu_gb']} GB" if run["peak_gpu_gb"] else ""), flush=True)


# ---------------------------------------------------------------------------
# FW2.5 - Barren plateaus
# ---------------------------------------------------------------------------


def run_barren(cfg: dict, device: str) -> dict:
    """FW2.5: per encoding, L, d and observable the variance over ``draws`` random angle vectors of the partial
    derivatives of the cost C = mean_i <O>_i (32 samples of the first n_cv sample), averaged over the parameters; its
    decay rate with d (slope of log2 Var vs d) per encoding, L and observable."""
    import torch

    v, b = vcfg(cfg), vcfg(cfg)["barren"]
    seed = seeds_of(cfg)[0]
    x_tr, _, _, _ = load_qk(cfg, v["variant"], int(v["n_cv"]), seed)
    rng = np.random.default_rng([seed, 5])
    rows = rng.choice(len(x_tr), int(b["samples"]), replace=False)
    out, table = {}, []
    for d in [int(x) for x in b["dims"]]:
        a = reduce_features(x_tr, d)[0][rows]
        th = torch.as_tensor(feature_angles(a, float(b["c"])), dtype=torch.float64, device=device)
        cx, sign = cx_chain_index(d, device), z_signs(d, device).prod(1).float()
        for enc in v["encodings"]:
            for L in [int(x) for x in v["layers"]]:
                t0 = time.time()
                spec = Spec(enc, float(b["c"]), 1, L, 0.0)
                k = chunk_rows(d, L, float(v["memory_gb"]) / 2)
                grads = {"local": [], "global": []}
                values = {"local": [], "global": []}
                for draw in range(int(b["draws"])):
                    g = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, d, L, draw]).generate_state(1)[0]))
                    theta = ((torch.rand((L + 1, d), generator=g, dtype=torch.float64) * 2 - 1) * np.pi).to(device).requires_grad_()
                    acc = {"local": torch.zeros_like(theta), "global": torch.zeros_like(theta)}
                    val = {"local": 0.0, "global": 0.0}
                    for s in range(0, len(th), k):
                        psi = vqc_states(spec, th[s:s + k], theta, cx)
                        obs = {"local": z_last(psi).double().sum() / len(th), "global": parity(psi, sign).double().sum() / len(th)}
                        for name, o in obs.items():
                            acc[name] += torch.autograd.grad(o, theta, retain_graph=name == "local")[0]
                            val[name] += float(o.detach())
                    for name in acc:
                        grads[name].append(acc[name].detach().cpu().numpy().ravel())
                        values[name].append(val[name])
                for name in grads:
                    gv = np.var(np.stack(grads[name]), axis=0)
                    key = f"{enc}_L{L}_{name}_d{d}"
                    out[key] = {"var_grad_mean": float(f"{gv.mean():.4g}"), "var_grad_min": float(f"{gv.min():.4g}"),
                                "var_grad_max": float(f"{gv.max():.4g}"), "var_cost": float(f"{np.var(values[name]):.4g}")}
                    table.append({"encoding": enc, "L": L, "observable": name, "d": d, "var": gv.mean()})
                print(f"FW2.5 d{d} {enc} L{L}: Var grad local {out[f'{enc}_L{L}_local_d{d}']['var_grad_mean']:.3g}, "
                      f"global {out[f'{enc}_L{L}_global_d{d}']['var_grad_mean']:.3g}, {time.time() - t0:.0f} s", flush=True)
    decay = {}
    for enc in v["encodings"]:
        for L in [int(x) for x in v["layers"]]:
            for name in ("local", "global"):
                t = [r for r in table if r["encoding"] == enc and r["L"] == L and r["observable"] == name]
                ds, vs = np.array([r["d"] for r in t]), np.array([r["var"] for r in t])
                slope = np.polyfit(ds, np.log2(np.maximum(vs, 1e-300)), 1)[0]
                decay[f"{enc}_L{L}_{name}"] = {"log2_var_slope_per_qubit": round(float(slope), 3),
                                               "var_ratio_d_last_over_d_first": float(f"{vs[-1] / vs[0]:.3g}")}
    report = {"variance": out, "decay": decay, "sample": f"{b['samples']} samples of {v['variant']}_n{v['n_cv']}_s{seed}",
              "draws": int(b["draws"]), "c": float(b["c"]), "dims": b["dims"],
              "note": "cost = mean <O> over the samples, O = Z of the last qubit (local, the VQC output) or the parity of "
                      "all qubits (global, the Qiskit VQC default); variance over uniform random angles in [-pi, pi] of every "
                      "partial derivative, mean / min / max over the parameters; slope of log2 Var vs d: about -1 = "
                      "exponential decay as 2^-d (barren plateau), near 0 = no plateau; QK-Z encoding with r = 1"}
    save_report(cfg, "FW2.5", report)
    return report


# ---------------------------------------------------------------------------
# FW2.6 - Device noise at inference
# ---------------------------------------------------------------------------


def qiskit_vqc_circuit(spec: Spec, d: int, theta: np.ndarray):
    """The VQC as a Qiskit circuit: the QI2 feature map (parameters = the d angles) followed by ``real_amplitudes``
    (linear entanglement, L reps) bound to the trained angles ``theta`` (L + 1, d)."""
    from qiskit.circuit.library import real_amplitudes

    from qc_kernels import feature_map

    fmap = feature_map(spec.encoding, d, spec.r)
    ans = real_amplitudes(d, reps=spec.L, entanglement="linear")
    ans = ans.assign_parameters(dict(zip(sorted(ans.parameters, key=lambda p: p.index), np.asarray(theta, float).ravel())))
    return fmap.compose(ans)


def counts_z_last(counts: dict, d: int, shots: int) -> float:
    """<Z> of logical qubit d - 1 (clbit d - 1 = first character of the bit string) from measurement counts."""
    one = sum(c for k, c in counts.items() if k.replace(" ", "")[0] == "1")
    return 1 - 2 * one / shots


def run_noise(cfg: dict, device: str) -> dict:
    """FW2.6 (see the module docstring); report section FW2.6, raw values in ``noise/fw2_noise.npz``."""
    from qiskit import transpile
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit_aer import AerSimulator

    from qc_experiments import f1
    from qc_noise import circuit_summary, fake_backend, qk1_data

    v, nz = vcfg(cfg), cfg["noise"]
    seed = seeds_of(cfg)[0]
    shots = int(nz["shots"])
    spec, _ = chosen_spec(cfg, seed)
    x_tr, i_tr, x_te, i_te = load_qk(cfg, v["variant"], int(v["n_cv"]), seed)
    rows = qk1_data(cfg)["te_rows"]
    y_te = i_te["cls"].astype(int)[rows]
    store, out = {}, {"configuration": {"encoding": spec.encoding, "c": spec.c, "r": spec.r, "L": spec.L, "lr": spec.lr}}
    for d in [int(x) for x in v["noise"]["dims"]]:
        t0 = time.time()
        a_tr, a_te = reduce_features(x_tr, d, x_te[rows])
        model, cur, _ = fit_vqc(spec, a_tr, i_tr["cls"].astype(int), [seed, 99, spec.L, d], cfg, device)
        th_te = feature_angles(a_te, spec.c)
        e_ex = model.expectations(th_te, float(v["memory_gb"]))
        theta = model.theta.detach().cpu().numpy()
        qc = qiskit_vqc_circuit(spec, d, theta)
        params = sorted(qc.parameters, key=lambda p: p.index)
        z_op = SparsePauliOp("Z" + "I" * (d - 1))
        e_sv = np.array([Statevector(qc.assign_parameters(dict(zip(params, t)))).expectation_value(z_op).real for t in th_te[:5]])
        rng = np.random.default_rng([seed, d, 7])
        ests = {"exact": e_ex, "shots": shot_estimate(e_ex, shots, rng)}
        res = {"train_final_loss": round(cur["loss"][-1], 4),
               "check_torch_vs_qiskit_statevector_max_abs": float(f"{np.abs(e_sv - e_ex[:5]).max():.2g}")}
        for bname in nz["backends"]:
            backend = fake_backend(bname)
            qm = qc.copy()
            qm.measure_all()
            tq = transpile(qm, backend, optimization_level=int(nz["optimization_level"]), seed_transpiler=int(cfg["seed"]))
            tparams = sorted(tq.parameters, key=lambda p: p.index)
            sim = AerSimulator.from_backend(backend, method=nz["method"], max_parallel_experiments=0)
            circs = [tq.assign_parameters(dict(zip(tparams, t))) for t in th_te]
            result = sim.run(circs, shots=shots, seed_simulator=int(cfg["seed"]) + d).result()
            ests[bname] = np.array([counts_z_last(result.get_counts(i), d, shots) for i in range(len(circs))])
            res[f"{bname}_circuit"] = circuit_summary(tq)
        ap_ex = average_precision(model.logits(e_ex), y_te)
        pred_ex = (model.logits(e_ex) >= 0).astype(int)
        for k, e in ests.items():
            lg = model.logits(e)
            pred = (lg >= 0).astype(int)
            slope = float(np.sum(e * e_ex) / max(np.sum(e_ex ** 2), 1e-12))
            res[k] = {"ap": round(average_precision(lg, y_te), 4), "f1": round(f1(pred, y_te), 4),
                      "agreement_with_exact": round(float(np.mean(pred == pred_ex)), 4),
                      "mean_abs_diff_z": float(f"{np.abs(e - e_ex).mean():.3g}"), "contraction_slope": round(slope, 4)}
            store[f"d{d}_{k}"] = e
        res["ap_exact_check"] = round(ap_ex, 4)
        res["seconds"] = round(time.time() - t0, 1)
        out[f"d{d}"] = res
        print(f"FW2.6 d{d}: AP exact {res['exact']['ap']}, shots {res['shots']['ap']}, "
              + ", ".join(f"{b} {res[b]['ap']} (slope {res[b]['contraction_slope']})" for b in nz["backends"])
              + f", {res['seconds']:.0f} s", flush=True)
    store["y"], store["rows"] = y_te, rows
    save_npz_atomic(fw2_paths(cfg)["noise"], store)
    written(fw2_paths(cfg)["noise"])
    out.update({"test": f"{len(rows)} class-balanced test candidates of QK1", "shots": shots, "backends": nz["backends"],
                "training": f"exact, {v['variant']}_n{v['n_cv']}_s{seed}, configuration chosen at d = {v['d']}",
                "note": "inference only; <Z_last> from the counts of the transpiled circuit with the device noise model "
                        "(Aer density matrix); contraction_slope = least-squares slope of noisy vs exact <Z> (1 = no "
                        "damping); agreement = same prediction (logit >= 0) as the exact model"})
    save_report(cfg, "FW2.6", out)
    return out


# ---------------------------------------------------------------------------
# Pilot and summary
# ---------------------------------------------------------------------------


def run_pilot(cfg: dict, device: str, iterations: int = 5) -> None:
    """Time of one full-batch Adam iteration per L and encoding at n = n_cv, d (no files), and of one shot-noise
    parameter-shift iteration (L = 2): to size the GPU jobs."""
    v = vcfg(cfg)
    seed = seeds_of(cfg)[0]
    x_tr, i_tr, _, _ = load_qk(cfg, v["variant"], int(v["n_cv"]), seed)
    a = reduce_features(x_tr, int(v["d"]))[0]
    y = i_tr["cls"].astype(int)
    pcfg = {**cfg, "variational": {**v, "iterations": iterations}}
    for L in v["layers"]:
        for enc in v["encodings"]:
            ch = qsvc_choice(cfg, enc, seed)
            spec = Spec(enc, ch["c"], ch["r"] if enc == "QK-Z" else 1, int(L), 0.1)
            _, cur, secs = fit_vqc(spec, a, y, [seed, 0], pcfg, device)
            print(f"pilot {spec_key(spec)}: {secs / iterations:.2f} s / iteration (n {len(y)}, d {v['d']}), "
                  f"300 iterations ~{300 * secs / iterations / 60:.1f} min; loss {cur['loss'][0]:.3f} -> {cur['loss'][-1]:.3f}",
                  flush=True)
    spec = Spec("QK-Z", 0.1, 1, 2, 0.1)
    _, _, secs = fit_vqc(spec, a, y, [seed, 0], {**pcfg, "variational": {**v, "iterations": 1}}, device,
                         shots=int(cfg["diagnostics"]["shots_reference"]))
    print(f"pilot shot-noise gradient (L 2, {2 * int(v['d']) * 3 + 1} forwards): {secs:.1f} s / iteration, "
          f"300 iterations ~{300 * secs / 3600:.1f} h", flush=True)


def paired_diff(a: dict, b: dict, y: np.ndarray, blocks: np.ndarray, n_boot: int, seed: int) -> dict:
    """Seed-averaged AP of the scores ``a`` and ``b`` ({seed: score}) and the block-bootstrap 95 % CI of the
    difference a - b (same resamples, QJ3)."""
    from qc_probes import block_bootstrap, bootstrap_ap, ci95

    common = sorted(set(a) & set(b))
    wts = block_bootstrap(blocks, n_boot, seed)
    da = np.mean([bootstrap_ap(a[s], y, wts) for s in common], 0)
    db = np.mean([bootstrap_ap(b[s], y, wts) for s in common], 0)
    diff = float(np.mean([average_precision(a[s], y) - average_precision(b[s], y) for s in common]))
    return {"seeds": len(common), "ap_diff": round(diff, 4), "ci95": ci95(da - db)}


def run_summary(cfg: dict) -> dict:
    """Report sections FW2.3 (regime a), FW2.4 (learning curve) and FW2.5-training (training-curve flags)."""
    import pandas as pd

    from qc_experiments import mean_std, qg1_on_candidates, qi4_paths, stage2_metrics, stage2_paths

    v = vcfg(cfg)
    vid, d, n0 = v["variant"], int(v["d"]), int(v["n_cv"])
    p = fw2_paths(cfg)
    runs = pd.read_csv(p["runs"])
    z = np.load(p["scores"])
    cur = np.load(p["curves"]) if p["curves"].exists() else {}
    ms = lambda s: mean_std(s, with_n=True)
    q4 = pd.read_csv(qi4_paths(cfg)["runs"])
    q4 = q4[(q4["role"] == "chosen") & (q4["d"] == d) & (q4["variant"] == vid)]
    j1 = pd.read_csv(stage2_paths(cfg, "qj1")["runs"])
    j1 = j1[(j1["variant"] == vid) & (j1["d"] == d) & j1["map"].isin(["RBF", "LIN"])]
    j2 = pd.read_csv(stage2_paths(cfg, "qj2")["runs"])
    j2 = j2[j2["variant"] == vid]
    out3 = {}
    a = runs[runs["n"] == n0]
    if len(a):
        roles = {}
        for role, g in a.groupby("role"):
            roles[role] = {"test_ap": ms(g["test_ap"]), "test_ap_shots": ms(g["test_ap_shots"]), "test_f1": ms(g["test_f1"]),
                           "final_loss": ms(g["final_loss"]), "train_seconds": ms(g["train_seconds"]),
                           "hw_circuits_train": float(f"{g['hw_circuits_train'].mean():.3g}")}
        ch = a[a["role"] == "chosen"]
        roles["chosen"].update({"cv_ap": ms(ch["cv_ap"]), "configurations": ch[["seed", "encoding", "c", "r", "L", "lr"]]
                                .to_dict("records")})
        ref = {**{f"QSVC {m}": ms(g["test_ap"]) for m, g in q4[q4["n"] == n0].groupby("map")},
               **{m: ms(g["test_ap"]) for m, g in j1[j1["n"] == n0].groupby("map")},
               "LIN-full": ms(j2[j2["n"] == n0]["test_ap"])}
        y, blocks = z["test_cls"].astype(int), z["test_block"]
        vqc = {int(r.seed): z[f"{r.run_id}__margin"].astype(np.float64) for r in ch.itertuples()}
        zq = np.load(qi4_paths(cfg)["scores"])
        zl = np.load(stage2_paths(cfg, "qj1", vid)["scores"])
        paired = {}
        for name, frame, zz in (("QK-A", q4, zq), ("QK-Z", q4, zq), ("QK-P", q4, zq), ("LIN", j1, zl)):
            g = frame[(frame["map"] == name) & (frame["n"] == n0)]
            other = {int(r.seed): zz[f"{r.run_id}__margin"].astype(np.float64) for r in g.itertuples()}
            paired[f"VQC - {name}"] = paired_diff(vqc, other, y, blocks, int(cfg["probes"]["bootstrap"]), int(cfg["seed"]))
        metrics = stage2_metrics(cfg, vid, ch, z)
        out3 = {"vqc": roles, "references_test_ap": ref, "paired_ap_difference": paired, "qi4_4_metrics": metrics,
                "note": "n = 2,000, d = 16, same QH4 samples and 2,000 test candidates as QI4.3 / QJ1 / QJ2; chosen = CV + "
                        "Adam refit; cobyla / shot_training = the same configuration and initial angles with COBYLA / "
                        "shot-noise gradients; test_ap_shots = the same model evaluated with N shots per <Z>; "
                        "paired CI = block bootstrap of the seed-averaged AP difference (QJ3)"}
        save_report(cfg, "FW2.3", out3)
    sc = runs[runs["role"] == "scaling"]
    if len(sc):
        curve = {}
        base = {"VQC": runs[(runs["role"] == "chosen") & (runs["n"] == n0)], "QK-P": q4[(q4["map"] == "QK-P") & (q4["n"] == n0)],
                "LIN": j1[(j1["map"] == "LIN") & (j1["n"] == n0)], "LIN-full": j2[j2["n"] == n0],
                "RBF": j1[(j1["map"] == "RBF") & (j1["n"] == n0)]}
        for m in [m for m in v["scaling_methods"] if m != "RBF" or (sc["map"] == "RBF").any()]:
            rows = {f"n{n0}": {"test_ap": ms(base[m]["test_ap"]), "seconds": ms(base[m]["seconds"]) if "seconds" in base[m] else None}}
            for n, g in sc[sc["map"] == m].groupby("n"):
                rows[f"n{n}"] = {"test_ap": ms(g["test_ap"]), "train_seconds": ms(g["train_seconds"]),
                                 "peak_rss_gb": float(g["peak_rss_gb"].max()),
                                 "peak_gpu_gb": None if g["peak_gpu_gb"].isna().all() else float(g["peak_gpu_gb"].max())}
            curve[m] = rows
        probe = qg1_on_candidates(cfg, vid)
        probe_ap = average_precision(probe["score"], probe["y"])
        qkp = sc[sc["map"] == "QK-P"]
        largest = int(qkp.groupby("n").size().loc[lambda s: s == len(seeds_of(cfg))].index.max()) if len(qkp) else None
        save_report(cfg, "FW2.4", {"curve": curve, "qg1_probe_ap": round(probe_ap, 4),
                                   "qk_p_largest_n_all_seeds": largest,
                                   "note": "test AP [mean, std, runs] on the 2,000 test candidates; every method with the "
                                           "configuration its CV chose at n = 2,000 for the same seed; n = 2,000 from "
                                           "FW2.3 / QI4.3 / QJ1 / QJ2; the largest n of VQC = all labelled QK-pool candidates "
                                           "(natural ratio); peak RSS = process peak (includes earlier runs of the job); "
                                           "gap to the QG1 probe = qg1_probe_ap - test AP"})
        if (sc["map"] == "RBF").any():
            fw27_summary(cfg, runs, z, q4, j1)
    if len(cur):
        flags = {}
        for r in runs[runs["map"] == "VQC"].itertuples():
            loss = cur.get(f"{r.run_id}__loss")
            gn = cur.get(f"{r.run_id}__grad_norm")
            if loss is None:
                continue
            drop = float((loss[0] - loss[-1]) / max(loss[0], 1e-12))
            flags[r.run_id] = {"loss_first": round(float(loss[0]), 4), "loss_last": round(float(loss[-1]), 4),
                               "relative_loss_drop": round(drop, 4),
                               "grad_norm_first": None if gn is None else float(f"{gn[0]:.3g}"),
                               "grad_norm_last": None if gn is None else float(f"{gn[-1]:.3g}"),
                               "stalled": bool(drop < 0.01 and (gn is None or gn[0] < 1e-3))}
        save_report(cfg, "FW2.5-training", {"runs": flags, "stalled_runs": [k for k, f in flags.items() if f["stalled"]],
                                            "note": "stalled = loss reduced by < 1 % in all the iterations and initial "
                                                    "gradient norm < 1e-3 (barren-plateau signal during training)"})
    return out3


def fw27_summary(cfg: dict, runs, z, q4, j1) -> dict:
    """FW2.7 report: at every n of the curve the test AP of QK-P, RBF and LIN (n = 2,000 from QI4.3 / QJ1, larger n
    from FW2.4 / FW2.7) and the paired differences QK-P - RBF, QK-P - LIN and RBF - LIN with the seed-averaged AP and
    the block-bootstrap 95 % CI of QJ3 (``paired_diff``); the RBF configuration (C, s) of every seed."""
    from qc_experiments import mean_std, qi4_paths, stage2_paths

    v = vcfg(cfg)
    vid, n0 = v["variant"], int(v["n_cv"])
    y, blocks = z["test_cls"].astype(int), z["test_block"]
    zq, zl = np.load(qi4_paths(cfg)["scores"]), np.load(stage2_paths(cfg, "qj1", vid)["scores"])
    for k in ("test_cls", "test_block"):                      # same test candidates, same order, in the three files
        if not (np.array_equal(zq[k], z[k]) and np.array_equal(zl[k], z[k])):
            raise ValueError(f"test candidates differ ({k})")
    sc = runs[runs["role"] == "scaling"]
    nb, sd = int(cfg["probes"]["bootstrap"]), int(cfg["seed"])
    out, configs = {}, {}
    for n in [n0] + sorted(int(n) for n in sc.loc[sc["map"] == "RBF", "n"].unique()):
        marg, ap = {}, {}
        for m in ("QK-P", "RBF", "LIN"):
            if n == n0:
                g, zz = (q4[(q4["map"] == m) & (q4["n"] == n)], zq) if m == "QK-P" else (j1[(j1["map"] == m) & (j1["n"] == n)], zl)
            else:
                g, zz = sc[(sc["map"] == m) & (sc["n"] == n)], z
            marg[m] = {int(r.seed): zz[f"{r.run_id}__margin"].astype(np.float64) for r in g.itertuples()}
            ap[m] = mean_std(g["test_ap"], with_n=True)
            if m == "RBF":
                configs[f"n{n}"] = {int(r.seed): {"C": float(r.C), "s": float(r.s)} for r in g.itertuples()}
        out[f"n{n}"] = {"test_ap": ap, **{f"{a} - {b}": paired_diff(marg[a], marg[b], y, blocks, nb, sd)
                                         for a, b in (("QK-P", "RBF"), ("QK-P", "LIN"), ("RBF", "LIN"))}}
    # check: the scaling code (sample, PCA, RBF refit) at n = 2,000 gives the test AP of the QJ1 run of the same seed
    from qc_experiments import classical_scores, reduce_inputs

    seed = seeds_of(cfg)[0]
    x_tr, i_tr, x_te, i_te = load_sample(cfg, n0, seed, np.load(features_path(cfg)), np.load(fw2_paths(cfg)["pool"]))
    a_tr, a_te = reduce_inputs(x_tr, int(v["d"]), x_te)
    pr = classical_scores(cfg, "RBF", classical_choice(cfg, "RBF", seed), a_tr, i_tr["cls"].astype(int), a_te, seed)["proba"]
    ref = float(j1[(j1["map"] == "RBF") & (j1["n"] == n0) & (j1["seed"] == seed)]["test_ap"].iloc[0])
    check = {"seed": seed, "test_ap_refit": round(average_precision(pr, i_te["cls"].astype(int)), 5), "test_ap_qj1": ref}
    check["abs_diff_below_1e-4"] = bool(abs(check["test_ap_refit"] - ref) < 1e-4)
    rbf = sc[sc["map"] == "RBF"]
    res = {"curve": out, "rbf_configuration": configs, "check_n2000_refit_vs_qj1": check,
           "rbf_cost": {f"n{n}": {"train_seconds": mean_std(g["train_seconds"]), "seconds": mean_std(g["seconds"]),
                                  "peak_rss_gb": float(g["peak_rss_gb"].max())} for n, g in rbf.groupby("n")},
           "note": "F-X, d = 16, class-balanced samples of FW2.4, 2,000 test candidates; RBF = the SVM of QJ1 on the same 16 "
                   "standardised PCA components as QK-P and LIN, exact kernel, gamma = s x the median gamma of the training "
                   "sample, C and s = its CV choice at n = 2,000 for the same seed (as every method of FW2.4); n = 2,000 "
                   "from QI4.3 / QJ1; test_ap [mean, std, runs]; difference = seed-averaged AP of a - b with the "
                   "block-bootstrap 95 % CI (QJ3)"}
    save_report(cfg, "FW2.7", res)
    return res


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------


def selftest() -> None:
    """Synthetic checks (CPU, seconds): simulator against Qiskit, gradients against the parameter-shift rule, chunked
    full-batch gradient, training on separable data, COBYLA budget, shot estimates, band cap of the sampler."""
    import torch
    from qiskit.quantum_info import SparsePauliOp, Statevector

    from qc_stage1 import qk_strata, stratum_sizes

    rng = np.random.default_rng(0)
    d, L = 4, 2
    cx = cx_chain_index(d)
    for enc, r in (("QK-A", 1), ("QK-Z", 1), ("QK-Z", 2)):
        spec = Spec(enc, 0.7, r, L, 0.1)
        th = rng.uniform(-1.5, 1.5, (3, d))
        theta = rng.uniform(-np.pi, np.pi, (L + 1, d))
        psi = vqc_states(spec, torch.as_tensor(th), torch.as_tensor(theta), cx).to(torch.complex128).numpy()
        qc = qiskit_vqc_circuit(spec, d, theta)
        params = sorted(qc.parameters, key=lambda p: p.index)
        ref = np.stack([Statevector(qc.assign_parameters(dict(zip(params, t)))).data for t in th])
        ov = np.abs(np.sum(ref.conj() * psi, 1))
        assert np.all(np.abs(ov - 1) < 1e-5), (enc, ov)
        zq = np.array([Statevector(qc.assign_parameters(dict(zip(params, t)))).expectation_value(SparsePauliOp("Z" + "I" * (d - 1))).real for t in th])
        zt = z_last(torch.as_tensor(psi)).numpy()
        assert np.abs(zq - zt).max() < 1e-5
        par = parity(torch.as_tensor(psi), z_signs(d).prod(1)).numpy()
        pq = np.array([Statevector(qc.assign_parameters(dict(zip(params, t)))).expectation_value(SparsePauliOp("Z" * d)).real for t in th])
        assert np.abs(par - pq).max() < 1e-5
    print("selftest: simulator equal to Qiskit (states, <Z_last>, parity) for QK-A, QK-Z r = 1, 2", flush=True)
    spec = Spec("QK-Z", 0.7, 1, L, 0.1)
    th = torch.as_tensor(rng.uniform(-1.5, 1.5, (5, d)))
    theta = torch.as_tensor(rng.uniform(-np.pi, np.pi, (L + 1, d))).requires_grad_()
    f = lambda t: z_last(vqc_states(spec, th, t, cx)).double().sum()
    g = torch.autograd.grad(f(theta), theta)[0].numpy()
    ps = np.zeros_like(g)
    with torch.no_grad():
        for j in range(g.size):
            e = torch.zeros(g.size, dtype=torch.float64)
            e[j] = np.pi / 2
            ps.flat[j] = (float(f(theta + e.view(g.shape))) - float(f(theta - e.view(g.shape)))) / 2
    assert np.abs(g - ps).max() < 1e-4, np.abs(g - ps).max()
    print(f"selftest: autograd gradient = parameter-shift rule (max diff {np.abs(g - ps).max():.1e})", flush=True)
    cfg = {"variational": {"iterations": 60, "curve_every": 20, "memory_gb": 1e-4}, "diagnostics": {"shots_reference": 4096}}
    n = 64
    a = rng.normal(size=(n, d))
    y = (a[:, 0] + 0.5 * a[:, 1] > 0).astype(int)
    m1 = Model(spec, d, [1], "cpu")
    m2 = Model(spec, d, [1], "cpu")
    t_th = torch.as_tensor(feature_angles(a, spec.c))
    ty, w = torch.as_tensor(y, dtype=torch.float64), torch.ones(n, dtype=torch.float64)
    full_batch_loss(m1, t_th, ty, w, 1e-4, True)                          # 1 row per chunk
    full_batch_loss(m2, t_th, ty, w, 10.0, True)                          # one chunk
    assert torch.allclose(m1.theta.grad, m2.theta.grad, atol=1e-6) and torch.allclose(m1.ab.grad, m2.ab.grad, atol=1e-6)
    print("selftest: chunked full-batch gradient = one-batch gradient", flush=True)
    spec = Spec("QK-A", 1.0, 1, 1, 0.1)
    model, cur, _ = fit_vqc(spec, a, y, [2], cfg, "cpu", a_val=a, y_val=y)
    ap = average_precision(model.logits(model.expectations(feature_angles(a, 1.0), 1.0)), y)
    assert cur["loss"][-1] < 0.8 * cur["loss"][0] and ap > 0.7, (cur["loss"][0], cur["loss"][-1], ap)
    _, cur_c, _ = fit_vqc(spec, a, y, [2], cfg, "cpu", optimizer="cobyla")
    assert len(cur_c["loss"]) <= 61 and cur_c["loss"][-1] < cur_c["loss"][0]          # <= 60 evaluations + the returned point
    assert cur_c["loss"][-1] <= min(cur_c["loss"][:-1]) + 1e-9                        # COBYLA returns its best point
    _, cur_s, _ = fit_vqc(spec, a, y, [2], {**cfg, "variational": {**cfg["variational"], "iterations": 15}}, "cpu",
                          shots=4096)
    assert cur_s["loss"][-1] < cur_s["loss"][0]
    print(f"selftest: Adam AP {ap:.3f} (loss {cur['loss'][0]:.3f} -> {cur['loss'][-1]:.3f}), COBYLA "
          f"{len(cur_c['loss']) - 1} evaluations (returned point = best), shot-noise gradients decrease the loss", flush=True)
    e = np.full(200000, 0.3)
    est = shot_estimate(e, 4096, rng)
    assert abs(est.mean() - 0.3) < 1e-3 and abs(est.std() - np.sqrt((1 - 0.09) / 4096)) < 1e-3
    cls = np.r_[np.ones(300, int), np.zeros(700, int)]
    band = np.r_[np.zeros(200, int), np.ones(80, int), np.full(20, 2), np.zeros(700, int)]
    terc = rng.integers(0, 3, 1000)
    st = qk_strata(cls, band, terc, np.ones(1000, bool))
    alloc = stratum_sizes(500, st, 0.5, 0.1, cap=True)
    per_band = [sum(alloc["pos", b, t] for t in range(3)) for b in range(3)]
    assert per_band[2] == 20 and sum(per_band) == 250 and all(alloc[k] <= len(st[k]) for k in st), per_band
    assert stratum_sizes(100, st, 0.5, 0.1, cap=True) == stratum_sizes(100, st, 0.5, 0.1)
    print(f"selftest: shot estimates unbiased; band cap {per_band} (4-8 km: all 20); no cap effect when bands suffice",
          flush=True)
    print("selftest OK")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", nargs="?", choices=["data", "pilot", "cv", "cobyla", "shot-training", "scaling", "barren",
                                                    "noise", "summary"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--sizes", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    cfg = load_config()
    if args.command == "data":
        run_data(cfg)
    elif args.command == "pilot":
        run_pilot(cfg, args.device)
    elif args.command == "cv":
        run_cv(cfg, args.device, args.seeds)
    elif args.command in ("cobyla", "shot-training"):
        run_variant_refit(cfg, args.device, args.command.replace("-", "_"), args.seeds)
    elif args.command == "scaling":
        run_scaling(cfg, args.methods or vcfg(cfg)["scaling_methods"], args.device, args.sizes, args.seeds)
    elif args.command == "barren":
        run_barren(cfg, args.device)
    elif args.command == "noise":
        run_noise(cfg, args.device)
    elif args.command == "summary":
        run_summary(cfg)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
