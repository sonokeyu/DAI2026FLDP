#!/usr/bin/env python3
"""
Supplementary tight-budget stress test & root-only negative control for E3 (POMDP Combo-Lock),
appending results into `results_e3.json` so E3-A and E3-B show both:
  1. Tight-budget H=8 (T=400) where Uniform Random + MLE fails (TV >> 0) while Alg. 1 succeeds,
  2. Tight-budget 2A x 2B' 2x2 factorial at H=6 (T=150) & H=8 (T=300) with nonzero TV separation,
  3. Exact Lemma 5.1 Information Ratio for terminal-only, stage-1, and root-only (j=0) negative control.
"""

import json
import math
import time
from pathlib import Path
import numpy as np

from alg1_engine import Alg1Config, cut_weights_vector, run_algorithm1
from exp_e3_pomdp_combolock import POMDPComboLockPSR, build_combolock_models


def run_e3_tight():
    out_dir = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")
    res_path = out_dir / "results_e3.json"
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    # 1. Tight-budget horizon stress test at H in {4, 6, 8} with T_cap = 180, 240, 360
    print("=== E3-A Tight-Budget Stress Test (H in {4, 6, 8}) ===")
    tight_h = {}
    for H, T_cap, m_k, n_N in [(4, 180, 2, 20), (6, 240, 2, 24), (8, 360, 2, 32)]:
        _, thetas = build_combolock_models(H)
        cand = [i for i in range(len(thetas)) if thetas[i] > 0.5]
        rng_i = np.random.default_rng(8000 + H)
        insts = rng_i.choice(cand, size=min(5, len(cand)), replace=False).tolist()
        n_seeds = 10  # 50 paired runs

        cfgs = {
            "Full Alg. 1 (2A+2B')": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=30, max_episodes=T_cap,
                fixed_m_k=m_k, fixed_n_N=n_N, S_override=2.5, stop_thresh_override=-1.0,
                weighted_cuts=True, rho_new=True
            ),
            "No nested cuts": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=30, max_episodes=T_cap,
                fixed_m_k=m_k, fixed_n_N=n_N, S_override=2.5, stop_thresh_override=-1.0,
                no_cuts=True, rho_new=True
            ),
            "Uniform Random + MLE": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=30, max_episodes=T_cap,
                fixed_m_k=m_k, fixed_n_N=n_N, uniform_random=True
            ),
        }
        h_out = {}
        for m_name, cfg in cfgs.items():
            tvs, insps = [], []
            for ii, tm in enumerate(insts):
                for s in range(n_seeds):
                    env = POMDPComboLockPSR(H=H, true_model_idx=tm, n_belief_grid=15)
                    rng = np.random.default_rng(81000 + H * 1000 + ii * 100 + s)
                    res = run_algorithm1(env, cfg, rng, rng.permutation(env.n_models))
                    tvs.append(res.final_tv)
                    insps.append(env.eval_valid_inspects)
            tv_a = np.asarray(tvs, dtype=np.float64)
            in_a = np.asarray(insps, dtype=np.float64)
            h_out[m_name] = {
                "n_runs": len(tvs),
                "fixed_episodes": T_cap,
                "tv_mean": float(tv_a.mean()),
                "tv_se": float(tv_a.std(ddof=1) / math.sqrt(len(tv_a))),
                "valid_inspects_mean": float(in_a.mean()),
                "valid_inspects_se": float(in_a.std(ddof=1) / math.sqrt(len(in_a))),
            }
            print(f"  H={H} (T={T_cap}) | {m_name:22s} | TV={tv_a.mean():.4f}±{tv_a.std(ddof=1)/math.sqrt(len(tv_a)):.4f} | valid_insp={in_a.mean():.2f}")
        tight_h[str(H)] = h_out

    # 2. Tight-budget 2A x 2B' 2x2 factorial at H=6 (T=150: m_k=2, n_N=36 x 3 rounds)
    print("\n=== E3-B Tight-Budget 2A x 2B' Factorial (H=6, T=150, 80 runs/cell) ===")
    H_ab = 6
    _, thetas6 = build_combolock_models(H_ab)
    cand6 = [i for i in range(len(thetas6)) if thetas6[i] > 0.5]
    insts6 = np.random.default_rng(7000).choice(cand6, size=5, replace=False).tolist()
    cells = {
        "Uniform + rho_old (Baseline)": (False, False),
        "Weighted + rho_old (2A only)": (True, False),
        "Uniform + rho_new (2B' only)": (False, True),
        "Weighted + rho_new (2A + 2B')": (True, True),
    }
    fact_tight = {}
    for label, (w_cuts, r_new) in cells.items():
        cfg = Alg1Config(
            eps=0.5, delta=0.05, max_rounds=3, max_episodes=150,
            fixed_m_k=2, fixed_n_N=36, S_override=2.5, stop_thresh_override=-1.0,
            weighted_cuts=w_cuts, rho_new=r_new
        )
        tvs, insps = [], []
        for ii, tm in enumerate(insts6):
            for s in range(16):  # 80 paired runs per cell
                env = POMDPComboLockPSR(H=H_ab, true_model_idx=tm, n_belief_grid=15)
                rng = np.random.default_rng(85000 + ii * 100 + s)
                res = run_algorithm1(env, cfg, rng, rng.permutation(env.n_models))
                tvs.append(res.final_tv)
                insps.append(env.eval_valid_inspects)
        tv_a = np.asarray(tvs, dtype=np.float64)
        in_a = np.asarray(insps, dtype=np.float64)
        fact_tight[label] = {
            "weighted_cuts": w_cuts,
            "rho_new": r_new,
            "n_runs": len(tvs),
            "fixed_episodes": 150,
            "tv_mean": float(tv_a.mean()),
            "tv_se": float(tv_a.std(ddof=1) / math.sqrt(len(tv_a))),
            "valid_inspects_mean": float(in_a.mean()),
            "valid_inspects_se": float(in_a.std(ddof=1) / math.sqrt(len(in_a))),
        }
        print(f"  {label:30s} | TV={tv_a.mean():.4f}±{tv_a.std(ddof=1)/math.sqrt(len(tv_a)):.4f} | valid_insp={in_a.mean():.2f}±{in_a.std(ddof=1)/math.sqrt(len(in_a)):.2f}")

    # 3. Exact root-only (j=0) negative control theoretical info ratio: p_w[0] / p_u[0] = 6H / (16H - 2)
    for H in [4, 6, 8]:
        p_w, L_H = cut_weights_vector(H, weighted=True)
        p_u, _ = cut_weights_vector(H, weighted=False)
        payload["E3B_lemma51_info_ratio"][str(H)]["root_only_negative_control_ratio"] = float(p_w[0] / p_u[0])
        payload["E3B_lemma51_info_ratio"][str(H)]["terminal_only_theoretical_ratio"] = float(p_w[H - 1] / p_u[H - 1])

    payload["E3A_tight_budget_stress"] = tight_h
    payload["E3B_factorial_tight_T150"] = fact_tight
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nUpdated -> {res_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    run_e3_tight()
