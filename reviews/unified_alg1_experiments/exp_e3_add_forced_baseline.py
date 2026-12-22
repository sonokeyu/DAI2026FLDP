#!/usr/bin/env python3
"""
Add the `Random + Forced Terminal Inspection` baseline (P2) to E3-A in `results_e3.json`
using the EXACT same stratified instances, seeds, and integer-round budgets as E3-A,
and remove the deprecated truncated-trajectory analytical info ratio key.
"""

import json
import math
import time
from pathlib import Path
import numpy as np

from exp_e3_pomdp_combolock import POMDPComboLockPSR, select_stratified_instances


def run_forced_inspect_baseline():
    out_dir = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")
    res_path = out_dir / "results_e3.json"
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    specs = [
        (4, 180,  8, 20),
        (6, 228, 16, 15),
        (8, 350, 20, 10),
    ]
    print("=== Running E3-A Supplementary Baseline: Random + Forced Terminal Inspection ===")
    for H, T_tot, n_inst, n_seeds in specs:
        insts = select_stratified_instances(H, n_inst, seed=9000 + H)
        tvs, term_errs, insps = [], [], []
        for ii, tm in enumerate(insts):
            for s in range(n_seeds):
                env = POMDPComboLockPSR(H=H, true_model_idx=tm, n_belief_grid=51)
                rng = np.random.default_rng(60000 + H * 1000 + ii * 100 + s)
                tie_perm = rng.permutation(env.n_models)
                dataset = env.empty_dataset()
                for _ in range(T_tot):
                    s_true = 0
                    obs_seq = []
                    act_seq = []
                    for t in range(1, H):
                        o = env._emit_obs(s_true, rng)
                        obs_seq.append(o)
                        # Uniform random for t = 1..H-2, FORCED inspect (a=0) at t = H-1
                        a = int(rng.integers(0, 2)) if t < H - 1 else 0
                        act_seq.append(a)
                        s_true, y = env._step_true_env(s_true, t, a, rng)
                        if t == H - 1:
                            obs_seq.append(y)
                    env._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))
                final_m = env.fit_mle(dataset, tie_perm)
                tvs.append(env.evaluate_exact_tv(final_m))
                term_errs.append(env.evaluate_term_param_error(final_m))
                insps.append(env.eval_valid_inspects)

        n_tot = len(tvs)
        tv_a = np.asarray(tvs, dtype=np.float64)
        te_a = np.asarray(term_errs, dtype=np.float64)
        in_a = np.asarray(insps, dtype=np.float64)
        payload["E3A_horizon_stress"][str(H)]["Random + Forced Insp."] = {
            "n_runs": n_tot,
            "fixed_episodes": T_tot,
            "tv_mean": float(tv_a.mean()),
            "tv_se": float(tv_a.std(ddof=1) / math.sqrt(n_tot)),
            "term_err_mean": float(te_a.mean()),
            "term_err_se": float(te_a.std(ddof=1) / math.sqrt(n_tot)),
            "valid_inspects_mean": float(in_a.mean()),
            "valid_inspects_se": float(in_a.std(ddof=1) / math.sqrt(n_tot)),
            "valid_inspect_rate": float(in_a.mean() / T_tot),
            "socp_solves_mean": 0.0,
            "max_dual_gap": 0.0,
        }
        print(
            f"  H={H} (T={T_tot:3d}, n={n_tot}) | Random + Forced Insp.  | "
            f"TV={tv_a.mean():.4f}±{tv_a.std(ddof=1)/math.sqrt(n_tot):.4f} | "
            f"TermErr={te_a.mean():.4f}±{te_a.std(ddof=1)/math.sqrt(n_tot):.4f} | "
            f"ValidInsp={in_a.mean():5.2f} ({100*in_a.mean()/T_tot:4.1f}%; theory {100*(0.475**(H-2)):4.1f}%)"
        )

    # Remove deprecated truncated-trajectory analytical info ratio key
    payload.pop("E3B_lemma51_info_ratio", None)
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Updated -> {res_path} ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    run_forced_inspect_baseline()
