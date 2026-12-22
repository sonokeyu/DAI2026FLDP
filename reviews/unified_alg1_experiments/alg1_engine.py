#!/usr/bin/env python3
"""
Unified Algorithm 1 Engine shared across ALL experiments (E1, E2, E3).

Strictly faithful to Algorithm 1 of the paper:
  Step 4: Ordinary cumulative MLE on all complete logs / sufficient stats in D
          (fixed pre-generated tie-breaking permutation independent of theta*).
  Step 5: Re-encode ALL stored training prefixes I_h under the NEW fit theta_hat_k,
          compute exact weighted thin QR factor R, build Clarabel lifted SOCP.
  Step 6: Single-model bonus planning in theta_hat_k, returning (pi^k, v_bar_k).
  Step 7: Self-stopping strictly via v_bar_k <= 3*eps/16 (ZERO peeking at true TV!).
  Step 8: Freeze theta_hat_k, pi^k, and deterministic SOCP dual rule (u, w).
  Step 9: Training batch ((H+1)*m_k episodes via exact Multinomial aggregation)
          -> updates BOTH D and (I_h, N_0).
  Step 10: Nested diagnostic batch (n_N episodes via exact Multinomial aggregation)
          using rho_k built from frozen SOCP duals (u, w) and cut weights p_cut
          -> updates ONLY D (never I_h or N_0).
  Step 11: Append complete logs to D.

Supports both:
  - Theorem-budget Alg. 1 (exact paper formulas via Multinomial aggregation)
  - Reduced-budget Alg. 1 (explicitly scaled batch constants for ablation/efficiency)
  - Controlled ablations: Frequent-Refit, Fixed-Batch, Planning-Only, q-Only,
    No-Nested-Cuts, 2A (weighted vs uniform cuts), 2B' (rho_new vs rho_old),
    and Uniform Random + MLE.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import time
import numpy as np

from socp_core import StageSOCPSolver, SOCPSolveStats, thin_qr_weighted


def cut_weights_vector(H: int, weighted: bool = True) -> Tuple[np.ndarray, float]:
    """
    Return (p_cut, L_H) for cuts j in {0, ..., H-1}.
    - weighted=True (2A): w = (6, 16, ..., 16, 24), L_H = 16H - 2 (H >= 2), or (10,), L_1 = 10.
    - weighted=False (uniform): p_j = 1/H, worst-case constant 24*H.
    """
    if H == 1:
        return np.array([1.0], dtype=np.float64), (10.0 if weighted else 24.0)
    if weighted:
        w = np.full(H, 16.0, dtype=np.float64)
        w[0] = 6.0
        w[H - 1] = 24.0
        L_H = float(np.sum(w))  # 16*H - 2
        return w / L_H, L_H
    else:
        return np.full(H, 1.0 / H, dtype=np.float64), float(24 * H)


def compute_theorem_budgets(
    H: int,
    A: int,
    U: int,
    Lambda_B: float,
    n_models: int,
    eps: float,
    delta: float = 0.05,
    weighted_cuts: bool = True,
    rho_new: bool = True,
    k_round: int = 1,
    budget_scale: float = 1.0,
) -> Dict[str, float]:
    """
    Compute exact paper budgets (when budget_scale=1.0) or explicitly scaled
    reduced-budget counterparts (when budget_scale < 1.0).
    """
    W = Lambda_B * math.sqrt(U)
    Y = (Lambda_B ** 2) * A * U
    beta = max(1.0, math.log(3.0 * n_models / delta))
    S = 8.0 * Y * beta

    # 2B' (rho_new = 1/(2H) sum D_h^s) => 2HW transfer, eta = eps/(32HW)
    # old rho (1/3 pi + 2/3 rho_new)  => 3HW transfer, eta = eps/(48HW)
    eta = eps / (32.0 * H * W) if rho_new else eps / (48.0 * H * W)
    _, L_H = cut_weights_vector(H, weighted=weighted_cuts)

    # Exact nested batch from proof-budgets.tex + 2A + 2B'
    # Old uniform used 3072*(H+1) = 128 * 24*(H+1); 2A uses 128 * L_H.
    n_N_theo = math.ceil(128.0 * L_H * Y * beta / (eta ** 2))

    # Exact training batch m_k from proof-budgets.tex
    E_cal = 2.0 * (H + 1) * S + 16.0 * Y * beta
    R_a_sq = max(2.0 * E_cal, ((H + 1) * W) ** 2)
    c_univ = 32.0
    m_k_theo = math.ceil(
        c_univ * (R_a_sq / ((eps / 8.0) ** 2)) * math.log(c_univ * (H + 1) * ((k_round + 1) ** 2) / delta)
    )

    if budget_scale == 1.0:
        m_k = int(m_k_theo)
        n_N = int(n_N_theo)
    else:
        m_k = max(1, int(round(m_k_theo * budget_scale)))
        n_N = max(1, int(round(n_N_theo * budget_scale)))

    return {
        "W": W,
        "Y": Y,
        "beta": beta,
        "S": S,
        "eta": eta,
        "L_H": L_H,
        "m_k": m_k,
        "n_N": n_N,
        "m_k_theo": m_k_theo,
        "n_N_theo": n_N_theo,
    }


@dataclass
class Alg1Config:
    eps: float = 0.4
    delta: float = 0.05
    max_rounds: int = 40
    max_episodes: Optional[int] = None
    # Mode switches
    theorem_budget: bool = False
    fixed_m_k: Optional[int] = None
    fixed_n_N: Optional[int] = None
    S_override: Optional[float] = None
    stop_thresh_override: Optional[float] = None
    # Ablations
    weighted_cuts: bool = True          # 2A
    rho_new: bool = True                # 2B' (no 1/3 pi component)
    q_only: bool = False                # q-only bonus ablation (still runs legitimate D_h^u)
    planning_only: bool = False         # only roll out planned policy pi^k (no diagnostics/cuts)
    no_cuts: bool = False               # execute rho_k directly without random cuts
    uniform_random: bool = False        # passive uniform random + ordinary MLE
    eval_every_round: bool = False      # record exact TV trace at every round (evaluator-only!)


@dataclass
class Alg1RunResult:
    stopped: bool
    censored: bool
    stop_round: int
    total_episodes: int
    mle_calls: int
    plan_calls: int
    socp_solves: int
    socp_cache_hits: int
    max_primal_res: float
    max_dual_gap: float
    max_hist_res: float
    wall_time: float
    final_model_idx: int
    final_v_bar: float
    final_tv: float
    final_reward_gap: Optional[float] = None
    trace: List[Dict[str, float]] = field(default_factory=list)


def run_algorithm1(env, cfg: Alg1Config, rng: np.random.Generator, tie_perm: np.ndarray) -> Alg1RunResult:
    """
    Execute unified Algorithm 1 (or a controlled ablation) on any PSREnvInterface `env`.
    Strictly isolated from true_model_idx, true_rank, hidden states, and exact_tv!
    """
    t_start = time.perf_counter()
    H = env.H
    A = env.A
    U = env.U
    Lambda_B = env.Lambda_B
    n_models = env.n_models

    W = Lambda_B * math.sqrt(U)
    Y = (Lambda_B ** 2) * A * U
    beta = max(1.0, math.log(3.0 * n_models / cfg.delta))
    S = cfg.S_override if cfg.S_override is not None else (8.0 * Y * beta)
    stop_thresh = cfg.stop_thresh_override if cfg.stop_thresh_override is not None else (3.0 * cfg.eps / 16.0)

    p_cut, _ = cut_weights_vector(H, weighted=cfg.weighted_cuts)

    # Learner state
    dataset = env.empty_dataset()
    prefix_counts = env.empty_prefix_counts()   # I_h counts per stage h=1..H
    N0 = 0                                      # root initial-core count

    socp_stats = SOCPSolveStats()
    mle_calls = 0
    plan_calls = 0
    total_episodes = 0
    stopped = False
    censored = False
    data_added_since_last_fit = False
    final_model_idx = int(tie_perm[0])
    final_v_bar = float((H + 1) * W)
    trace = []

    for k in range(1, cfg.max_rounds + 1):
        # Step 4: Ordinary cumulative MLE on ALL complete logs in D
        theta_hat = env.fit_mle(dataset, tie_perm)
        mle_calls += 1
        final_model_idx = theta_hat
        data_added_since_last_fit = False

        if cfg.uniform_random:
            # Passive baseline: no planning or SOCP; evaluate TV trace and collect uniform batch
            if cfg.fixed_m_k is not None and cfg.fixed_n_N is not None:
                batch_eps = (H + 1) * cfg.fixed_m_k + cfg.fixed_n_N
            else:
                b_info = compute_theorem_budgets(
                    H, A, U, Lambda_B, n_models, cfg.eps, cfg.delta,
                    weighted_cuts=cfg.weighted_cuts, rho_new=cfg.rho_new, k_round=k
                )
                batch_eps = (H + 1) * b_info["m_k"] + b_info["n_N"]

            if cfg.eval_every_round:
                tv_k = env.evaluate_exact_tv(theta_hat)
                trace.append({
                    "round": k,
                    "episodes": total_episodes,
                    "mle_calls": mle_calls,
                    "plan_calls": plan_calls,
                    "v_bar": float("nan"),
                    "tv": tv_k,
                })
            if cfg.max_episodes is not None and total_episodes >= cfg.max_episodes:
                censored = True
                break
            if cfg.max_episodes is not None:
                batch_eps = min(batch_eps, cfg.max_episodes - total_episodes)
                if batch_eps <= 0:
                    censored = True
                    break
            env.sample_uniform_random_batch(dataset, batch_eps, rng)
            total_episodes += batch_eps
            data_added_since_last_fit = True
            continue

        # Step 5: Re-encode ALL stored training prefixes I_h under theta_hat_k & build Clarabel SOCP
        v0 = min(W, math.sqrt(S / N0)) if N0 > 0 else W
        stage_solvers = {}
        for h in range(1, H + 1):
            feats_h, counts_h = env.reencode_training_prefixes(theta_hat, h, prefix_counts)
            R_h = thin_qr_weighted(feats_h, counts_h)
            stage_solvers[h] = StageSOCPSolver(
                d_cur=env.d_per_stage[h - 1],
                O=env.O_per_stage[h - 1],
                A=A,
                d_next=env.d_per_stage[h],
                Lambda_B=Lambda_B,
                R=R_h,
                S=S,
                q_only=cfg.q_only,
                stats=socp_stats,
            )

        # Step 6: Single-model bonus planning in theta_hat_k -> returns (pi^k, v_bar_k)
        pi_k, v_bar_k = env.plan_bonus(theta_hat, stage_solvers, v0)
        plan_calls += 1
        final_v_bar = float(v_bar_k)

        if cfg.eval_every_round:
            tv_k = env.evaluate_exact_tv(theta_hat)
            trace.append({
                "round": k,
                "episodes": total_episodes,
                "mle_calls": mle_calls,
                "plan_calls": plan_calls,
                "v_bar": float(v_bar_k),
                "tv": tv_k,
            })

        # Step 7: Self-stopping strictly via v_bar_k <= 3*eps/16 (no peeking!)
        if v_bar_k <= stop_thresh:
            stopped = True
            break

        # Check episode cap before collecting next batch
        if cfg.max_episodes is not None and total_episodes >= cfg.max_episodes:
            censored = True
            break

        # Determine round batch sizes
        if cfg.theorem_budget:
            b_info = compute_theorem_budgets(
                H, A, U, Lambda_B, n_models, cfg.eps, cfg.delta,
                weighted_cuts=cfg.weighted_cuts, rho_new=cfg.rho_new, k_round=k
            )
            m_k = b_info["m_k"]
            n_N = b_info["n_N"]
        else:
            m_k = cfg.fixed_m_k if cfg.fixed_m_k is not None else 4
            n_N = cfg.fixed_n_N if cfg.fixed_n_N is not None else 24

        # Step 8-11: Collect training batch + nested diagnostic batch
        if cfg.planning_only:
            # Ablation: spend the entire round budget rolling out pi^k directly
            round_eps = (H + 1) * m_k + n_N
            if cfg.max_episodes is not None:
                round_eps = min(round_eps, cfg.max_episodes - total_episodes)
            env.sample_planning_only_batch(dataset, prefix_counts, pi_k, round_eps, rng)
            N0 += max(1, round_eps // (H + 1))
            total_episodes += round_eps
            if round_eps > 0:
                data_added_since_last_fit = True
        else:
            # Step 9: Training batch ((H+1) * m_k episodes) -> updates D AND (I_h, N_0)
            train_eps = (H + 1) * m_k
            if cfg.max_episodes is not None and total_episodes + train_eps > cfg.max_episodes:
                rem = cfg.max_episodes - total_episodes
                m_k_eff = rem // (H + 1)
                if m_k_eff > 0:
                    env.sample_training_batch(dataset, prefix_counts, pi_k, m_k_eff, rng)
                    N0 += m_k_eff
                    total_episodes += (H + 1) * m_k_eff
                    data_added_since_last_fit = True
                censored = True
                break

            env.sample_training_batch(dataset, prefix_counts, pi_k, m_k, rng)
            N0 += m_k
            total_episodes += train_eps
            data_added_since_last_fit = True

            # Step 10: Nested diagnostic batch (n_N episodes) -> updates ONLY D
            n_N_eff = n_N
            if cfg.max_episodes is not None:
                n_N_eff = min(n_N, cfg.max_episodes - total_episodes)
            if n_N_eff > 0:
                env.sample_nested_batch(
                    dataset=dataset,
                    theta_hat=theta_hat,
                    pi_k=pi_k,
                    stage_solvers=stage_solvers,
                    n_N=n_N_eff,
                    p_cut=p_cut,
                    rho_new=cfg.rho_new,
                    no_cuts=cfg.no_cuts,
                    q_only=cfg.q_only,
                    rng=rng,
                )
                total_episodes += n_N_eff
                data_added_since_last_fit = True
    else:
        # Exhausted max_rounds without stopping
        censored = True

    # Final MLE fit for ANY method that collected data after its last MLE fit (fair full-budget evaluation!)
    if (not stopped) and data_added_since_last_fit:
        final_model_idx = env.fit_mle(dataset, tie_perm)
        mle_calls += 1
        if cfg.eval_every_round:
            tv_fin = env.evaluate_exact_tv(final_model_idx)
            trace.append({
                "round": len(trace) + 1,
                "episodes": total_episodes,
                "mle_calls": mle_calls,
                "plan_calls": plan_calls,
                "v_bar": float("nan"),
                "tv": tv_fin,
            })

    final_tv = env.evaluate_exact_tv(final_model_idx)
    final_gap = env.evaluate_reward_gap(final_model_idx) if hasattr(env, "evaluate_reward_gap") else None
    wall_time = time.perf_counter() - t_start

    return Alg1RunResult(
        stopped=stopped,
        censored=censored or (not stopped),
        stop_round=k if stopped else cfg.max_rounds,
        total_episodes=total_episodes,
        mle_calls=mle_calls,
        plan_calls=plan_calls,
        socp_solves=socp_stats.total_solves,
        socp_cache_hits=socp_stats.cache_hits,
        max_primal_res=socp_stats.max_primal_res,
        max_dual_gap=socp_stats.max_dual_gap,
        max_hist_res=socp_stats.max_hist_res,
        wall_time=wall_time,
        final_model_idx=final_model_idx,
        final_v_bar=final_v_bar,
        final_tv=final_tv,
        final_reward_gap=final_gap,
        trace=trace,
    )
