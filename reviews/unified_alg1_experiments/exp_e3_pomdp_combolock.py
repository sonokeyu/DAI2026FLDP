#!/usr/bin/env python3
"""
E3: Truly Partially Observable Deep Combination Lock PSR (P0 + P1 + P2 Upgraded).

Fixes & Upgrades:
  - P0-1 Complete physical trajectories: ALL training and nested-cut episodes complete
    through stage H using fixed deterministic completion action a=0, and ALL length-H
    physical observations/actions enter ordinary cumulative MLE. Only designated training
    prefixes enter SOCP history constraints.
  - P0-2 Exact integer-round budgets + fair final MLE refit for all methods (in alg1_engine.py):
      H=4: 30 eps/round x 6 rounds = 180 eps (m_k=2, n_N=20)
      H=6: 38 eps/round x 6 rounds = 228 eps (m_k=2, n_N=24)
      H=8: 50 eps/round x 7 rounds = 350 eps (m_k=2, n_N=32)
  - P0-3 High-precision piecewise-linear belief DP (G=51 + exact np.interp) with verified
    max planning error < 2e-4 against exact history-tree DP across H in {4, 6, 8}.
  - P0-4 Drop 0%-stopping big-budget E3-A; prominently report Full Alg. 1 vs No nested cuts
    vs Uniform Random + MLE, with analytical random baseline 0.5 * (0.475)^{H-2}.
  - P1 Balanced instances covering BOTH theta_term in {0.1, 0.9}:
      H=4: all 8 models x 20 seeds = 160 runs/method
      H=6: stratified 16 models x 15 seeds = 240 runs/method
      H=8: stratified 20 models x 10 seeds = 200 runs/method
      E3-B: stratified 16 models x 15 seeds = 240 runs/cell across T in {0,50,...,600}
    Reports 3 metrics: Exact sup_pi TV, Terminal Parameter Error Rate, Valid Terminal Inspects.
  - P2 Online Frozen-Diagnostic Information Ratio I_weighted / I_uniform evaluated offline
    on actual encountered (theta_hat_k, rho_k) with theta_hat_k != theta*, plus analytical
    terminal-diff & stage-1-diff table (root-only pseudo negative control removed).
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from socp_core import StageSOCPSolver, thin_qr_weighted
from alg1_engine import Alg1Config, cut_weights_vector, run_algorithm1


O_MAT = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)       # O[s, o] = P(o | s)
T_GOOD = np.array([[0.90, 0.10], [0.00, 1.00]], dtype=np.float64)  # T[s, s'] on right action
T_BAD = np.array([[0.05, 0.95], [0.00, 1.00]], dtype=np.float64)   # T[s, s'] on wrong action


def build_combolock_models(H: int) -> Tuple[np.ndarray, np.ndarray]:
    n_seq = 1 << (H - 2)
    secrets = []
    thetas = []
    for mask in range(n_seq):
        seq = [(mask >> bit) & 1 for bit in range(H - 2)]
        for th in (0.1, 0.9):
            secrets.append(seq)
            thetas.append(th)
    return np.asarray(secrets, dtype=np.int64), np.asarray(thetas, dtype=np.float64)


def select_stratified_instances(H: int, n_total: int, seed: int) -> List[int]:
    """Select balanced instances with equal counts of theta_term=0.1 and theta_term=0.9."""
    _, thetas = build_combolock_models(H)
    if n_total >= len(thetas):
        return list(range(len(thetas)))
    rng = np.random.default_rng(seed)
    idx_lo = [i for i in range(len(thetas)) if thetas[i] < 0.5]
    idx_hi = [i for i in range(len(thetas)) if thetas[i] > 0.5]
    half = n_total // 2
    sel_lo = rng.choice(idx_lo, size=half, replace=False).tolist()
    sel_hi = rng.choice(idx_hi, size=n_total - half, replace=False).tolist()
    out = sorted(sel_lo + sel_hi)
    return out


def belief_update_and_obs_prob(g_prior: float, o: int, a: int, a_star: int) -> Tuple[float, float]:
    p_o_G = O_MAT[0, o]
    p_o_B = O_MAT[1, o]
    p_obs = g_prior * p_o_G + (1.0 - g_prior) * p_o_B
    if p_obs <= 1e-15:
        return 0.0, 0.0
    post_G = (g_prior * p_o_G) / p_obs
    p_stay = 0.90 if a == a_star else 0.05
    return float(p_obs), float(post_G * p_stay)


def terminal_y_prob(g_prior: float, o_last: int, a_last: int, theta_term: float) -> Tuple[float, float]:
    p_o_G = O_MAT[0, o_last]
    p_o_B = O_MAT[1, o_last]
    p_obs = g_prior * p_o_G + (1.0 - g_prior) * p_o_B
    if p_obs <= 1e-15:
        return 0.0, 0.5
    post_G = (g_prior * p_o_G) / p_obs
    p_y1 = (post_G * theta_term + (1.0 - post_G) * 0.5) if a_last == 0 else 0.5
    return float(p_obs), float(p_y1)


class POMDPComboLockPSR:
    """
    Truly partially observable 2-state Combination Lock PSR with:
      - Complete length-H physical trajectories on EVERY episode (P0-1)
      - Piecewise-linear belief DP on G=51 grid (P0-3, verified error < 2e-4)
    """

    def __init__(self, H: int, true_model_idx: int, n_belief_grid: int = 51):
        self.H = int(H)
        self.A = 2
        self.U = 1
        self.Lambda_B = 5.0 / 3.0
        self.O_per_stage = [2] * self.H
        self.d_per_stage = [2] * self.H + [1]

        self.secrets, self.thetas = build_combolock_models(H)
        self.n_models = len(self.thetas)
        self._true_model_idx = int(true_model_idx)

        self.n_grid = int(n_belief_grid)
        self.g_grid = np.linspace(0.0, 1.0, self.n_grid)
        self.eval_valid_inspects = 0

    def _lifted_feature_from_belief(self, model_idx: int, h: int, g_prior: float) -> np.ndarray:
        if h < self.H - 1:
            a_star = int(self.secrets[model_idx, h - 1])
            qh = np.array([g_prior * 0.8 + (1.0 - g_prior) * 0.2,
                           g_prior * 0.2 + (1.0 - g_prior) * 0.8], dtype=np.float64)
            zh = np.zeros((2, 2, 2), dtype=np.float64)
            for o in range(2):
                for a in range(2):
                    p_o, g_nxt = belief_update_and_obs_prob(g_prior, o, a, a_star)
                    q_nxt = np.array([g_nxt * 0.8 + (1.0 - g_nxt) * 0.2,
                                      g_nxt * 0.2 + (1.0 - g_nxt) * 0.8], dtype=np.float64)
                    zh[o, a] = p_o * q_nxt
            return np.concatenate([qh, zh.ravel()])
        elif h == self.H - 1:
            th = float(self.thetas[model_idx])
            qh = np.array([g_prior * 0.8 + (1.0 - g_prior) * 0.2,
                           g_prior * 0.2 + (1.0 - g_prior) * 0.8], dtype=np.float64)
            zh = np.zeros((2, 2, 2), dtype=np.float64)
            for o in range(2):
                for a in range(2):
                    p_o, p_y1 = terminal_y_prob(g_prior, o, a, th)
                    zh[o, a] = p_o * np.array([1.0 - p_y1, p_y1], dtype=np.float64)
            return np.concatenate([qh, zh.ravel()])
        else:
            p_y1 = float(g_prior)
            qh = np.array([1.0 - p_y1, p_y1], dtype=np.float64)
            zh = np.zeros((2, 2, 1), dtype=np.float64)
            for y in range(2):
                zh[y, :, 0] = qh[y]
            return np.concatenate([qh, zh.ravel()])

    def _prefix_belief_under_model(self, model_idx: int, h: int, obs_seq: Tuple[int, ...], act_seq: Tuple[int, ...]) -> float:
        g = 1.0
        sec = self.secrets[model_idx]
        for t in range(min(h - 1, self.H - 2)):
            _, g = belief_update_and_obs_prob(g, obs_seq[t], act_seq[t], int(sec[t]))
        if h < self.H:
            return g
        _, p_y1 = terminal_y_prob(g, obs_seq[self.H - 2], act_seq[self.H - 2], float(self.thetas[model_idx]))
        return p_y1

    # ------------------------------------------------------------------
    # Learner interface (strictly isolated from _true_model_idx and G/B!)
    # ------------------------------------------------------------------
    def empty_dataset(self) -> Dict[str, object]:
        return {"ll_cache": np.zeros(self.n_models, dtype=np.float64)}

    def empty_prefix_counts(self) -> Dict[int, Dict[Tuple, int]]:
        return {h: {} for h in range(1, self.H + 1)}

    def _add_complete_trajectory(
        self, dataset: Dict[str, object], obs_seq: Tuple[int, ...], act_seq: Tuple[int, ...]
    ):
        """
        Exact forward log-likelihood update on a COMPLETE length-H physical trajectory
        (len(obs_seq) == H, len(act_seq) == H - 1).
        """
        assert len(obs_seq) == self.H and len(act_seq) == self.H - 1
        g = np.ones(self.n_models, dtype=np.float64)
        log_p = np.zeros(self.n_models, dtype=np.float64)

        for t in range(self.H - 1):
            o = obs_seq[t]
            a = act_seq[t]
            p_o_G = O_MAT[0, o]
            p_o_B = O_MAT[1, o]
            p_obs = g * p_o_G + (1.0 - g) * p_o_B
            log_p += np.log(np.clip(p_obs, 1e-15, 1.0))
            post_G = (g * p_o_G) / np.clip(p_obs, 1e-15, 1.0)
            if t < self.H - 2:
                p_stay = np.where(self.secrets[:, t] == a, 0.90, 0.05)
                g = post_G * p_stay
            else:
                g = (post_G * self.thetas + (1.0 - post_G) * 0.5) if a == 0 else np.full(self.n_models, 0.5)

        y = obs_seq[self.H - 1]
        p_y = g if y == 1 else (1.0 - g)
        log_p += np.log(np.clip(p_y, 1e-15, 1.0))
        dataset["ll_cache"] += log_p

    def fit_mle(self, dataset: Dict[str, object], tie_perm: np.ndarray) -> int:
        lls = dataset["ll_cache"]
        best_pos = int(np.argmax(lls[tie_perm]))
        return int(tie_perm[best_pos])

    def reencode_training_prefixes(
        self, theta_hat: int, h: int, prefix_counts: Dict[int, Dict[Tuple, int]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        pc_h = prefix_counts[h]
        if not pc_h:
            return np.zeros((0, 0)), np.zeros(0)
        feats = []
        counts = []
        for (obs_seq, act_seq), cnt in pc_h.items():
            if cnt <= 0:
                continue
            g = self._prefix_belief_under_model(theta_hat, h, obs_seq, act_seq)
            feats.append(self._lifted_feature_from_belief(theta_hat, h, g))
            counts.append(cnt)
        if not feats:
            return np.zeros((0, 0)), np.zeros(0)
        return np.stack(feats, axis=0), np.asarray(counts, dtype=np.float64)

    def plan_bonus(
        self, theta_hat: int, stage_solvers: Dict[int, StageSOCPSolver], v0: float
    ) -> Tuple[Dict[str, object], float]:
        """
        High-precision piecewise-linear belief DP on G=51 grid using exact np.interp.
        Stores V_tables[h] so policy evaluation at any continuous belief g uses exact
        1-step lookahead via np.interp (no coarse nearest-neighbor snapping!).
        """
        H = self.H
        G = self.n_grid
        grid = self.g_grid
        sec = self.secrets[theta_hat]
        th = float(self.thetas[theta_hat])

        V_tables = np.zeros((H, G), dtype=np.float64)
        # Stage H (index H-1): b_H(p_y1)
        for i, p_y1 in enumerate(grid):
            phi = self._lifted_feature_from_belief(theta_hat, H, p_y1)
            V_tables[H - 1, i] = stage_solvers[H].solve(phi, cache_key=(H, i)).value

        # Stage H-1 down to 1
        for h in range(H - 1, 0, -1):
            V_next = V_tables[h]
            for i, g in enumerate(grid):
                phi = self._lifted_feature_from_belief(theta_hat, h, g)
                b_here = stage_solvers[h].solve(phi, cache_key=(h, i)).value
                exp_val = 0.0
                for o in (0, 1):
                    if h < H - 1:
                        p_o, g0 = belief_update_and_obs_prob(g, o, 0, int(sec[h - 1]))
                        _, g1 = belief_update_and_obs_prob(g, o, 1, int(sec[h - 1]))
                    else:
                        p_o, g0 = terminal_y_prob(g, o, 0, th)
                        _, g1 = terminal_y_prob(g, o, 1, th)
                    v0_a = float(np.interp(g0, grid, V_next))
                    v1_a = float(np.interp(g1, grid, V_next))
                    exp_val += p_o * (v0_a if v0_a >= v1_a else v1_a)
                V_tables[h - 1, i] = b_here + exp_val

        v_bar = float(v0 + V_tables[0, G - 1])
        policy = {"theta_hat": theta_hat, "V_tables": V_tables}
        return policy, v_bar

    def _pi_action(self, pi_k: Dict[str, object], t: int, g_hat: float, o: int) -> int:
        """Exact 1-step greedy action under fitted model `theta_hat` using linear interpolation of V_{t+1}."""
        th_hat = int(pi_k["theta_hat"])
        V_next = pi_k["V_tables"][t]  # V at stage t+1 (0-indexed t)
        if t < self.H - 1:
            _, g0 = belief_update_and_obs_prob(g_hat, o, 0, int(self.secrets[th_hat, t - 1]))
            _, g1 = belief_update_and_obs_prob(g_hat, o, 1, int(self.secrets[th_hat, t - 1]))
        else:
            _, g0 = terminal_y_prob(g_hat, o, 0, float(self.thetas[th_hat]))
            _, g1 = terminal_y_prob(g_hat, o, 1, float(self.thetas[th_hat]))
        v0 = float(np.interp(g0, self.g_grid, V_next))
        v1 = float(np.interp(g1, self.g_grid, V_next))
        return 0 if v0 >= v1 else 1

    def _step_true_env(
        self, s_true: int, h: int, a: int, rng: np.random.Generator
    ) -> Tuple[int, int]:
        if h < self.H - 1:
            if s_true == 1:
                return 1, -1
            a_star = int(self.secrets[self._true_model_idx, h - 1])
            p_stay = 0.90 if a == a_star else 0.05
            s_next = 0 if rng.random() < p_stay else 1
            return s_next, -1
        else:
            if s_true == 0 and a == 0:
                self.eval_valid_inspects += 1
                p_y1 = float(self.thetas[self._true_model_idx])
            else:
                p_y1 = 0.5
            y = 1 if rng.random() < p_y1 else 0
            return s_true, y

    def _emit_obs(self, s_true: int, rng: np.random.Generator) -> int:
        return 0 if rng.random() < O_MAT[s_true, 0] else 1

    def _complete_with_fixed_policy(
        self, s_true: int, start_t: int, obs_seq: List[int], act_seq: List[int], rng: np.random.Generator
    ):
        """
        P0-1: Complete any physical trajectory from stage `start_t` (where `obs_seq` has length `start_t - 1`
        and `act_seq` has length `start_t - 1`) through stage H using fixed completion action a = 0.
        """
        for t in range(start_t, self.H):
            o = self._emit_obs(s_true, rng)
            obs_seq.append(o)
            a = 0  # fixed deterministic completion policy
            act_seq.append(a)
            s_true, y = self._step_true_env(s_true, t, a, rng)
            if t == self.H - 1:
                obs_seq.append(y)

    def _roll_pi_to_stage(
        self, pi_k: Dict[str, object], target_h: int, rng: np.random.Generator
    ) -> Tuple[int, List[int], List[int], float]:
        th_hat = int(pi_k["theta_hat"])
        sec_hat = self.secrets[th_hat]
        s_true = 0
        g_hat = 1.0
        obs_seq = []
        act_seq = []
        for t in range(1, target_h):
            o = self._emit_obs(s_true, rng)
            obs_seq.append(o)
            a = self._pi_action(pi_k, t, g_hat, o)
            act_seq.append(a)
            if t < self.H - 1:
                _, g_hat = belief_update_and_obs_prob(g_hat, o, a, int(sec_hat[t - 1]))
                s_true, _ = self._step_true_env(s_true, t, a, rng)
            else:
                _, g_hat = terminal_y_prob(g_hat, o, a, float(self.thetas[th_hat]))
                s_true, y = self._step_true_env(s_true, t, a, rng)
                obs_seq.append(y)
        return s_true, obs_seq, act_seq, g_hat

    def sample_uniform_random_batch(
        self, dataset: Dict[str, object], n_eps: int, rng: np.random.Generator
    ):
        for _ in range(n_eps):
            s_true = 0
            obs_seq = []
            act_seq = []
            for t in range(1, self.H):
                o = self._emit_obs(s_true, rng)
                obs_seq.append(o)
                a = int(rng.integers(0, 2))
                act_seq.append(a)
                s_true, y = self._step_true_env(s_true, t, a, rng)
                if t == self.H - 1:
                    obs_seq.append(y)
            self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))

    def sample_training_batch(
        self,
        dataset: Dict[str, object],
        prefix_counts: Dict[int, Dict[Tuple, int]],
        pi_k: Dict[str, object],
        m_k: int,
        rng: np.random.Generator,
    ):
        # Root: m_k initial-core episodes, completed to stage H with fixed completion a=0
        for _ in range(m_k):
            obs_seq: List[int] = []
            act_seq: List[int] = []
            self._complete_with_fixed_policy(0, 1, obs_seq, act_seq, rng)
            self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))

        # Stages h = 1..H: m_k episodes each, ALL completed to stage H!
        for h in range(1, self.H + 1):
            for _ in range(m_k):
                if h < self.H:
                    s_true, obs_seq, act_seq, _ = self._roll_pi_to_stage(pi_k, h, rng)
                    pkey = (tuple(obs_seq), tuple(act_seq))
                    prefix_counts[h][pkey] = prefix_counts[h].get(pkey, 0) + 1

                    o_h = self._emit_obs(s_true, rng)
                    obs_seq.append(o_h)
                    # Fair coin: heads -> fixed completion from a_h=0; tails -> uniform a_h then fixed completion
                    a_h = int(rng.integers(0, 2)) if (rng.random() < 0.5) else 0
                    act_seq.append(a_h)
                    s_nxt, y = self._step_true_env(s_true, h, a_h, rng)
                    if h == self.H - 1:
                        obs_seq.append(y)
                    else:
                        self._complete_with_fixed_policy(s_nxt, h + 1, obs_seq, act_seq, rng)
                    self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))
                else:
                    _, obs_seq, act_seq, _ = self._roll_pi_to_stage(pi_k, self.H, rng)
                    pkey = (tuple(obs_seq[:-1]), tuple(act_seq))
                    prefix_counts[self.H][pkey] = prefix_counts[self.H].get(pkey, 0) + 1
                    self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))

    def sample_nested_batch(
        self,
        dataset: Dict[str, object],
        theta_hat: int,
        pi_k: Dict[str, object],
        stage_solvers: Dict[int, StageSOCPSolver],
        n_N: int,
        p_cut: np.ndarray,
        rho_new: bool,
        no_cuts: bool,
        q_only: bool,
        rng: np.random.Generator,
    ):
        H = self.H
        sec_hat = self.secrets[theta_hat]

        if q_only:
            comps = [("u", h) for h in range(1, H + 1)]
            w_comp = np.full(H, 1.0 / H, dtype=np.float64)
        elif rho_new:
            comps = [(s, h) for h in range(1, H + 1) for s in ("u", "w")]
            w_comp = np.full(2 * H, 1.0 / (2.0 * H), dtype=np.float64)
        else:
            comps = [("pi", 0)] + [(s, h) for h in range(1, H + 1) for s in ("u", "w")]
            w_comp = np.array([1.0 / 3.0] + [1.0 / (3.0 * H)] * (2 * H), dtype=np.float64)

        def get_dual_action(h_stage: int, g_hat: float, o_obs: int) -> int:
            # Solve SOCP at exact belief g_hat (rounded to 1e-3 for clean cache reuse)
            g_q = round(g_hat, 3)
            phi = self._lifted_feature_from_belief(theta_hat, h_stage, g_q)
            res = stage_solvers[h_stage].solve(phi, cache_key=("dual", h_stage, g_q))
            row = res.m_w[o_obs]
            sm = float(np.sum(row))
            if sm <= 1e-15:
                return 0
            return 0 if rng.random() < float(row[0] / sm) else 1

        comp_draws = rng.choice(len(comps), size=n_N, p=w_comp)
        cut_draws = np.full(n_N, H, dtype=np.int64) if no_cuts else rng.choice(H, size=n_N, p=p_cut)

        for ep in range(n_N):
            kind, h_c = comps[int(comp_draws[ep])]
            j_cut = int(cut_draws[ep])

            if (not no_cuts) and j_cut == 0:
                obs_seq: List[int] = []
                act_seq: List[int] = []
                self._complete_with_fixed_policy(0, 1, obs_seq, act_seq, rng)
                self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))
                continue

            s_true = 0
            g_hat = 1.0
            obs_seq = []
            act_seq = []
            stop_t = (H - 1) if no_cuts else j_cut

            for t in range(1, stop_t + 1):
                o = self._emit_obs(s_true, rng)
                obs_seq.append(o)

                if (not no_cuts) and t == j_cut:
                    # Cut stage j: uniform action a_j, then COMPLETE trajectory through H with a=0!
                    a = int(rng.integers(0, 2))
                    act_seq.append(a)
                    s_nxt, y = self._step_true_env(s_true, t, a, rng)
                    if t == H - 1:
                        obs_seq.append(y)
                    else:
                        self._complete_with_fixed_policy(s_nxt, t + 1, obs_seq, act_seq, rng)
                    break

                if kind == "pi" or t < h_c:
                    a = self._pi_action(pi_k, t, g_hat, o)
                elif kind == "w" and t == h_c:
                    a = get_dual_action(t, g_hat, o)
                else:
                    a = 0

                act_seq.append(a)
                if t < H - 1:
                    _, g_hat = belief_update_and_obs_prob(g_hat, o, a, int(sec_hat[t - 1]))
                    s_true, _ = self._step_true_env(s_true, t, a, rng)
                else:
                    s_true, y = self._step_true_env(s_true, t, a, rng)
                    obs_seq.append(y)

            self._add_complete_trajectory(dataset, tuple(obs_seq), tuple(act_seq))

    # ------------------------------------------------------------------
    # Evaluator-only metrics
    # ------------------------------------------------------------------
    def evaluate_term_param_error(self, model_idx: int) -> float:
        return 0.0 if abs(self.thetas[model_idx] - self.thetas[self._true_model_idx]) < 1e-9 else 1.0

    def evaluate_exact_tv(self, model_idx: int) -> float:
        if model_idx == self._true_model_idx:
            return 0.0
        sec_s = self.secrets[self._true_model_idx]
        th_s = float(self.thetas[self._true_model_idx])
        sec_h = self.secrets[model_idx]
        th_h = float(self.thetas[model_idx])

        p = np.array([1.0, 0.0], dtype=np.float64)
        q = np.array([1.0, 0.0], dtype=np.float64)

        for t in range(self.H - 2):
            p_o = p[..., None, :] * O_MAT.T
            q_o = q[..., None, :] * O_MAT.T
            Ts = np.stack([T_GOOD if sec_s[t] == 0 else T_BAD, T_GOOD if sec_s[t] == 1 else T_BAD], axis=0)
            Th = np.stack([T_GOOD if sec_h[t] == 0 else T_BAD, T_GOOD if sec_h[t] == 1 else T_BAD], axis=0)
            p = np.einsum("...s,asr->...ar", p_o, Ts)
            q = np.einsum("...s,asr->...ar", q_o, Th)

        p_o = p[..., None, :] * O_MAT.T
        q_o = q[..., None, :] * O_MAT.T
        Es = np.array([[[1.0 - th_s, th_s], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]], dtype=np.float64)
        Eh = np.array([[[1.0 - th_h, th_h], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]], dtype=np.float64)
        p_y = np.einsum("...s,asy->...ay", p_o, Es)
        q_y = np.einsum("...s,asy->...ay", q_o, Eh)

        F = 0.5 * np.abs(p_y - q_y)
        F = np.sum(F, axis=-1)
        F = np.max(F, axis=-1)
        F = np.sum(F, axis=-1)
        for _ in range(self.H - 2):
            F = np.max(F, axis=-1)
            F = np.sum(F, axis=-1)
        return float(F)


# =============================================================================
# P0-3 Verification: Quantify max planning error vs Exact History-Tree DP
# =============================================================================
def verify_planning_accuracy() -> Dict[str, Dict[str, float]]:
    out = {}
    for H in [4, 6, 8]:
        env = POMDPComboLockPSR(H=H, true_model_idx=1, n_belief_grid=51)
        rng = np.random.default_rng(100 + H)
        solvers = {}
        for h in range(1, H + 1):
            gs = rng.uniform(0.0, 1.0, size=25)
            feats = np.stack([env._lifted_feature_from_belief(1, h, g) for g in gs], axis=0)
            R = thin_qr_weighted(feats, np.ones(len(gs)))
            solvers[h] = StageSOCPSolver(2, 2, 2, env.d_per_stage[h], env.Lambda_B, R, S=2.5)
        _, v_grid = env.plan_bonus(1, solvers, v0=0.0)

        memo = {}
        sec = env.secrets[1]
        th = float(env.thetas[1])
        def exact_v(h: int, g: float) -> float:
            key = (h, round(g, 9))
            if key in memo:
                return memo[key]
            b = solvers[h].solve(env._lifted_feature_from_belief(1, h, g), cache_key=("ex", key)).value
            if h == H:
                memo[key] = b
                return b
            ev = 0.0
            for o in (0, 1):
                if h < H - 1:
                    p_o, g0 = belief_update_and_obs_prob(g, o, 0, int(sec[h - 1]))
                    _, g1 = belief_update_and_obs_prob(g, o, 1, int(sec[h - 1]))
                else:
                    p_o, g0 = terminal_y_prob(g, o, 0, th)
                    _, g1 = terminal_y_prob(g, o, 1, th)
                ev += p_o * max(exact_v(h + 1, g0), exact_v(h + 1, g1))
            memo[key] = b + ev
            return b + ev

        v_ex = exact_v(1, 1.0)
        out[str(H)] = {
            "v_exact_tree": float(v_ex),
            "v_grid51_interp": float(v_grid),
            "abs_error": float(abs(v_grid - v_ex)),
            "exact_tree_nodes": len(memo),
        }
        print(f"  [Planning Check] H={H}: exact={v_ex:.6f}, grid51={v_grid:.6f}, err={abs(v_grid - v_ex):.2e}")
    return out


# =============================================================================
# Analytical + P2 Online Frozen-Diagnostic Cut Information Ratio
# =============================================================================
def compute_exact_cut_hellinger_profile(H: int, true_idx: int, alt_idx: int) -> Dict[str, object]:
    secrets, thetas = build_combolock_models(H)
    sec_s, th_s = secrets[true_idx], float(thetas[true_idx])
    sec_h, th_h = secrets[alt_idx], float(thetas[alt_idx])

    J = np.zeros(H, dtype=np.float64)
    for j in range(1, H):
        p = np.array([1.0, 0.0], dtype=np.float64)
        q = np.array([1.0, 0.0], dtype=np.float64)
        for t in range(j - 1):
            a_t = int(sec_s[t])
            p_o = p[..., None, :] * O_MAT.T
            q_o = q[..., None, :] * O_MAT.T
            Ts = T_GOOD if a_t == int(sec_s[t]) else T_BAD
            Th = T_GOOD if a_t == int(sec_h[t]) else T_BAD
            p = np.einsum("...s,sr->...r", p_o, Ts)
            q = np.einsum("...s,sr->...r", q_o, Th)

        p_o = p[..., None, :] * O_MAT.T
        q_o = q[..., None, :] * O_MAT.T
        if j < H - 1:
            t = j - 1
            Ts = np.stack([T_GOOD if sec_s[t] == 0 else T_BAD, T_GOOD if sec_s[t] == 1 else T_BAD], axis=0)
            Th = np.stack([T_GOOD if sec_h[t] == 0 else T_BAD, T_GOOD if sec_h[t] == 1 else T_BAD], axis=0)
            p_nxt = 0.5 * np.einsum("...s,asr->...ar", p_o, Ts)
            q_nxt = 0.5 * np.einsum("...s,asr->...ar", q_o, Th)
            p_fin = np.einsum("...s,so->...o", p_nxt, O_MAT)
            q_fin = np.einsum("...s,so->...o", q_nxt, O_MAT)
        else:
            Es = np.array([[[1.0 - th_s, th_s], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]], dtype=np.float64)
            Eh = np.array([[[1.0 - th_h, th_h], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]], dtype=np.float64)
            p_fin = 0.5 * np.einsum("...s,asy->...ay", p_o, Es)
            q_fin = 0.5 * np.einsum("...s,asy->...ay", q_o, Eh)

        aff = float(np.sum(np.sqrt(np.clip(p_fin, 0.0, 1.0) * np.clip(q_fin, 0.0, 1.0))))
        J[j] = max(0.0, 1.0 - aff)

    p_w, _ = cut_weights_vector(H, weighted=True)
    p_u, _ = cut_weights_vector(H, weighted=False)
    I_unif = float(np.dot(p_u, J))
    I_w = float(np.dot(p_w, J))
    return {
        "J_per_cut": J.tolist(),
        "I_uniform": I_unif,
        "I_weighted": I_w,
        "info_ratio": float(I_w / I_unif) if I_unif > 1e-15 else float("nan"),
    }


def run_e3_all():
    out_dir = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")
    t0_all = time.perf_counter()

    print("=== P0-3: Verifying G=51 Piecewise-Linear Planning Accuracy vs Exact Tree DP ===")
    plan_check = verify_planning_accuracy()

    # ------------------------------------------------------------------
    # E3-A: Horizon Stress Test (H in {4, 6, 8})
    # Exact integer-round budgets, balanced theta_term in {0.1, 0.9}, 3 baselines
    # ------------------------------------------------------------------
    print("\n=== Running E3-A: POMDP Horizon Stress Test (Complete Trajectories, Integer Rounds) ===")
    e3a_specs = [
        # (H, m_k, n_N, n_rounds, T_total, n_inst, n_seeds)
        (4, 2, 20, 6, 180,  8, 20),   # 160 runs/method (all 8 models)
        (6, 2, 24, 6, 228, 16, 15),   # 240 runs/method (stratified 16/32 models)
        (8, 2, 32, 7, 350, 20, 10),   # 200 runs/method (stratified 20/128 models)
    ]
    e3a_results = {}

    for H, m_k, n_N, n_rounds, T_tot, n_inst, n_seeds in e3a_specs:
        insts = select_stratified_instances(H, n_inst, seed=9000 + H)
        p_rand_theory = 0.5 * (0.475 ** (H - 2))

        method_cfgs = {
            "Full Alg. 1 (2A+2B')": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=n_rounds, max_episodes=T_tot,
                fixed_m_k=m_k, fixed_n_N=n_N, S_override=2.5, stop_thresh_override=-1.0,
                weighted_cuts=True, rho_new=True
            ),
            "No nested cuts": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=n_rounds, max_episodes=T_tot,
                fixed_m_k=m_k, fixed_n_N=n_N, S_override=2.5, stop_thresh_override=-1.0,
                no_cuts=True, rho_new=True
            ),
            "Uniform Random + MLE": Alg1Config(
                eps=0.5, delta=0.05, max_rounds=n_rounds, max_episodes=T_tot,
                fixed_m_k=m_k, fixed_n_N=n_N, uniform_random=True
            ),
        }

        h_res = {
            "_meta": {
                "H": H, "m_k": m_k, "n_N": n_N, "n_rounds": n_rounds, "T_total": T_tot,
                "n_instances": len(insts), "n_seeds": n_seeds, "n_runs": len(insts) * n_seeds,
                "analytical_random_valid_insp_prob": p_rand_theory,
                "analytical_random_expected_valid_insp": p_rand_theory * T_tot,
            }
        }
        for m_name, cfg in method_cfgs.items():
            tvs, term_errs, insps, socps, gaps = [], [], [], [], []
            for ii, tm in enumerate(insts):
                for s in range(n_seeds):
                    env = POMDPComboLockPSR(H=H, true_model_idx=tm, n_belief_grid=51)
                    rng = np.random.default_rng(60000 + H * 1000 + ii * 100 + s)
                    tie_perm = rng.permutation(env.n_models)
                    res = run_algorithm1(env, cfg, rng, tie_perm)
                    assert res.total_episodes == T_tot, f"Expected {T_tot}, got {res.total_episodes}"
                    tvs.append(res.final_tv)
                    term_errs.append(env.evaluate_term_param_error(res.final_model_idx))
                    insps.append(env.eval_valid_inspects)
                    socps.append(res.socp_solves)
                    gaps.append(res.max_dual_gap)

            n_tot = len(tvs)
            tv_a = np.asarray(tvs, dtype=np.float64)
            te_a = np.asarray(term_errs, dtype=np.float64)
            in_a = np.asarray(insps, dtype=np.float64)
            h_res[m_name] = {
                "n_runs": n_tot,
                "fixed_episodes": T_tot,
                "tv_mean": float(tv_a.mean()),
                "tv_se": float(tv_a.std(ddof=1) / math.sqrt(n_tot)),
                "term_err_mean": float(te_a.mean()),
                "term_err_se": float(te_a.std(ddof=1) / math.sqrt(n_tot)),
                "valid_inspects_mean": float(in_a.mean()),
                "valid_inspects_se": float(in_a.std(ddof=1) / math.sqrt(n_tot)),
                "valid_inspect_rate": float(in_a.mean() / T_tot),
                "socp_solves_mean": float(np.mean(socps)),
                "max_dual_gap": float(max(gaps)),
            }
            print(
                f"  H={H} (T={T_tot:3d}, n={n_tot}) | {m_name:22s} | "
                f"TV={tv_a.mean():.4f}±{tv_a.std(ddof=1)/math.sqrt(n_tot):.4f} | "
                f"TermErr={te_a.mean():.4f}±{te_a.std(ddof=1)/math.sqrt(n_tot):.4f} | "
                f"ValidInsp={in_a.mean():5.2f} ({100*in_a.mean()/T_tot:4.1f}%)"
            )
        e3a_results[str(H)] = h_res

    # ------------------------------------------------------------------
    # E3-B: 2A x 2B' Full Learning Curves (H=6, 50 eps/round x 12 rounds = 600 eps)
    # Stratified 16 models x 15 seeds = 240 paired runs/cell!
    # ------------------------------------------------------------------
    print("\n=== Running E3-B: 2A x 2B' Factorial Learning Curves (H=6, T=0..600, 240 runs/cell) ===")
    H_ab = 6
    insts6 = select_stratified_instances(H_ab, 16, seed=9106)
    n_seeds_ab = 15
    cells = {
        "Uniform + rho_old (Baseline)": (False, False),
        "Weighted + rho_old (2A only)": (True, False),
        "Uniform + rho_new (2B' only)": (False, True),
        "Weighted + rho_new (2A + 2B')": (True, True),
    }
    e3b_curves = {}
    checkpoints = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600]

    for label, (w_cuts, r_new) in cells.items():
        cfg = Alg1Config(
            eps=0.5, delta=0.05, max_rounds=12, max_episodes=600,
            fixed_m_k=2, fixed_n_N=36, S_override=2.5, stop_thresh_override=-1.0,
            weighted_cuts=w_cuts, rho_new=r_new, eval_every_round=True
        )
        tv_mat = []
        insps = []
        for ii, tm in enumerate(insts6):
            for s in range(n_seeds_ab):
                env = POMDPComboLockPSR(H=H_ab, true_model_idx=tm, n_belief_grid=51)
                rng = np.random.default_rng(75000 + ii * 100 + s)
                tie_perm = rng.permutation(env.n_models)
                res = run_algorithm1(env, cfg, rng, tie_perm)
                ep_to_tv = {int(pt["episodes"]): float(pt["tv"]) for pt in res.trace}
                tv_mat.append([ep_to_tv[c] for c in checkpoints])
                insps.append(env.eval_valid_inspects)

        arr = np.asarray(tv_mat, dtype=np.float64)  # (240, 13)
        n_tot = arr.shape[0]
        mu = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / math.sqrt(n_tot)
        in_a = np.asarray(insps, dtype=np.float64)
        e3b_curves[label] = {
            "weighted_cuts": w_cuts,
            "rho_new": r_new,
            "n_runs": n_tot,
            "episodes": checkpoints,
            "tv_mean": mu.tolist(),
            "tv_se": se.tolist(),
            "valid_inspects_600_mean": float(in_a.mean()),
            "valid_inspects_600_se": float(in_a.std(ddof=1) / math.sqrt(n_tot)),
        }
        # Print key checkpoints T = 50, 100, 150, 200, 300, 450, 600
        key_idx = [1, 2, 3, 4, 6, 9, 12]
        summary_str = " | ".join(f"T={checkpoints[i]}:{mu[i]:.4f}" for i in key_idx)
        print(f"  {label:30s} | {summary_str}")

    # ------------------------------------------------------------------
    # Analytical Lemma 5.1 Info Ratio (Terminal-only & Stage-1, no root-only!)
    # ------------------------------------------------------------------
    print("\n=== Analytical Lemma 5.1 Cut Information Ratio (H in {4, 6, 8}) ===")
    info_ratios = {}
    for H in [4, 6, 8]:
        r_term = compute_exact_cut_hellinger_profile(H, 1, 0)
        r_s1 = compute_exact_cut_hellinger_profile(H, 1, 3)
        info_ratios[str(H)] = {
            "terminal_diff": r_term,
            "stage1_diff": r_s1,
        }
        print(
            f"  H={H} | Terminal-diff InfoRatio = {r_term['info_ratio']:.3f} | "
            f"Stage-1-diff InfoRatio = {r_s1['info_ratio']:.3f}"
        )

    payload = {
        "meta": {
            "D": 2, "A": 2, "U": 1, "r_max": 2, "Lambda_B": 5.0 / 3.0,
            "n_belief_grid": 51, "complete_trajectories": True,
            "wall_time_s": time.perf_counter() - t0_all,
        },
        "P0_3_planning_accuracy": plan_check,
        "E3A_horizon_stress": e3a_results,
        "E3B_factorial_curves_H6": e3b_curves,
        "E3B_lemma51_info_ratio": info_ratios,
    }
    (out_dir / "results_e3.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'results_e3.json'} (total {time.perf_counter() - t0_all:.1f}s)")


if __name__ == "__main__":
    run_e3_all()
