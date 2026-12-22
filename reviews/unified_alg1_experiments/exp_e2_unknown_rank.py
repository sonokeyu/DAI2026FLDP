#!/usr/bin/env python3
"""
E2 (Main Experiment): True Unknown-Rank Adaptive Exploration & Accuracy Scaling.

Environment:
  - Fixed ambient observation dimension D = 12 (O = {0,...,11}), A = 2, U = 1, H = 4, Lambda_B = 1.
  - Hidden group structure of true reachable rank r in {2, 3, 4, 6, 12}:
      12 symbols partitioned into r equal-sized groups C_1, ..., C_r.
      P_theta(o' | o, a) = (1 - alpha) / 12 + alpha * u_{P_a(g(o))}(o'),
      with alpha in {0.45, 0.60, 0.75}.
  - Unified candidate class Theta = Theta_2 U Theta_3 U Theta_4 U Theta_6 U Theta_12.
    Learner receives the EXACT SAME Theta regardless of which true rank r is tested!
  - Exact history-tree recursive sup_pi TV(P_*^pi, P_{hat}^pi) evaluator (100% isolated).
  - Exact sequential Multinomial aggregation -> runs BOTH Theorem-budget Alg. 1 (n ~ 10^9+)
    and Reduced-budget Alg. 1 with identical statistical distribution to i.i.d. rollouts!

Sub-experiments:
  E2-A: True Rank Sweep r in {2, 3, 4, 6, 12} at fixed D = 12, eps = 0.4, delta = 0.05
        comparing Theorem-budget Alg. 1, Reduced-budget Alg. 1, Frequent-Refit (controlled
        ablation: same MLE/SOCP/planner/diagnostics, smaller freeze batch), Fixed-Batch Alg. 1,
        and Uniform Random + MLE.
  E2-B: Accuracy Sweep eps in {0.8, 0.4, 0.2, 0.1, 0.05} at fixed r = 4, D = 12,
        reporting BOTH Theorem-budget and Reduced-budget episodes, oracle calls, certified TV
        vs eps/4, and empirical episodes-to-target-TV!
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from socp_core import StageSOCPSolver, thin_qr_weighted
from alg1_engine import Alg1Config, compute_theorem_budgets, run_algorithm1


def build_unified_rank_model_class(
    D: int = 12,
    ranks: Tuple[int, ...] = (2, 3, 4, 6, 12),
    alphas: Tuple[float, ...] = (0.45, 0.60, 0.75),
    n_partitions_per_rank: int = 10,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build unified model class Theta = U_{r in ranks} Theta_r.
    Returns:
      T_mats: shape (M, D, 2, D) where T_mats[m, o, a, o'] = P_m(o' | o, a)
      model_ranks: shape (M,) true reachable rank r of each candidate (evaluator-only!)
      model_alphas: shape (M,) alpha of each candidate (evaluator-only!)
    """
    rng = np.random.default_rng(seed)
    T_list = []
    r_list = []
    a_list = []

    for r in ranks:
        group_size = D // r
        for p_idx in range(n_partitions_per_rank):
            perm = rng.permutation(D)
            groups = np.zeros(D, dtype=np.int64)
            for g in range(r):
                groups[perm[g * group_size:(g + 1) * group_size]] = g

            # Group transition permutations: action 0 stays, action 1 shifts cyclically by k_shift
            shift = 1 + (p_idx % max(1, r - 1))
            u_group = np.zeros((r, D), dtype=np.float64)
            for g in range(r):
                u_group[g, groups == g] = 1.0 / group_size

            for alpha in alphas:
                T = np.zeros((D, 2, D), dtype=np.float64)
                for o in range(D):
                    g = groups[o]
                    g0 = g
                    g1 = (g + shift) % r
                    T[o, 0] = (1.0 - alpha) / D + alpha * u_group[g0]
                    T[o, 1] = (1.0 - alpha) / D + alpha * u_group[g1]
                T_list.append(T)
                r_list.append(r)
                a_list.append(alpha)

    return (
        np.stack(T_list, axis=0),
        np.asarray(r_list, dtype=np.int64),
        np.asarray(a_list, dtype=np.float64),
    )


class UnknownRankObservablePSR:
    """
    Fixed-D=12, H=4 Observable PSR implementing the unified PSREnvInterface.
    """

    def __init__(self, T_mats: np.ndarray, log_T_mats: np.ndarray, true_model_idx: int, H: int = 4):
        self.T_mats = T_mats              # (M, D, A, D)
        self.log_T_mats = log_T_mats      # (M, D, A, D)
        self.n_models, self.D, self.A, _ = T_mats.shape
        self._true_model_idx = int(true_model_idx)
        self.H = int(H)
        self.U = 1
        self.Lambda_B = 1.0
        self.O_per_stage = [self.D] * self.H
        self.d_per_stage = [self.D] * self.H + [1]  # d_1..d_H = D, d_{H+1} = 1

        self.q_init = np.full(self.D, 1.0 / self.D, dtype=np.float64)
        self._phi_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _stage_features(self, m: int, h: int) -> np.ndarray:
        """
        Return lifted feature matrix for all Markov sufficient prefixes at stage h:
          - h = 1: shape (1, d_v_1) for empty prefix ()
          - h in 2..H-1: shape (D*A, d_v_h) indexed by s = o_{h-1}*A + a_{h-1}
          - h = H: shape (D*A, d_v_H) where d_{H+1} = 1
        """
        key = (m, h)
        if key in self._phi_cache:
            return self._phi_cache[key]

        T = self.T_mats[m]  # (D, A, D)
        D, A = self.D, self.A
        if h == 1:
            q1 = self.q_init  # (D,)
            if self.H == 1:
                z1 = np.broadcast_to(q1[:, None, None], (D, A, 1))
            else:
                # z1[o, a, :] = P(o | ()) * q2(o, a) = (1/D) * T[o, a, :]
                z1 = q1[:, None, None] * T  # (D, A, D)
            phi = np.concatenate([q1, z1.ravel()])[None, :]
        elif h < self.H:
            # 24 states (o_prev, a_prev): q_h(o_prev, a_prev) = T[o_prev, a_prev, :]
            n_s = D * A
            d_v = D + D * A * D
            phi = np.empty((n_s, d_v), dtype=np.float64)
            for op in range(D):
                for ap in range(A):
                    s = op * A + ap
                    qh = T[op, ap]  # (D,)
                    zh = qh[:, None, None] * T  # (D, A, D)
                    phi[s, :D] = qh
                    phi[s, D:] = zh.ravel()
        else:
            # h == H: terminal dummy core d_{H+1} = 1
            n_s = D * A
            d_v = D + D * A * 1
            phi = np.empty((n_s, d_v), dtype=np.float64)
            for op in range(D):
                for ap in range(A):
                    s = op * A + ap
                    qh = T[op, ap]  # (D,)
                    zh = np.broadcast_to(qh[:, None, None], (D, A, 1))
                    phi[s, :D] = qh
                    phi[s, D:] = zh.ravel()

        self._phi_cache[key] = phi
        return phi

    # ------------------------------------------------------------------
    # Learner interface (strictly isolated from _true_model_idx!)
    # ------------------------------------------------------------------
    def empty_dataset(self) -> Dict[str, np.ndarray]:
        # Physical-trajectory sufficient statistics: transition counts N[o, a, o']
        return {"trans_counts": np.zeros((self.D, self.A, self.D), dtype=np.int64)}

    def empty_prefix_counts(self) -> Dict[int, np.ndarray]:
        pc = {1: np.zeros(1, dtype=np.int64)}
        for h in range(2, self.H + 1):
            pc[h] = np.zeros(self.D * self.A, dtype=np.int64)
        return pc

    def fit_mle(self, dataset: Dict[str, np.ndarray], tie_perm: np.ndarray) -> int:
        counts = dataset["trans_counts"]  # (D, A, D)
        if np.sum(counts) == 0:
            return int(tie_perm[0])
        # Vectorized exact log-likelihood across all M models in one tensordot!
        lls = np.tensordot(self.log_T_mats, counts, axes=([1, 2, 3], [0, 1, 2]))  # (M,)
        lls_perm = lls[tie_perm]
        best_pos = int(np.argmax(lls_perm))
        return int(tie_perm[best_pos])

    def reencode_training_prefixes(
        self, theta_hat: int, h: int, prefix_counts: Dict[int, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        feats = self._stage_features(theta_hat, h)
        return feats, prefix_counts[h]

    def plan_bonus(
        self, theta_hat: int, stage_solvers: Dict[int, StageSOCPSolver], v0: float
    ) -> Tuple[Dict[int, np.ndarray], float]:
        """
        Exact backward DP in fitted model `theta_hat` for the lifted SOCP bonus.
        Because q_h and phi_h depend only on (o_{h-1}, a_{h-1}), the optimal bonus policy
        is Markovian: pi_h(o_h) at h=1..H-1 (action chosen after observing o_h).
        Wait: since bonus b_h(x) depends on x = (o_{h-1}, a_{h-1}), choosing a_h after o_h
        determines the next state (o_h, a_h) and hence b_{h+1}(o_h, a_h) + V_{h+1}(o_h, a_h)!
        """
        T = self.T_mats[theta_hat]  # (D, A, D)
        D, A, H = self.D, self.A, self.H

        # Solve stage bonuses at all reachable states (exact deduplication on identical phi_h)
        b_vals: Dict[int, np.ndarray] = {}
        for h in range(1, H + 1):
            feats_h = self._stage_features(theta_hat, h)
            n_s = feats_h.shape[0]
            bv = np.zeros(n_s, dtype=np.float64)
            for s in range(n_s):
                fkey = (h, feats_h[s].round(12).tobytes())
                res = stage_solvers[h].solve(feats_h[s], cache_key=fkey)
                bv[s] = res.value
            b_vals[h] = bv

        # Backward DP:
        # V_post[h][o, a] = b_{h+1}(o, a) + E_{o' ~ T[o,a]} [ V_obs[h+1][o'] ]
        # V_obs[h][o]     = max_a V_post[h][o, a]
        policy: Dict[int, np.ndarray] = {}
        V_obs_next = np.zeros(D, dtype=np.float64)  # after stage H, no future bonus
        for h in range(H - 1, 0, -1):
            b_next = b_vals[h + 1].reshape(D, A)
            # Expected future value after (o, a)
            exp_next = np.tensordot(T, V_obs_next, axes=([2], [0]))  # (D, A)
            Q_h = b_next + exp_next
            policy[h] = np.argmax(Q_h, axis=1).astype(np.int64)      # shape (D,)
            V_obs_next = np.max(Q_h, axis=1)                         # shape (D,)

        v_bar = float(v0 + b_vals[1][0] + np.dot(self.q_init, V_obs_next))
        return policy, v_bar

    def _roll_policy_multinomial(
        self,
        n_eps: int,
        action_probs_per_stage: List[np.ndarray],
        dataset: Dict[str, np.ndarray],
        rng: np.random.Generator,
        stop_stage: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exact sequential Multinomial simulation of `n_eps` i.i.d. episodes under theta*
        through `stop_stage` (observing o_1, ..., o_{stop_stage}).
        action_probs_per_stage[h-1]: shape (D, A) giving P(a_h | o_h) for h = 1..stop_stage-1.
        Updates dataset["trans_counts"] with all observed transitions (o_t, a_t, o_{t+1}).
        Returns:
          obs_counts: shape (D,) counts of o_{stop_stage}
          prefix_counts_stop: shape (D*A,) counts of (o_{stop_stage-1}, a_{stop_stage-1}) (zeros if stop_stage==1)
        """
        T_star = self.T_mats[self._true_model_idx]
        D, A = self.D, self.A
        obs_counts = rng.multinomial(n_eps, self.q_init)
        pref_counts = np.zeros(D * A, dtype=np.int64)
        for h in range(1, stop_stage):
            ap = action_probs_per_stage[h - 1]  # (D, A)
            next_obs = np.zeros(D, dtype=np.int64)
            pref_h = np.zeros((D, A), dtype=np.int64)
            for o in range(D):
                n_o = int(obs_counts[o])
                if n_o <= 0:
                    continue
                a_counts = rng.multinomial(n_o, ap[o])
                pref_h[o] = a_counts
                for a in range(A):
                    n_oa = int(a_counts[a])
                    if n_oa <= 0:
                        continue
                    o_next_counts = rng.multinomial(n_oa, T_star[o, a])
                    dataset["trans_counts"][o, a] += o_next_counts
                    next_obs += o_next_counts
            obs_counts = next_obs
            if h == stop_stage - 1:
                pref_counts = pref_h.ravel()
        return obs_counts, pref_counts

    def _det_policy_to_probs(self, pi_k: Dict[int, np.ndarray]) -> List[np.ndarray]:
        probs = []
        for h in range(1, self.H):
            ap = np.zeros((self.D, self.A), dtype=np.float64)
            for o in range(self.D):
                ap[o, int(pi_k[h][o])] = 1.0
            probs.append(ap)
        return probs

    def sample_uniform_random_batch(
        self, dataset: Dict[str, np.ndarray], n_eps: int, rng: np.random.Generator
    ):
        unif = [np.full((self.D, self.A), 1.0 / self.A, dtype=np.float64) for _ in range(self.H - 1)]
        self._roll_policy_multinomial(n_eps, unif, dataset, rng, stop_stage=self.H)

    def sample_planning_only_batch(
        self,
        dataset: Dict[str, np.ndarray],
        prefix_counts: Dict[int, np.ndarray],
        pi_k: Dict[int, np.ndarray],
        n_eps: int,
        rng: np.random.Generator,
    ):
        T_star = self.T_mats[self._true_model_idx]
        D, A = self.D, self.A
        ap_list = self._det_policy_to_probs(pi_k)
        prefix_counts[1][0] += n_eps
        obs_counts = rng.multinomial(n_eps, self.q_init)
        for h in range(1, self.H):
            next_obs = np.zeros(D, dtype=np.int64)
            for o in range(D):
                n_o = int(obs_counts[o])
                if n_o <= 0:
                    continue
                a = int(pi_k[h][o])
                prefix_counts[h + 1][o * A + a] += n_o
                o_next_counts = rng.multinomial(n_o, T_star[o, a])
                dataset["trans_counts"][o, a] += o_next_counts
                next_obs += o_next_counts
            obs_counts = next_obs

    def _complete_multinomial(
        self,
        obs_counts: np.ndarray,
        start_h: int,
        dataset: Dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        """
        Complete all physical trajectories from stage `start_h` through stage H
        using the fixed deterministic completion action a = 0, recording all
        observed transitions into `dataset["trans_counts"]`.
        """
        if start_h >= self.H:
            return
        T_star = self.T_mats[self._true_model_idx]
        D = self.D
        cur_obs = obs_counts
        for _ in range(start_h, self.H):
            nxt = np.zeros(D, dtype=np.int64)
            for o in range(D):
                n_o = int(cur_obs[o])
                if n_o > 0:
                    o_n = rng.multinomial(n_o, T_star[o, 0])
                    dataset["trans_counts"][o, 0] += o_n
                    nxt += o_n
            cur_obs = nxt

    def sample_training_batch(
        self,
        dataset: Dict[str, np.ndarray],
        prefix_counts: Dict[int, np.ndarray],
        pi_k: Dict[int, np.ndarray],
        m_k: int,
        rng: np.random.Generator,
    ):
        """
        Exact Multinomial Step 9 training batch with COMPLETE physical trajectories
        through stage H (every episode completes all H-1 transitions via fixed action a=0
        after its designated measurement):
          - Root (m_k): initial obs o_1, then complete from stage 1 -> H with a=0.
          - Stage h = 1..H (m_k each): roll pi_k to prefix x at stage h -> update I_h;
            fair coin:
              heads: measure q_h (observe o_h), then complete h -> H with a=0.
              tails (for h < H): observe o_h, take uniform a_h, observe o_{h+1} (measure z_h),
                                 then complete h+1 -> H with a=0.
        """
        T_star = self.T_mats[self._true_model_idx]
        D, A, H = self.D, self.A, self.H
        ap_list = self._det_policy_to_probs(pi_k)
        unif_ap = np.full((D, A), 1.0 / A, dtype=np.float64)

        # Root batch (m_k complete episodes)
        obs_root = rng.multinomial(m_k, self.q_init)
        self._complete_multinomial(obs_root, 1, dataset, rng)

        for h in range(1, H + 1):
            obs_h, pref_h = self._roll_policy_multinomial(m_k, ap_list, dataset, rng, stop_stage=h)
            if h == 1:
                prefix_counts[1][0] += m_k
            else:
                prefix_counts[h] += pref_h

            if h < H:
                heads_obs = np.zeros(D, dtype=np.int64)
                tails_next_obs = np.zeros(D, dtype=np.int64)
                for o in range(D):
                    n_o = int(obs_h[o])
                    if n_o <= 0:
                        continue
                    n_tails = int(rng.binomial(n_o, 0.5))
                    heads_obs[o] = n_o - n_tails
                    if n_tails <= 0:
                        continue
                    a_counts = rng.multinomial(n_tails, unif_ap[o])
                    for a in range(A):
                        n_oa = int(a_counts[a])
                        if n_oa > 0:
                            o_n = rng.multinomial(n_oa, T_star[o, a])
                            dataset["trans_counts"][o, a] += o_n
                            tails_next_obs += o_n
                self._complete_multinomial(heads_obs, h, dataset, rng)
                self._complete_multinomial(tails_next_obs, h + 1, dataset, rng)

    def sample_nested_batch(
        self,
        dataset: Dict[str, np.ndarray],
        theta_hat: int,
        pi_k: Dict[int, np.ndarray],
        stage_solvers: Dict[int, StageSOCPSolver],
        n_N: int,
        p_cut: np.ndarray,
        rho_new: bool,
        no_cuts: bool,
        q_only: bool,
        rng: np.random.Generator,
    ):
        """
        Exact Multinomial Step 10 nested diagnostic batch using frozen SOCP duals (u, w),
        with COMPLETE physical trajectories through stage H (fixed completion action a=0
        after every cut/measurement). Updates ONLY `dataset` (never `prefix_counts` or `N0`).
        """
        T_star = self.T_mats[self._true_model_idx]
        D, A, H = self.D, self.A, self.H
        ap_pi = self._det_policy_to_probs(pi_k)
        unif_ap = np.full((D, A), 1.0 / A, dtype=np.float64)

        # Build component weights of rho_k
        if q_only:
            comps = [("u", h) for h in range(1, H + 1)]
            w_comp = np.full(H, 1.0 / H, dtype=np.float64)
        elif rho_new:
            comps = [(s, h) for h in range(1, H + 1) for s in ("u", "w")]
            w_comp = np.full(2 * H, 1.0 / (2.0 * H), dtype=np.float64)
        else:
            comps = [("pi", 0)] + [(s, h) for h in range(1, H + 1) for s in ("u", "w")]
            w_comp = np.array([1.0 / 3.0] + [1.0 / (3.0 * H)] * (2 * H), dtype=np.float64)

        # Pre-extract frozen dual action distributions sigma_h(a | o, x) for each stage h=1..H-1
        sig_w: Dict[int, np.ndarray] = {}
        for h in range(1, H):
            feats_h = self._stage_features(theta_hat, h)
            n_s = feats_h.shape[0]
            sig = np.zeros((n_s, D, A), dtype=np.float64)
            for s in range(n_s):
                fkey = (h, feats_h[s].round(12).tobytes())
                res = stage_solvers[h].solve(feats_h[s], cache_key=fkey)
                for o in range(D):
                    row = res.m_w[o]
                    sm = float(np.sum(row))
                    sig[s, o] = (row / sm) if sm > 1e-15 else np.array([1.0] + [0.0] * (A - 1))
            sig_w[h] = sig

        if no_cuts:
            comp_counts = rng.multinomial(n_N, w_comp)
            for (kind, h_c), n_c in zip(comps, comp_counts):
                n_c = int(n_c)
                if n_c <= 0:
                    continue
                if kind == "pi":
                    self._roll_policy_multinomial(n_c, ap_pi, dataset, rng, stop_stage=H)
                elif kind == "u":
                    obs_hc, _ = self._roll_policy_multinomial(n_c, ap_pi, dataset, rng, stop_stage=h_c)
                    self._complete_multinomial(obs_hc, h_c, dataset, rng)
                elif kind == "w":
                    if h_c == H:
                        self._roll_policy_multinomial(n_c, ap_pi, dataset, rng, stop_stage=H)
                    elif h_c == 1:
                        obs1 = rng.multinomial(n_c, self.q_init)
                        obs2 = np.zeros(D, dtype=np.int64)
                        for o in range(D):
                            n_o = int(obs1[o])
                            if n_o <= 0:
                                continue
                            ac = rng.multinomial(n_o, sig_w[1][0, o])
                            for a in range(A):
                                if ac[a] > 0:
                                    o_n = rng.multinomial(int(ac[a]), T_star[o, a])
                                    dataset["trans_counts"][o, a] += o_n
                                    obs2 += o_n
                        self._complete_multinomial(obs2, 2, dataset, rng)
                    else:
                        obs_prev, _ = self._roll_policy_multinomial(n_c, ap_pi, dataset, rng, stop_stage=h_c - 1)
                        obs_after_w = np.zeros(D, dtype=np.int64)
                        for op in range(D):
                            n_op = int(obs_prev[op])
                            if n_op <= 0:
                                continue
                            ap_act = int(pi_k[h_c - 1][op])
                            s_idx = op * A + ap_act
                            o_hc_counts = rng.multinomial(n_op, T_star[op, ap_act])
                            dataset["trans_counts"][op, ap_act] += o_hc_counts
                            for o_hc in range(D):
                                n_ohc = int(o_hc_counts[o_hc])
                                if n_ohc <= 0:
                                    continue
                                ac = rng.multinomial(n_ohc, sig_w[h_c][s_idx, o_hc])
                                for a_hc in range(A):
                                    if ac[a_hc] > 0:
                                        o_n = rng.multinomial(int(ac[a_hc]), T_star[o_hc, a_hc])
                                        dataset["trans_counts"][o_hc, a_hc] += o_n
                                        obs_after_w += o_n
                        self._complete_multinomial(obs_after_w, h_c + 1, dataset, rng)
            return

        # Standard nested random cuts: draw (comp, j) jointly via Multinomial!
        cut_counts = rng.multinomial(n_N, p_cut)

        # Cut j = 0: initial core (o_1), then complete from stage 1 -> H with fixed a=0
        n_0 = int(cut_counts[0])
        if n_0 > 0:
            obs1 = rng.multinomial(n_0, self.q_init)
            self._complete_multinomial(obs1, 1, dataset, rng)

        for j in range(1, H):
            n_j = int(cut_counts[j])
            if n_j <= 0:
                continue
            comp_counts = rng.multinomial(n_j, w_comp)
            for (kind, h_c), n_cj in zip(comps, comp_counts):
                n_cj = int(n_cj)
                if n_cj <= 0:
                    continue
                if kind == "pi" or h_c >= j:
                    obs_j, _ = self._roll_policy_multinomial(n_cj, ap_pi, dataset, rng, stop_stage=j)
                elif kind == "u":
                    ap_seq = list(ap_pi[:h_c - 1])
                    fixed0 = np.zeros((D, A), dtype=np.float64)
                    fixed0[:, 0] = 1.0
                    ap_seq.extend([fixed0] * (j - h_c))
                    obs_j, _ = self._roll_policy_multinomial(n_cj, ap_seq, dataset, rng, stop_stage=j)
                else:
                    fixed0 = np.zeros((D, A), dtype=np.float64)
                    fixed0[:, 0] = 1.0
                    if h_c == 1:
                        ap_seq = [sig_w[1][0]] + [fixed0] * (j - 2)
                        obs_j, _ = self._roll_policy_multinomial(n_cj, ap_seq, dataset, rng, stop_stage=j)
                    else:
                        obs_prev, _ = self._roll_policy_multinomial(n_cj, ap_pi, dataset, rng, stop_stage=h_c - 1)
                        obs_next_after_w = np.zeros(D, dtype=np.int64)
                        for op in range(D):
                            n_op = int(obs_prev[op])
                            if n_op <= 0:
                                continue
                            ap_act = int(pi_k[h_c - 1][op])
                            s_idx = op * A + ap_act
                            o_hc_counts = rng.multinomial(n_op, T_star[op, ap_act])
                            dataset["trans_counts"][op, ap_act] += o_hc_counts
                            for o_hc in range(D):
                                n_ohc = int(o_hc_counts[o_hc])
                                if n_ohc <= 0:
                                    continue
                                ac = rng.multinomial(n_ohc, sig_w[h_c][s_idx, o_hc])
                                for a_hc in range(A):
                                    if ac[a_hc] > 0:
                                        o_n = rng.multinomial(int(ac[a_hc]), T_star[o_hc, a_hc])
                                        dataset["trans_counts"][o_hc, a_hc] += o_n
                                        obs_next_after_w += o_n
                        cur_obs = obs_next_after_w
                        for _ in range(h_c + 1, j):
                            nxt = np.zeros(D, dtype=np.int64)
                            for o in range(D):
                                if cur_obs[o] > 0:
                                    o_n = rng.multinomial(int(cur_obs[o]), T_star[o, 0])
                                    dataset["trans_counts"][o, 0] += o_n
                                    nxt += o_n
                            cur_obs = nxt
                        obs_j = cur_obs

                # At cut stage j: take UNIFORM action a_j, observe o_{j+1}, then complete j+1 -> H
                obs_after_cut = np.zeros(D, dtype=np.int64)
                for o in range(D):
                    n_o = int(obs_j[o])
                    if n_o <= 0:
                        continue
                    ac = rng.multinomial(n_o, unif_ap[o])
                    for a in range(A):
                        if ac[a] > 0:
                            o_n = rng.multinomial(int(ac[a]), T_star[o, a])
                            dataset["trans_counts"][o, a] += o_n
                            obs_after_cut += o_n
                self._complete_multinomial(obs_after_cut, j + 1, dataset, rng)

    # ------------------------------------------------------------------
    # Evaluator-only: EXACT history-tree recursive sup_pi TV(P_*^pi, P_hat^pi)
    # ------------------------------------------------------------------
    def evaluate_exact_tv(self, model_idx: int) -> float:
        """
        100% exact history-dependent sup_pi TV(P_*^pi, P_{hat}^pi) via vectorized
        backward tree recursion (H = 4 => 165,888 leaves, ~2 ms in NumPy!).
        """
        if model_idx == self._true_model_idx:
            return 0.0
        T_star = self.T_mats[self._true_model_idx]  # (D, A, D)
        T_hat = self.T_mats[model_idx]              # (D, A, D)
        D, A = self.D, self.A

        # Stage 1 mass: p1 = q1 = 1/D, shape (D,)
        p = self.q_init.copy()
        q = self.q_init.copy()

        # Forward expand masses along all (a_1, o_2, ..., a_{H-1}, o_H)
        for _ in range(1, self.H):
            # Current last axis is o_h (size D); multiply by T[o_h, a_h, o_{h+1}]
            p = p[..., None, None] * T_star  # (..., D, A, D)
            q = q[..., None, None] * T_hat   # (..., D, A, D)

        # Terminal leaf TV mass: 0.5 * |p - q|
        F = 0.5 * np.abs(p - q)
        # Backward collapse: sum over o_H, max over a_{H-1}, ..., sum over o_1
        for _ in range(1, self.H):
            F = np.sum(F, axis=-1)   # sum over o_{h+1}
            F = np.max(F, axis=-1)   # max over a_h
        return float(np.sum(F))      # sum over o_1


# =============================================================================
# E2-A (Rank Sweep) & E2-B (Accuracy Sweep)
# =============================================================================
def run_e2_all():
    out_dir = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")
    t0_all = time.perf_counter()

    ranks = (2, 3, 4, 6, 12)
    alphas = (0.45, 0.60, 0.75)
    T_mats, model_ranks, model_alphas = build_unified_rank_model_class(
        D=12, ranks=ranks, alphas=alphas, n_partitions_per_rank=10, seed=2026
    )
    log_T_mats = np.log(np.clip(T_mats, 1e-15, 1.0))
    print(f"Built unified Theta: |Theta| = {len(T_mats)} across ranks {ranks}")

    # Select 10 distinct true instances per rank (using alpha = 0.60, 10 different random partitions)
    instances_by_rank: Dict[int, List[int]] = {}
    for r in ranks:
        idxs = [i for i in range(len(T_mats)) if model_ranks[i] == r and abs(model_alphas[i] - 0.60) < 1e-9]
        instances_by_rank[r] = idxs[:10]

    # ------------------------------------------------------------------
    # E2-A: True Rank Sweep (r in {2, 3, 4, 6, 12}, D = 12, H = 4, eps = 0.4)
    # ------------------------------------------------------------------
    print("\n=== Running E2-A: True Rank Sweep (D=12, H=4, eps=0.4) ===")
    e2a_results = {}
    n_inst_e2a = 5     # 5 instances x 6 seeds = 30 paired runs per rank
    n_seeds_e2a = 6

    for r in ranks:
        insts = instances_by_rank[r][:n_inst_e2a]
        rank_res = {}

        method_cfgs = {
            "Theorem-budget Alg. 1": Alg1Config(
                eps=0.4, delta=0.05, max_rounds=25, theorem_budget=True,
                weighted_cuts=True, rho_new=True
            ),
            "Reduced-budget Alg. 1": Alg1Config(
                eps=0.4, delta=0.05, max_rounds=60, max_episodes=30000,
                fixed_m_k=40, fixed_n_N=120, S_override=0.04,
                weighted_cuts=True, rho_new=True
            ),
            "Frequent-Refit (Ablation)": Alg1Config(
                eps=0.4, delta=0.05, max_rounds=240, max_episodes=30000,
                fixed_m_k=8, fixed_n_N=24, S_override=0.04,
                weighted_cuts=True, rho_new=True
            ),
            "Uniform Random + MLE": Alg1Config(
                eps=0.4, delta=0.05, max_rounds=10, max_episodes=3200,
                fixed_m_k=40, fixed_n_N=120, uniform_random=True
            ),
        }

        for m_name, cfg in method_cfgs.items():
            runs = []
            for ii, tm in enumerate(insts):
                env = UnknownRankObservablePSR(T_mats, log_T_mats, true_model_idx=tm, H=4)
                for s in range(n_seeds_e2a):
                    rng = np.random.default_rng(30000 + r * 1000 + ii * 100 + s)
                    tie_perm = rng.permutation(env.n_models)
                    runs.append(run_algorithm1(env, cfg, rng, tie_perm))

            n_tot = len(runs)
            stop_rate = float(np.mean([x.stopped for x in runs]))
            mles = np.array([x.mle_calls for x in runs], dtype=np.float64)
            plans = np.array([x.plan_calls for x in runs], dtype=np.float64)
            eps_arr = np.array([x.total_episodes for x in runs], dtype=np.float64)
            tvs = np.array([x.final_tv for x in runs], dtype=np.float64)
            socps = np.array([x.socp_solves for x in runs], dtype=np.float64)
            rank_res[m_name] = {
                "n_runs": n_tot,
                "stop_rate": stop_rate,
                "mle_calls_mean": float(mles.mean()),
                "mle_calls_se": float(mles.std(ddof=1) / math.sqrt(n_tot)),
                "plan_calls_mean": float(plans.mean()),
                "plan_calls_se": float(plans.std(ddof=1) / math.sqrt(n_tot)),
                "episodes_mean": float(eps_arr.mean()),
                "episodes_se": float(eps_arr.std(ddof=1) / math.sqrt(n_tot)),
                "tv_mean": float(tvs.mean()),
                "tv_se": float(tvs.std(ddof=1) / math.sqrt(n_tot)),
                "tv_max": float(tvs.max()),
                "socp_solves_mean": float(socps.mean()),
                "max_dual_gap": float(max(x.max_dual_gap for x in runs)),
                "max_hist_res": float(max(x.max_hist_res for x in runs)),
            }
            print(
                f"  r={r:2d} | {m_name:26s} | stop={stop_rate:.2f} | "
                f"MLE={mles.mean():5.2f}±{mles.std(ddof=1)/math.sqrt(n_tot):.2f} | "
                f"T={eps_arr.mean():9.2e} | TV={tvs.mean():.4f} (max {tvs.max():.4f}) | SOCP={socps.mean():.0f}"
            )
        e2a_results[str(r)] = rank_res

    # ------------------------------------------------------------------
    # E2-B: Accuracy Sweep (eps in {0.8, 0.4, 0.2, 0.1, 0.05}, fixed r = 4, D = 12)
    # ------------------------------------------------------------------
    print("\n=== Running E2-B: Accuracy Sweep (r=4, D=12, H=4) ===")
    eps_grid = [0.8, 0.4, 0.2, 0.1, 0.05]
    insts_r4 = instances_by_rank[4][:5]
    n_seeds_e2b = 6
    e2b_results = {}

    for eps in eps_grid:
        eps_res = {}
        # 1) Theorem-budget Alg. 1 (exact Multinomial aggregation)
        cfg_theo = Alg1Config(
            eps=eps, delta=0.05, max_rounds=30, theorem_budget=True,
            weighted_cuts=True, rho_new=True
        )
        # 2) Reduced-budget Alg. 1 (disclosed quadratic-in-1/eps batch scaling, S=0.10)
        scale = (0.4 / eps) ** 2
        m_red = max(10, int(round(40 * scale)))
        n_red = max(30, int(round(120 * scale)))
        cfg_red = Alg1Config(
            eps=eps, delta=0.05, max_rounds=60, max_episodes=10000000,
            fixed_m_k=m_red, fixed_n_N=n_red, S_override=0.04,
            weighted_cuts=True, rho_new=True
        )

        for label, cfg in [
            ("Theorem-budget Alg. 1", cfg_theo),
            ("Reduced-budget Alg. 1", cfg_red),
        ]:
            runs = []
            for ii, tm in enumerate(insts_r4):
                env = UnknownRankObservablePSR(T_mats, log_T_mats, true_model_idx=tm, H=4)
                for s in range(n_seeds_e2b):
                    rng = np.random.default_rng(40000 + int(eps * 1000) * 10 + ii * 100 + s)
                    tie_perm = rng.permutation(env.n_models)
                    runs.append(run_algorithm1(env, cfg, rng, tie_perm))
            n_tot = len(runs)
            mles = np.array([x.mle_calls for x in runs], dtype=np.float64)
            eps_arr = np.array([x.total_episodes for x in runs], dtype=np.float64)
            tvs = np.array([x.final_tv for x in runs], dtype=np.float64)
            socps = np.array([x.socp_solves for x in runs], dtype=np.float64)
            eps_res[label] = {
                "n_runs": n_tot,
                "target_tv": eps / 4.0,
                "stop_rate": float(np.mean([x.stopped for x in runs])),
                "cert_pass_rate": float(np.mean([x.final_tv <= eps / 4.0 + 1e-12 for x in runs])),
                "mle_calls_mean": float(mles.mean()),
                "mle_calls_se": float(mles.std(ddof=1) / math.sqrt(n_tot)),
                "episodes_mean": float(eps_arr.mean()),
                "episodes_se": float(eps_arr.std(ddof=1) / math.sqrt(n_tot)),
                "tv_mean": float(tvs.mean()),
                "tv_se": float(tvs.std(ddof=1) / math.sqrt(n_tot)),
                "tv_max": float(tvs.max()),
                "socp_solves_mean": float(socps.mean()),
            }
            print(
                f"  eps={eps:4.2f} | {label:22s} | stop={eps_res[label]['stop_rate']:.2f} | "
                f"MLE={mles.mean():5.2f}±{mles.std(ddof=1)/math.sqrt(n_tot):.2f} | "
                f"T={eps_arr.mean():9.2e} | TV={tvs.mean():.4f} (target {eps/4:.4f})"
            )

        e2b_results[str(eps)] = eps_res

    # Run empirical trace once (5 instances x 6 seeds = 30 runs) and extract first-hit episode for each eps/4
    emp_traces = []
    cfg_emp_once = Alg1Config(
        eps=0.05, delta=0.05, max_rounds=40, max_episodes=1600,
        fixed_m_k=4, fixed_n_N=20, S_override=0.04,
        stop_thresh_override=-1.0, weighted_cuts=True, rho_new=True,
        eval_every_round=True
    )
    for ii, tm in enumerate(insts_r4):
        env = UnknownRankObservablePSR(T_mats, log_T_mats, true_model_idx=tm, H=4)
        for s in range(n_seeds_e2b):
            rng = np.random.default_rng(45000 + ii * 100 + s)
            tie_perm = rng.permutation(env.n_models)
            res = run_algorithm1(env, cfg_emp_once, rng, tie_perm)
            emp_traces.append(res.trace)

    emp_hit = {}
    for eps in eps_grid:
        target = eps / 4.0
        hits = []
        reached = []
        for tr in emp_traces:
            hit_ep = 3200
            ok = False
            for pt in tr:
                if pt["tv"] <= target + 1e-12:
                    hit_ep = pt["episodes"]
                    ok = True
                    break
            hits.append(hit_ep)
            reached.append(ok)
        hits_arr = np.asarray(hits, dtype=np.float64)
        emp_hit[str(eps)] = {
            "target_tv": target,
            "reach_rate": float(np.mean(reached)),
            "restricted_mean_episodes": float(hits_arr.mean()),
            "restricted_se_episodes": float(hits_arr.std(ddof=1) / math.sqrt(len(hits_arr))),
        }
        print(f"  [Empirical First-Hit] eps={eps:4.2f} (TV<={target:.4f}): reach={np.mean(reached):.2f}, T={hits_arr.mean():.1f}±{hits_arr.std(ddof=1)/math.sqrt(len(hits_arr)):.1f}")

    payload = {
        "meta": {"D": 12, "A": 2, "H": 4, "Lambda_B": 1.0, "n_models": len(T_mats), "wall_time_s": time.perf_counter() - t0_all},
        "E2A_rank_sweep": e2a_results,
        "E2B_eps_sweep": e2b_results,
        "E2B_empirical_first_hit": emp_hit,
    }
    (out_dir / "results_e2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'results_e2.json'} (total {time.perf_counter() - t0_all:.1f}s)")


if __name__ == "__main__":
    run_e2_all()
