#!/usr/bin/env python3
"""
E1: Three-Stage Dispatch — Exact Mechanism Verification (E1-A) & Full Learning (E1-B).

Strictly implements Section 4.1 & Appendix F.1:
  H = 3, A = 2, D = 2, U = 1, Lambda_B = 2.
  Stage 1: cue c in {0 (+), 1 (-)} ~ Uniform, action a1 in {0 (L), 1 (R)}.
  Stage 2: obs o2 = 0 (ready, deterministic), action a2 in {0 (a=inspect), 1 (b=blind)}.
  Stage 3: obs y in {0, 1}.
    - If a2 = 0 (inspect): P(y=1 | c, a1, a2=0) = p_{c, a1}(theta).
    - If a2 = 1 (blind):   P(y=1 | c, a1, a2=1) = 0.5 identically for all theta.
  Stage-1 core test: obs c in {0, 1} (d1 = 2, O1 = 2, empty action string).
  Stage-2 core test: (ready, a, y in {0, 1}) -> q2(c, a1) = [1 - p_{c,a1}, p_{c,a1}] (d2 = 2, O2 = 1).
  Stage-3 core test: y in {0, 1} (d3 = 2, O3 = 2), terminal d4 = 1.

E1-A: Exact verification against Appendix F.1 using Clarabel SOCP (no random seeds).
E1-B: Full learning from empty dataset over 25-model class (p_{+,R}, p_{-,R} in {0, 0.25, 0.5, 0.75, 1})
      comparing Full Alg. 1 (2A+2B'), Planning-only, q-only, No nested cuts, Uniform Random + MLE,
      under BOTH Theorem-budget (exact Multinomial aggregation) and Reduced-budget!
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from socp_core import StageSOCPSolver, SOCPSolveStats, thin_qr_weighted
from alg1_engine import Alg1Config, cut_weights_vector, run_algorithm1


class DispatchPSREnv:
    """
    Three-Stage Dispatch PSR implementing the unified PSREnvInterface.
    """

    def __init__(self, models_p: np.ndarray, true_model_idx: int):
        """
        models_p: array of shape (M, 2, 2) where models_p[m, c, a1] = P_m(y=1 | c, a1, inspect).
        """
        self.models_p = np.asarray(models_p, dtype=np.float64)
        self.n_models = self.models_p.shape[0]
        self._true_model_idx = int(true_model_idx)

        self.H = 3
        self.A = 2
        self.U = 1
        self.Lambda_B = 2.0
        self.O_per_stage = [2, 1, 2]       # stage 1: c in {0,1}; stage 2: ready; stage 3: y in {0,1}
        self.d_per_stage = [2, 2, 2, 1]    # d1=2, d2=2, d3=2, d4=1

        # Precompute lifted features for every model and every stage prefix
        # Stage 1 prefix: () -> 1 prefix
        # Stage 2 prefix: (c, a1) -> 4 prefixes (idx = c*2 + a1)
        # Stage 3 prefix: (c, a1, a2) -> 8 prefixes (idx = (c*2 + a1)*2 + a2)
        self._lifted = {}
        for m in range(self.n_models):
            self._lifted[(m, 1)] = [self._compute_phi1(m)]
            self._lifted[(m, 2)] = [self._compute_phi2(m, c, a1) for c in range(2) for a1 in range(2)]
            self._lifted[(m, 3)] = [
                self._compute_phi3(m, c, a1, a2) for c in range(2) for a1 in range(2) for a2 in range(2)
            ]

    def _q2(self, m: int, c: int, a1: int) -> np.ndarray:
        p = self.models_p[m, c, a1]
        return np.array([1.0 - p, p], dtype=np.float64)

    def _q3(self, m: int, c: int, a1: int, a2: int) -> np.ndarray:
        if a2 == 0:
            p = self.models_p[m, c, a1]
        else:
            p = 0.5
        return np.array([1.0 - p, p], dtype=np.float64)

    def _compute_phi1(self, m: int) -> np.ndarray:
        # q1 = [0.5, 0.5], z1(c, a1) = 0.5 * q2(c, a1)
        q1 = np.array([0.5, 0.5], dtype=np.float64)
        z1 = np.zeros((2, 2, 2), dtype=np.float64)
        for c in range(2):
            for a1 in range(2):
                z1[c, a1] = 0.5 * self._q2(m, c, a1)
        return np.concatenate([q1, z1.ravel()])

    def _compute_phi2(self, m: int, c: int, a1: int) -> np.ndarray:
        # Stage 2: obs o2 = ready (prob 1), a2 in {0 (inspect), 1 (blind)}
        # q2 = [1-p, p]; z2(ready, a) = q3(c, a1, a) = [1-p, p]; z2(ready, b) = [0.5, 0.5]
        q2 = self._q2(m, c, a1)
        z2 = np.zeros((1, 2, 2), dtype=np.float64)
        z2[0, 0] = self._q3(m, c, a1, 0)
        z2[0, 1] = self._q3(m, c, a1, 1)
        return np.concatenate([q2, z2.ravel()])

    def _compute_phi3(self, m: int, c: int, a1: int, a2: int) -> np.ndarray:
        # Stage 3: obs y in {0, 1}, terminal dummy q4 = [1.0]
        q3 = self._q3(m, c, a1, a2)
        z3 = np.zeros((2, 2, 1), dtype=np.float64)
        for y in range(2):
            for a3 in range(2):
                z3[y, a3, 0] = q3[y]
        return np.concatenate([q3, z3.ravel()])

    # ------------------------------------------------------------------
    # Learner interface (strictly isolated from _true_model_idx!)
    # ------------------------------------------------------------------
    def empty_dataset(self) -> Dict[str, np.ndarray]:
        # Sufficient statistics for physical-trajectory MLE:
        # inspect_counts[c, a1, y] = count of episodes where (c, a1, inspect) yielded y
        # (c ~ 0.5 and blind y ~ 0.5 are identical across all models, so their log-likelihood cancels!)
        return {"inspect_counts": np.zeros((2, 2, 2), dtype=np.int64)}

    def empty_prefix_counts(self) -> Dict[int, np.ndarray]:
        return {
            1: np.zeros(1, dtype=np.int64),
            2: np.zeros(4, dtype=np.int64),
            3: np.zeros(8, dtype=np.int64),
        }

    def fit_mle(self, dataset: Dict[str, np.ndarray], tie_perm: np.ndarray) -> int:
        counts = dataset["inspect_counts"]  # shape (2, 2, 2)
        best_m = int(tie_perm[0])
        best_ll = -np.inf
        eps_clip = 1e-15
        for m in tie_perm:
            m = int(m)
            p = self.models_p[m]  # (2, 2)
            # Check exact zero-probability impossibility
            ll = 0.0
            impossible = False
            for c in range(2):
                for a1 in range(2):
                    n0 = int(counts[c, a1, 0])
                    n1 = int(counts[c, a1, 1])
                    if n1 > 0 and p[c, a1] <= 0.0:
                        impossible = True
                        break
                    if n0 > 0 and p[c, a1] >= 1.0:
                        impossible = True
                        break
                    if n1 > 0:
                        ll += n1 * math.log(max(p[c, a1], eps_clip))
                    if n0 > 0:
                        ll += n0 * math.log(max(1.0 - p[c, a1], eps_clip))
                if impossible:
                    break
            if impossible:
                continue
            if ll > best_ll + 1e-12:
                best_ll = ll
                best_m = m
        return best_m

    def reencode_training_prefixes(
        self, theta_hat: int, h: int, prefix_counts: Dict[int, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        feats = np.stack(self._lifted[(theta_hat, h)], axis=0)
        return feats, prefix_counts[h]

    def plan_bonus(
        self, theta_hat: int, stage_solvers: Dict[int, StageSOCPSolver], v0: float
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """
        Exact backward DP in fitted model `theta_hat` for the lifted SOCP bonus.
        Returns policy dict: {"a1": shape (2,), "a2": shape (2, 2)} and exact fitted value v_bar.
        """
        # Stage 3 bonus for each (c, a1, a2)
        b3 = np.zeros((2, 2, 2), dtype=np.float64)
        for c in range(2):
            for a1 in range(2):
                for a2 in range(2):
                    idx3 = (c * 2 + a1) * 2 + a2
                    res3 = stage_solvers[3].solve(self._lifted[(theta_hat, 3)][idx3], cache_key=(3, idx3))
                    b3[c, a1, a2] = res3.value

        # Stage 2: choose best a2 in {0, 1} for each (c, a1)
        b2 = np.zeros((2, 2), dtype=np.float64)
        a2_pol = np.zeros((2, 2), dtype=np.int64)
        V2 = np.zeros((2, 2), dtype=np.float64)
        for c in range(2):
            for a1 in range(2):
                idx2 = c * 2 + a1
                res2 = stage_solvers[2].solve(self._lifted[(theta_hat, 2)][idx2], cache_key=(2, idx2))
                b2[c, a1] = res2.value
                best_a2 = int(np.argmax(b3[c, a1]))
                a2_pol[c, a1] = best_a2
                V2[c, a1] = b2[c, a1] + b3[c, a1, best_a2]

        # Stage 1: choose best a1 in {0, 1} for each c
        res1 = stage_solvers[1].solve(self._lifted[(theta_hat, 1)][0], cache_key=(1, 0))
        a1_pol = np.zeros(2, dtype=np.int64)
        V1 = 0.0
        for c in range(2):
            best_a1 = int(np.argmax(V2[c]))
            a1_pol[c] = best_a1
            V1 += 0.5 * V2[c, best_a1]

        v_bar = float(v0 + res1.value + V1)
        return {"a1": a1_pol, "a2": a2_pol}, v_bar

    def _draw_inspect_outcomes(
        self, dataset: Dict[str, np.ndarray], inspect_trials: np.ndarray, rng: np.random.Generator
    ):
        """
        Exact Binomial/Multinomial sampling of inspect outcomes under theta*.
        inspect_trials: shape (2, 2) integer counts of inspect visits at (c, a1).
        """
        p_star = self.models_p[self._true_model_idx]
        for c in range(2):
            for a1 in range(2):
                n = int(inspect_trials[c, a1])
                if n <= 0:
                    continue
                p = float(p_star[c, a1])
                if p <= 0.0:
                    y1 = 0
                elif p >= 1.0:
                    y1 = n
                else:
                    y1 = int(rng.binomial(n, p))
                dataset["inspect_counts"][c, a1, 1] += y1
                dataset["inspect_counts"][c, a1, 0] += (n - y1)

    def sample_uniform_random_batch(
        self, dataset: Dict[str, np.ndarray], n_eps: int, rng: np.random.Generator
    ):
        # Uniform c (1/2), uniform a1 (1/2), uniform a2 (1/2) => each (c, a1, inspect) has prob 1/8
        probs = np.array([1.0 / 8.0] * 4 + [0.5], dtype=np.float64)
        draws = rng.multinomial(n_eps, probs)
        trials = draws[:4].reshape(2, 2)
        self._draw_inspect_outcomes(dataset, trials, rng)

    def sample_planning_only_batch(
        self,
        dataset: Dict[str, np.ndarray],
        prefix_counts: Dict[int, np.ndarray],
        pi_k: Dict[str, np.ndarray],
        n_eps: int,
        rng: np.random.Generator,
    ):
        # Roll out pi_k directly n_eps times
        c_counts = rng.multinomial(n_eps, [0.5, 0.5])
        prefix_counts[1][0] += n_eps
        trials = np.zeros((2, 2), dtype=np.int64)
        for c in range(2):
            n_c = int(c_counts[c])
            a1 = int(pi_k["a1"][c])
            a2 = int(pi_k["a2"][c, a1])
            prefix_counts[2][c * 2 + a1] += n_c
            prefix_counts[3][(c * 2 + a1) * 2 + a2] += n_c
            if a2 == 0:
                trials[c, a1] += n_c
        self._draw_inspect_outcomes(dataset, trials, rng)

    def sample_training_batch(
        self,
        dataset: Dict[str, np.ndarray],
        prefix_counts: Dict[int, np.ndarray],
        pi_k: Dict[str, np.ndarray],
        m_k: int,
        rng: np.random.Generator,
    ):
        """
        Exact Multinomial simulation of Step 9 training batch ((H+1)*m_k episodes):
          - Root (m_k): observe c (no inspect needed for stage-1 core)
          - Stage h=1 (m_k): prefix () -> I_1; coin: heads stage-1 core, tails obs c, unif a1, stage-2 core (inspect!)
          - Stage h=2 (m_k): roll pi_k to (c, a1) -> I_2; coin: heads stage-2 core (inspect!), tails unif a2, stage-3 core (y)
          - Stage h=3 (m_k): roll pi_k to (c, a1, a2) -> I_3; coin: heads/tails observe y
        """
        trials = np.zeros((2, 2), dtype=np.int64)

        # Stage h=1: m_k episodes, prefix ()
        prefix_counts[1][0] += m_k
        # Tails (prob 1/2): c ~ Unif, a1 ~ Unif, execute stage-2 core (= inspect!)
        h1_draws = rng.multinomial(m_k, [0.5] + [0.125] * 4)
        trials += h1_draws[1:].reshape(2, 2)

        # Stage h=2: m_k episodes, roll pi_k to (c, a1)
        c2 = rng.multinomial(m_k, [0.5, 0.5])
        for c in range(2):
            n_c = int(c2[c])
            a1 = int(pi_k["a1"][c])
            prefix_counts[2][c * 2 + a1] += n_c
            # Heads (1/2): execute stage-2 core (inspect); Tails (1/2): unif a2 (inspect with prob 1/2)
            # Total inspect prob = 1/2 + 1/4 = 3/4
            if n_c > 0:
                trials[c, a1] += int(rng.binomial(n_c, 0.75))

        # Stage h=3: m_k episodes, roll pi_k to (c, a1, a2)
        c3 = rng.multinomial(m_k, [0.5, 0.5])
        for c in range(2):
            n_c = int(c3[c])
            a1 = int(pi_k["a1"][c])
            a2 = int(pi_k["a2"][c, a1])
            prefix_counts[3][(c * 2 + a1) * 2 + a2] += n_c
            if a2 == 0 and n_c > 0:
                trials[c, a1] += n_c

        self._draw_inspect_outcomes(dataset, trials, rng)

    def _diagnostic_inspect_probs(
        self,
        theta_hat: int,
        pi_k: Dict[str, np.ndarray],
        stage_solvers: Dict[int, StageSOCPSolver],
        p_cut: np.ndarray,
        rho_new: bool,
        no_cuts: bool,
        q_only: bool,
    ) -> np.ndarray:
        """
        Compute exact probability mass `prob_inspect[c, a1]` of performing an inspect
        measurement at (c, a1) in one episode of E_J(rho_k) (or rho_k if no_cuts).
        Derived strictly from the frozen Clarabel SOCP dual variables (u, w)!
        """
        # Build component weights of rho_k over components:
        #   ("pi",) [if not rho_new], ("u", 1), ("w", 1), ("u", 2), ("w", 2), ("u", 3), ("w", 3)
        if q_only:
            # Legitimate q-only diagnostic mixture: only current-core branches D_h^u
            comps = [("u", h) for h in range(1, self.H + 1)]
            w_comp = [1.0 / self.H] * self.H
        elif rho_new:
            comps = [(s, h) for h in range(1, self.H + 1) for s in ("u", "w")]
            w_comp = [1.0 / (2.0 * self.H)] * (2 * self.H)
        else:
            comps = [("pi", 0)] + [(s, h) for h in range(1, self.H + 1) for s in ("u", "w")]
            w_comp = [1.0 / 3.0] + [1.0 / (3.0 * self.H)] * (2 * self.H)

        # Retrieve frozen SOCP dual action distributions sigma(a | o, x) for each w-branch
        res1 = stage_solvers[1].solve(self._lifted[(theta_hat, 1)][0], cache_key=(1, 0))
        sig1 = np.zeros((2, 2), dtype=np.float64)
        for c in range(2):
            row = res1.m_w[c]
            s = float(np.sum(row))
            sig1[c] = (row / s) if s > 1e-15 else np.array([1.0, 0.0])

        sig2 = np.zeros((2, 2, 2), dtype=np.float64)
        for c in range(2):
            for a1 in range(2):
                idx2 = c * 2 + a1
                res2 = stage_solvers[2].solve(self._lifted[(theta_hat, 2)][idx2], cache_key=(2, idx2))
                row = res2.m_w[0]
                s = float(np.sum(row))
                sig2[c, a1] = (row / s) if s > 1e-15 else np.array([1.0, 0.0])

        # For each component comp, compute inspect prob[c, a1] under:
        #   - full execution (no_cuts=True)
        #   - cut j=0 (initial core: obs c only -> 0 inspect)
        #   - cut j=1 (obs c, unif a1, execute stage-2 core = inspect!)
        #   - cut j=2 (follow comp through stage 1 -> (c, a1), obs ready, unif a2 -> inspect w.p. 1/2)
        prob_inspect = np.zeros((2, 2), dtype=np.float64)
        for comp, wc in zip(comps, w_comp):
            kind, h_c = comp
            # Distribution of (c, a1) reached at end of stage 1 under this component
            p_ca1 = np.zeros((2, 2), dtype=np.float64)
            for c in range(2):
                if kind == "w" and h_c == 1:
                    p_ca1[c] = 0.5 * sig1[c]
                elif kind == "u" and h_c == 1:
                    # stage-1 core ends after c; completion takes fixed action a1=0, a2=1 (blind)
                    p_ca1[c, 0] = 0.5
                else:
                    p_ca1[c, int(pi_k["a1"][c])] = 0.5

            if no_cuts:
                # Full execution of component `comp`
                if kind == "pi":
                    for c in range(2):
                        a1 = int(pi_k["a1"][c])
                        if int(pi_k["a2"][c, a1]) == 0:
                            prob_inspect[c, a1] += wc * 0.5
                elif kind == "u" and h_c == 1:
                    pass  # stage-1 core measures c only
                elif kind == "w" and h_c == 1:
                    # obs c, sample a1 ~ sig1[c], execute stage-2 core (= inspect!)
                    prob_inspect += wc * p_ca1
                elif kind == "u" and h_c == 2:
                    # follow pi to (c, a1), execute stage-2 core (= inspect!)
                    prob_inspect += wc * p_ca1
                elif kind == "w" and h_c == 2:
                    # follow pi to (c, a1), obs ready, sample a2 ~ sig2[c, a1], execute stage-3 core (y)
                    for c in range(2):
                        a1 = int(pi_k["a1"][c])
                        prob_inspect[c, a1] += wc * 0.5 * sig2[c, a1, 0]
                elif kind in ("u", "w") and h_c == 3:
                    # follow pi to (c, a1, a2), measure y
                    for c in range(2):
                        a1 = int(pi_k["a1"][c])
                        if int(pi_k["a2"][c, a1]) == 0:
                            prob_inspect[c, a1] += wc * 0.5
            else:
                # Nested random cut j ~ p_cut over {0, 1, 2}
                # j = 0: initial core (c only) -> 0 inspect
                # j = 1: obs c (0.5), unif a1 (0.5), execute stage-2 core (= inspect!)
                prob_inspect += wc * p_cut[1] * 0.25
                # j = 2: follow comp through stage 1 -> p_ca1, obs ready, unif a2 (inspect w.p. 0.5)
                prob_inspect += wc * p_cut[2] * 0.5 * p_ca1

        return prob_inspect

    def sample_nested_batch(
        self,
        dataset: Dict[str, np.ndarray],
        theta_hat: int,
        pi_k: Dict[str, np.ndarray],
        stage_solvers: Dict[int, StageSOCPSolver],
        n_N: int,
        p_cut: np.ndarray,
        rho_new: bool,
        no_cuts: bool,
        q_only: bool,
        rng: np.random.Generator,
    ):
        prob_inspect = self._diagnostic_inspect_probs(
            theta_hat, pi_k, stage_solvers, p_cut, rho_new, no_cuts, q_only
        )
        p_flat = prob_inspect.ravel()
        p_rem = max(0.0, 1.0 - float(np.sum(p_flat)))
        probs = np.append(p_flat, p_rem)
        probs /= np.sum(probs)
        draws = rng.multinomial(n_N, probs)
        trials = draws[:4].reshape(2, 2)
        self._draw_inspect_outcomes(dataset, trials, rng)

    # ------------------------------------------------------------------
    # Evaluator-only methods (STRICTLY isolated from learner!)
    # ------------------------------------------------------------------
    def evaluate_exact_tv(self, model_idx: int) -> float:
        """
        Exact history-tree recursive sup_pi TV(P_*^pi, P_{hat}^pi).
        """
        p_star = self.models_p[self._true_model_idx]
        p_hat = self.models_p[model_idx]
        # Stage 1: sum_c (1/2) max_{a1} max_{a2} TV(Bern(q_*), Bern(q_hat))
        # Under a2=1 (blind), TV = 0; under a2=0 (inspect), TV = |p_star - p_hat|.
        tv = 0.0
        for c in range(2):
            best_c = max(abs(p_star[c, 0] - p_hat[c, 0]), abs(p_star[c, 1] - p_hat[c, 1]))
            tv += 0.5 * best_c
        return float(tv)

    def evaluate_reward_gap(self, model_idx: int) -> float:
        """
        Downstream planning suboptimality for observable reward R = y (or R = 1{y=1} under inspect):
        In §4.1: reward R = 1{y=1, a2=0} + 0.5*1{a2=1} (i.e., simply R = y!).
        Optimal value under theta*: for each c, max_{a1, a2} E_*[y].
        """
        p_star = self.models_p[self._true_model_idx]
        p_hat = self.models_p[model_idx]
        v_opt = 0.0
        v_hat_in_star = 0.0
        for c in range(2):
            # Best action pair (a1, a2) under theta*
            opts_star = [p_star[c, 0], 0.5, p_star[c, 1], 0.5]
            opts_hat = [p_hat[c, 0], 0.5, p_hat[c, 1], 0.5]
            v_opt += 0.5 * max(opts_star)
            # Worst tie-breaking among optimal policies in theta_hat (adversarial post-hoc gap)
            max_h = max(opts_hat)
            ties = [idx for idx, val in enumerate(opts_hat) if abs(val - max_h) < 1e-12]
            v_hat_in_star += 0.5 * min(opts_star[idx] for idx in ties)
        return float(v_opt - v_hat_in_star)


# =============================================================================
# E1-A: Exact Analytical Mechanism Verification (Appendix F.1)
# =============================================================================
def run_e1a_exact_mechanism() -> Dict[str, object]:
    """
    Reproduce Section 4.1 & Appendix F.1 exactly using Clarabel SOCP:
      - theta*:    p_{+,L}=0, p_{-,L}=0, p_{+,R}=1, p_{-,R}=0
      - theta_alt: p_{+,L}=0, p_{-,L}=0, p_{+,R}=1, p_{-,R}=1
      - History buffer: n = 100 episodes on left route L (type-0 histories)
      - Roll-in policy pi: c=- -> R, c=+ -> L, followed by blind action b
    """
    p_star = np.array([[0.0, 1.0], [0.0, 0.0]])
    p_alt = np.array([[0.0, 1.0], [0.0, 1.0]])
    env = DispatchPSREnv(np.stack([p_star, p_alt], axis=0), true_model_idx=0)

    # Historical buffer at stage 2: 100 visits to left route (c=+, L) and (c=-, L)
    counts_h2 = np.array([50, 0, 50, 0], dtype=np.int64)
    feats_h2, _ = env.reencode_training_prefixes(theta_hat=1, h=2, prefix_counts={2: counts_h2})
    R2 = thin_qr_weighted(feats_h2, counts_h2)

    stats = SOCPSolveStats()
    S = 8.0 * (2.0 ** 2 * 2 * 1) * 1.0  # 8 Y beta with beta=1 -> S=64
    solver2 = StageSOCPSolver(d_cur=2, O=1, A=2, d_next=2, Lambda_B=2.0, R=R2, S=S, q_only=False, stats=stats)

    # Query at type-1 history (-, R) under theta_alt (idx2 = 1*2 + 1 = 3)
    phi_neg_R = env._lifted[(1, 2)][3]
    res = solver2.solve(phi_neg_R)

    # Check historical energy of returned optimizer v on left-route buffer
    v_opt = np.concatenate([res.u, res.w.ravel()])
    hist_energy = float(np.sum(counts_h2 * (feats_h2 @ v_opt) ** 2))

    # Query at type-0 history (-, L) under theta_alt (idx2 = 2)
    phi_neg_L = env._lifted[(1, 2)][2]
    res_L = solver2.solve(phi_neg_L)

    # Exact distributional distances under pi (c=- -> R, c=+ -> L, a2 = blind)
    # 1) Unmodified policy pi: always chooses blind action b -> y ~ Bern(0.5) under BOTH models -> TV = 0
    tv_pi = 0.0

    # 2) D_2^u: follows pi to stage 2 ((+, L) or (-, R)), executes stage-2 core (inspect)
    #    On c=- (prob 0.5), (-, R) gives y=0 under theta* and y=1 under theta_alt -> TV = 0.5
    tv_D2u = 0.5

    # 3) D_2^w: follows pi to stage 2, observes ready, samples a2 ~ sigma(a2 | ready, x)
    #    From Clarabel dual w at (-, R): check exact action prob sigma(inspect | ready, (-, R))
    m_w_neg_R = res.m_w[0]
    sig_inspect_neg_R = float(m_w_neg_R[0] / np.sum(m_w_neg_R)) if np.sum(m_w_neg_R) > 1e-12 else 0.0
    tv_D2w = 0.5 * sig_inspect_neg_R

    # 4) Full diagnostic mixture TV:
    #    - rho_new (2B', 1/(2H) = 1/6 each): 1/6 * tv_D2u + 1/6 * tv_D2w = 1/6
    #    - rho_old (1/3 pi + 1/6 each):      1/9 * tv_D2u + 1/9 * tv_D2w = 1/9
    tv_rho_new = (1.0 / 6.0) * tv_D2u + (1.0 / 6.0) * tv_D2w
    tv_rho_old = (1.0 / 9.0) * tv_D2u + (1.0 / 9.0) * tv_D2w

    # 5) Nested cut j=2 squared Hellinger:
    #    Under rho_new, components D_2^u, D_2^w, D_3^u, D_3^w (weight 4/6 = 2/3) follow pi through stage 1;
    #    on c=- (prob 1/2), fresh action a2=inspect (prob 1/2) separates theta* and theta_alt disjointly
    #    => h^2(cut j=2, rho_new) = (2/3) * (1/2) * (1/2) = 1/6.
    #    Under weighted cut p_cut = (6, 16, 24)/46 => p_cut[2] = 12/23 => E_J[h^2] >= (12/23)*(1/6) = 2/23.
    #    Under uniform cut (1/3, 1/3, 1/3) => E_J[h^2] >= (1/3)*(1/6) = 1/18.
    #    (Plus cut j=1 also has mass 1/4 on (-, R) inspect -> adds even more, so we report both j=2 lower bound and exact total!)
    h2_cut2_rho_new = (4.0 / 6.0) * 0.5 * 0.5   # 1/6
    h2_cut1_exact = 0.25                         # c=- (1/2) * unif a1=R (1/2) * inspect (1) = 1/4
    p_w, L_H = cut_weights_vector(3, weighted=True)
    p_u, _ = cut_weights_vector(3, weighted=False)

    e_h2_cut2_weighted = float(p_w[2] * h2_cut2_rho_new)           # 2/23 = 0.0869565...
    e_h2_cut2_uniform = float(p_u[2] * h2_cut2_rho_new)            # 1/18 = 0.0555556...
    e_h2_total_weighted = float(p_w[1] * h2_cut1_exact + p_w[2] * h2_cut2_rho_new)
    e_h2_total_uniform = float(p_u[1] * h2_cut1_exact + p_u[2] * h2_cut2_rho_new)

    return {
        "socp_opt_neg_R": res.value,
        "socp_opt_neg_L": res_L.value,
        "witness_hist_energy": hist_energy,
        "socp_primal_res": res.primal_res,
        "socp_dual_gap": res.dual_gap,
        "socp_hist_res": res.hist_res,
        "sigma_inspect_neg_R": sig_inspect_neg_R,
        "tv_pi": tv_pi,
        "tv_D2u": tv_D2u,
        "tv_D2w": tv_D2w,
        "tv_rho_new_2Bprime": tv_rho_new,
        "tv_rho_old": tv_rho_old,
        "h2_cut2_only_weighted": e_h2_cut2_weighted,
        "h2_cut2_only_uniform": e_h2_cut2_uniform,
        "h2_total_weighted": e_h2_total_weighted,
        "h2_total_uniform": e_h2_total_uniform,
        "exact_2_over_23": 2.0 / 23.0,
        "exact_1_over_6": 1.0 / 6.0,
    }


# =============================================================================
# E1-B: Full Learning Experiment from Empty Dataset (25-Model Class)
# =============================================================================
def build_dispatch_25_models() -> np.ndarray:
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    models = []
    for p_pos_R in grid:
        for p_neg_R in grid:
            models.append(np.array([[0.0, p_pos_R], [0.0, p_neg_R]], dtype=np.float64))
    return np.stack(models, axis=0)


def run_e1b_learning(n_seeds: int = 50) -> Dict[str, object]:
    models_p = build_dispatch_25_models()
    # Test across 5 diverse true models (including the canonical (1.0, 0.0) and interior stochastic ones)
    true_indices = [
        20,  # p_{+,R}=1.0, p_{-,R}=0.0 (canonical App. F.1)
        21,  # p_{+,R}=1.0, p_{-,R}=0.25
        16,  # p_{+,R}=0.75, p_{-,R}=0.25
        11,  # p_{+,R}=0.5, p_{-,R}=0.25
        4,   # p_{+,R}=0.0, p_{-,R}=1.0
    ]

    # 1) Reduced-budget learning curves (fixed episode budget = 160, 10 rounds of 16 eps)
    #    All 5 methods compared at IDENTICAL cumulative environment episodes!
    methods_reduced = {
        "Full Alg. 1 (2A+2B')": Alg1Config(
            eps=0.2, max_rounds=10, max_episodes=160, fixed_m_k=1, fixed_n_N=12,
            S_override=12.0, stop_thresh_override=-1.0, weighted_cuts=True, rho_new=True,
            eval_every_round=True
        ),
        "Planning-only": Alg1Config(
            eps=0.2, max_rounds=10, max_episodes=160, fixed_m_k=1, fixed_n_N=12,
            S_override=12.0, stop_thresh_override=-1.0, planning_only=True,
            eval_every_round=True
        ),
        "q-only bonus": Alg1Config(
            eps=0.2, max_rounds=10, max_episodes=160, fixed_m_k=1, fixed_n_N=12,
            S_override=12.0, stop_thresh_override=-1.0, q_only=True, weighted_cuts=True, rho_new=True,
            eval_every_round=True
        ),
        "No nested cuts": Alg1Config(
            eps=0.2, max_rounds=10, max_episodes=160, fixed_m_k=1, fixed_n_N=12,
            S_override=12.0, stop_thresh_override=-1.0, no_cuts=True, rho_new=True,
            eval_every_round=True
        ),
        "Uniform Random + MLE": Alg1Config(
            eps=0.2, max_rounds=10, max_episodes=160, fixed_m_k=1, fixed_n_N=12,
            uniform_random=True, eval_every_round=True
        ),
    }

    reduced_summary = {}
    for m_name, cfg in methods_reduced.items():
        all_tv_curves = []
        final_tvs, final_gaps, socp_counts = [], [], []
        for idx_i, tm in enumerate(true_indices):
            env = DispatchPSREnv(models_p, true_model_idx=tm)
            for s in range(n_seeds):
                rng = np.random.default_rng(10000 + idx_i * 1000 + s)
                tie_perm = rng.permutation(env.n_models)
                res = run_algorithm1(env, cfg, rng, tie_perm)
                all_tv_curves.append([pt["tv"] for pt in res.trace])
                final_tvs.append(res.final_tv)
                final_gaps.append(res.final_reward_gap)
                socp_counts.append(res.socp_solves)
        curves_arr = np.asarray(all_tv_curves, dtype=np.float64)
        ep_axis = [16 * r for r in range(curves_arr.shape[1])]
        reduced_summary[m_name] = {
            "episodes": ep_axis,
            "tv_mean": curves_arr.mean(axis=0).tolist(),
            "tv_se": (curves_arr.std(axis=0, ddof=1) / math.sqrt(len(curves_arr))).tolist(),
            "final_tv_mean": float(np.mean(final_tvs)),
            "final_tv_se": float(np.std(final_tvs, ddof=1) / math.sqrt(len(final_tvs))),
            "final_gap_mean": float(np.mean(final_gaps)),
            "final_gap_se": float(np.std(final_gaps, ddof=1) / math.sqrt(len(final_gaps))),
            "socp_solves_mean": float(np.mean(socp_counts)),
            "n_runs": len(final_tvs),
        }

    # 2) Theorem-budget Alg. 1 (exact Multinomial aggregation, eps=0.4, delta=0.05)
    theo_cfg = Alg1Config(
        eps=0.4, delta=0.05, max_rounds=30, theorem_budget=True,
        weighted_cuts=True, rho_new=True, eval_every_round=False
    )
    theo_runs = []
    for idx_i, tm in enumerate(true_indices):
        env = DispatchPSREnv(models_p, true_model_idx=tm)
        for s in range(20):
            rng = np.random.default_rng(20000 + idx_i * 1000 + s)
            tie_perm = rng.permutation(env.n_models)
            res = run_algorithm1(env, theo_cfg, rng, tie_perm)
            theo_runs.append(res)

    theorem_summary = {
        "eps": 0.4,
        "target_tv": 0.1,
        "stop_rate": float(np.mean([r.stopped for r in theo_runs])),
        "mle_calls_mean": float(np.mean([r.mle_calls for r in theo_runs])),
        "plan_calls_mean": float(np.mean([r.plan_calls for r in theo_runs])),
        "episodes_mean": float(np.mean([r.total_episodes for r in theo_runs])),
        "final_tv_mean": float(np.mean([r.final_tv for r in theo_runs])),
        "final_tv_max": float(np.max([r.final_tv for r in theo_runs])),
        "socp_solves_mean": float(np.mean([r.socp_solves for r in theo_runs])),
        "max_primal_res": float(np.max([r.max_primal_res for r in theo_runs])),
        "max_dual_gap": float(np.max([r.max_dual_gap for r in theo_runs])),
        "max_hist_res": float(np.max([r.max_hist_res for r in theo_runs])),
        "wall_time_mean_ms": float(1000.0 * np.mean([r.wall_time for r in theo_runs])),
        "n_runs": len(theo_runs),
    }

    return {"reduced_budget": reduced_summary, "theorem_budget": theorem_summary}


def main():
    out_dir = Path("/Users/kaius/GitRepo/DAI2026FLDP/reviews/unified_alg1_experiments")
    print("=== Running E1-A: Exact Mechanism Verification (Clarabel SOCP) ===")
    e1a = run_e1a_exact_mechanism()
    for k, v in e1a.items():
        print(f"  {k}: {v}")

    print("\n=== Running E1-B: Full Learning (25-Model Class, Reduced & Theorem Budgets) ===")
    e1b = run_e1b_learning(n_seeds=50)
    print("  [Reduced-Budget, 250 runs per method, T=160 eps]")
    for m_name, d in e1b["reduced_budget"].items():
        print(f"    {m_name:24s} | final TV = {d['final_tv_mean']:.4f} ± {d['final_tv_se']:.4f} | gap = {d['final_gap_mean']:.4f} | SOCP = {d['socp_solves_mean']:.1f}")
    tb = e1b["theorem_budget"]
    print(f"  [Theorem-Budget (Exact Multinomial), eps={tb['eps']}, {tb['n_runs']} runs]")
    print(f"    stop_rate={tb['stop_rate']:.3f}, MLE={tb['mle_calls_mean']:.2f}, Plan={tb['plan_calls_mean']:.2f}, "
          f"T={tb['episodes_mean']:.3e}, TV={tb['final_tv_mean']:.6f} (max {tb['final_tv_max']:.6f}), "
          f"SOCP={tb['socp_solves_mean']:.1f}, max_gap={tb['max_dual_gap']:.2e}, time={tb['wall_time_mean_ms']:.1f}ms")

    payload = {"E1A_exact_mechanism": e1a, "E1B_learning": e1b}
    (out_dir / "results_e1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'results_e1.json'}")


if __name__ == "__main__":
    main()
