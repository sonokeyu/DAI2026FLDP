#!/usr/bin/env python3
"""
Exact Clarabel-backed SOCP solver for Algorithm 1's lifted stage bonus:

    b_{k,h}(x) = max_{v = (u, (w_{oa})_{o,a}) in K_h}  <v, phi_hat_h(x)>
                 s.t.  || R v ||_2 <= sqrt(S),

where R is the thin QR factor of the weighted historical feature matrix
diag(sqrt(C_h(x_i))) Phi_hat_h (with U = 1 single-step core tests).

For U = 1:
  - ||u||_inf <= Lambda_B / 2
  - for each o in {0,...,O-1}: sum_{a=0}^{A-1} ||w_{oa}||_inf <= Lambda_B / 2
  - ||R v||_2 <= sqrt(S)  (SecondOrderConeT(1 + m))

Supports:
  - Full lifted mode (u and w_{oa})
  - q-only ablation mode (w_{oa} = 0, keeping legitimate u dual block)
  - Exact diagnostics logging: primal feasibility residual, dual gap,
    history energy residual, solve count, and runtime.
"""

from dataclasses import dataclass, field
import time
import numpy as np
import scipy.sparse as sp
import clarabel


@dataclass
class SOCPSolveStats:
    total_solves: int = 0
    cache_hits: int = 0
    max_primal_res: float = 0.0
    max_dual_gap: float = 0.0
    max_hist_res: float = 0.0
    total_solve_time: float = 0.0
    non_optimal_count: int = 0


@dataclass
class SOCPResult:
    value: float
    u: np.ndarray               # shape (d_cur,)
    w: np.ndarray               # shape (O, A, d_next)
    m_u: float                  # ||u||_inf
    m_w: np.ndarray             # shape (O, A), ||w_{oa}||_inf
    primal_res: float
    dual_gap: float
    hist_res: float
    status: str


def thin_qr_weighted(features: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """
    Compute thin QR factor R of diag(sqrt(counts)) @ features.
    features: shape (n_unique, d)
    counts:   shape (n_unique,), nonnegative (can be 10^9+ from Multinomial aggregation)
    Returns R of shape (m, d) with m <= min(n_active, d) such that ||R v||_2 == ||diag(sqrt(c)) Phi v||_2.
    """
    if features is None or len(features) == 0:
        return np.zeros((0, 0), dtype=np.float64)
    mask = counts > 0
    if not np.any(mask):
        return np.zeros((0, features.shape[1]), dtype=np.float64)
    W_feat = features[mask] * np.sqrt(counts[mask])[:, None]
    _, R = np.linalg.qr(W_feat, mode="reduced")
    return np.ascontiguousarray(R, dtype=np.float64)


class StageSOCPSolver:
    """
    Clarabel SOCP solver for a single stage h with fixed historical QR factor R,
    history budget S, and stability constant Lambda_B (U = 1).

    Reuses the sparse constraint matrix A_mat and cone specification across all
    queries f = phi_hat_h(x) within the same frozen round!
    """

    def __init__(
        self,
        d_cur: int,
        O: int,
        A: int,
        d_next: int,
        Lambda_B: float,
        R: np.ndarray,
        S: float,
        q_only: bool = False,
        stats: SOCPSolveStats = None,
    ):
        self.d_cur = d_cur
        self.O = O
        self.A = A
        self.d_next = d_next
        self.Lambda_B = float(Lambda_B)
        self.half_LB = 0.5 * self.Lambda_B
        self.S = float(S)
        self.sqrt_S = float(np.sqrt(max(S, 0.0)))
        self.q_only = bool(q_only)
        self.stats = stats if stats is not None else SOCPSolveStats()

        self.d_v = d_cur + O * A * d_next
        if R is None or R.size == 0 or R.shape[0] == 0:
            self.R = np.zeros((0, self.d_v), dtype=np.float64)
        else:
            self.R = np.asarray(R, dtype=np.float64)
            assert self.R.shape[1] == self.d_v, f"R shape {self.R.shape} != (*, {self.d_v})"

        if self.q_only:
            self.R_eff = self.R[:, :d_cur] if self.R.shape[0] > 0 else np.zeros((0, d_cur))
            if self.R_eff.shape[0] > d_cur:
                _, self.R_eff = np.linalg.qr(self.R_eff, mode="reduced")
        else:
            self.R_eff = self.R

        self._build_clarabel_template()
        self._cache = {}

    def _build_clarabel_template(self):
        """
        Build constant P, A, b, cones for Clarabel:
            min  q^T z
            s.t. A z + s = b,   s in K
        """
        if self.q_only:
            # Decision variable z = u (dim d_cur)
            n_vars = self.d_cur
            rows = []
            cols = []
            vals = []
            b_list = []
            cones = []
            row_idx = 0

            # 1) u_j <= half_LB  and  -u_j <= half_LB
            n_lin = 2 * self.d_cur
            for j in range(self.d_cur):
                rows.append(row_idx); cols.append(j); vals.append(1.0); b_list.append(self.half_LB); row_idx += 1
                rows.append(row_idx); cols.append(j); vals.append(-1.0); b_list.append(self.half_LB); row_idx += 1
            cones.append(clarabel.NonnegativeConeT(n_lin))

            # 2) History SOC: [sqrt_S; R_eff @ u] in Q_{1 + m}
            # In Clarabel: A z + s = b, s in Q  =>  s = b - A z
            # Put b_0 = sqrt_S, A_0 = 0;  b_{1:} = 0, A_{1:} = -R_eff  => s = [sqrt_S; R_eff @ u]
            m = self.R_eff.shape[0]
            if m > 0:
                b_list.append(self.sqrt_S)
                row_idx += 1
                for r in range(m):
                    for c in range(self.d_cur):
                        val = self.R_eff[r, c]
                        if abs(val) > 1e-15:
                            rows.append(row_idx); cols.append(c); vals.append(-val)
                    b_list.append(0.0)
                    row_idx += 1
                cones.append(clarabel.SecondOrderConeT(1 + m))

            self.n_vars = n_vars
            self.P = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
            self.A_mat = sp.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars), dtype=np.float64)
            self.b_vec = np.asarray(b_list, dtype=np.float64)
            self.cones = cones
        else:
            # Decision variable z = [u (d_cur), w (O*A*d_next), t (O*A)]
            # where t_{oa} >= ||w_{oa}||_inf and sum_a t_{oa} <= half_LB
            n_w = self.O * self.A * self.d_next
            n_t = self.O * self.A
            n_vars = self.d_cur + n_w + n_t
            t_offset = self.d_cur + n_w

            rows = []
            cols = []
            vals = []
            b_list = []
            cones = []
            row_idx = 0

            # Linear nonnegative cone constraints: A z <= b  (i.e. b - A z >= 0)
            # (a) -half_LB <= u_j <= half_LB
            for j in range(self.d_cur):
                rows.append(row_idx); cols.append(j); vals.append(1.0); b_list.append(self.half_LB); row_idx += 1
                rows.append(row_idx); cols.append(j); vals.append(-1.0); b_list.append(self.half_LB); row_idx += 1

            # (b) -t_{oa} <= w_{oa, j} <= t_{oa}  <=>  w - t <= 0  and  -w - t <= 0
            for o in range(self.O):
                for a in range(self.A):
                    t_idx = t_offset + o * self.A + a
                    w_base = self.d_cur + (o * self.A + a) * self.d_next
                    for j in range(self.d_next):
                        w_idx = w_base + j
                        # w - t <= 0
                        rows.extend([row_idx, row_idx]); cols.extend([w_idx, t_idx]); vals.extend([1.0, -1.0])
                        b_list.append(0.0); row_idx += 1
                        # -w - t <= 0
                        rows.extend([row_idx, row_idx]); cols.extend([w_idx, t_idx]); vals.extend([-1.0, -1.0])
                        b_list.append(0.0); row_idx += 1
                    # t_{oa} >= 0  <=>  -t_{oa} <= 0
                    rows.append(row_idx); cols.append(t_idx); vals.append(-1.0)
                    b_list.append(0.0); row_idx += 1

            # (c) sum_a t_{oa} <= half_LB  for each o
            for o in range(self.O):
                for a in range(self.A):
                    t_idx = t_offset + o * self.A + a
                    rows.append(row_idx); cols.append(t_idx); vals.append(1.0)
                b_list.append(self.half_LB); row_idx += 1

            cones.append(clarabel.NonnegativeConeT(row_idx))

            # (d) History SOC: [sqrt_S; R @ v] in Q_{1 + m}
            m = self.R_eff.shape[0]
            if m > 0:
                b_list.append(self.sqrt_S)
                row_idx += 1
                for r in range(m):
                    for c in range(self.d_v):
                        val = self.R_eff[r, c]
                        if abs(val) > 1e-15:
                            rows.append(row_idx); cols.append(c); vals.append(-val)
                    b_list.append(0.0)
                    row_idx += 1
                cones.append(clarabel.SecondOrderConeT(1 + m))

            self.n_vars = n_vars
            self.P = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
            self.A_mat = sp.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars), dtype=np.float64)
            self.b_vec = np.asarray(b_list, dtype=np.float64)
            self.cones = cones

        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.tol_gap_abs = 1e-9
        self.settings.tol_gap_rel = 1e-9
        self.settings.tol_feas = 1e-9
        self.settings.max_iter = 200

    def solve(self, phi: np.ndarray, cache_key=None) -> SOCPResult:
        """
        Solve max_{v in K_h, ||Rv||_2 <= sqrt(S)} <v, phi>.
        """
        if cache_key is not None and cache_key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[cache_key]

        phi = np.asarray(phi, dtype=np.float64)
        assert phi.shape == (self.d_v,), f"phi shape {phi.shape} != ({self.d_v},)"

        q_vec = np.zeros(self.n_vars, dtype=np.float64)
        if self.q_only:
            q_vec[:self.d_cur] = -phi[:self.d_cur]
        else:
            q_vec[:self.d_v] = -phi

        t0 = time.perf_counter()
        solver = clarabel.DefaultSolver(self.P, q_vec, self.A_mat, self.b_vec, self.cones, self.settings)
        sol = solver.solve()
        dt = time.perf_counter() - t0

        self.stats.total_solves += 1
        self.stats.total_solve_time += dt

        status_str = str(sol.status)
        if "Solved" not in status_str and "AlmostSolved" not in status_str:
            self.stats.non_optimal_count += 1
            # Safe fallback: zero feasible certificate
            res = SOCPResult(
                value=0.0,
                u=np.zeros(self.d_cur),
                w=np.zeros((self.O, self.A, self.d_next)),
                m_u=0.0,
                m_w=np.zeros((self.O, self.A)),
                primal_res=0.0,
                dual_gap=0.0,
                hist_res=0.0,
                status=status_str,
            )
            if cache_key is not None:
                self._cache[cache_key] = res
            return res

        z = np.asarray(sol.x, dtype=np.float64)
        if self.q_only:
            u = z[:self.d_cur].copy()
            w = np.zeros((self.O, self.A, self.d_next), dtype=np.float64)
            v = np.concatenate([u, w.ravel()])
            # Check exact feasibility & inward projection if tiny numerical overshoot
            u_norm = float(np.max(np.abs(u))) if u.size > 0 else 0.0
            scale = 1.0
            if u_norm > self.half_LB:
                scale = min(scale, self.half_LB / u_norm)
            hist_norm = float(np.linalg.norm(self.R_eff @ u)) if self.R_eff.shape[0] > 0 else 0.0
            hist_res = max(0.0, hist_norm - self.sqrt_S)
            if hist_norm > self.sqrt_S and self.sqrt_S > 0:
                scale = min(scale, self.sqrt_S / hist_norm)
            elif hist_norm > 0 and self.sqrt_S == 0:
                scale = 0.0
            if scale < 1.0:
                u *= scale
                v = np.concatenate([u, w.ravel()])
            m_u = float(np.max(np.abs(u))) if u.size > 0 else 0.0
            m_w = np.zeros((self.O, self.A), dtype=np.float64)
            val = float(max(0.0, np.dot(u, phi[:self.d_cur])))
        else:
            v = z[:self.d_v].copy()
            u = v[:self.d_cur].copy()
            w = v[self.d_cur:].reshape(self.O, self.A, self.d_next).copy()
            m_u = float(np.max(np.abs(u))) if u.size > 0 else 0.0
            m_w = np.max(np.abs(w), axis=2) if self.d_next > 0 else np.zeros((self.O, self.A))
            # Check exact feasibility & inward shrink if tiny solver tolerance overshoot
            scale = 1.0
            if m_u > self.half_LB:
                scale = min(scale, self.half_LB / m_u)
            row_sums = np.sum(m_w, axis=1)
            max_row = float(np.max(row_sums)) if row_sums.size > 0 else 0.0
            if max_row > self.half_LB:
                scale = min(scale, self.half_LB / max_row)
            hist_norm = float(np.linalg.norm(self.R_eff @ v)) if self.R_eff.shape[0] > 0 else 0.0
            hist_res = max(0.0, hist_norm - self.sqrt_S)
            if hist_norm > self.sqrt_S and self.sqrt_S > 0:
                scale = min(scale, self.sqrt_S / hist_norm)
            elif hist_norm > 0 and self.sqrt_S == 0:
                scale = 0.0
            if scale < 1.0:
                u *= scale
                w *= scale
                v *= scale
                m_u *= scale
                m_w *= scale
            val = float(max(0.0, np.dot(v, phi)))

        primal_res = float(max(0.0, sol.r_prim))
        dual_gap = float(abs(sol.obj_val - sol.obj_val_dual))

        self.stats.max_primal_res = max(self.stats.max_primal_res, primal_res)
        self.stats.max_dual_gap = max(self.stats.max_dual_gap, dual_gap)
        self.stats.max_hist_res = max(self.stats.max_hist_res, hist_res)

        res = SOCPResult(
            value=val,
            u=u,
            w=w,
            m_u=m_u,
            m_w=m_w,
            primal_res=primal_res,
            dual_gap=dual_gap,
            hist_res=hist_res,
            status=status_str,
        )
        if cache_key is not None:
            self._cache[cache_key] = res
        return res
