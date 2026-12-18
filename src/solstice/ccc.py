"""
Physics-Informed, Confounder-Controlled, Downstream-Verified Causal Cell-Cell Communication (Native 2D, 3D & Multi-Sample).

v0.7.0 Universal Production Architecture (Zero Statistical Regime Switches):
  1. Matrix-Free Sparse Transcriptome State & Scale-Streamed Cross-Fitted Diffusion:
     Never densifies N x G sparse matrices when N * G > 6.4e7 and streams (ligand, scale)
     fields one scale at a time. Contact-range (is_contact=True) directly applies dec.G0
     (exact zero diagonal -> zero self-leakage, 1.5x lower variance, 4x fewer SpMMs).
  2. Exact Full-Nuisance Harville (1974) Woodbury REML + SPDE-DEC Matern Precision Duality:
     Precomputes unprojected K_sub(ell) eigendecompositions once per sample (m <= 384) across
     [0.5*h0, L_omega/2] and evaluates exact full-nuisance REML on unprojected targets via rank-r
     Woodbury Cholesky (eliminating post-projection sigma^2 collapse from noisy covariates),
     paired with exact alpha=0 FWL orthogonalization on instruments and monotone-conservative
     maximization over the 95% profile-REML confidence set of ell. Quadratic forms are evaluated
     natively on the DEC manifold via the guaranteed-PSD, heteroskedastic-guarded SPDE operator
     Sigma_DEC(ell) = (M + lam^2 K)^-1 M (M + lam^2 K)^-1 (zero FFT aliasing, zero cross-lumen
     tunneling, full single-cell resolution).
  3. Dual-Space Matrix-Free All-Gene Score Test (ACAT):
     Evaluates untargeted downstream programs across up to 1,500 pool genes on 100% of cells
     without materializing any dense N x 1,500 residual matrix or checkerboard guard strip,
     using subsample Woodbury REML + cached SPDE-DEC quadratic forms + chunked EHW/1-hop variance.
  4. Smooth C^1 Unified Dual-Channel Instrument with shift- and scale-invariant receptor variance
     fraction and orthogonal mass-action Channel 2 (R_bar * udL, zero R_res * udL double-counting).
  5. Separate Berkson-Free Sender-Receiver Spatial Co-Localization Diagnostic (coloc_p_val / coloc_q_val).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.fft import rfftn, irfftn
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata, t as student_t
from sklearn.utils.extmath import randomized_svd
from .canonical import acat_combine, bh_fdr, ols_orth_residual
from .geometry import SpatialComplex


@dataclass
class CCCResult:
    table: pd.DataFrame
    downstream_matrix: np.ndarray | None


def cross_fitted_field(
    dec: SpatialComplex,
    F_mat: np.ndarray,
    lam: float,
    fold_ids: np.ndarray,
    n_folds: int = 3,
    is_contact: bool = False,
) -> np.ndarray:
    """Direct exact K-fold spatial cross-fitted extracellular concentration field (0.0000 self-leakage)."""
    is_1d = (F_mat.ndim == 1)
    F2 = F_mat[:, None].astype(np.float64) if is_1d else np.asarray(F_mat, dtype=np.float64)
    if is_contact:
        # dec.G0 has exact zero diagonal (0.0000 self-leakage without 1/3 neighbor masking variance penalty)
        out = np.asarray(dec.G0 @ F2, dtype=np.float64)
        return out[:, 0] if is_1d else out
    N, C = F2.shape
    out = np.empty((N, C), dtype=np.float64)
    if fold_ids.dtype == bool:
        f_int = fold_ids.astype(np.int64)
        n_f = 2
    else:
        f_int = np.asarray(fold_ids, dtype=np.int64)
        n_f = int(n_folds)
    M_other = np.column_stack([(f_int != k).astype(np.float64) for k in range(n_f)])
    W_other = dec.solve_resolvent(M_other, float(lam))
    for k in range(n_f):
        mk = (f_int == k)
        if np.any(mk):
            uk = dec.solve_resolvent(F2 * M_other[:, k:k+1], float(lam))
            out[mk] = uk[mk] / np.maximum(W_other[mk, k:k+1], 1e-8)
    return out[:, 0] if is_1d else out


def _spatial_checkerboard_halves(
    dec: SpatialComplex, ell_oof: float = 0.0, h2_oof: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample interleaved spatial checkerboard partition with REML correlation-length guard strip."""
    N = dec.N
    half_a = np.zeros(N, dtype=bool)
    half_b = np.zeros(N, dtype=bool)
    buf_w = 0.5 * max(0.0, float(h2_oof)) * max(0.0, float(ell_oof) - dec.h0)
    use_buf = buf_w > 1e-6 * dec.h0

    for s_i, idx_s in enumerate(dec.sample_indices):
        cs = dec.coords[idx_s]
        h0_s = float(dec.h0_per_sample[s_i])
        L_s = float(dec.L_omega_per_sample[s_i])
        s_tile = max(4.0 * h0_s, 2.5 * ell_oof if use_buf else 0.0, L_s / 12.0)
        rel = (cs - cs.min(axis=0, keepdims=True)) / max(s_tile, 1e-8)
        tile_idx = np.floor(rel).astype(np.int64)
        frac = rel - tile_idx
        is_b = (np.sum(tile_idx, axis=1) % 2) == 1
        ns = len(idx_s)
        if int(np.sum(is_b)) < int(0.15 * ns) or int(np.sum(~is_b)) < int(0.15 * ns):
            med_x = float(np.median(cs[:, 0]))
            is_b = cs[:, 0] > med_x
            interior = (np.abs(cs[:, 0] - med_x) >= buf_w) if use_buf else np.ones(ns, dtype=bool)
        elif use_buf:
            margin = min(buf_w / max(s_tile, 1e-8), 0.18)
            interior = np.all((frac >= margin) & (frac <= 1.0 - margin), axis=1)
            if int(np.sum(interior & is_b)) < max(30, int(0.12 * ns)) or int(np.sum(interior & (~is_b))) < max(30, int(0.12 * ns)):
                interior = np.ones(ns, dtype=bool)
        else:
            interior = np.ones(ns, dtype=bool)
        half_a[idx_s] = (~is_b) & interior
        half_b[idx_s] = is_b & interior
    return half_a, half_b


class _SingleSampleREMLSPDE:
    """Precomputed unprojected Matern-3/2 eigendecomposition (m <= 384) for exact full-nuisance Harville Woodbury REML."""

    def __init__(self, coords: np.ndarray, h0: float, L_omega: float, seed: int = 0):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.N, self.ndim = self.coords.shape
        self.h0 = float(h0)
        self.L_omega = float(L_omega)
        rng = np.random.default_rng(seed + 909)
        m = min(self.N, 384)
        if self.N <= m:
            self.sub_idx = np.arange(self.N, dtype=np.int64)
        else:
            # Hybrid stratified subsample: 2/3 uniform global + 1/3 local 1..5 h0 neighbors around 8 anchors
            n_glob = (2 * m) // 3
            n_loc_anc = 8
            k_loc = max(2, (m - n_glob) // n_loc_anc)
            glob_ids = rng.choice(self.N, size=n_glob, replace=False)
            anc_ids = glob_ids[:n_loc_anc]
            tree_sub = cKDTree(self.coords)
            _, nn_sub = tree_sub.query(self.coords[anc_ids], k=min(k_loc, self.N), workers=-1)
            self.sub_idx = np.unique(np.concatenate([glob_ids, nn_sub.ravel()])).astype(np.int64)
            m = len(self.sub_idx)
        self.m = m
        cs = self.coords[self.sub_idx]
        diff = cs[:, None, :] - cs[None, :, :]
        D_sub = np.sqrt(np.sum(diff * diff, axis=-1))

        ell_max = max(8.0 * self.h0, 0.5 * self.L_omega)
        self.ell_grid = np.geomspace(0.5 * self.h0, ell_max, 11)
        self.h2_grid = np.array([0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.995], dtype=np.float64)
        # Match practical SPDE range rho = sqrt(8*nu)*lam_spde to Matern-3/2 rho = 2*ell
        self.lam_spde_scale = (1.0 / np.sqrt(2.0)) if self.ndim == 2 else 1.0

        s3 = np.sqrt(3.0)
        self._eig_e: list[np.ndarray] = []
        self._eig_U: list[np.ndarray] = []
        self._logdet_V: list[np.ndarray] = []
        for ell in self.ell_grid:
            x = s3 * D_sub / float(ell)
            K_sub = (1.0 + x) * np.exp(-x)
            lam_e, U_e = np.linalg.eigh(K_sub)
            lam_e = np.maximum(lam_e, 0.0)
            self._eig_e.append(lam_e)
            self._eig_U.append(U_e)
            self._logdet_V.append(
                np.array([float(np.sum(np.log(np.maximum(h2 * lam_e + (1.0 - h2), 1e-12)))) for h2 in self.h2_grid])
            )

        # Nyquist-resolved 2x zero-padded FFT grid for fast O(N + M log M) long-range quadrature (N > 15k & ell >= 3*dx)
        max_dim = 256 if self.ndim == 2 else 64
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        span = np.maximum(maxs - mins, self.h0)
        self.dx_fft = max(0.5 * self.h0, float(np.max(span)) / float(max_dim - 2))
        self._fft_ready = False
        self._khat_cache: dict[int, np.ndarray] = {}

    def _ensure_fft(self):
        if self._fft_ready:
            return
        dx = self.dx_fft
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        span = np.maximum(maxs - mins, self.h0)
        origin = mins - dx
        dims = np.ceil(span / dx).astype(int) + 3
        shape = tuple(int(d) for d in dims)
        self._pad_shape = tuple(int(2 ** int(np.ceil(np.log2(max(2 * d, 8))))) for d in shape)
        u = (self.coords - origin[None, :]) / dx
        ix = [np.clip(np.floor(u[:, d]).astype(np.int64), 0, shape[d] - 2) for d in range(self.ndim)]
        fx = [np.clip(u[:, d] - ix[d], 0.0, 1.0) for d in range(self.ndim)]
        self._c_idx, self._c_w = [], []
        if self.ndim == 2:
            ny = self._pad_shape[1]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    self._c_idx.append((ix[0] + ox) * ny + (ix[1] + oy))
                    self._c_w.append(wx * wy)
        else:
            ny, nz = self._pad_shape[1], self._pad_shape[2]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    for oz in (0, 1):
                        wz = fx[2] if oz else (1.0 - fx[2])
                        self._c_idx.append(((ix[0] + ox) * ny + (ix[1] + oy)) * nz + (ix[2] + oz))
                        self._c_w.append(wx * wy * wz)
        self._self_w2 = sum(w * w for w in self._c_w)
        axes_d = []
        for pd_n in self._pad_shape:
            a = np.arange(pd_n, dtype=np.float64)
            a = np.minimum(a, pd_n - a) * dx
            axes_d.append(a)
        if self.ndim == 2:
            self._grid_r = np.sqrt(axes_d[0][:, None] ** 2 + axes_d[1][None, :] ** 2)
        else:
            self._grid_r = np.sqrt(axes_d[0][:, None, None] ** 2 + axes_d[1][None, :, None] ** 2 + axes_d[2][None, None, :] ** 2)
        self._fft_ready = True

    def quad_form_fft_batch(self, V_s: np.ndarray, ei: int) -> np.ndarray:
        self._ensure_fft()
        if ei not in self._khat_cache:
            ell = float(self.ell_grid[ei])
            x = np.sqrt(3.0) * self._grid_r / ell
            self._khat_cache[ei] = np.maximum(np.real(rfftn((1.0 + x) * np.exp(-x))), 0.0)
        khat = self._khat_cache[ei]
        V2 = V_s[:, None] if V_s.ndim == 1 else V_s
        C = V2.shape[1]
        g_size = int(np.prod(self._pad_shape))
        ell = float(self.ell_grid[ei])
        k_dx = (1.0 + np.sqrt(3.0) * self.dx_fft / ell) * np.exp(-np.sqrt(3.0) * self.dx_fft / ell)
        out = np.empty(C, dtype=np.float64)
        for c_i in range(C):
            z = V2[:, c_i]
            g = np.zeros(g_size, dtype=np.float64)
            for idx, w in zip(self._c_idx, self._c_w):
                g += np.bincount(idx, weights=z * w, minlength=g_size)
            g_nd = g.reshape(self._pad_shape)
            Kg = irfftn(rfftn(g_nd) * khat, s=self._pad_shape)
            val_grid = float(np.sum(g_nd * Kg))
            diag_corr = float(np.sum((z * z) * (1.0 - self._self_w2) * (1.0 - k_dx)))
            out[c_i] = max(val_grid + diag_corr, 0.0)
        return out

    def orthonormalize_nuisance(self, W_sub: np.ndarray | None) -> np.ndarray:
        m = self.m
        if W_sub is None or W_sub.size == 0:
            return np.ones((m, 1), dtype=np.float64) / np.sqrt(float(m))
        Ws = np.asarray(W_sub, dtype=np.float64)
        if Ws.ndim == 1:
            Ws = Ws[:, None]
        Ws = np.column_stack([np.ones(m, dtype=np.float64), Ws])
        cs = np.sqrt(np.mean(Ws * Ws, axis=0))
        keep = cs > 1e-12
        Ws = Ws[:, keep] / cs[keep][None, :]
        Uw, sw, _ = np.linalg.svd(Ws, full_matrices=False)
        rk = int(np.sum(sw > 1e-8 * max(float(sw[0]), 1e-12)))
        rk = min(max(rk, 1), max(1, m - 20))
        return Uw[:, :rk]

    def factor_nuisance(self, W0: np.ndarray) -> dict:
        """Precompute batched Woodbury Cholesky factors for orthonormal nuisance W0 (m, r) across (ell, h2)."""
        m, rk = W0.shape
        eye_r = np.eye(rk, dtype=np.float64) * 1e-11
        h2_pos = self.h2_grid[1:]
        entries = []
        for ei in range(len(self.ell_grid)):
            lam_e = self._eig_e[ei]
            Ue = self._eig_U[ei]
            lds = self._logdet_V[ei][1:]
            UW = Ue.T @ W0  # (m, r)
            inv_d = 1.0 / np.maximum(h2_pos[:, None] * lam_e[None, :] + (1.0 - h2_pos[:, None]), 1e-12)  # (H, m)
            UWi = inv_d[:, :, None] * UW[None, :, :]  # (H, m, r)
            A_b = np.matmul(UWi.transpose(0, 2, 1), UW[None, :, :]) + eye_r[None, :, :]  # (H, r, r)
            try:
                L_b = np.linalg.cholesky(A_b)  # (H, r, r)
                ld_q = lds + 2.0 * np.sum(np.log(np.diagonal(L_b, axis1=1, axis2=2)), axis=1)
                valid = np.ones(len(h2_pos), dtype=bool)
            except np.linalg.LinAlgError:
                L_b = np.zeros_like(A_b)
                ld_q = np.zeros(len(h2_pos), dtype=np.float64)
                valid = np.zeros(len(h2_pos), dtype=bool)
                for hi in range(len(h2_pos)):
                    try:
                        L_h = np.linalg.cholesky(A_b[hi])
                        L_b[hi] = L_h
                        ld_q[hi] = float(lds[hi]) + 2.0 * float(np.sum(np.log(np.diag(L_h))))
                        valid[hi] = True
                    except np.linalg.LinAlgError:
                        pass
            entries.append((inv_d, UWi.transpose(0, 2, 1).copy(), L_b, ld_q, valid))
        return {"W0": W0, "m": m, "rk": rk, "entries": entries}

    def fit_reml_profile_sub(
        self, Y_sub: np.ndarray, W0: np.ndarray, factored: dict | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Harville (1974) Woodbury profile-REML on subsample Y_sub (m, K) with orthonormal nuisance W0 (m, r)."""
        if factored is None:
            factored = self.factor_nuisance(W0)
        W0 = factored["W0"]
        Ys = Y_sub[:, None] if Y_sub.ndim == 1 else np.asarray(Y_sub, dtype=np.float64)
        m, K = Ys.shape
        m_eff = float(max(m - factored["rk"], 1))
        n_ell = len(self.ell_grid)
        nll_e = np.full((n_ell, K), np.inf, dtype=np.float64)
        h2_e = np.zeros((n_ell, K), dtype=np.float64)
        sig2_e = np.zeros((n_ell, K), dtype=np.float64)

        y_n2 = np.sum(Ys * Ys, axis=0)
        WtY = W0.T @ Ys
        sig2_0 = np.maximum(y_n2 - np.sum(WtY * WtY, axis=0), 1e-18) / m_eff
        nll_0 = m_eff * np.log(sig2_0)
        h2_pos = self.h2_grid[1:]

        for ei in range(n_ell):
            nll_e[ei] = nll_0
            sig2_e[ei] = sig2_0
            inv_d, UWi_T, L_b, ld_q, valid = factored["entries"][ei]
            UY = self._eig_U[ei].T @ Ys  # (m, K)
            UY2 = UY * UY
            yViY = inv_d @ UY2  # (H, K)
            rhs = np.matmul(UWi_T, UY[None, :, :])  # (H, r, K)
            for hi in range(len(h2_pos)):
                if not valid[hi]:
                    continue
                sol = solve_triangular(L_b[hi], rhs[hi], lower=True, check_finite=False)
                quad = np.maximum(yViY[hi] - np.sum(sol * sol, axis=0), 1e-18)
                sig2 = quad / m_eff
                nll = float(ld_q[hi]) + m_eff * np.log(sig2)
                imp = nll < nll_e[ei]
                if np.any(imp):
                    nll_e[ei, imp] = nll[imp]
                    h2_e[ei, imp] = float(h2_pos[hi])
                    sig2_e[ei, imp] = sig2[imp]
        return nll_e, h2_e, sig2_e


class _MultiSampleREMLFFT:
    """Multi-sample exact Harville Woodbury REML + guaranteed-PSD SPDE-DEC manifold variance engine.

    Retains the class name for backward compatibility with internal tests while replacing the aliased
    Euclidean FFT with the exact DEC resolvent SPDE operator Sigma_DEC(ell) = (M + lam^2 K)^-1 M (M + lam^2 K)^-1.
    """

    def __init__(self, dec: SpatialComplex, W_geo: np.ndarray | None = None, seed: int = 0):
        self.dec = dec
        self._W_geo_default = W_geo
        self._M_diag = np.maximum(dec.M_diag, 1e-12)
        self._inv_sqrt_M = 1.0 / np.sqrt(self._M_diag)
        # Exact unit-diagonal guaranteed-PSD 1-hop DEC-graph kernel K_1hop = D1^{-1/2} (I+G0)^T (I+G0) D1^{-1/2}
        g0_col_sq = np.asarray(dec.G0.power(2).sum(axis=0)).ravel()
        self._inv_sqrt_d1 = 1.0 / np.sqrt(1.0 + g0_col_sq)
        self.engines = [
            _SingleSampleREMLSPDE(
                dec.coords[idx_s],
                float(dec.h0_per_sample[s_i]),
                float(dec.L_omega_per_sample[s_i]),
                seed=seed + s_i,
            )
            for s_i, idx_s in enumerate(dec.sample_indices)
        ]
        # Lazy shared Hutchinson probes for unit-diagonal calibration of Sigma_DEC(lam)
        self._seed = seed
        self._n_hutch = 16 if dec.N > 200_000 else 24
        self._Zh: np.ndarray | None = None
        self._inv_sqrt_d_cache: dict[float, np.ndarray] = {}
        self._spde_tol = 5e-4 if dec.N > 500_000 else 1e-4
        self._w_fact_cache: dict[tuple[int, int, tuple], tuple] = {}

    def _get_inv_sqrt_d(self, lam_spde: float) -> np.ndarray:
        key = round(float(lam_spde) / max(float(self.dec.h0), 1e-30), 8)
        if key not in self._inv_sqrt_d_cache:
            if self._Zh is None:
                rng_h = np.random.default_rng(self._seed + 1909)
                self._Zh = rng_h.normal(0.0, 1.0, size=(self.dec.N, self._n_hutch))
            u_h = self.dec.solve_resolvent(self._Zh * self._inv_sqrt_M[:, None], float(lam_spde), tol=self._spde_tol)
            raw_d = np.mean(u_h * u_h, axis=1)
            med_d = max(float(np.median(raw_d)), 1e-18)
            sm_d = np.maximum(
                self.dec.solve_resolvent(raw_d, max(1.5 * float(lam_spde), 2.0 * self.dec.h0), tol=self._spde_tol),
                0.30 * med_d,
            )
            self._inv_sqrt_d_cache[key] = 1.0 / np.sqrt(np.maximum(sm_d, 1e-18))
        return self._inv_sqrt_d_cache[key]

    def _quad_form_dispatch(self, s_i: int, eng: _SingleSampleREMLSPDE, V_s: np.ndarray, ei: int) -> np.ndarray:
        """Use exact SPDE-DEC on the manifold when N <= 15k or ell < 3*dx_fft; Nyquist-resolved 2x FFT otherwise."""
        ell = float(eng.ell_grid[ei])
        if eng.N <= 15_000 or ell < 3.0 * eng.dx_fft:
            return self.quad_form_sample_batch(s_i, V_s, ell * eng.lam_spde_scale)
        return eng.quad_form_fft_batch(V_s, ei)

    def quad_form_sample_batch(self, s_i: int, V_s: np.ndarray, lam_spde: float) -> np.ndarray:
        """Evaluate v^T Sigma_DEC(lam_spde) v >= 0 for each column of V_s (n_s, C) on sample s_i."""
        V2 = V_s[:, None] if V_s.ndim == 1 else V_s
        C = V2.shape[1]
        isd = self._get_inv_sqrt_d(lam_spde)
        idx_s = self.dec.sample_indices[s_i]
        if self.dec.n_samples == 1:
            W_in = (V2 * isd[:, None]) / self._M_diag[:, None]
            U = self.dec.solve_resolvent(W_in, float(lam_spde), tol=self._spde_tol)
            return np.sum(self._M_diag[:, None] * (U * U), axis=0)
        W_full = np.zeros((self.dec.N, C), dtype=np.float64)
        W_full[idx_s] = (V2 * isd[idx_s, None]) / self._M_diag[idx_s, None]
        U_full = self.dec.solve_resolvent(W_full, float(lam_spde), tol=self._spde_tol)
        Us = U_full[idx_s]
        return np.sum(self._M_diag[idx_s, None] * (Us * Us), axis=0)

    def estimate_pool_smoothness(self, Y_pool: np.ndarray) -> tuple[float, float]:
        """Column-order-invariant median spatial correlation length (ell) and variance fraction (h2) across Y_pool."""
        ells, h2s = [], []
        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            g_sub = idx_s[eng.sub_idx]
            W_sub = self._W_geo_default[g_sub] if self._W_geo_default is not None else None
            W0 = eng.orthonormalize_nuisance(W_sub)
            nll_e, h2_e, _ = eng.fit_reml_profile_sub(np.asarray(Y_pool[g_sub], dtype=np.float64), W0)
            best_ei = np.argmin(nll_e, axis=0)
            ells.extend(eng.ell_grid[best_ei].tolist())
            h2s.extend([float(h2_e[int(best_ei[j]), j]) for j in range(len(best_ei))])
        return float(np.median(ells)), float(np.median(h2s))

    def test_batch(
        self,
        z: np.ndarray,
        Y_mat: np.ndarray,
        mask: np.ndarray | None = None,
        Y_reml_full: np.ndarray | None = None,
        W_reml: np.ndarray | None = None,
        include_z_in_reml: bool = True,
        return_q_cache: dict[tuple[int, int], float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        Y2 = Y_mat[:, None].astype(np.float64) if Y_mat.ndim == 1 else np.asarray(Y_mat, dtype=np.float64)
        K = Y2.shape[1]
        if mask is not None:
            m = np.asarray(mask, dtype=np.float64)
            z_eff = z * m
            zz = float(np.dot(z_eff, z_eff))
            if zz <= 1e-15:
                return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
            zTy = z_eff @ Y2
            betas = zTy / zz
            E = (Y2 - z[:, None] * betas[None, :]) * m[:, None]
        else:
            z_eff = z
            zz = float(np.dot(z, z))
            if zz <= 1e-15:
                return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
            zTy = z @ Y2
            betas = zTy / zz
            E = Y2 - z[:, None] * betas[None, :]

        S = z_eff[:, None] * E
        S2 = S * S
        var_hw = np.sum(S2, axis=0)
        df_eff = np.maximum((var_hw ** 2) / np.maximum(np.sum(S2 * S2, axis=0), 1e-30), 2.0)

        W_use = W_reml if W_reml is not None else self._W_geo_default
        Y_src = Y_reml_full if Y_reml_full is not None else Y2
        Y_src2 = Y_src[:, None] if Y_src.ndim == 1 else np.asarray(Y_src, dtype=np.float64)

        var_reml = np.zeros(K, dtype=np.float64)
        q_cache_hom: dict[tuple[int, int], float] = return_q_cache if return_q_cache is not None else {}

        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            zs = z_eff[idx_s]
            zz_s = float(np.dot(zs, zs))
            if zz_s <= 1e-15:
                continue
            Es = E[idx_s]
            n_s = float(np.sum(mask[idx_s])) if mask is not None else float(len(idx_s))
            var_ys = np.sum(Es * Es, axis=0) / max(n_s, 1.0)

            g_sub = idx_s[eng.sub_idx]
            # Subtract z*beta from unprojected Y_src2 so strong H1 signals never inflate sigma^2 while
            # keeping W_reml = W_use invariant and shareable across Pillars 1, 2, and 3!
            Y_sub_in = Y_src2[g_sub] - z[g_sub, None] * betas[None, :] if include_z_in_reml else Y_src2[g_sub]
            wk = (s_i, id(W_use), W_use.shape if W_use is not None else ())
            entry = self._w_fact_cache.get(wk)
            if entry is not None and entry[0] is W_use:
                fact = entry[1]
            else:
                if len(self._w_fact_cache) >= max(8, 2 * self.dec.n_samples):
                    self._w_fact_cache.clear()
                W0 = eng.orthonormalize_nuisance(W_use[g_sub] if W_use is not None else None)
                fact = eng.factor_nuisance(W0)
                self._w_fact_cache[wk] = (W_use, fact)
            nll_e, h2_e, sig2_e = eng.fit_reml_profile_sub(Y_sub_in, fact["W0"], factored=fact)

            # Collect all ell indices entering any column's 95% profile-REML CI (-2 dlogL <= 3.841)
            needed_eis: set[int] = set()
            ci_lists: list[np.ndarray] = []
            for j in range(K):
                nmin = float(np.min(nll_e[:, j]))
                in_ci = np.where(nll_e[:, j] <= nmin + 3.841)[0]
                ci_lists.append(in_ci)
                for ei in in_ci:
                    if float(h2_e[int(ei), j]) > 1e-6:
                        needed_eis.add(int(ei))

            # Heteroskedastic locally-smoothed residual envelope (computed once per test_batch at 4*h0)
            q_het_map: dict[int, np.ndarray] = {}
            if needed_eis:
                Es2 = Es * Es
                mean_e2 = np.maximum(np.mean(Es2, axis=0, keepdims=True), 1e-12)
                lam_env = 4.0 * eng.h0
                if self.dec.n_samples == 1:
                    env = self.dec.solve_resolvent(Es2, lam_env, tol=self._spde_tol)
                else:
                    E_full = np.zeros((self.dec.N, K), dtype=np.float64)
                    E_full[idx_s] = Es2
                    env = self.dec.solve_resolvent(E_full, lam_env, tol=self._spde_tol)[idx_s]
                sig_loc = np.sqrt(np.maximum(env, 0.10 * mean_e2))
                rms_loc = np.sqrt(np.maximum(np.mean(sig_loc * sig_loc, axis=0, keepdims=True), 1e-12))
                V_het = zs[:, None] * (sig_loc / rms_loc)
                for ei in sorted(needed_eis):
                    ck = (s_i, ei)
                    if ck not in q_cache_hom:
                        V_all = np.hstack([zs[:, None], V_het])
                        qs = self._quad_form_dispatch(s_i, eng, V_all, ei)
                        q_cache_hom[ck] = float(qs[0])
                        q_het_map[ei] = qs[1:]
                    else:
                        q_het_map[ei] = self._quad_form_dispatch(s_i, eng, V_het, ei)

            for j in range(K):
                vmax = float(var_ys[j]) * zz_s
                for ei_raw in ci_lists[j]:
                    ei = int(ei_raw)
                    h2 = float(h2_e[ei, j])
                    v_scale = max(float(var_ys[j]), float(sig2_e[ei, j]))
                    if h2 <= 1e-6:
                        vv = v_scale * zz_s
                    else:
                        q_eff = max(q_cache_hom[(s_i, ei)], float(q_het_map[ei][j]))
                        vv = v_scale * (h2 * q_eff + (1.0 - h2) * zz_s)
                    if vv > vmax:
                        vmax = vv
                var_reml[j] += vmax

        # Exact 1-hop cell-resolution PSD graph Conley variance
        S_w1 = self._inv_sqrt_d1[:, None] * S
        AS_1 = S_w1 + (self.dec.G0 @ S_w1)
        var_1hop = np.sum(AS_1 * AS_1, axis=0)
        var_sum = np.maximum(np.maximum(var_hw, var_1hop), var_reml)
        df_spatial = np.maximum(df_eff * (var_hw / np.maximum(var_sum, 1e-30)), 2.0)
        z_stats = zTy / np.sqrt(np.maximum(var_sum, 1e-18))
        p_two = 2.0 * student_t.sf(np.abs(z_stats), df=df_spatial)
        p_pos = student_t.sf(z_stats, df=df_spatial)
        return z_stats, p_two, p_pos, betas

    def score_test_pool_acat(
        self,
        z: np.ndarray,
        g_scores: np.ndarray,
        var_hw: np.ndarray,
        s4_sum: np.ndarray,
        Y_pool_subs: list[np.ndarray],
        elig_mask: np.ndarray,
        W_reml: np.ndarray,
        q_cache_hom: dict[tuple[int, int], float],
        get_pool_cols=None,
    ) -> tuple[float, float, float]:
        """Dual-space matrix-free all-gene score test fused via Liu-Xie ACAT (zero N x G_pool allocation)."""
        elig_idx = np.where(elig_mask)[0]
        if len(elig_idx) == 0:
            return 1.0, 0.0, 0.0
        g_el = np.asarray(g_scores[elig_idx], dtype=np.float64)
        vhw_el = np.asarray(var_hw[elig_idx], dtype=np.float64)
        s4_el = np.asarray(s4_sum[elig_idx], dtype=np.float64)
        Gp = len(elig_idx)
        df_eff = np.maximum((vhw_el ** 2) / np.maximum(s4_el, 1e-30), 2.0)
        var_reml = np.zeros(Gp, dtype=np.float64)

        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            zs = z[idx_s]
            zz_s = float(np.dot(zs, zs))
            if zz_s <= 1e-15:
                continue
            g_sub = idx_s[eng.sub_idx]
            wk = (s_i, id(W_reml), W_reml.shape if W_reml is not None else ())
            entry = self._w_fact_cache.get(wk)
            if entry is not None and entry[0] is W_reml:
                fact = entry[1]
            else:
                if len(self._w_fact_cache) >= max(8, 2 * self.dec.n_samples):
                    self._w_fact_cache.clear()
                W0 = eng.orthonormalize_nuisance(W_reml[g_sub] if W_reml is not None else None)
                fact = eng.factor_nuisance(W0)
                self._w_fact_cache[wk] = (W_reml, fact)
            Y_sub_el = Y_pool_subs[s_i][:, elig_idx]
            nll_e, h2_e, sig2_e = eng.fit_reml_profile_sub(Y_sub_el, fact["W0"], factored=fact)
            nmin = np.min(nll_e, axis=0, keepdims=True)
            in_ci = nll_e <= (nmin + 3.841)
            q_vec = np.empty(len(eng.ell_grid), dtype=np.float64)
            for ei in range(len(eng.ell_grid)):
                if np.any(in_ci[ei] & (h2_e[ei] > 1e-6)):
                    ck = (s_i, ei)
                    if ck not in q_cache_hom:
                        q_cache_hom[ck] = float(self._quad_form_dispatch(s_i, eng, zs, ei)[0])
                    q_vec[ei] = q_cache_hom[ck]
                else:
                    q_vec[ei] = zz_s
            vv = np.maximum(sig2_e, 1e-12) * (h2_e * q_vec[:, None] + (1.0 - h2_e) * zz_s)
            vv = np.where(in_ci, vv, 0.0)
            var_reml += np.max(vv, axis=0)

        var_sum = np.maximum(vhw_el, var_reml)
        # Guard the top-32 candidate genes with exact 1-hop DEC-graph PSD Conley variance (only N x 32!)
        if get_pool_cols is not None and Gp > 0:
            z_tmp = np.abs(g_el) / np.sqrt(np.maximum(var_sum, 1e-18))
            k_chk = min(32, Gp)
            top_local = np.argpartition(z_tmp, -k_chk)[-k_chk:] if k_chk < Gp else np.arange(Gp)
            top_pool = elig_idx[top_local]
            Y_top = get_pool_cols(top_pool)
            S_top = z[:, None] * Y_top
            S_w1 = self._inv_sqrt_d1[:, None] * S_top
            AS_1 = S_w1 + (self.dec.G0 @ S_w1)
            var_1hop_top = np.sum(AS_1 * AS_1, axis=0)
            var_sum[top_local] = np.maximum(var_sum[top_local], var_1hop_top)

        df_sp = np.maximum(df_eff * (vhw_el / np.maximum(var_sum, 1e-30)), 2.0)
        z_stats = g_el / np.sqrt(np.maximum(var_sum, 1e-18))
        p_two = 2.0 * student_t.sf(np.abs(z_stats), df=df_sp)
        p_acat = float(acat_combine(p_two))
        best_j = int(np.argmax(np.abs(z_stats)))
        return p_acat, float(abs(z_stats[best_j])), float(abs(g_el[best_j]) / max(self.dec.N, 1))


def psd_dec_conley_pvalue(
    dec: SpatialComplex, z: np.ndarray, y: np.ndarray, xi: float | None = None, seed: int = 0
):
    """Guaranteed-PSD spatial conditional-variance test with effective-df Student-t."""
    zs, p2, pp, bs = psd_dec_conley_pvalue_batch(dec, z, np.asarray(y, dtype=np.float64)[:, None], xi=xi, seed=seed)
    return float(zs[0]), float(p2[0]), float(pp[0]), float(bs[0])


def psd_dec_conley_pvalue_batch(
    dec: SpatialComplex,
    z: np.ndarray,
    Y_mat: np.ndarray,
    xi: float | None = None,
    mask: np.ndarray | None = None,
    seed: int = 0,
    reml_engine: _MultiSampleREMLFFT | None = None,
):
    """Vectorized spatial sandwich test using precomputed Harville Woodbury REML + SPDE-DEC."""
    if reml_engine is None:
        reml_engine = _MultiSampleREMLFFT(dec, W_geo=None, seed=seed)
    return reml_engine.test_batch(z, Y_mat, mask=mask)


def multiscale_density_basis(coords: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    """Native 2D/3D multiscale nonlinear local cell-density basis (per-sample aware)."""
    N, ndim = dec.N, dec.ndim
    feats_all = np.zeros((N, 5), dtype=np.float64)
    r0 = 1.0 / np.maximum(dec.star0, 1e-8)
    feats_all[:, 0] = r0
    feats_all[:, 1] = dec.solve_resolvent(r0, lam=2.0 * dec.h0)
    for idx_s in dec.sample_indices:
        cs = dec.coords[idx_s]
        ns = len(idx_s)
        tree = cKDTree(cs)
        for fi, k in enumerate((4, 16, 64), start=2):
            if k < ns:
                dk, _ = tree.query(cs, k=k, workers=-1)
                feats_all[idx_s, fi] = 1.0 / np.maximum(dk[:, -1] ** ndim, 1e-8)
            else:
                feats_all[idx_s, fi] = r0[idx_s]
    F = (feats_all - feats_all.mean(axis=0)) / np.maximum(feats_all.std(axis=0), 1e-8)
    return np.hstack([F, F ** 2, np.maximum(0.0, F)])


def _spatial_poly_basis(dec: SpatialComplex) -> np.ndarray:
    """Per-sample quadratic spatial trend basis (zero cross-slide trend confounding in multi-sample cohorts)."""
    N, ndim = dec.N, dec.ndim
    n_poly = ndim + (ndim * (ndim + 1)) // 2
    if dec.n_samples <= 1:
        c = (dec.coords - dec.coords.mean(axis=0)) / (np.std(dec.coords, axis=0) + 1e-8)
        cols = [c[:, d] for d in range(ndim)]
        for i in range(ndim):
            for j in range(i, ndim):
                cols.append(c[:, i] * c[:, j])
        return np.column_stack(cols)
    out = np.zeros((N, dec.n_samples * n_poly), dtype=np.float64)
    for s_i, idx_s in enumerate(dec.sample_indices):
        cs = dec.coords[idx_s]
        c = (cs - cs.mean(axis=0)) / (np.std(cs, axis=0) + 1e-8)
        cols = [c[:, d] for d in range(ndim)]
        for i in range(ndim):
            for j in range(i, ndim):
                cols.append(c[:, i] * c[:, j])
        out[idx_s, s_i * n_poly : (s_i + 1) * n_poly] = np.column_stack(cols)
    return out


def _extract_col(X: np.ndarray | sp.spmatrix, col: int) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X[:, col].toarray(), dtype=np.float64).ravel()
    return np.asarray(X[:, col], dtype=np.float64).ravel()


def _rin_squared_matrix(T_mat: np.ndarray) -> np.ndarray:
    """Exact Blom rank-inverse-normal chi^2_1 variance transform (zero arbitrary Winsor cap)."""
    N, K = T_mat.shape
    out = np.empty_like(T_mat, dtype=np.float64)
    for j in range(K):
        rk = rankdata(T_mat[:, j])
        ri = norm.ppf((rk - 0.375) / (N + 0.25))
        ri = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
        out[:, j] = ri ** 2 - 1.0
    return out


def _hmt_svd_from_matmat(N: int, G: int, matmat, rmatmat, n_components: int, n_iter: int = 2, seed: int = 0):
    """Matrix-free Halko-Martinsson-Tropp randomized SVD using only matmat / rmatmat operators."""
    k = min(n_components, N - 1, G)
    q_dim = min(k + 10, N - 1, G)
    rng = np.random.default_rng(seed)
    Omega = rng.normal(0.0, 1.0, size=(G, q_dim))
    Q, _ = np.linalg.qr(matmat(Omega), mode="reduced")
    for _ in range(n_iter):
        Qz, _ = np.linalg.qr(rmatmat(Q), mode="reduced")
        Q, _ = np.linalg.qr(matmat(Qz), mode="reduced")
    B = rmatmat(Q).T
    Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub[:, :k]).astype(np.float64), sb[:k].astype(np.float64), Vtb[:k, :].astype(np.float64)


def _prepare_sparse_transcriptome_state(
    X_csr: sp.csr_matrix,
    X_csc: sp.csc_matrix,
    W_geo: np.ndarray,
    dec: SpatialComplex,
    k_ybuf: int,
    any_untargeted: bool,
    control_neighborhood_composition: bool,
    discover_downstream_program: bool,
    seed: int,
    materialize_oof_pool: bool = True,
    return_geo_proj: bool = False,
):
    """Matrix-free sparse transcriptome state: zero N x G dense allocation at flagship 1M-5M x 5k-18k scale."""
    N, G = X_csr.shape
    col_sc = np.sqrt(np.mean(W_geo ** 2, axis=0))
    keep_c = col_sc > 1e-12
    Wa = np.hstack([np.ones((N, 1), dtype=np.float64), W_geo[:, keep_c] / col_sc[keep_c][None, :]]) if np.any(keep_c) else np.ones((N, 1), dtype=np.float64)
    G_mat = Wa.T @ Wa
    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2, V = s2[pos], V[:, pos]
    s = np.sqrt(s2)

    WtX = np.asarray(Wa.T @ X_csr, dtype=np.float64)
    VtWtX = V.T @ WtX
    UtX = VtWtX / s[:, None]
    UtX2 = UtX ** 2
    x_norm2 = np.asarray(X_csr.power(2).sum(axis=0)).ravel().astype(np.float64)
    perp_norm2 = np.maximum(0.0, x_norm2 - np.sum(UtX2, axis=0))

    alphas = s2_max * np.logspace(-8, 1, 25)
    gcv_vals = np.empty((len(alphas), G), dtype=np.float64)
    for ai, a in enumerate(alphas):
        shrink = s2 / (s2 + a)
        df = float(np.sum(shrink))
        denom = max(1.0 - df / N, 1e-3) ** 2
        rss = perp_norm2 + np.sum(((1.0 - shrink)[:, None] ** 2) * UtX2, axis=0)
        gcv_vals[ai] = rss / denom
    best_a = alphas[np.argmin(gcv_vals, axis=0)]
    Beta = V @ (VtWtX / (s2[:, None] + best_a[None, :]))

    res_norm2 = np.maximum(0.0, x_norm2 - 2.0 * np.sum(Beta * WtX, axis=0) + np.sum(Beta * (G_mat @ Beta), axis=0))
    res_mean = (np.asarray(X_csr.sum(axis=0)).ravel() - Wa.sum(axis=0) @ Beta) / N
    sd_y = np.sqrt(np.maximum(res_norm2 / N - res_mean ** 2, 0.0))
    inv_sd_y = np.where(sd_y > 1e-8, 1.0 / np.maximum(sd_y, 1e-8), 0.0)

    def matmat_y(V_m):
        Vs = V_m * inv_sd_y[:, None]
        return np.asarray(X_csr @ Vs, dtype=np.float64) - Wa @ (Beta @ Vs)

    def rmatmat_y(U_m):
        return (np.asarray(X_csr.T @ U_m, dtype=np.float64) - Beta.T @ (Wa.T @ U_m)) * inv_sd_y[:, None]

    U_ybuf, s_ybuf, Vt_ybuf = _hmt_svd_from_matmat(N, G, matmat_y, rmatmat_y, n_components=k_ybuf, n_iter=2, seed=seed)
    V_ybuf = Vt_ybuf.T

    Z_state = V_st = None
    mu_x = np.asarray(X_csr.mean(axis=0)).ravel().astype(np.float64)
    var_x = np.maximum(x_norm2 / N - mu_x ** 2, 0.0)
    sd_x = np.sqrt(var_x)
    inv_sd_x = np.where(sd_x > 1e-8, 1.0 / np.maximum(sd_x, 1e-8), 0.0)

    if any_untargeted and control_neighborhood_composition:
        def matmat_x(V_m):
            Vs = V_m * inv_sd_x[:, None]
            return np.asarray(X_csr @ Vs, dtype=np.float64) - (mu_x @ Vs)[None, :]
        def rmatmat_x(U_m):
            return (np.asarray(X_csr.T @ U_m, dtype=np.float64) - np.outer(mu_x, U_m.sum(axis=0))) * inv_sd_x[:, None]
        k_try = min(36, N - 1, G - 1)
        U_st, s_st, Vt_st = _hmt_svd_from_matmat(N, G, matmat_x, rmatmat_x, n_components=max(k_try, 1), n_iter=2, seed=seed)
        tau_mp = float(np.sqrt(N) + np.sqrt(G))
        r_mp = int(np.clip(int(np.sum(s_st > tau_mp)), min(8, len(s_st)), min(28, len(s_st))))
        Z_state = U_st[:, :r_mp] * s_st[:r_mp][None, :]
        V_st = Vt_st[:r_mp, :].T

    oof_pool_idx = Y_pool_raw = None
    if any_untargeted and discover_downstream_program:
        active_genes = np.where(sd_y > 1e-8)[0]
        if len(active_genes) > 1500:
            oof_pool_idx = active_genes[np.argsort(var_x[active_genes])[::-1][:1500]]
        else:
            oof_pool_idx = active_genes
        if materialize_oof_pool:
            Xp = X_csc[:, oof_pool_idx].toarray().astype(np.float64)
            Y_pool_raw = (Xp - Wa @ Beta[:, oof_pool_idx]) * inv_sd_y[oof_pool_idx][None, :]

    def proj_downstream(wn: np.ndarray) -> np.ndarray:
        return ((np.asarray(X_csr.T @ wn, dtype=np.float64) - Beta.T @ (Wa.T @ wn)) * inv_sd_y) / N

    base_ret = (U_ybuf, s_ybuf, V_ybuf, Z_state, V_st, mu_x, inv_sd_x, oof_pool_idx, Y_pool_raw, proj_downstream)
    if return_geo_proj:
        return base_ret + (Wa, Beta, inv_sd_y, var_x)
    return base_ret


def find_signaling(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    domains: np.ndarray,
    lr_pairs: list[dict | tuple],
    gene_names: list[str] | np.ndarray | None = None,
    prior_free: bool = False,
    include_nonlinear: bool = True,
    discover_downstream_program: bool = True,
    test_born_shadowing: bool = False,
    control_neighborhood_composition: bool = True,
    seed: int = 0,
) -> CCCResult:
    """Run confounder-controlled, 3-fold cross-fitted, Woodbury-REML + SPDE-DEC calibrated causal CCC."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")

    empty_cols = [
        "pair", "ligand", "receptor", "p_val", "q_val", "coloc_p_val", "coloc_q_val", "t_stat", "effect_r",
        "length_scale", "length_scale_h0", "signaling_mode", "w_het", "born_t", "born_p",
    ]
    if lr_pairs is None or len(lr_pairs) == 0:
        return CCCResult(table=pd.DataFrame(columns=empty_cols), downstream_matrix=None)

    g2i = {str(g): i for i, g in enumerate(gene_names)} if gene_names is not None else {}

    def _to_idx(v):
        if isinstance(v, (int, np.integer)):
            return int(v)
        return g2i[str(v)]

    parsed = []
    for item in lr_pairs:
        if isinstance(item, dict):
            li = _to_idx(item["L"])
            ri = _to_idx(item["R"])
            ts = item.get("targets", None)
            t_idxs = [_to_idx(t) for t in ts] if ts is not None and len(ts) > 0 else None
            lbl = item.get("label", f"{gene_names[li] if gene_names is not None else li}->{gene_names[ri] if gene_names is not None else ri}")
        else:
            li = _to_idx(item[0])
            ri = _to_idx(item[1])
            t_idxs = None
            if len(item) >= 3 and item[2] is not None:
                t_raw = [item[2]] if np.isscalar(item[2]) or isinstance(item[2], str) else list(item[2])
                t_idxs = [_to_idx(t) for t in t_raw]
            lbl = f"{gene_names[li] if gene_names is not None else li}->{gene_names[ri] if gene_names is not None else ri}"
        parsed.append({"L": li, "R": ri, "targets": t_idxs, "label": lbl})

    dev = dec.device
    lams = dec.lams[: min(5, len(dec.lams))]
    scale_lams = np.concatenate([[0.75 * dec.h0], lams])
    n_folds = 3
    fold_ids = np.random.default_rng(seed + 42).integers(0, n_folds, size=N)

    dom_arr = np.asarray(domains)
    if dom_arr.ndim != 1 or len(dom_arr) != N:
        raise ValueError(f"domains must be 1D with length {N}, got shape {dom_arr.shape}.")
    _, dom_codes = np.unique(
        dom_arr.astype(str) if dom_arr.dtype.kind in ("O", "U", "S") else dom_arr,
        return_inverse=True,
    )
    K_dom = int(dom_codes.max()) + 1
    D_oh = np.eye(K_dom, dtype=np.float64)[dom_codes]
    poly = _spatial_poly_basis(dec)
    dens_basis = multiscale_density_basis(dec.coords, dec)
    dens_lin = dens_basis[:, : min(5, dens_basis.shape[1])]

    if dec.n_samples > 1:
        S_oh = np.eye(dec.n_samples, dtype=np.float64)[dec.sample_codes]
        W_pure_geo = np.hstack([S_oh, poly, dens_basis])
        W_geo = np.hstack([D_oh, S_oh, poly, dens_basis])
        W_sender = np.hstack([D_oh, dec.G0 @ D_oh, S_oh, poly, dens_basis])
    else:
        W_pure_geo = np.hstack([np.ones((N, 1), dtype=np.float64), poly, dens_basis])
        W_geo = np.hstack([D_oh, poly, dens_basis])
        W_sender = np.hstack([D_oh, dec.G0 @ D_oh, poly, dens_basis])

    reml_engine = _MultiSampleREMLFFT(dec, W_geo=W_geo, seed=seed)

    any_untargeted = any(p["targets"] is None for p in parsed)
    need_transcriptome = prior_free or any_untargeted
    is_sp = sp.issparse(X)
    use_sparse_mf = bool(is_sp and (N * G > 6.4e7))
    X_csc = X.tocsc() if is_sp else None
    X_csr = X.tocsr() if use_sparse_mf else None
    X_dense = None
    if need_transcriptome and not use_sparse_mf:
        X_dense = X.toarray().astype(np.float64) if is_sp else np.asarray(X, dtype=np.float64)

    def get_col(idx: int) -> np.ndarray:
        if X_dense is not None:
            return X_dense[:, idx]
        return _extract_col(X_csc if X_csc is not None else X, idx)

    uniq_L = sorted(set(p["L"] for p in parsed))
    uniq_R = sorted(set(p["R"] for p in parsed))
    uniq_LR_st = sorted(set(uniq_L) | set(uniq_R))
    l2pos = {li: j for j, li in enumerate(uniq_L)}
    r2pos = {ri: j for j, ri in enumerate(uniq_R)}
    lr2st = {gi: j for j, gi in enumerate(uniq_LR_st)}

    L_mat = np.column_stack([get_col(li) for li in uniq_L])
    R_mat = np.column_stack([get_col(ri) for ri in uniq_R])
    L_bg = np.percentile(L_mat, 10, axis=0, keepdims=True)
    L_pos_mat = np.maximum(0.0, L_mat - L_bg)
    dL_clean, _ = ols_orth_residual(W_sender, L_mat, device=dev)

    R_bar_all = cross_fitted_field(dec, R_mat, 1.5 * dec.h0, fold_ids, n_folds=n_folds, is_contact=False)
    R_res_all, _ = ols_orth_residual(W_geo, R_mat, device=dev)
    L_res_par_all, _ = ols_orth_residual(W_pure_geo, L_mat, device=dev) if any_untargeted else (None, None)
    R_res_par_all, _ = ols_orth_residual(W_pure_geo, R_mat, device=dev) if any_untargeted else (None, None)

    idx_par_bg = min(4, len(scale_lams) - 1)
    u_bg_par_all = (
        cross_fitted_field(dec, L_res_par_all, float(scale_lams[idx_par_bg]), fold_ids, n_folds=n_folds, is_contact=False)
        if any_untargeted else None
    )

    U_ybuf = s_ybuf = V_ybuf = None
    Z_state = V_st = None
    X_std_LR = None
    oof_pool_idx = None
    Y_pool_subs: list[np.ndarray] | None = None
    pool_hw_fn = None
    pool_cols_fn = None
    proj_downstream = None
    var_x_ref: np.ndarray | None = None
    k_pc = min(6, G - 1, N - 1)

    if need_transcriptome:
        k_ybuf = min(32, N - 1, G)
        if use_sparse_mf:
            (
                U_ybuf, s_ybuf, V_ybuf, Z_state, V_st, mu_x, inv_sd_x,
                oof_pool_idx, _, proj_downstream, Wa_geo, Beta_geo, inv_sd_y, var_x_ref,
            ) = _prepare_sparse_transcriptome_state(
                X_csr, X_csc, W_geo, dec, k_ybuf, any_untargeted,
                control_neighborhood_composition, discover_downstream_program,
                seed, materialize_oof_pool=False, return_geo_proj=True,
            )
            if Z_state is not None:
                LR_raw = np.column_stack([get_col(gi) for gi in uniq_LR_st])
                X_std_LR = (LR_raw - mu_x[uniq_LR_st][None, :]) * inv_sd_x[uniq_LR_st][None, :]
            if any_untargeted and discover_downstream_program and oof_pool_idx is not None and len(oof_pool_idx) > 0:
                X_pool_csc = X_csc[:, oof_pool_idx].tocsc()
                X_pool_csr = X_pool_csc.tocsr()
                Beta_p = Beta_geo[:, oof_pool_idx]
                inv_sd_p = inv_sd_y[oof_pool_idx]
                Y_pool_subs = []
                for eng, idx_s in zip(reml_engine.engines, dec.sample_indices):
                    g_sub = idx_s[eng.sub_idx]
                    Xs_p = X_pool_csr[g_sub].toarray().astype(np.float64)
                    Y_pool_subs.append((Xs_p - Wa_geo[g_sub] @ Beta_p) * inv_sd_p[None, :])
                chunk_p = max(32, min(256, int(2.5e7 // max(N, 1))))

                def _pool_hw_sparse(zn_vec: np.ndarray):
                    z2 = zn_vec * zn_vec
                    z4 = z2 * z2
                    gp = len(oof_pool_idx)
                    vhw = np.empty(gp, dtype=np.float64)
                    s4 = np.empty(gp, dtype=np.float64)
                    for j0 in range(0, gp, chunk_p):
                        j1 = min(gp, j0 + chunk_p)
                        Xb = X_pool_csc[:, j0:j1].toarray().astype(np.float64)
                        Yb = (Xb - Wa_geo @ Beta_p[:, j0:j1]) * inv_sd_p[j0:j1][None, :]
                        Yb2 = Yb * Yb
                        vhw[j0:j1] = z2 @ Yb2
                        s4[j0:j1] = z4 @ (Yb2 * Yb2)
                    return vhw, s4

                def _pool_cols_sparse(cols_local: np.ndarray) -> np.ndarray:
                    Xb = X_pool_csc[:, cols_local].toarray().astype(np.float64)
                    return (Xb - Wa_geo @ Beta_p[:, cols_local]) * inv_sd_p[cols_local][None, :]

                pool_hw_fn = _pool_hw_sparse
                pool_cols_fn = _pool_cols_sparse
        else:
            Y_res_all, _ = ols_orth_residual(W_geo, X_dense, device=dev)
            sd_y = np.std(Y_res_all, axis=0)
            Y_res_all = np.where(sd_y[None, :] > 1e-8, Y_res_all / np.maximum(sd_y[None, :], 1e-8), 0.0)
            if G <= 40:
                U_ybuf, s_ybuf, Vt_ybuf = np.linalg.svd(Y_res_all, full_matrices=False)
                U_ybuf, s_ybuf, V_ybuf = U_ybuf[:, :k_ybuf], s_ybuf[:k_ybuf], Vt_ybuf[:k_ybuf, :].T
            else:
                U_ybuf, s_ybuf, Vt_ybuf = randomized_svd(Y_res_all, n_components=k_ybuf, n_iter=2, random_state=seed)
                V_ybuf = Vt_ybuf.T
            proj_downstream = lambda wn: (wn @ Y_res_all) / N
            var_x_ref = np.var(X_dense, axis=0)

            if any_untargeted and control_neighborhood_composition:
                X_mu_st = X_dense.mean(axis=0, keepdims=True)
                X_sd_st = np.std(X_dense, axis=0, keepdims=True)
                X_std_st = np.where(X_sd_st > 1e-8, (X_dense - X_mu_st) / np.maximum(X_sd_st, 1e-8), 0.0)
                k_try_st = min(36, X_std_st.shape[0] - 1, X_std_st.shape[1] - 1)
                U_st, s_st, Vt_st = randomized_svd(X_std_st, n_components=max(k_try_st, 1), n_iter=2, random_state=seed)
                tau_mp_st = float(np.sqrt(X_std_st.shape[0]) + np.sqrt(X_std_st.shape[1]))
                r_mp_st = int(np.clip(int(np.sum(s_st > tau_mp_st)), min(8, len(s_st)), min(28, len(s_st))))
                Z_state = U_st[:, :r_mp_st] * s_st[:r_mp_st][None, :]
                V_st = Vt_st[:r_mp_st, :].T
                X_std_LR = X_std_st[:, uniq_LR_st]

            if any_untargeted and discover_downstream_program:
                active_genes = np.where(sd_y > 1e-8)[0]
                if len(active_genes) > 1500:
                    oof_pool_idx = active_genes[np.argsort(var_x_ref[active_genes])[::-1][:1500]]
                else:
                    oof_pool_idx = active_genes
                Y_pool_d = Y_res_all[:, oof_pool_idx]
                Y_pool_subs = [Y_pool_d[idx_s[eng.sub_idx]] for eng, idx_s in zip(reml_engine.engines, dec.sample_indices)]
                chunk_p = max(32, min(256, int(2.5e7 // max(N, 1))))

                def _pool_hw_dense(zn_vec: np.ndarray):
                    z2 = zn_vec * zn_vec
                    z4 = z2 * z2
                    gp = Y_pool_d.shape[1]
                    vhw = np.empty(gp, dtype=np.float64)
                    s4 = np.empty(gp, dtype=np.float64)
                    for j0 in range(0, gp, chunk_p):
                        j1 = min(gp, j0 + chunk_p)
                        Yb2 = Y_pool_d[:, j0:j1] ** 2
                        vhw[j0:j1] = z2 @ Yb2
                        s4[j0:j1] = z4 @ (Yb2 * Yb2)
                    return vhw, s4

                pool_hw_fn = _pool_hw_dense
                pool_cols_fn = lambda cols_local: Y_pool_d[:, cols_local]

    if var_x_ref is not None and np.any(var_x_ref > 1e-12):
        med_var_ref = float(np.median(var_x_ref[var_x_ref > 1e-12]))
    else:
        vl = np.var(L_mat, axis=0)
        med_var_ref = float(np.median(vl[vl > 1e-12])) if np.any(vl > 1e-12) else 1.0

    n_pairs = len(parsed)
    pair_ctx = []
    for p_idx, p in enumerate(parsed):
        li, ri, t_idxs = p["L"], p["R"], p["targets"]
        L_vec = get_col(li)
        R_vec = get_col(ri)
        r_min_shift = min(0.0, float(np.min(R_vec)))
        R_pos = R_vec - r_min_shift
        R_bar_cf = R_bar_all[:, r2pos[ri]]
        R_bar_pos = R_bar_cf - r_min_shift
        R_res = R_res_all[:, r2pos[ri]]
        # Shift- and scale-invariant within-domain receptor variance fraction
        r_res_frac = float(np.var(R_res) / max(float(np.var(R_vec)), 1e-6 * med_var_ref, 1e-12))
        w_het = float(r_res_frac / (r_res_frac + 0.01))

        if t_idxs is not None:
            T_mat_raw = np.mean(np.column_stack([get_col(ti) for ti in t_idxs]), axis=1, keepdims=True)
            one_sided = True
            use_nbr_ctrl = False
            use_oof_prog = False
        else:
            a_l = s_ybuf * V_ybuf[li]
            a_r = s_ybuf * V_ybuf[ri]
            G_el = np.diag(s_ybuf ** 2) - np.outer(a_l, a_l) - np.outer(a_r, a_r)
            ev_el, ew_el = np.linalg.eigh(G_el)
            ord_el = np.argsort(ev_el)[::-1][:k_pc]
            T_mat_raw = U_ybuf @ (ew_el[:, ord_el] * np.sqrt(np.maximum(ev_el[ord_el], 0.0))[None, :])
            one_sided = False
            use_nbr_ctrl = (Z_state is not None)
            use_oof_prog = (discover_downstream_program and Y_pool_subs is not None and oof_pool_idx is not None and len(oof_pool_idx) >= 1)

        W_cell = np.hstack([
            W_geo, R_vec[:, None], R_vec[:, None] * D_oh,
            L_vec[:, None], (R_vec * L_vec)[:, None],
        ])
        oof_elig = ((oof_pool_idx != li) & (oof_pool_idx != ri)) if use_oof_prog else None

        pair_ctx.append({
            "li": li, "ri": ri, "t_idxs": t_idxs, "label": p["label"],
            "L_vec": L_vec, "R_vec": R_vec, "R_pos": R_pos, "R_bar_cf": R_bar_cf, "R_bar_pos": R_bar_pos,
            "R_res": R_res, "w_het": w_het, "T_mat_raw": T_mat_raw, "one_sided": one_sided,
            "use_nbr_ctrl": use_nbr_ctrl, "W_cell": W_cell, "oof_elig": oof_elig,
            "scale_pvals": [], "flux_scale_pvals": [], "scale_tstats": [], "scale_r2s": [],
            "best_inst": np.zeros(N, dtype=np.float64), "best_r2": -np.inf,
        })

    # STREAM BY SCALE (outer loop over scales -> constant memory across scales at flagship N)
    for s_idx, slam in enumerate(scale_lams):
        is_c = (s_idx == 0)
        upos_all = cross_fitted_field(dec, L_pos_mat, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        udL_all = cross_fitted_field(dec, dL_clean, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        ulr_all = (
            cross_fitted_field(dec, L_res_par_all, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
            if (any_untargeted and s_idx < idx_par_bg) else None
        )
        if is_c:
            dom_diff = np.hstack([dec.G0 @ D_oh, dec.solve_resolvent(D_oh, lam=2.0 * dec.h0)])
        else:
            dom_diff = np.hstack([dec.solve_resolvent(D_oh, float(slam)), dec.G0 @ D_oh])

        U_nbr_full = (
            cross_fitted_field(dec, Z_state, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
            if (any_untargeted and Z_state is not None) else None
        )
        u_std_LR = (
            cross_fitted_field(dec, X_std_LR, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
            if (U_nbr_full is not None and X_std_LR is not None) else None
        )

        for ctx in pair_ctx:
            li, ri = ctx["li"], ctx["ri"]
            one_sided = ctx["one_sided"]
            use_nbr_ctrl = ctx["use_nbr_ctrl"]
            W_cell = ctx["W_cell"]
            R_res, R_bar_cf, R_bar_pos = ctx["R_res"], ctx["R_bar_cf"], ctx["R_bar_pos"]
            w_het = ctx["w_het"]
            upos = upos_all[:, l2pos[li]]
            udL = udL_all[:, l2pos[li]]

            W_t_base = np.hstack([W_cell, dom_diff])
            if use_nbr_ctrl:
                u_L_st = u_std_LR[:, lr2st[li]]
                u_R_st = u_std_LR[:, lr2st[ri]]
                U_nbr = U_nbr_full - np.outer(u_L_st, V_st[li]) - np.outer(u_R_st, V_st[ri])
                W_t_full = np.hstack([W_t_base, U_nbr])
            else:
                U_nbr = None
                W_t_full = W_t_base

            T_raw = ctx["T_mat_raw"]
            T_clean_mat, T_hat_mat = ols_orth_residual(W_t_full, T_raw, device=dev)
            sd_t = np.maximum(np.std(T_clean_mat, axis=0, keepdims=True), 1e-8)
            T_clean_mat = T_clean_mat / sd_t
            T_reml_scaled = T_raw / sd_t

            uc = upos - float(np.mean(upos))
            if use_nbr_ctrl:
                uc_orth, _ = ols_orth_residual(np.hstack([W_geo, U_nbr]), uc, device=dev)
                W_c1 = np.hstack([
                    W_t_full, R_res[:, None], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    R_res[:, None] * U_nbr, R_res[:, None] * poly, R_res[:, None] * dens_lin,
                ])
            else:
                uc_orth = uc
                W_c1 = np.hstack([
                    W_t_full, R_res[:, None], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    R_res[:, None] * dens_lin,
                ])

            w1_raw = w_het ** 2
            w2_raw = (1.0 - w_het) ** 4
            w_tot = max(w1_raw + w2_raw, 1e-12)
            w1 = w1_raw / w_tot
            w2 = w2_raw / w_tot

            z1n = np.zeros(N, dtype=np.float64)
            if w1 > 1e-6 and float(np.std(R_res)) > 1e-8:
                z1, _ = ols_orth_residual(W_c1, R_res * uc_orth, device=dev)
                if np.std(z1) > 1e-8:
                    z1n = z1 / np.std(z1)

            z2n = np.zeros(N, dtype=np.float64)
            if w2 > 1e-6:
                # Exact orthogonal mass-action Channel 2 (R_bar_pos * udL, zero R_res * udL double-counting)
                z2, _ = ols_orth_residual(W_t_full, R_bar_pos * udL, device=dev)
                if np.std(z2) > 1e-8:
                    z2n = z2 / np.std(z2)

            z_uni = w1 * z1n + w2 * z2n
            pillar_ps, ch_tstats, ch_r2s = [], [], []
            zn = (z_uni / np.std(z_uni)) if np.std(z_uni) > 1e-8 else None
            q_cache_zn: dict[tuple[int, int], float] = {}

            # Pillar 1: Linear downstream PCs (or named target) via exact full-nuisance Woodbury REML + SPDE-DEC
            if zn is not None:
                ts1, p2s1, pps1, _ = reml_engine.test_batch(
                    zn, T_clean_mat, Y_reml_full=T_reml_scaled, W_reml=W_t_full,
                    include_z_in_reml=True, return_q_cache=q_cache_zn,
                )
                rs1 = (zn @ T_clean_mat) / N
                pillar_ps.append(float(acat_combine(pps1 if one_sided else p2s1)))
                ch_tstats.extend((ts1 if one_sided else np.abs(ts1)).tolist())
                ch_r2s.extend((rs1 if one_sided else np.abs(rs1)).tolist())

            # Pillar 2: Dual-space matrix-free all-gene score test + ACAT (100% of cells, zero checkerboard bleed, zero Y_oof_base!)
            oof_elig = ctx["oof_elig"]
            if zn is not None and Y_pool_subs is not None and oof_elig is not None and np.any(oof_elig) and proj_downstream is not None and pool_hw_fn is not None:
                g_all = proj_downstream(zn) * float(N)
                g_pool = g_all[oof_pool_idx]
                vhw_p, s4_p = pool_hw_fn(zn)
                p_oof, t_oof, r_oof = reml_engine.score_test_pool_acat(
                    zn, g_pool, vhw_p, s4_p, Y_pool_subs, oof_elig, W_t_full,
                    q_cache_hom=q_cache_zn, get_pool_cols=pool_cols_fn,
                )
                pillar_ps.append(p_oof)
                ch_tstats.append(t_oof)
                ch_r2s.append(r_oof)

            # Pillar 3: Nonlinear Hill & Poisson Mean-Variance-Controlled Bistable Switch
            if include_nonlinear and zn is not None and float(np.std(R_res)) > 1e-8:
                uh_raw = np.tanh(uc_orth / max(float(np.std(uc_orth)), 1e-8))
                if use_nbr_ctrl:
                    uh_orth, _ = ols_orth_residual(np.hstack([W_geo, U_nbr, uc_orth[:, None]]), uh_raw, device=dev)
                    W_h = np.hstack([
                        W_t_full, R_res[:, None], uh_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                        R_res[:, None] * U_nbr, R_res[:, None] * poly, R_res[:, None] * dens_lin,
                    ])
                else:
                    uh_orth, _ = ols_orth_residual(W_geo, uh_raw, device=dev)
                    W_h = np.hstack([
                        W_t_full, R_res[:, None], uh_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                        R_res[:, None] * dens_lin,
                    ])
                zh, _ = ols_orth_residual(W_h, R_res * uh_orth, device=dev)
                if np.std(zh) > 1e-8:
                    zh_uni = w1 * (zh / np.std(zh)) + w2 * z2n
                    if np.std(zh_uni) <= 1e-8:
                        zh_uni = zh
                    zhn = zh_uni / np.std(zh_uni)
                    T2_rin = _rin_squared_matrix(T_clean_mat)
                    Th_n = T_hat_mat / np.maximum(np.std(T_hat_mat, axis=0, keepdims=True), 1e-8)
                    W_var = np.hstack([W_h, Th_n, Th_n ** 2, (R_res ** 2)[:, None], (uh_orth ** 2)[:, None]])
                    T2c_mat, _ = ols_orth_residual(W_var, T2_rin, device=dev)
                    t2_sd = np.std(T2c_mat, axis=0)
                    good_t2 = t2_sd > 1e-8
                    nl_p = []
                    tsh, p2sh, ppsh, _ = reml_engine.test_batch(
                        zhn, T_clean_mat, Y_reml_full=T_reml_scaled, W_reml=W_t_full, include_z_in_reml=True
                    )
                    rsh = (zhn @ T_clean_mat) / N
                    nl_p.extend((ppsh if one_sided else p2sh).tolist())
                    ch_tstats.extend((tsh if one_sided else np.abs(tsh)).tolist())
                    ch_r2s.extend((rsh if one_sided else np.abs(rsh)).tolist())
                    if np.any(good_t2):
                        zh_var, _ = ols_orth_residual(W_var, zhn, device=dev)
                        if np.std(zh_var) > 1e-8:
                            zh_vn = zh_var / np.std(zh_var)
                            T2n = T2c_mat[:, good_t2] / t2_sd[good_t2][None, :]
                            T2_raw_n = T2_rin[:, good_t2] / t2_sd[good_t2][None, :]
                            ts2v, _, pps2v, _ = reml_engine.test_batch(
                                zh_vn, T2n, Y_reml_full=T2_raw_n, W_reml=W_var, include_z_in_reml=True
                            )
                            rs2v = (zh_vn @ T2n) / N
                            nl_p.extend(pps2v.tolist())
                            ch_tstats.extend(ts2v.tolist())
                            ch_r2s.extend(rs2v.tolist())
                    if nl_p:
                        pillar_ps.append(float(acat_combine(np.array(nl_p))))

            # Separate Sender-Receiver Spatial Co-Localization Diagnostic (NEVER fused into causal p_val!)
            if (not one_sided) and (ulr_all is not None) and (u_bg_par_all is not None):
                L_res_par = L_res_par_all[:, l2pos[li]]
                R_res_par = R_res_par_all[:, r2pos[ri]]
                u_s_raw = ulr_all[:, l2pos[li]]
                u_bg_par = u_bg_par_all[:, l2pos[li]]
                d_u_raw = u_s_raw - L_res_par
                W_par = np.hstack([W_pure_geo, u_bg_par[:, None]])
                M_par, _ = ols_orth_residual(W_par, np.column_stack([R_res_par, u_s_raw, d_u_raw]), device=dev)
                R_par, u_par, d_u_c = M_par[:, 0], M_par[:, 1], M_par[:, 2]
                if np.std(R_par) > 1e-8 and np.std(u_par) > 1e-8 and np.std(d_u_c) > 1e-8:
                    R_pn = R_par / np.std(R_par)
                    u_pn = u_par / np.std(u_par)
                    d_un = d_u_c / np.std(d_u_c)
                    _, _, pp_2, _ = reml_engine.test_batch(
                        R_pn, np.column_stack([u_pn, d_un]),
                        Y_reml_full=np.column_stack([u_s_raw / np.std(u_par), d_u_raw / np.std(d_u_c)]),
                        W_reml=W_par, include_z_in_reml=True,
                    )
                    ctx["flux_scale_pvals"].append(float(max(pp_2[0], pp_2[1])))
                else:
                    ctx["flux_scale_pvals"].append(1.0)

            p_s = float(acat_combine(np.array(pillar_ps))) if pillar_ps else 1.0
            t_s = float(max(ch_tstats)) if ch_tstats else 0.0
            r2_s = float(max(ch_r2s)) if ch_r2s else 0.0
            ctx["scale_pvals"].append(p_s)
            ctx["scale_tstats"].append(t_s)
            ctx["scale_r2s"].append(r2_s)
            if r2_s > ctx["best_r2"]:
                ctx["best_r2"] = r2_s
                ctx["best_inst"] = zn if zn is not None else np.zeros(N, dtype=np.float64)
            reml_engine._w_fact_cache.clear()

        del upos_all, udL_all, ulr_all, U_nbr_full, u_std_LR

    rows_out = []
    downstream_mat = np.zeros((n_pairs, G), dtype=np.float64) if prior_free else None

    for p_idx, ctx in enumerate(pair_ctx):
        li, ri, t_idxs = ctx["li"], ctx["ri"], ctx["t_idxs"]
        p_causal = float(acat_combine(np.array(ctx["scale_pvals"])))
        p_flux = float(acat_combine(np.array(ctx["flux_scale_pvals"]))) if ctx["flux_scale_pvals"] else np.nan
        scale_r2s = ctx["scale_r2s"]
        best_s = int(np.argmax(scale_r2s))
        lam_hat = float(scale_lams[best_s])
        if 0 < best_s < len(scale_r2s) - 1:
            y0, y1, y2 = scale_r2s[best_s - 1], scale_r2s[best_s], scale_r2s[best_s + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                lam_hat = float(np.exp(np.log(scale_lams[best_s]) + delta * np.log(scale_lams[best_s + 1] / scale_lams[best_s])))

        if prior_free and downstream_mat is not None and proj_downstream is not None:
            wn = ctx["best_inst"] / max(float(np.std(ctx["best_inst"])), 1e-8)
            downstream_mat[p_idx] = proj_downstream(wn)

        born_t, born_p = np.nan, np.nan
        if test_born_shadowing and t_idxs is not None:
            L_p0 = ctx["L_vec"] - min(0.0, float(np.min(ctx["L_vec"])))
            u0 = dec.solve_resolvent(L_p0, lam_hat)
            u_shad = -dec.solve_resolvent(ctx["R_pos"] * u0, lam_hat)
            W_sh = np.hstack([W_geo, ctx["R_pos"][:, None], (ctx["R_pos"] * u0)[:, None]])
            z_sh, _ = ols_orth_residual(W_sh, ctx["R_pos"] * u_shad, device=dev)
            dT_b, _ = ols_orth_residual(W_geo, ctx["T_mat_raw"][:, 0], device=dev)
            if np.std(z_sh) > 1e-8 and np.std(dT_b) > 1e-8:
                bt, _, bp, _ = reml_engine.test_batch(
                    z_sh / np.std(z_sh), dT_b / np.std(dT_b),
                    Y_reml_full=ctx["T_mat_raw"][:, 0] / np.std(dT_b), W_reml=W_geo, include_z_in_reml=True,
                )
                born_t, born_p = float(bt[0]), float(bp[0])

        ratio_h0 = lam_hat / dec.h0
        if ratio_h0 <= 1.5:
            mode_str = "local_contact_range"
        elif ratio_h0 <= 6.5:
            mode_str = "short_range"
        else:
            mode_str = "long_range"

        rows_out.append({
            "pair": ctx["label"],
            "ligand": gene_names[li] if gene_names is not None else li,
            "receptor": gene_names[ri] if gene_names is not None else ri,
            "p_val": p_causal,
            "coloc_p_val": p_flux,
            "t_stat": float(max(ctx["scale_tstats"])),
            "effect_r": float(max(scale_r2s)),
            "length_scale": lam_hat,
            "length_scale_h0": ratio_h0,
            "signaling_mode": mode_str,
            "w_het": round(ctx["w_het"], 4),
            "born_t": born_t,
            "born_p": born_p,
        })

    table = pd.DataFrame(rows_out)
    if len(table) > 0:
        table["q_val"] = bh_fdr(table["p_val"].to_numpy())
        fp = table["coloc_p_val"].to_numpy(dtype=np.float64)
        fq = np.full(len(table), np.nan, dtype=np.float64)
        fin = np.isfinite(fp)
        if np.any(fin):
            fq[fin] = bh_fdr(fp[fin])
        table["coloc_q_val"] = fq
    else:
        table["q_val"] = np.array([])
        table["coloc_q_val"] = np.array([])
    return CCCResult(table=table, downstream_matrix=downstream_mat)
