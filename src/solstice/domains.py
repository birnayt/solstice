"""
Unified Multi-Scale Spatial Domains, Micro-Niches, and Zero-Drift Out-of-Sample transform().

Architecture:
  1. Multiscale Empirical-Bayes Spatial-Coherence gene weighting (exact centered 1-hop/2-hop
     coherence on both sparse and dense inputs).
  2. Unified Measure-Valued Cell-State Lift combining exact first-moment DEC-SVD coordinates
     with higher-order Characteristic Kernel Mean Embedding (KME-RFF) weighted by (1 - rho_lag1)_+^2.
  3. Adaptive smoothing scale lam* = clip(1.45 / sqrt(max(rho_lag1, 0.08)), 1.5, 4.2) * h0
     followed by Spherical Charbonnier-Huber Ambrosio-Tortorelli (BV perp H^1).
  4. Sample-size-invariant dimensionless Silhouette maximization over K in [2, 12] when n_domains=None.
  5. Exact zero-drift out-of-sample transform(X_new, coords_new).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.utils.extmath import randomized_svd
from .canonical import fit_kme_rff_lift, transform_kme_rff
from .geometry import SpatialComplex

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False


@dataclass
class DomainResult:
    domains: np.ndarray
    embedding_bv: np.ndarray
    embedding_h1: np.ndarray
    edge_integrity: np.ndarray
    niche_score: np.ndarray
    lag1_coherence: float
    lam_ratio: float
    n_domains: int
    n_spatial_genes: int


class DomainModel:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self._fitted = False

    def _compute_spatial_gene_weights(self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix):
        """Exact centered 1-hop & 2-hop spatial coherence (sparse and dense agree to machine precision)."""
        N, G = X.shape
        if sp.issparse(X):
            X_csr = X.tocsr().astype(np.float64)
            mu = np.asarray(X_csr.mean(axis=0)).ravel()
            sum_X = mu * N
            var_g = np.maximum(np.asarray(X_csr.multiply(X_csr).sum(axis=0)).ravel() - N * (mu ** 2), 0.0)

            # Exact centered 1-hop covariance: sum_i (X_i - mu) * (G0 (X - mu))_i
            # Since G0 (X - mu) = G0 X - mu * g0_1 (where g0_1 = G0 @ 1, 1 for non-isolated, 0 for isolated):
            g0_1 = np.asarray(dec.G0.sum(axis=1)).ravel()  # (N,)
            g0_1_sum = float(np.sum(g0_1))
            G0X = dec.G0 @ X_csr
            sum_G0X = np.asarray(G0X.sum(axis=0)).ravel()
            x_g0_1 = np.asarray(X_csr.T @ g0_1).ravel()
            cov0 = (
                np.asarray(X_csr.multiply(G0X).sum(axis=0)).ravel()
                - mu * sum_G0X
                - mu * x_g0_1
                + (mu ** 2) * g0_1_sum
            )
            rho0 = cov0 / np.maximum(var_g, 1e-12)

            # Exact centered 2-hop coherence: cov(G0 Xc, G0^2 Xc) / var(G0 Xc)
            # Let g1_i = (G0 @ 1)_i, g2_i = (G0^2 @ 1)_i
            g2_1 = dec.G0 @ g0_1
            G2X = dec.G0 @ G0X
            var1 = np.maximum(
                np.asarray(G0X.multiply(G0X).sum(axis=0)).ravel()
                - 2.0 * mu * np.asarray(G0X.T @ g0_1).ravel()
                + (mu ** 2) * float(np.sum(g0_1 ** 2)),
                0.0,
            )
            cov2 = (
                np.asarray(G0X.multiply(G2X).sum(axis=0)).ravel()
                - mu * np.asarray(G0X.T @ g2_1).ravel()
                - mu * np.asarray(G2X.T @ g0_1).ravel()
                + (mu ** 2) * float(np.dot(g0_1, g2_1))
            )
            rho2 = cov2 / np.maximum(var1, 1e-12)
        else:
            X_arr = np.asarray(X, dtype=np.float64)
            if not np.all(np.isfinite(X_arr)):
                raise ValueError("Expression matrix X contains NaN or Inf values.")
            mu = X_arr.mean(axis=0)
            Xc = X_arr - mu[None, :]
            var_g = np.sum(Xc * Xc, axis=0)
            G0X = dec.G0 @ Xc
            rho0 = np.sum(Xc * G0X, axis=0) / np.maximum(var_g, 1e-12)
            G2X = dec.G0 @ G0X
            rho2 = np.sum(G0X * G2X, axis=0) / np.maximum(np.sum(G0X * G0X, axis=0), 1e-12)

        avg_deg = float(dec.G0.nnz / max(N, 1))
        se0 = 1.0 / np.sqrt(max(N * avg_deg * 0.5, 1.0))
        keep_sp = (var_g > 1e-8) & ((rho0 > 2.5 * se0) | (rho2 > 0.20))
        if int(np.sum(keep_sp)) < min(30, G):
            keep_sp = var_g > 1e-8
        if int(np.sum(keep_sp)) < 2:
            raise ValueError(f"Expression matrix must contain at least 2 non-constant genes, found {int(np.sum(keep_sp))}.")
        w_g = np.zeros(G, dtype=np.float64)
        rho_eff = np.maximum(rho0, 0.5 * np.maximum(rho2 - 0.15, 0.0))
        w_g[keep_sp] = np.sqrt(np.maximum(rho_eff[keep_sp], 0.05))
        return mu, keep_sp, w_g

    def _project_weighted_svd(
        self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, mu: np.ndarray, keep_sp: np.ndarray, w_g: np.ndarray
    ):
        N = X.shape[0]
        G_sp = int(np.sum(keep_sp))
        k_p = min(24, N - 1, G_sp - 1)
        if k_p < 1:
            raise ValueError(f"Insufficient rank for SVD (N={N}, G_spatial={G_sp}).")
        mu_k = mu[keep_sp]
        w_k = w_g[keep_sp]

        if sp.issparse(X):
            Xk = X.tocsc()[:, keep_sp].tocsr()
            if N * G_sp <= 1.2e8:
                Xw = (Xk.toarray().astype(np.float64) - mu_k[None, :]) * w_k[None, :]
                U_s, s_s, Vt_s = randomized_svd(Xw, n_components=k_p, n_iter=3, random_state=self.seed)
            else:
                from scipy.sparse.linalg import LinearOperator
                def mv(v):
                    vw = v * w_k
                    return np.asarray(Xk @ vw).ravel() - float(np.dot(mu_k, vw))
                def rmv(u):
                    return (np.asarray(Xk.T @ u).ravel() - mu_k * float(np.sum(u))) * w_k
                op = LinearOperator((N, G_sp), matvec=mv, rmatvec=rmv, dtype=np.float64)
                U_s, s_s, Vt_s = randomized_svd(op, n_components=k_p, n_iter=3, random_state=self.seed)
        else:
            # Strictly respect dec.device == "cuda" AND guarded optional torch import!
            if dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and N >= 100_000:
                Xw_t = (
                    _torch.from_numpy(np.ascontiguousarray(X[:, keep_sp], dtype=np.float32)).cuda()
                    - _torch.from_numpy(mu_k.astype(np.float32)).cuda()[None, :]
                ) * _torch.from_numpy(w_k.astype(np.float32)).cuda()[None, :]
                if G_sp <= 1024:
                    gram = (Xw_t.T @ Xw_t).to(_torch.float64)
                    eigvals, eigvecs = _torch.linalg.eigh(gram)
                    idx_top = _torch.argsort(eigvals, descending=True)[:k_p]
                    s_s = _torch.sqrt(eigvals[idx_top].clamp_min(0.0)).cpu().numpy()
                    Vt_s = eigvecs[:, idx_top].T.cpu().numpy()
                    U_s = (
                        (Xw_t @ eigvecs[:, idx_top].to(_torch.float32))
                        / _torch.from_numpy(np.maximum(s_s, 1e-12).astype(np.float32)).cuda()[None, :]
                    ).cpu().numpy().astype(np.float64)
                else:
                    U_t, s_t, V_t = _torch.svd_lowrank(Xw_t, q=k_p, niter=3)
                    U_s = U_t.cpu().numpy().astype(np.float64)
                    s_s = s_t.cpu().numpy().astype(np.float64)
                    Vt_s = V_t.T.cpu().numpy().astype(np.float64)
                del Xw_t
            else:
                Xw = (np.asarray(X, dtype=np.float64)[:, keep_sp] - mu_k[None, :]) * w_k[None, :]
                U_s, s_s, Vt_s = randomized_svd(Xw, n_components=k_p, n_iter=3, random_state=self.seed)

        cum = np.cumsum(s_s ** 2) / (np.sum(s_s ** 2) + 1e-12)
        r_use = int(np.clip(np.searchsorted(cum, 0.90) + 1, min(6, k_p), min(14, k_p)))
        Z_lin = U_s[:, :r_use] * s_s[:r_use][None, :]
        z_rms = float(np.sqrt(np.mean(np.sum(Z_lin ** 2, axis=1))) + 1e-12)
        Z_lin /= z_rms
        V_r = Vt_s[:r_use, :].T
        return Z_lin, V_r, z_rms, r_use

    def _spherical_charbonnier_at(self, dec: SpatialComplex, M_lift: np.ndarray, lam_star: float):
        U_h1 = dec.solve_resolvent(M_lift, lam=lam_star)
        U_s = U_h1 / np.maximum(np.linalg.norm(U_h1, axis=1, keepdims=True), 1e-8)
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        U_at = U_s.copy()
        v_edge = np.ones(dec.E, dtype=np.float64)
        for _ in range(2):
            j2 = np.sum((U_at[u_e] - U_at[v_e]) ** 2, axis=1)
            med = float(np.median(j2)) + 1e-12
            q75 = float(np.percentile(j2, 75)) + 1e-12
            crit = med + 4.0 * max(q75 - med, 1e-12)
            v_edge = 1.0 / np.sqrt(1.0 + np.maximum(0.0, j2 / crit - 1.0))
            w_mod = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
            U_tmp = dec.solve_resolvent(M_lift, lam=lam_star, w_override=w_mod)
            U_at = U_tmp / np.maximum(np.linalg.norm(U_tmp, axis=1, keepdims=True), 1e-8)
        return U_at, U_h1, v_edge

    def fit(self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, n_domains: int | None = None) -> DomainResult:
        N, G = X.shape
        if N != dec.N:
            raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
        if G < 2:
            raise ValueError(f"X must have at least 2 genes, got {G}.")
        mu, keep_sp, w_g = self._compute_spatial_gene_weights(dec, X)
        Z_lin, V_r, z_rms, r_use = self._project_weighted_svd(dec, X, mu, keep_sp, w_g)

        g0Z = dec.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        kme_w = float(max(0.0, 1.0 - lag1_Z) ** 2)

        rff = fit_kme_rff_lift(Z_lin, seed=self.seed)
        phi_raw = rff["phi"]
        phi_mean = phi_raw.mean(axis=0)
        phi_c = phi_raw - phi_mean[None, :]
        phi_rms = float(np.sqrt(np.mean(np.sum(phi_c ** 2, axis=1))) + 1e-12)
        phi_n = phi_c / phi_rms

        M_lift = np.hstack([Z_lin, kme_w * phi_n])
        lam_ratio = float(np.clip(1.45 / np.sqrt(max(lag1_Z, 0.08)), 1.5, 4.2))
        lam_star = lam_ratio * dec.h0

        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec, M_lift, lam_star)
        G_bg = dec.solve_resolvent(M_lift, lam=max(2.0 * dec.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        F = U_at[:, :r_use] if kme_w < 0.25 else U_at
        if F.shape[1] > 18:
            Fc = F - F.mean(axis=0, keepdims=True)
            uf, sf, vtf = randomized_svd(Fc, n_components=14, n_iter=3, random_state=self.seed)
            F_clust = uf * sf[None, :]
            self._f_proj = vtf.T
            self._f_mean = F.mean(axis=0)
        else:
            F_clust = F
            self._f_proj = None
            self._f_mean = None

        sub_idx = np.random.default_rng(self.seed).choice(N, min(N, 15_000), replace=False) if N > 15_000 else np.arange(N)
        F_sub = F_clust[sub_idx]
        if n_domains is not None:
            gmm = GaussianMixture(n_components=n_domains, covariance_type="tied", n_init=8, random_state=self.seed)
            gmm.fit(F_sub)
            k_best = n_domains
        else:
            # Dimensionless Silhouette maximization on fixed <=3,000-cell subsample (100% invariant to N!)
            rng_sil = np.random.default_rng(self.seed)
            sil_idx = rng_sil.choice(len(F_sub), min(len(F_sub), 3000), replace=False) if len(F_sub) > 3000 else np.arange(len(F_sub))
            F_sil = F_sub[sil_idx]
            best_sil = -2.0
            gmm = None
            k_best = 2
            max_k = min(12, max(2, len(F_sil) // 20))
            for K_c in range(2, max_k + 1):
                cand = GaussianMixture(n_components=K_c, covariance_type="tied", n_init=5, random_state=self.seed)
                cand.fit(F_sub)
                lab_s = cand.predict(F_sil)
                sil = float(silhouette_score(F_sil, lab_s, metric="euclidean")) if len(np.unique(lab_s)) >= 2 else -1.0
                if sil > best_sil:
                    best_sil = sil
                    gmm = cand
                    k_best = K_c

        prob = gmm.predict_proba(F_clust)
        w_bv = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec.solve_resolvent(prob, lam=1.0 * dec.h0, w_override=w_bv)
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)

        self.n_features_ = G
        self.mu = mu
        self.keep_sp = keep_sp
        self.w_g = w_g
        self.V_r = V_r
        self.z_rms = z_rms
        self.r_use = r_use
        self.rff = rff
        self.phi_mean = phi_mean
        self.phi_rms = phi_rms
        self.kme_w = kme_w
        self.lam_ratio = lam_ratio
        self.gmm = gmm
        self.n_domains = k_best
        self._fitted = True

        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            lag1_coherence=lag1_Z,
            lam_ratio=lam_ratio,
            n_domains=k_best,
            n_spatial_genes=int(np.sum(keep_sp)),
        )

    def transform(self, dec_new: SpatialComplex, X_new: np.ndarray | sp.spmatrix) -> DomainResult:
        """Exact zero-drift out-of-sample projection onto an unseen slide."""
        if not self._fitted:
            raise RuntimeError("DomainModel must be fit() before transform().")
        if X_new.shape[0] != dec_new.N:
            raise ValueError(f"X_new has {X_new.shape[0]} rows but SpatialComplex has {dec_new.N} cells.")
        if X_new.shape[1] != self.n_features_:
            raise ValueError(f"X_new has {X_new.shape[1]} genes, expected {self.n_features_} matching fit().")
        mu_k = self.mu[self.keep_sp]
        w_k = self.w_g[self.keep_sp]
        if sp.issparse(X_new):
            Xk = X_new.tocsc()[:, self.keep_sp].tocsr()
            proj = np.asarray(Xk @ (self.V_r * w_k[:, None])) - (mu_k * w_k) @ self.V_r
        else:
            X_arr = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
            proj = ((X_arr - mu_k[None, :]) * w_k[None, :]) @ self.V_r
        Z_lin = proj / self.z_rms
        phi_n = (transform_kme_rff(Z_lin, self.rff) - self.phi_mean[None, :]) / self.phi_rms
        M_lift = np.hstack([Z_lin, self.kme_w * phi_n])
        lam_star = self.lam_ratio * dec_new.h0

        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec_new, M_lift, lam_star)
        G_bg = dec_new.solve_resolvent(M_lift, lam=max(2.0 * dec_new.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        F = U_at[:, :self.r_use] if self.kme_w < 0.25 else U_at
        F_clust = (F - self._f_mean[None, :]) @ self._f_proj if self._f_proj is not None else F
        prob = self.gmm.predict_proba(F_clust)
        w_bv = dec_new.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec_new.solve_resolvent(prob, lam=1.0 * dec_new.h0, w_override=w_bv)
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)
        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            lag1_coherence=float(np.sum(Z_lin * (dec_new.G0 @ Z_lin)) / max(np.sum(Z_lin ** 2), 1e-12)),
            lam_ratio=self.lam_ratio,
            n_domains=self.n_domains,
            n_spatial_genes=int(np.sum(self.keep_sp)),
        )
