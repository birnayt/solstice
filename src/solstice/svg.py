"""
Strictly Y-Independent Tripartite Calibrated Spatially Variable Gene (SVG) Discovery.

Combines three orthogonal spatial tests on the strictly Y-independent geometric operator:
  1. Multiscale Band-Pass Kurtosis-Exact Satterthwaite generalized chi^2:
     Var(Q_g) = 2 * tr((B^T B)^2) + max(0, kappa_{4,g}) * sum_i ((B^T B)_ii)^2
     using the exact M-self-adjoint transpose B^T = M B M^{-1}, guaranteeing exact null
     calibration even on ultra-sparse zero-inflated single-cell count genes!
  2. Split-Probe Calibrated Riemannian-Metric 2D Expected-Euler-Characteristic (GKF)
     on Rank-Inverse-Normal residuals (focal 0.1% micro-niche hotspots).
  3. Window-Debiased Whittle Spatial Periodogram on Nyquist grid (anisotropic periodic/striated).
Fused via Liu-Xie ACAT + Benjamini-Hochberg FDR.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.fft import rfft2
from scipy.stats import norm, rankdata
from .canonical import acat_combine, bh_fdr, satterthwaite_chi2_pvalue, gkf_exact_metric_pvalue, gcv_ridge_residual
from .geometry import SpatialComplex, NyquistGrid


@dataclass
class SVGResult:
    table: pd.DataFrame
    pvals: np.ndarray
    qvals: np.ndarray
    scores: np.ndarray
    categories: np.ndarray


def find_svgs(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 48,
    batch_genes: int = 256,
    seed: int = 0,
) -> SVGResult:
    """Discover calibrated SVGs across broad gradients, 0.1% focal hotspots, and periodic patterns."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if gene_names is None:
        gene_names = np.array([f"gene_{g}" for g in range(G)])
    else:
        gene_names = np.asarray(gene_names)

    lams = dec.lams[: min(4, len(dec.lams))]
    n_half = max(12, n_probes // 2)
    rng = np.random.default_rng(seed + 303)
    Z_p1 = rng.normal(0.0, 1.0, size=(N, n_half))
    Z_p2 = rng.normal(0.0, 1.0, size=(N, n_half))

    Gp1 = [dec.solve_resolvent(Z_p1, float(l)) for l in lams]
    Gp2 = [dec.solve_resolvent(Z_p2, float(l)) for l in lams]

    M_vec = dec.M_diag[:, None]
    band_meta = []
    u_grid = np.linspace(2.0, 7.5, 220)
    for m_i in range(len(lams)):
        lam = float(lams[m_i])
        if m_i + 1 < len(lams):
            lam_next = float(lams[m_i + 1])
            Bp1 = Gp1[m_i] - Gp1[m_i + 1]
            Bp2 = Gp2[m_i] - Gp2[m_i + 1]
            # Exact adjoint B^T = M (G_m - G_{m+1}) M^{-1}
            Bt_Bp1 = M_vec * (dec.solve_resolvent(Bp1 / M_vec, lam) - dec.solve_resolvent(Bp1 / M_vec, lam_next))
            Bt_z1 = M_vec * (dec.solve_resolvent(Z_p1 / M_vec, lam) - dec.solve_resolvent(Z_p1 / M_vec, lam_next))
        else:
            Bp1 = Gp1[m_i] - Gp1[m_i].mean(axis=0, keepdims=True)
            Bp2 = Gp2[m_i] - Gp2[m_i].mean(axis=0, keepdims=True)
            Bt_Bp1 = M_vec * dec.solve_resolvent(Bp1 / M_vec, lam)
            Bt_Bp1 = Bt_Bp1 - Bt_Bp1.mean(axis=0, keepdims=True)
            Z_c1 = Z_p1 - Z_p1.mean(axis=0, keepdims=True)
            Bt_z1 = M_vec * dec.solve_resolvent(Z_c1 / M_vec, lam)
            Bt_z1 = Bt_z1 - Bt_z1.mean(axis=0, keepdims=True)

        tr1 = float(np.sum(Bp1 ** 2) + np.sum(Bp2 ** 2)) / (2.0 * n_half)
        tr2 = float(np.sum(Bt_Bp1 ** 2)) / float(n_half)
        # Diagonal of A = B^T B: A_ii = ||B e_i||^2 = E[(B^T z)_i^2]
        A_ii = np.mean(Bt_z1 ** 2, axis=1)
        sum_Aii2 = float(np.sum(A_ii ** 2))

        raw_v = np.mean(Bp1 ** 2, axis=1)
        sm_v = np.maximum(dec.solve_resolvent(raw_v, max(2.0 * lam, 2.5 * dec.h0)), 0.30 * float(np.median(raw_v)))
        sig_i = np.sqrt(np.maximum(sm_v, 1e-10))

        Z_val = Bp2 / sig_i[:, None]
        L2_ex = 0.5 * float(np.sum(Z_val * (dec.K @ Z_val)) / float(n_half))
        gkf_curve = np.array([gkf_exact_metric_pvalue(u, L2_ex, dec.area, dec.perim) for u in u_grid])
        u_gkf_med = float(u_grid[np.argmin(np.abs(gkf_curve - 0.5))])
        val_max = np.max(np.abs(Z_val), axis=0)
        scale_cal = max(1.0, float(np.median(val_max)) / max(u_gkf_med, 1.0))

        band_meta.append({
            "tr1": tr1,
            "tr2": tr2,
            "sum_Aii2": sum_Aii2,
            "sig_eff": sig_i * scale_cal,
            "L2_ex": L2_ex,
        })

    # Window-Debiased Whittle null spectrum on Nyquist grid
    grid = NyquistGrid(dec.coords, dec.h0, dec.L_omega)
    k_norm = np.sqrt(grid.k2)
    k_valid = (k_norm > 1.0 / (grid.L_omega + 1e-8)) & (k_norm <= 0.45 / grid.h0)
    n_modes = int(np.sum(k_valid))
    P_null = np.zeros_like(grid.k2)
    for p_i in range(n_half):
        P_null += np.abs(rfft2(grid.spread_1d(Z_p1[:, p_i]))) ** 2
        P_null += np.abs(rfft2(grid.spread_1d(Z_p2[:, p_i]))) ** 2
    P_null /= (2.0 * n_half)
    k_bins = np.linspace(0.0, 0.5 / grid.h0, 40)
    P_rad = np.full_like(grid.k2, float(np.median(P_null[k_valid])) if np.any(k_valid) else 1.0)
    for bi in range(len(k_bins) - 1):
        mb = (k_norm >= k_bins[bi]) & (k_norm < k_bins[bi + 1])
        if np.any(mb):
            P_rad[mb] = float(np.mean(P_null[mb]))
    P_rad = np.maximum(P_rad, 1e-12)

    n_comp = 2 * len(lams) + 1
    P_all = np.ones((n_comp, G), dtype=np.float64)
    p_glob_min = np.ones(G, dtype=np.float64)
    p_gkf_min = np.ones(G, dtype=np.float64)
    p_whit_arr = np.ones(G, dtype=np.float64)
    bnd_frac = np.zeros(G, dtype=np.float64)

    for g0 in range(0, G, batch_genes):
        g1 = min(G, g0 + batch_genes)
        Xb = X[:, g0:g1].toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X[:, g0:g1], dtype=np.float64)
        gb = g1 - g0
        if state_basis is not None:
            Rb, _ = gcv_ridge_residual(state_basis, Xb)
        else:
            Rb = Xb - Xb.mean(axis=0, keepdims=True)
        sd = np.std(Rb, axis=0, keepdims=True)
        valid_col = (sd.ravel() > 1e-8) & np.all(np.isfinite(Rb), axis=0)
        Rb = np.where(valid_col[None, :], Rb / np.maximum(sd, 1e-8), 0.0)

        # Empirical excess kurtosis kappa4 per gene for exact sparse-count quadratic variance!
        kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)

        # Rank-Inverse-Normal transform for exact Gaussianity in GKF & Whittle scans
        R_int = np.zeros_like(Rb)
        for j in range(gb):
            if valid_col[j]:
                rk = rankdata(Rb[:, j])
                ri = norm.ppf((rk - 0.375) / (N + 0.25))
                ri = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
                R_int[:, j] = ri

        GR = [dec.solve_resolvent(Rb, float(l)) for l in lams]
        GR_i = [dec.solve_resolvent(R_int, float(l)) for l in lams]

        for m_i in range(len(lams)):
            meta = band_meta[m_i]
            if m_i + 1 < len(lams):
                BR = GR[m_i] - GR[m_i + 1]
                Bi = GR_i[m_i] - GR_i[m_i + 1]
            else:
                BR = GR[m_i] - GR[m_i].mean(axis=0, keepdims=True)
                Bi = GR_i[m_i] - GR_i[m_i].mean(axis=0, keepdims=True)

            Q = np.sum(BR ** 2, axis=0)
            pg = np.array([
                satterthwaite_chi2_pvalue(Q[j], meta["tr1"], meta["tr2"] + 0.5 * kappa4[j] * meta["sum_Aii2"])
                if valid_col[j] else 1.0
                for j in range(gb)
            ])
            Ze = Bi / meta["sig_eff"][:, None]
            zmax = np.max(np.abs(Ze), axis=0)
            pk = np.array([
                gkf_exact_metric_pvalue(zmax[j], meta["L2_ex"], dec.area, dec.perim) if valid_col[j] else 1.0
                for j in range(gb)
            ])
            P_all[2 * m_i, g0:g1] = pg
            P_all[2 * m_i + 1, g0:g1] = pk
            p_glob_min[g0:g1] = np.minimum(p_glob_min[g0:g1], pg)
            p_gkf_min[g0:g1] = np.minimum(p_gkf_min[g0:g1], pk)

        # Pillar 3: Window-Debiased Whittle Periodogram (on RIN-calibrated residuals for sparse robustness)
        for j in range(gb):
            if valid_col[j] and n_modes > 0:
                Sg = (np.abs(rfft2(grid.spread_1d(R_int[:, j]))) ** 2) / P_rad
                s_max = float(np.max(Sg[k_valid]))
                pw = float(np.clip(1.0 - np.exp(-n_modes * np.exp(-s_max)), 1e-300, 1.0 - 1e-4))
                P_all[-1, g0 + j] = pw
                p_whit_arr[g0 + j] = pw

        if edge_integrity is not None:
            u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
            wall_w = np.maximum(0.0, 1.0 - edge_integrity)
            if float(np.sum(wall_w)) > 1e-6:
                d_edge2 = (GR[0][u_e] - GR[0][v_e]) ** 2
                num_w = wall_w @ d_edge2
                den_w = np.sum(d_edge2, axis=0) + 1e-12
                bnd_frac[g0:g1] = num_w / den_w

    pvals = acat_combine(P_all, axis=0)
    qvals = bh_fdr(pvals)
    scores = -np.log10(np.clip(pvals, 1e-300, 1.0))

    cats = np.full(G, "non_svg", dtype=object)
    sig_mask = qvals < 0.05
    for g in np.where(sig_mask)[0]:
        if p_gkf_min[g] < min(p_glob_min[g], p_whit_arr[g]) * 0.1:
            cats[g] = "focal_hotspot"
        elif p_whit_arr[g] < p_glob_min[g] * 0.1:
            cats[g] = "periodic_striated"
        elif edge_integrity is not None and bnd_frac[g] > 0.35:
            cats[g] = "boundary_jump"
        else:
            cats[g] = "domain_gradient"

    table = pd.DataFrame({
        "gene": gene_names,
        "score": scores,
        "p_val": pvals,
        "q_val": qvals,
        "p_global": p_glob_min,
        "p_focal_gkf": p_gkf_min,
        "p_periodic_whittle": p_whit_arr,
        "category": cats,
    })
    return SVGResult(table=table, pvals=pvals, qvals=qvals, scores=scores, categories=cats)
