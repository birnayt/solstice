"""
Strictly Y-Independent Tripartite Calibrated Spatially Variable Gene (SVG) Discovery (Native 2D, 3D & Multi-Sample).

v0.7.0 Universal Production Architecture:
  1. Multiscale Band-Pass Kurtosis-Exact Satterthwaite generalized chi^2:
     Var(Q_g) = 2 * tr((B^T B)^2) + max(0, kappa_{4,g}) * sum_i ((B^T B)_ii)^2.
  2. Split-Probe Calibrated Riemannian-Metric 2D/3D Expected-Euler-Characteristic (GKF)
     fusing Rank-Inverse-Normal band-pass residuals (dense/heavy-tailed) with the outlier-invariant
     Leave-Self-Out (LSO) Binary-Indicator Bennett bound on the pole-free Matern-1 resolvent R_lam^2
     via Liu-Xie ACAT (exact sparse null control + high power on weak sparse hotspots).
  3. Streaming All-Tile Welch-Tiled Full-Resolution Window-Debiased 2D/3D Whittle Spatial Periodogram
     with exact Hermitian unique_mask deduplication, Gamma-Satterthwaite probe-variance calibration
     for averaged Welch spectra, and Nyquist frequency bound k_hi = min(0.45 / h0, 0.90 * k_nyq).
  4. Uncapped dyadic scale ladder, per-connected-component centering on the coarsest band, exact sparse O(nnz log nnz)
     rank-inverse-normal transform, and scale-streamed N-adaptive gene batching.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import gamma, norm, rankdata
from .canonical import acat_combine, bh_fdr, satterthwaite_chi2_pvalue, gkf_exact_metric_pvalue, gcv_ridge_residual
from .geometry import SpatialComplex, NyquistGrid


@dataclass
class SVGResult:
    table: pd.DataFrame
    pvals: np.ndarray
    qvals: np.ndarray
    scores: np.ndarray
    categories: np.ndarray


def _center_by_sample(Xb: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    if dec.n_samples <= 1:
        return Xb - Xb.mean(axis=0, keepdims=True)
    Xc = Xb.copy()
    for idx_s in dec.sample_indices:
        Xc[idx_s] -= Xc[idx_s].mean(axis=0, keepdims=True)
    return Xc


def _build_component_projector(dec: SpatialComplex):
    """Exact ker(K) projector (per-connected-component centering; subsumes sample centering and zeros isolated nodes)."""
    n_comp, labels = connected_components(dec.G0, directed=False, return_labels=True)
    if n_comp <= 1:
        return 1, labels, None
    counts = np.bincount(labels, minlength=n_comp).astype(np.float64)
    inv_counts = 1.0 / np.maximum(counts, 1.0)
    return n_comp, labels, inv_counts


def _center_by_component(Xb: np.ndarray, n_comp: int, labels: np.ndarray, inv_counts: np.ndarray | None) -> np.ndarray:
    if n_comp <= 1 or inv_counts is None:
        return Xb - Xb.mean(axis=0, keepdims=True)
    sums = np.zeros((n_comp, Xb.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, Xb)
    means = sums * inv_counts[:, None]
    return Xb - means[labels]


def _sparse_rin_col(col_csc: sp.csc_matrix, N: int) -> np.ndarray:
    """Exact Blom rank-inverse-normal on a single sparse CSC column in O(nnz log nnz)."""
    data = col_csc.data
    idx = col_csc.indices
    nz = data != 0.0
    if not np.all(nz):
        data = data[nz]
        idx = idx[nz]
    nnz = len(data)
    n_zero = N - nnz
    n_neg = int(np.sum(data < 0.0)) if nnz > 0 else 0
    rk_zero = n_neg + 0.5 * (n_zero + 1.0)
    ri_zero = float(norm.ppf((rk_zero - 0.375) / (N + 0.25)))
    ri = np.full(N, ri_zero, dtype=np.float64)
    if nnz > 0:
        rk_nz = rankdata(data)
        rk_nz = np.where(data > 0.0, rk_nz + n_zero, rk_nz)
        ri[idx] = norm.ppf((rk_nz - 0.375) / (N + 0.25))
    return (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)


def _sidak_from_min_p(p1: float, n_modes: int) -> float:
    lam = float(n_modes) * float(np.clip(p1, 1e-300, 1.0))
    pc = float(-np.expm1(-lam)) if lam < 1e-2 else float(1.0 - np.exp(-min(lam, 700.0)))
    return float(np.clip(pc, 1e-300, 1.0 - 1e-4))


def find_svgs(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    gene_names: list[str] | np.ndarray | None = None,
    state_basis: np.ndarray | None = None,
    edge_integrity: np.ndarray | None = None,
    n_probes: int = 96,
    batch_genes: int | None = None,
    seed: int = 0,
) -> SVGResult:
    """Discover calibrated SVGs in native 2D, 3D, or multi-sample tissues across broad, focal, and periodic patterns."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")
    if gene_names is None:
        gene_names = np.array([f"gene_{g}" for g in range(G)])
    else:
        gene_names = np.asarray(gene_names)

    # N-adaptive batching caps working memory even at flagship N = 5M cells
    if batch_genes is None:
        batch_genes = max(16, min(256, int(1.6e8 // max(N, 1))))
    batch_genes = max(1, int(batch_genes))

    ndim = dec.ndim
    lams = dec.lams[: min(4, len(dec.lams))]
    n_half = max(12, n_probes // 2)
    rng = np.random.default_rng(seed + 303)
    Z_p1 = rng.normal(0.0, 1.0, size=(N, n_half))
    Z_p2 = rng.normal(0.0, 1.0, size=(N, n_half))
    if dec.n_samples > 1:
        Z_p1 = _center_by_sample(Z_p1, dec)
        Z_p2 = _center_by_sample(Z_p2, dec)

    # Local 1-hop max cell volume/area for M-matrix LSO-Bennett off-diagonal bound
    M_diag = np.maximum(dec.M_diag, 1e-12)
    has_nbr = (np.asarray(dec.G0.sum(axis=1)).ravel() > 1e-12)[:, None]
    M_nbr = M_diag.copy()
    if dec.E > 0:
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        np.maximum.at(M_nbr, u_e, M_diag[v_e])
        np.maximum.at(M_nbr, v_e, M_diag[u_e])

    # Stream probe resolvents scale-by-scale (2 live tensors instead of len(lams))
    n_cc, cc_labels, cc_inv = _build_component_projector(dec)
    M_vec = M_diag[:, None]
    band_meta = []
    u_grid = np.linspace(2.0, 7.5, 220)
    gp1_curr = dec.solve_resolvent(Z_p1, float(lams[0]))
    gp2_curr = dec.solve_resolvent(Z_p2, float(lams[0]))
    for m_i in range(len(lams)):
        lam = float(lams[m_i])
        # Pole-free Matern-1 resolvent R_lam^2 probes for LSO binary-indicator Bennett focal bound
        gp1_2 = dec.solve_resolvent(gp1_curr, lam)
        gp2_2 = dec.solve_resolvent(gp2_curr, lam)
        raw_s2 = np.mean(gp1_2 ** 2, axis=1)
        sm_s2 = np.maximum(dec.solve_resolvent(raw_s2, max(2.0 * lam, 2.5 * dec.h0)), 0.30 * float(np.median(raw_s2)))
        raw_gii = 0.5 * (np.mean(Z_p1 * gp1_2, axis=1) + np.mean(Z_p2 * gp2_2, axis=1)) / M_diag
        med_gii = max(float(np.median(raw_gii)), 1e-18)
        sm_gii = np.maximum(dec.solve_resolvent(raw_gii, max(1.5 * lam, 2.0 * dec.h0)), 0.30 * med_gii)
        wii = np.clip(sm_gii * M_diag, 0.0, 0.90)
        one_m_w = 1.0 - wii
        sig_lso2 = np.maximum(sm_s2 - wii ** 2, 0.25 * sm_s2) / (one_m_w ** 2)
        sig_lso = np.sqrt(np.maximum(sig_lso2, 1e-12))
        b_i = np.minimum(sig_lso, np.maximum(wii, sm_gii * M_nbr) / one_m_w)
        b_i = np.maximum(b_i, 1e-12)
        Zv2 = gp2_2 / np.sqrt(np.maximum(sm_s2, 1e-10))[:, None]
        dir_e2 = float(np.sum(Zv2 * (dec.K @ Zv2)) / float(n_half))
        if ndim == 3:
            L_top2 = max(((max(dir_e2, 1e-12) / 3.0) ** 1.5) / np.sqrt(max(dec.area, 1e-12)), 1.0)
        else:
            L_top2 = 0.5 * dir_e2
        gkf_c2 = np.array([gkf_exact_metric_pvalue(u, L_top2, dec.area, dec.perim, ndim=ndim, two_sided=False) for u in u_grid])
        u_gkf2_90 = float(u_grid[np.argmin(np.abs(gkf_c2 - 0.10))])
        scale_cal2 = max(1.0, float(np.percentile(np.max(Zv2, axis=0), 90)) / max(u_gkf2_90, 1e-8))
        del gp1_2, gp2_2, Zv2

        if m_i + 1 < len(lams):
            lam_next = float(lams[m_i + 1])
            gp1_next = dec.solve_resolvent(Z_p1, lam_next)
            gp2_next = dec.solve_resolvent(Z_p2, lam_next)
            Bp1 = gp1_curr - gp1_next
            Bp2 = gp2_curr - gp2_next
            Bt_Bp1 = M_vec * (dec.solve_resolvent(Bp1 / M_vec, lam) - dec.solve_resolvent(Bp1 / M_vec, lam_next))
            Bt_z1 = M_vec * (dec.solve_resolvent(Z_p1 / M_vec, lam) - dec.solve_resolvent(Z_p1 / M_vec, lam_next))
            gp1_curr, gp2_curr = gp1_next, gp2_next
        else:
            Bp1 = _center_by_component(gp1_curr, n_cc, cc_labels, cc_inv)
            Bp2 = _center_by_component(gp2_curr, n_cc, cc_labels, cc_inv)
            Bt_Bp1 = _center_by_component(M_vec * dec.solve_resolvent(Bp1 / M_vec, lam), n_cc, cc_labels, cc_inv)
            Z_c1 = _center_by_component(Z_p1, n_cc, cc_labels, cc_inv)
            Bt_z1 = _center_by_component(M_vec * dec.solve_resolvent(Z_c1 / M_vec, lam), n_cc, cc_labels, cc_inv)

        tr1 = float(np.sum(Bp1 ** 2) + np.sum(Bp2 ** 2)) / (2.0 * n_half)
        tr2 = float(np.sum(Bt_Bp1 ** 2)) / float(n_half)
        A_ii = np.mean(Bt_z1 ** 2, axis=1)
        sum_Aii2 = float(np.sum(A_ii ** 2))
        if dec.n_samples > 1:
            tr1_by_s = np.array(
                [float(np.sum(Bp1[ix] ** 2) + np.sum(Bp2[ix] ** 2)) / (2.0 * n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            tr2_by_s = np.array(
                [float(np.sum(Bt_Bp1[ix] ** 2)) / float(n_half) for ix in dec.sample_indices],
                dtype=np.float64,
            )
            sum_Aii2_by_s = np.array(
                [float(np.sum(A_ii[ix] ** 2)) for ix in dec.sample_indices],
                dtype=np.float64,
            )
        else:
            tr1_by_s = tr2_by_s = sum_Aii2_by_s = None

        raw_v = np.mean(Bp1 ** 2, axis=1)
        lam_v = min(max(2.0 * lam, 2.5 * dec.h0), max(0.10 * dec.L_omega, 2.5 * dec.h0))
        med_rv = float(np.median(raw_v[raw_v > 0])) if np.any(raw_v > 0) else 1e-10
        sm_v = np.maximum(dec.solve_resolvent(raw_v, lam_v), np.maximum(0.50 * raw_v, max(0.30 * med_rv, 1e-10)))
        sig_i = np.sqrt(np.maximum(sm_v, 1e-10))

        Z_val = Bp2 / sig_i[:, None]
        dir_e = float(np.sum(Z_val * (dec.K @ Z_val)) / float(n_half))
        if ndim == 3:
            L_top = max(((max(dir_e, 1e-12) / 3.0) ** 1.5) / np.sqrt(max(dec.area, 1e-12)), 1.0)
        else:
            L_top = 0.5 * dir_e
        gkf_curve = np.array([gkf_exact_metric_pvalue(u, L_top, dec.area, dec.perim, ndim=ndim) for u in u_grid])
        u_gkf_90 = float(u_grid[np.argmin(np.abs(gkf_curve - 0.10))])
        val_max = np.max(np.abs(Z_val), axis=0)
        scale_cal = float(np.percentile(val_max, 90)) / max(u_gkf_90, 1e-8)

        band_meta.append({
            "tr1": tr1,
            "tr2": tr2,
            "sum_Aii2": sum_Aii2,
            "tr1_by_s": tr1_by_s,
            "tr2_by_s": tr2_by_s,
            "sum_Aii2_by_s": sum_Aii2_by_s,
            "sig_eff": sig_i * scale_cal,
            "L_top": L_top,
            "wii": wii,
            "one_m_w": one_m_w,
            "sig_lso2": sig_lso2,
            "b_i": b_i,
            "L_top2": L_top2,
            "scale_cal2": scale_cal2,
        })

    # Native 2D/3D streaming all-tile Welch-tiled & Hermitian-deduplicated Whittle null spectrum
    # with Gamma-Satterthwaite probe-variance calibration when Welch averaging is active.
    grids = [
        NyquistGrid(dec.coords[idx_s], float(dec.h0_per_sample[s_i]), float(dec.L_omega_per_sample[s_i]))
        for s_i, idx_s in enumerate(dec.sample_indices)
    ]
    n_tot_p = 2 * n_half
    whittle_specs = []
    for s_i, (gr, idx_s) in enumerate(zip(grids, dec.sample_indices)):
        kn = np.sqrt(gr.k2)
        k_nyq_s = 0.5 / gr.dx
        k_hi_s = min(0.45 / gr.h0, 0.90 * k_nyq_s)
        kv_base = (kn > 1.0 / (gr.L_omega + 1e-8)) & (kn <= k_hi_s) & gr.unique_mask
        kv_c = kv_base & (~gr.real_mask)
        kv_r = kv_base & gr.real_mask
        nm_c = int(np.sum(kv_c))
        nm_r = int(np.sum(kv_r))
        P_null = np.zeros_like(gr.k2)
        P_null_sq = np.zeros_like(gr.k2) if gr.use_welch else None
        for p_i in range(n_half):
            p1 = gr.power_spectrum_1d(Z_p1[idx_s, p_i])
            p2 = gr.power_spectrum_1d(Z_p2[idx_s, p_i])
            P_null += p1 + p2
            if P_null_sq is not None:
                P_null_sq += p1 * p1 + p2 * p2
        P_null /= float(n_tot_p)
        k_bins = np.linspace(0.0, min(0.5 / gr.h0, k_nyq_s), 40)
        P_rad = np.full_like(gr.k2, float(np.median(P_null[kv_base])) if np.any(kv_base) else 1.0)
        for bi in range(len(k_bins) - 1):
            mb = (kn >= k_bins[bi]) & (kn < k_bins[bi + 1])
            if np.any(mb):
                P_rad[mb] = float(np.mean(P_null[mb]))
        P_rad = np.maximum(P_rad, 1e-12)

        alpha_c = alpha_r = None
        if gr.use_welch and P_null_sq is not None:
            P_null_sq /= float(n_tot_p)
            bessel = float(n_tot_p) / max(float(n_tot_p - 1), 1.0)
            var_P = np.maximum((P_null_sq - P_null ** 2) * bessel, 1e-24)
            max_a = max(1.0, 2.0 * len(gr._welch_tiles))
            if nm_c > 0:
                a_glob_c = float(np.clip((np.mean(P_null[kv_c]) ** 2) / max(np.mean(var_P[kv_c]), 1e-24), 1.0, max_a))
                a_grid_c = np.full_like(gr.k2, a_glob_c)
                for bi in range(len(k_bins) - 1):
                    mb = kv_c & (kn >= k_bins[bi]) & (kn < k_bins[bi + 1])
                    if int(np.sum(mb)) >= 16:
                        a_grid_c[mb] = float(np.clip((np.mean(P_null[mb]) ** 2) / max(np.mean(var_P[mb]), 1e-24), 1.0, max_a))
                alpha_c = a_grid_c[kv_c]
            if nm_r > 0:
                a_glob_r = float(np.clip((np.mean(P_null[kv_r]) ** 2) / max(np.mean(var_P[kv_r]), 1e-24), 0.5, max_a))
                alpha_r = np.full(nm_r, a_glob_r, dtype=np.float64)
        whittle_specs.append((gr, idx_s, kv_c, kv_r, nm_c, nm_r, P_rad, alpha_c, alpha_r))

    n_comp = 2 * len(lams) + 1
    P_all = np.ones((n_comp, G), dtype=np.float64)
    p_glob_min = np.ones(G, dtype=np.float64)
    p_gkf_min = np.ones(G, dtype=np.float64)
    p_whit_arr = np.ones(G, dtype=np.float64)

    is_sp = sp.issparse(X)
    X_csc = X.tocsc() if is_sp else None
    use_lso_ben = (state_basis is None)
    use_sparse_rin = bool(is_sp and state_basis is None and dec.n_samples <= 1)

    for g0 in range(0, G, batch_genes):
        g1 = min(G, g0 + batch_genes)
        Xb = X_csc[:, g0:g1].toarray().astype(np.float64) if is_sp else np.asarray(X[:, g0:g1], dtype=np.float64)
        gb = g1 - g0
        if state_basis is not None:
            Rb, _ = gcv_ridge_residual(state_basis, Xb, device=dec.device)
        else:
            Rb = _center_by_sample(Xb, dec)
        if dec.n_samples <= 1:
            sd = np.std(Rb, axis=0, keepdims=True)
            valid_col = (sd.ravel() > 1e-8) & np.all(np.isfinite(Rb), axis=0)
            Rb = np.where(valid_col[None, :], Rb / np.maximum(sd, 1e-8), 0.0)
            kappa4 = np.where(valid_col, np.maximum(0.0, np.mean(Rb ** 4, axis=0) - 3.0), 0.0)
            ok_by_s = kappa4_by_s = None

            R_int = np.zeros_like(Rb)
            for j in range(gb):
                if not valid_col[j]:
                    continue
                if use_sparse_rin and X_csc is not None:
                    R_int[:, j] = _sparse_rin_col(X_csc[:, g0 + j], N)
                else:
                    rk = rankdata(Rb[:, j])
                    ri = norm.ppf((rk - 0.375) / (N + 0.25))
                    R_int[:, j] = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
        else:
            fin_col = np.all(np.isfinite(Rb), axis=0)
            R_int = np.zeros_like(Rb)
            ok_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64)
            kappa4_by_s = np.zeros((dec.n_samples, gb), dtype=np.float64)
            for s_i, idx_s in enumerate(dec.sample_indices):
                Rs = Rb[idx_s] - Rb[idx_s].mean(axis=0, keepdims=True)
                sd_s = np.std(Rs, axis=0, keepdims=True)
                ok_s = fin_col & (sd_s.ravel() > 1e-8)
                ok_by_s[s_i] = ok_s.astype(np.float64)
                Rs_n = np.where(ok_s[None, :], Rs / np.maximum(sd_s, 1e-8), 0.0)
                Rb[idx_s] = Rs_n
                kappa4_by_s[s_i] = np.where(ok_s, np.maximum(0.0, np.mean(Rs_n ** 4, axis=0) - 3.0), 0.0)
                if np.any(ok_s):
                    ns = len(idx_s)
                    rk_mat = rankdata(Rs_n[:, ok_s], axis=0)
                    ri_mat = norm.ppf((rk_mat - 0.375) / (ns + 0.25))
                    ri_mat -= np.mean(ri_mat, axis=0, keepdims=True)
                    ri_mat /= np.maximum(np.std(ri_mat, axis=0, keepdims=True), 1.0)
                    R_int[np.ix_(idx_s, np.where(ok_s)[0])] = ri_mat
            valid_col = np.any(ok_by_s > 0.0, axis=0)
            kappa4 = None

        if use_lso_ben:
            Ib = (Xb > 0.0).astype(np.float64)
            if dec.n_samples <= 1:
                phat = np.mean(Ib, axis=0, keepdims=True)
            else:
                phat = np.empty_like(Ib)
                for idx_s in dec.sample_indices:
                    phat[idx_s] = np.mean(Ib[idx_s], axis=0, keepdims=True)
            del Xb
            GI_curr = dec.solve_resolvent(Ib, float(lams[0]))
        else:
            Ib = phat = GI_curr = None
            del Xb

        # Stream scales to avoid holding all len(lams) dense batch copies simultaneously
        GR_curr = dec.solve_resolvent(Rb, float(lams[0]))
        GRi_curr = dec.solve_resolvent(R_int, float(lams[0]))

        for m_i in range(len(lams)):
            meta = band_meta[m_i]
            lam = float(lams[m_i])
            if m_i + 1 < len(lams):
                lam_next = float(lams[m_i + 1])
                GR_next = dec.solve_resolvent(Rb, lam_next)
                GRi_next = dec.solve_resolvent(R_int, lam_next)
                BR = GR_curr - GR_next
                Bi = GRi_curr - GRi_next
                GR_curr, GRi_curr = GR_next, GRi_next
            else:
                BR = _center_by_component(GR_curr, n_cc, cc_labels, cc_inv)
                Bi = _center_by_component(GRi_curr, n_cc, cc_labels, cc_inv)

            Q = np.sum(BR ** 2, axis=0)
            if ok_by_s is None:
                pg = np.array([
                    satterthwaite_chi2_pvalue(Q[j], meta["tr1"], meta["tr2"] + 0.5 * kappa4[j] * meta["sum_Aii2"])
                    if valid_col[j] else 1.0
                    for j in range(gb)
                ])
            else:
                tr1_g = meta["tr1_by_s"] @ ok_by_s
                tr2_g = meta["tr2_by_s"] @ ok_by_s + 0.5 * (meta["sum_Aii2_by_s"] @ kappa4_by_s)
                pg = np.array([
                    satterthwaite_chi2_pvalue(Q[j], float(tr1_g[j]), float(tr2_g[j]))
                    if valid_col[j] else 1.0
                    for j in range(gb)
                ])

            # 1) RIN GKF focal z-max (dense/heavy-tailed continuous genes; valid when L_top >= 16 resels)
            if meta["L_top"] >= 16.0:
                zmax_rin = np.max(np.abs(Bi) / meta["sig_eff"][:, None], axis=0)
                pk_rin = np.array([
                    gkf_exact_metric_pvalue(zmax_rin[j], meta["L_top"], dec.area, dec.perim, ndim=ndim)
                    if valid_col[j] else 1.0
                    for j in range(gb)
                ])
            else:
                pk_rin = np.ones(gb, dtype=np.float64)

            # 2) LSO binary-indicator Bennett bound on pole-free R_lam^2 (outlier-invariant sparse hotspots)
            if use_lso_ben and Ib is not None and phat is not None and GI_curr is not None:
                GI2 = dec.solve_resolvent(GI_curr, lam)
                if m_i + 1 < len(lams):
                    GI_curr = dec.solve_resolvent(Ib, float(lams[m_i + 1]))
                wii = meta["wii"][:, None]
                c_lso = (GI2 - wii * Ib) / meta["one_m_w"][:, None]
                t_ex = np.maximum(c_lso - phat, 0.0)
                v_i = phat * (1.0 - phat) * meta["sig_lso2"][:, None]
                b_i = meta["b_i"][:, None]
                ok = (v_i > 1e-18) & has_nbr
                v_safe = np.where(ok, v_i, 1.0)
                u_arg = np.where(ok, (b_i * t_ex) / v_safe, 0.0)
                h_val = (1.0 + u_arg) * np.log1p(u_arg) - u_arg
                z2_ben = np.where(u_arg < 1e-5, (t_ex * t_ex) / v_safe, (2.0 * v_safe / (b_i ** 2)) * h_val)
                z_ben = np.sqrt(np.where(ok, np.maximum(z2_ben, 0.0), 0.0))
                zmax_ben = np.max(z_ben, axis=0) / meta["scale_cal2"]
                pk_ben = np.array([
                    gkf_exact_metric_pvalue(zmax_ben[j], meta["L_top2"], dec.area, dec.perim, ndim=ndim, two_sided=False)
                    if valid_col[j] else 1.0
                    for j in range(gb)
                ])
                pk = np.minimum(0.95, 2.0 * np.minimum(pk_rin, pk_ben))
            else:
                pk = np.minimum(0.95, pk_rin)

            P_all[2 * m_i, g0:g1] = pg
            P_all[2 * m_i + 1, g0:g1] = pk
            p_glob_min[g0:g1] = np.minimum(p_glob_min[g0:g1], pg)
            p_gkf_min[g0:g1] = np.minimum(p_gkf_min[g0:g1], pk)

        for j in range(gb):
            if not valid_col[j]:
                continue
            ps_samp = []
            for s_w, (gr, idx_s, kv_c, kv_r, nm_c, nm_r, P_rad, alpha_c, alpha_r) in enumerate(whittle_specs):
                if ok_by_s is not None and ok_by_s[s_w, j] <= 0.0:
                    continue
                if nm_c + nm_r == 0:
                    continue
                Sg = gr.power_spectrum_1d(R_int[idx_s, j]) / P_rad
                p_modes = []
                if nm_c > 0:
                    if gr.use_welch and alpha_c is not None:
                        p1_c = float(np.min(gamma.sf(Sg[kv_c], a=alpha_c, scale=1.0 / alpha_c)))
                    else:
                        s_max_c = float(np.max(Sg[kv_c]))
                        p1_c = float(np.exp(-min(s_max_c, 700.0)))
                    p_modes.append(_sidak_from_min_p(p1_c, nm_c))
                if nm_r > 0:
                    if gr.use_welch and alpha_r is not None:
                        p1_r = float(np.min(gamma.sf(Sg[kv_r], a=alpha_r, scale=1.0 / alpha_r)))
                    else:
                        s_max_r = float(np.max(Sg[kv_r]))
                        p1_r = float(2.0 * norm.sf(np.sqrt(max(s_max_r, 0.0))))
                    p_modes.append(_sidak_from_min_p(p1_r, nm_r))
                if len(p_modes) == 1:
                    ps_samp.append(p_modes[0])
                elif len(p_modes) == 2:
                    ps_samp.append(float(acat_combine(np.array(p_modes))))
            if ps_samp:
                pw = ps_samp[0] if len(ps_samp) == 1 else float(acat_combine(np.array(ps_samp)))
                P_all[-1, g0 + j] = pw
                p_whit_arr[g0 + j] = pw

    pvals = acat_combine(np.minimum(P_all, 0.95), axis=0)
    qvals = bh_fdr(pvals)
    scores = -np.log10(np.clip(pvals, 1e-300, 1.0))

    cats = np.full(G, "non_svg", dtype=object)
    sig_mask = qvals < 0.05
    pillar_names = ("domain_gradient", "focal_hotspot", "periodic_striated")
    for g in np.where(sig_mask)[0]:
        best_pillar = int(np.argmin([p_glob_min[g], p_gkf_min[g], p_whit_arr[g]]))
        cats[g] = pillar_names[best_pillar]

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
