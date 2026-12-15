"""
Physics-Informed, Confounder-Controlled, Downstream-Verified Causal Cell-Cell Communication.

Key Mathematical Laws:
  1. Exact 2-Fold Spatial Cross-Fitted Extracellular Diffusion on Neumann Voronoi-DEC:
     Cells are split 50/50 into disjoint folds A and B; receivers in Fold A observe strictly
     ligand emitted by Fold B (and vice versa). This guarantees EXACT zero self-leakage
     (0.0000 to machine precision) and ZERO neighbor-overlap bias even on heavily skewed,
     zero-inflated single-cell count distributions.
  2. Causal Identifiability Dichotomy:
       - Regime I (Heterogeneous receptor R): Strictly cell-i target residualization against
         domain-specific receptor slopes (R * D_oh) + cross-fitted neighborhood cell-type
         composition control (U_nbr) + Nonlinear saturating Hill & zero-mean bistable switch.
       - Regime II (Constitutive receptor R): Sharp-BV + border-buffered cross-fitted
         Dual Sender-Innovation Field R * G_lam^{cf}[Delta L], analytically annihilating
         uniform border-distance hypoxia.
  3. Physical Arrival Gate preventing zero-flux numerical-dust amplification across voids.
  4. Guaranteed-PSD O(N) Voronoi-DEC Conley Residual Sandwich variance.
  5. Profile-R^2 continuous physical length-scale recovery (lam_hat), prior-free
     transcriptome-wide downstream target discovery, and First-Order Born shadowing.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.utils.extmath import randomized_svd
from .canonical import acat_combine, bh_fdr, gcv_ridge_residual
from .geometry import SpatialComplex


@dataclass
class CCCResult:
    table: pd.DataFrame
    downstream_matrix: np.ndarray | None


def cross_fitted_field(
    dec: SpatialComplex, F_mat: np.ndarray, lam: float, fold_A: np.ndarray, is_contact: bool = False
) -> np.ndarray:
    """Exact 2-fold spatial cross-fitted extracellular concentration field.

    Receivers in Fold A observe strictly ligand emitted by Fold B (and vice versa),
    normalized by the exact same fold-occupancy diffusion field so edge/void boundaries
    remain unbiased and self-leakage is identically 0.0 at every physical scale.
    """
    is_1d = (F_mat.ndim == 1)
    F2 = F_mat[:, None].astype(np.float64) if is_1d else np.asarray(F_mat, dtype=np.float64)
    mA = fold_A.astype(np.float64)[:, None]
    mB = (~fold_A).astype(np.float64)[:, None]
    if is_contact:
        u_B = dec.G0 @ (F2 * mB)
        w_B = np.maximum(dec.G0 @ mB, 1e-8)
        u_A = dec.G0 @ (F2 * mA)
        w_A = np.maximum(dec.G0 @ mA, 1e-8)
    else:
        u_B = dec.solve_resolvent(F2 * mB, float(lam), leave_self_out=False)
        w_B = np.maximum(dec.solve_resolvent(mB, float(lam), leave_self_out=False), 1e-8)
        u_A = dec.solve_resolvent(F2 * mA, float(lam), leave_self_out=False)
        w_A = np.maximum(dec.solve_resolvent(mA, float(lam), leave_self_out=False), 1e-8)
    out = np.where(fold_A[:, None], u_B / w_B, u_A / w_A)
    return out[:, 0] if is_1d else out


def estimate_residual_corr_length(dec: SpatialComplex, s: np.ndarray) -> float:
    s_c = s - float(np.mean(s))
    ss = float(np.dot(s_c, s_c))
    if ss <= 1e-18:
        return dec.h0
    r1 = float(np.dot(s_c, dec.G0 @ s_c) / ss)
    if r1 <= 0.05:
        return dec.h0
    xi = dec.h0 / max(-np.log(min(r1, 0.92)), 1.0 / 6.0)
    return float(np.clip(xi, dec.h0, 6.0 * dec.h0))


def psd_dec_conley_pvalue(
    dec: SpatialComplex, z: np.ndarray, y: np.ndarray, xi: float | None = None, seed: int = 0
):
    """Guaranteed-PSD O(N) Voronoi-DEC Conley Residual Sandwich test for y ~ beta * z."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    zz = float(np.dot(z, z))
    if zz <= 1e-15:
        return 0.0, 1.0, 1.0, 0.0
    beta = float(np.dot(z, y) / zz)
    e = y - beta * z
    s = z * e
    var_hw = float(np.dot(s, s))

    if xi is None:
        xi = estimate_residual_corr_length(dec, s)
    xi_q = max(1.0, round(2.0 * xi / max(dec.h0, 1e-8)) / 2.0) * dec.h0
    key = ("conley_d", round(xi_q / max(dec.h0, 1e-8), 2), int(seed))
    if key not in dec._conley_cache:
        rng = np.random.default_rng(seed + 777)
        Zp = rng.normal(0.0, 1.0, size=(dec.N, 24))
        Gp = dec.solve_resolvent(Zp, xi_q)
        d_raw = np.mean(Gp ** 2, axis=1)
        d_est = np.maximum(dec.solve_resolvent(d_raw, max(xi_q, 2.0 * dec.h0)), 0.25 * float(np.median(d_raw)))
        dec._conley_cache[key] = 1.0 / np.sqrt(np.maximum(d_est, 1e-10))
    inv_sqrt_d = dec._conley_cache[key]

    gs = dec.solve_resolvent(inv_sqrt_d * s, xi_q)
    var_conley = float(np.dot(gs, gs))
    var_sum = max(var_hw, var_conley)
    se_num = np.sqrt(max(var_sum, 1e-18))
    z_stat = float(np.dot(z, y)) / se_num
    p_two = float(2.0 * norm.sf(abs(z_stat)))
    p_pos = float(norm.sf(z_stat))
    return z_stat, p_two, p_pos, beta

def psd_dec_conley_pvalue_batch(
    dec: SpatialComplex, z: np.ndarray, Y_mat: np.ndarray, xi: float | None = None, seed: int = 0
):
    """Vectorized Guaranteed-PSD O(N) Voronoi-DEC Conley Residual Sandwich across K target columns in ONE solve."""
    z = np.asarray(z, dtype=np.float64)
    Y2 = Y_mat[:, None].astype(np.float64) if Y_mat.ndim == 1 else np.asarray(Y_mat, dtype=np.float64)
    K = Y2.shape[1]
    zz = float(np.dot(z, z))
    if zz <= 1e-15:
        return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
    zTy = z @ Y2  # (K,)
    betas = zTy / zz
    E = Y2 - z[:, None] * betas[None, :]
    S = z[:, None] * E  # (N, K)
    var_hw = np.sum(S * S, axis=0)

    if xi is None:
        # Take max residual correlation length across columns cleanly
        S_c = S - S.mean(axis=0, keepdims=True)
        G0S = dec.G0 @ S_c
        r1s = np.sum(S_c * G0S, axis=0) / np.maximum(np.sum(S_c * S_c, axis=0), 1e-18)
        r1_max = float(np.max(r1s))
        if r1_max <= 0.05:
            xi = dec.h0
        else:
            xi = float(np.clip(dec.h0 / max(-np.log(min(r1_max, 0.92)), 1.0 / 6.0), dec.h0, 6.0 * dec.h0))

    xi_q = max(1.0, round(2.0 * xi / max(dec.h0, 1e-8)) / 2.0) * dec.h0
    key = ("conley_d", round(xi_q / max(dec.h0, 1e-8), 2), int(seed))
    if key not in dec._conley_cache:
        rng = np.random.default_rng(seed + 777)
        Zp = rng.normal(0.0, 1.0, size=(dec.N, 24))
        Gp = dec.solve_resolvent(Zp, xi_q)
        d_raw = np.mean(Gp ** 2, axis=1)
        d_est = np.maximum(dec.solve_resolvent(d_raw, max(xi_q, 2.0 * dec.h0)), 0.25 * float(np.median(d_raw)))
        dec._conley_cache[key] = 1.0 / np.sqrt(np.maximum(d_est, 1e-10))
    inv_sqrt_d = dec._conley_cache[key]

    GS = dec.solve_resolvent(inv_sqrt_d[:, None] * S, xi_q)
    var_conley = np.sum(GS * GS, axis=0)
    var_sum = np.maximum(var_hw, var_conley)
    se_num = np.sqrt(np.maximum(var_sum, 1e-18))
    z_stats = zTy / se_num
    p_two = 2.0 * norm.sf(np.abs(z_stats))
    p_pos = norm.sf(z_stats)
    return z_stats, p_two, p_pos, betas


def multiscale_density_basis(coords: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    """Multiscale nonlinear local cell-density basis eliminating ReLU-clipped density confounders."""
    tree = cKDTree(coords[:, :2])
    N = len(coords)
    feats = []
    r0 = 1.0 / np.maximum(dec.star0, 1e-8)
    feats.append(r0)
    feats.append(dec.solve_resolvent(r0, lam=2.0 * dec.h0))
    for k in (4, 16, 64):
        if k < N:
            dk, _ = tree.query(coords[:, :2], k=k, workers=-1)
            feats.append(1.0 / np.maximum(dk[:, -1], 1e-8))
    F = np.column_stack(feats)
    F = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-8)
    return np.hstack([F, F ** 2, np.maximum(0.0, F)])


def _extract_col(X: np.ndarray | sp.spmatrix, col: int) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X[:, col].toarray(), dtype=np.float64).ravel()
    return np.asarray(X[:, col], dtype=np.float64).ravel()


def find_signaling(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    domains: np.ndarray,
    lr_pairs: list[dict | tuple],
    gene_names: list[str] | np.ndarray | None = None,
    prior_free: bool = False,
    include_nonlinear: bool = True,
    test_born_shadowing: bool = False,
    control_neighborhood_composition: bool = True,
    seed: int = 0,
) -> CCCResult:
    """Run confounder-controlled, cross-fitted, physical-scale-resolved causal CCC."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")

    empty_cols = [
        "pair", "ligand", "receptor", "p_val", "q_val", "t_stat", "effect_r",
        "length_scale", "length_scale_h0", "signaling_mode", "regime", "born_t", "born_p",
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

    lams = dec.lams[: min(5, len(dec.lams))]
    scale_lams = np.concatenate([[0.75 * dec.h0], lams])
    rng_cf = np.random.default_rng(seed + 42)
    fold_A = (rng_cf.random(N) < 0.5)

    K_dom = int(np.max(domains)) + 1
    D_oh = np.eye(K_dom, dtype=np.float64)[domains]
    c_norm = (dec.coords[:, :2] - dec.coords[:, :2].mean(axis=0)) / (np.std(dec.coords[:, :2], axis=0) + 1e-8)
    poly = np.column_stack([c_norm, c_norm[:, 0] ** 2, c_norm[:, 0] * c_norm[:, 1], c_norm[:, 1] ** 2])
    dens_basis = multiscale_density_basis(dec.coords, dec)

    W_geo = np.hstack([D_oh, poly, dens_basis])
    W_sender = np.hstack([D_oh, dec.G0 @ D_oh, dens_basis])

    # Avoid densifying full sparse X unless transcriptome-wide PCs or prior_free are needed!
    need_transcriptome = prior_free or any(p["targets"] is None for p in parsed)
    X_csc = X.tocsc() if sp.issparse(X) else None
    X_dense = None
    if need_transcriptome:
        X_dense = X.toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)

    def get_col(idx: int) -> np.ndarray:
        if X_dense is not None:
            return X_dense[:, idx]
        return _extract_col(X_csc if X_csc is not None else X, idx)

    uniq_L = sorted(set(p["L"] for p in parsed))
    L_mat = np.column_stack([get_col(li) for li in uniq_L])
    # Shift ONLY negative values so strictly positive expression is never zeroed out!
    # Measure ligand emission above lower-decile tissue baseline so constant background offsets never bypass the arrival gate
    L_bg = np.percentile(L_mat, 10, axis=0, keepdims=True)
    L_pos_mat = np.maximum(0.0, L_mat - L_bg)
    dL_clean, _ = gcv_ridge_residual(W_sender, L_mat)

    # Exact 2-fold cross-fitted ligand fields (0.0000 self-leakage at EVERY scale!)
    u_pos_map, u_dL_map, dom_diff_map = {}, {}, {}
    for s_idx, slam in enumerate(scale_lams):
        is_c = (s_idx == 0)
        upos = cross_fitted_field(dec, L_pos_mat, float(slam), fold_A, is_contact=is_c)
        udL = cross_fitted_field(dec, dL_clean, float(slam), fold_A, is_contact=is_c)
        if is_c:
            dom_diff_map[s_idx] = np.hstack([dec.G0 @ D_oh, dec.solve_resolvent(D_oh, lam=2.0 * dec.h0)])
        else:
            dom_diff_map[s_idx] = np.hstack([dec.solve_resolvent(D_oh, float(slam), leave_self_out=False), dec.G0 @ D_oh])
        for j, li in enumerate(uniq_L):
            u_pos_map[(li, s_idx)] = upos[:, j]
            u_dL_map[(li, s_idx)] = udL[:, j]

    # Transcriptome-wide residual PCs & cross-fitted neighborhood cell-type composition control (prior-free mode!)
    Y_res_all = None
    Y_pc_top = None
    U_nbr_map = None
    if need_transcriptome:
        Y_res_all, _ = gcv_ridge_residual(W_geo, X_dense)
        Y_res_all = Y_res_all / np.maximum(np.std(Y_res_all, axis=0, keepdims=True), 1e-8)
        k_pc = min(6, G - 1, N - 1)
        U_y, s_y, _ = randomized_svd(Y_res_all, n_components=k_pc, n_iter=2, random_state=seed)
        Y_pc_top = U_y * s_y[None, :]

        if control_neighborhood_composition and any(p["targets"] is None for p in parsed):
            Xc = X_dense - X_dense.mean(axis=0, keepdims=True)
            k_z = min(8, G - 1, N - 1)
            Uz, sz, _ = randomized_svd(Xc, n_components=k_z, n_iter=2, random_state=seed)
            Z_state = (Uz * sz[None, :]) / np.maximum(np.std(Uz * sz[None, :], axis=0, keepdims=True), 1e-8)
            U_nbr_map = {
                s_idx: cross_fitted_field(dec, Z_state, float(slam), fold_A, is_contact=(s_idx == 0))
                for s_idx, slam in enumerate(scale_lams)
            }

    rows_out = []
    downstream_mat = np.zeros((len(parsed), G), dtype=np.float64) if prior_free else None

    for p_idx, p in enumerate(parsed):
        li, ri, t_idxs = p["L"], p["R"], p["targets"]
        L_vec = get_col(li)
        R_vec = get_col(ri)
        # Shift ONLY negative values so strictly constant positive R (e.g. R == 2.5) stays 2.5, NOT 0!
        R_pos = R_vec - min(0.0, float(np.min(R_vec)))

        # Cross-fitted smoothed receptor R_bar_cf (strictly opposite fold -> ZERO self-leakage!)
        R_bar_cf = cross_fitted_field(dec, R_vec, 1.5 * dec.h0, fold_A, is_contact=False)
        dR_cf = R_vec - R_bar_cf
        r_var = float(np.var(R_vec))
        r_loc_ratio = float(np.var(dR_cf) / max(r_var, 1e-12)) if r_var > 1e-12 else 0.0
        is_constitutive_R = (r_var <= 1e-12) or (r_loc_ratio <= 0.04)

        # Receptor residual against W_geo (strictly cell-i -> ZERO neighbor-overlap bias on shuffled data!)
        R_res, _ = gcv_ridge_residual(W_geo, R_vec)

        if t_idxs is not None:
            T_targets = [np.mean(np.column_stack([get_col(ti) for ti in t_idxs]), axis=1)]
            one_sided = True
            use_nbr_ctrl = False
        else:
            T_targets = [Y_pc_top[:, c] for c in range(Y_pc_top.shape[1])]
            one_sided = False
            use_nbr_ctrl = (U_nbr_map is not None)

        L_scale = max(float(np.std(L_vec)), float(np.mean(np.abs(L_vec))), 1e-8)
        r_std = float(np.std(R_pos))
        r_active = (R_pos > (0.25 * r_std)) if r_std > 1e-8 else (R_pos > 1e-8)

        # Strictly cell-i confounder set for targets (kills autocrine L_i*R_i & domain-specific Cov(R,T|D_k), ZERO neighbor overlap!)
        W_cell = np.hstack([W_geo, R_vec[:, None], R_vec[:, None] * D_oh, L_vec[:, None], (R_vec * L_vec)[:, None]])

        scale_pvals, scale_tstats, scale_r2s = [], [], []
        best_inst = np.zeros(N, dtype=np.float64)
        best_r2 = -np.inf

        for s_idx, slam in enumerate(scale_lams):
            upos = u_pos_map[(li, s_idx)]
            udL = u_dL_map[(li, s_idx)]

            arrival_ratio = float(np.percentile(upos[r_active], 99) / L_scale) if np.any(r_active) else 0.0
            if arrival_ratio < 0.03:
                scale_pvals.append(1.0)
                scale_tstats.append(0.0)
                scale_r2s.append(0.0)
                continue

            W_s = np.hstack([W_geo, dom_diff_map[s_idx]])
            W_t_full = np.hstack([W_cell, dom_diff_map[s_idx]])

            ch_pvals, ch_tstats, ch_r2s = [], [], []
            w_inst = np.zeros(N, dtype=np.float64)

            if not is_constitutive_R:
                # Target residual strictly cell-i (ZERO neighbor T_j subtraction!)
                T_mat_raw = np.column_stack(T_targets)
                T_clean_mat, _ = gcv_ridge_residual(W_t_full, T_mat_raw)
                T_clean_mat = T_clean_mat / np.maximum(np.std(T_clean_mat, axis=0, keepdims=True), 1e-8)

                uc = upos - float(np.mean(upos))
                if use_nbr_ctrl:
                    U_nbr = U_nbr_map[s_idx]
                    uc_orth, _ = gcv_ridge_residual(np.hstack([W_geo, U_nbr]), uc)
                    W_c1 = np.hstack([
                        W_t_full, R_res[:, None], uc_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                        U_nbr, R_res[:, None] * U_nbr,
                    ])
                else:
                    uc_orth = uc
                    W_c1 = np.hstack([
                        W_t_full, R_res[:, None], uc_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    ])

                z1, _ = gcv_ridge_residual(W_c1, R_res * uc_orth)
                if np.std(z1) > 1e-8:
                    z1n = z1 / np.std(z1)
                    w_inst = z1n
                    ts1, p2s1, pps1, _ = psd_dec_conley_pvalue_batch(dec, z1n, T_clean_mat, xi=None, seed=seed)
                    rs1 = (z1n @ T_clean_mat) / N
                    ch_pvals.extend((pps1 if one_sided else p2s1).tolist())
                    ch_tstats.extend((ts1 if one_sided else np.abs(ts1)).tolist())
                    ch_r2s.extend((rs1 if one_sided else np.abs(rs1)).tolist())

                    if include_nonlinear:
                        u_hill = np.tanh((upos - float(np.median(upos))) / max(float(np.std(upos)), 1e-8))
                        if use_nbr_ctrl:
                            U_nbr = U_nbr_map[s_idx]
                            uh_orth, _ = gcv_ridge_residual(np.hstack([W_geo, U_nbr]), u_hill)
                            W_h = np.hstack([
                                W_t_full, R_res[:, None], uh_orth[:, None],
                                R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                                U_nbr, R_res[:, None] * U_nbr,
                            ])
                        else:
                            uh_orth = u_hill
                            W_h = np.hstack([
                                W_t_full, R_res[:, None], uh_orth[:, None],
                                R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                            ])
                        zh, _ = gcv_ridge_residual(W_h, R_res * uh_orth)
                        if np.std(zh) > 1e-8:
                            zhn = zh / np.std(zh)
                            tsh, p2sh, ppsh, _ = psd_dec_conley_pvalue_batch(dec, zhn, T_clean_mat, xi=None, seed=seed)
                            rsh = (zhn @ T_clean_mat) / N
                            ch_pvals.extend((ppsh if one_sided else p2sh).tolist())
                            ch_tstats.extend((tsh if one_sided else np.abs(tsh)).tolist())
                            ch_r2s.extend((rsh if one_sided else np.abs(rsh)).tolist())
                            # Batched zero-mean bistable variance switch (Huberized squared residual)
                            T2_safe = np.minimum(T_clean_mat ** 2, 16.0)
                            T2c_mat, _ = gcv_ridge_residual(W_h, T2_safe)
                            t2_sd = np.std(T2c_mat, axis=0)
                            good_t2 = t2_sd > 1e-8
                            if np.any(good_t2):
                                T2n = T2c_mat[:, good_t2] / t2_sd[good_t2][None, :]
                                tsb, _, ppsb, _ = psd_dec_conley_pvalue_batch(dec, zhn, T2n, xi=None, seed=seed)
                                rsb = (zhn @ T2n) / N
                                ch_pvals.extend(ppsb.tolist())
                                ch_tstats.extend(tsb.tolist())
                                ch_r2s.extend(rsb.tolist())
            else:
                # Regime II: Constitutive receptor -> cross-fitted Dual Sender-Innovation Field!
                W_c2 = np.hstack([W_s, R_pos[:, None]])
                z2, _ = gcv_ridge_residual(W_c2, R_pos * udL)
                if np.std(z2) > 1e-8:
                    z2n = z2 / np.std(z2)
                    w_inst = z2n
                    T_mat2 = np.column_stack(T_targets)
                    dT_s_mat, _ = gcv_ridge_residual(W_s, T_mat2)
                    dT_s_mat = dT_s_mat / np.maximum(np.std(dT_s_mat, axis=0, keepdims=True), 1e-8)
                    ts2, p2s2, pps2, _ = psd_dec_conley_pvalue_batch(dec, z2n, dT_s_mat, xi=None, seed=seed)
                    rs2 = (z2n @ dT_s_mat) / N
                    ch_pvals.extend((pps2 if one_sided else p2s2).tolist())
                    ch_tstats.extend((ts2 if one_sided else np.abs(ts2)).tolist())
                    ch_r2s.extend((rs2 if one_sided else np.abs(rs2)).tolist())

            p_s = float(acat_combine(np.array(ch_pvals))) if ch_pvals else 1.0
            t_s = float(max(ch_tstats)) if ch_tstats else 0.0
            r2_s = float(max(ch_r2s)) if ch_r2s else 0.0
            scale_pvals.append(p_s)
            scale_tstats.append(t_s)
            scale_r2s.append(r2_s)
            if r2_s > best_r2:
                best_r2 = r2_s
                best_inst = w_inst

        p_pair = float(acat_combine(np.array(scale_pvals)))
        best_s = int(np.argmax(scale_r2s))
        lam_hat = float(scale_lams[best_s])
        if 0 < best_s < len(scale_r2s) - 1:
            y0, y1, y2 = scale_r2s[best_s - 1], scale_r2s[best_s], scale_r2s[best_s + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                lam_hat = float(np.exp(np.log(scale_lams[best_s]) + delta * np.log(scale_lams[best_s + 1] / scale_lams[best_s])))

        if prior_free and downstream_mat is not None:
            wn = best_inst / max(float(np.std(best_inst)), 1e-8)
            downstream_mat[p_idx] = (wn @ Y_res_all) / N

        born_t, born_p = np.nan, np.nan
        if test_born_shadowing and t_idxs is not None:
            L_p0 = L_vec - min(0.0, float(np.min(L_vec)))
            u0 = dec.solve_resolvent(L_p0, lam_hat)
            u_shad = -dec.solve_resolvent(R_pos * u0, lam_hat)
            W_sh = np.hstack([W_geo, R_pos[:, None], (R_pos * u0)[:, None]])
            z_sh, _ = gcv_ridge_residual(W_sh, R_pos * u_shad)
            dT_b, _ = gcv_ridge_residual(W_geo, T_targets[0])
            if np.std(z_sh) > 1e-8 and np.std(dT_b) > 1e-8:
                born_t, _, born_p, _ = psd_dec_conley_pvalue(dec, z_sh / np.std(z_sh), dT_b / np.std(dT_b), xi=None, seed=seed)

        ratio_h0 = lam_hat / dec.h0
        if ratio_h0 <= 1.5:
            mode_str = "juxtacrine"
        elif ratio_h0 <= 6.5:
            mode_str = "short_paracrine"
        else:
            mode_str = "long_paracrine"

        rows_out.append({
            "pair": p["label"],
            "ligand": gene_names[li] if gene_names is not None else li,
            "receptor": gene_names[ri] if gene_names is not None else ri,
            "p_val": p_pair,
            "t_stat": float(max(scale_tstats)),
            "effect_r": float(max(scale_r2s)),
            "length_scale": lam_hat,
            "length_scale_h0": ratio_h0,
            "signaling_mode": mode_str,
            "regime": "constitutive_R" if is_constitutive_R else "heterogeneous_R",
            "born_t": born_t,
            "born_p": born_p,
        })

    table = pd.DataFrame(rows_out)
    table["q_val"] = bh_fdr(table["p_val"].to_numpy()) if len(table) > 0 else np.array([])
    return CCCResult(table=table, downstream_matrix=downstream_mat)
