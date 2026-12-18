"""
Mathematical canonicalization primitives for SOLSTICE v0.7.0 (native 2D & 3D, zero tuning knobs).
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2, norm

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False


def canonical_spatial_scales(coords: np.ndarray, sample_for_h0: int = 100_000, seed: int = 0):
    """Unit-invariant intrinsic d-D spacing h0, tissue diameter L_omega, and uncapped dyadic ladder l_m = 2^m h0.

    Computes exact median 1-NN spacing using full cKDTree queried on min(N, 100_000) uniform cells
    (eliminating heterogeneous-density patch variance above 200k cells).
    """
    c = np.asarray(coords, dtype=np.float64)
    N = c.shape[0]
    tree = cKDTree(c)
    if N > sample_for_h0:
        rng = np.random.default_rng(seed)
        sub = c[rng.choice(N, sample_for_h0, replace=False)]
        d1, _ = tree.query(sub, k=2, workers=-1)
    else:
        d1, _ = tree.query(c, k=2, workers=-1)
    h0 = max(float(np.median(d1[:, 1])), 1e-8)
    mins = c.min(axis=0)
    maxs = c.max(axis=0)
    L_omega = float(np.linalg.norm(maxs - mins))
    # Uncapped dyadic octave ladder up to natural tissue diameter L_omega / 4
    max_m = max(2, int(np.floor(np.log2(max(L_omega / (4.0 * h0), 2.0)))))
    lams = np.array([h0 * (2.0 ** m) for m in range(max_m + 1)], dtype=np.float64)
    return h0, L_omega, lams


def fit_kme_rff_lift(Z: np.ndarray, seed: int = 0) -> dict:
    """Characteristic Kernel Mean Embedding (Orthogonal Random Features) with median-distance bandwidth."""
    rng = np.random.default_rng(seed)
    N, r = Z.shape
    sub_n = min(N, 1024)
    idx = rng.choice(N, size=sub_n, replace=False) if N > sub_n else np.arange(N)
    Zs = Z[idx]
    d2 = np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=2)
    triu = d2[np.triu_indices(sub_n, k=1)]
    sigma_Z = float(np.sqrt(max(float(np.median(triu)), 1e-8)))

    K_sub = np.exp(-0.5 * d2 / (sigma_Z ** 2))
    eig = np.maximum(np.linalg.eigvalsh(K_sub)[::-1], 0.0)
    eff_rank = int(np.searchsorted(np.cumsum(eig) / (np.sum(eig) + 1e-12), 0.95)) + 1
    M_pairs = int(np.clip(eff_rank, 16, 48))

    n_blocks = int(np.ceil(M_pairs / max(r, 1)))
    blocks = []
    for _ in range(n_blocks):
        Gmat = rng.normal(0.0, 1.0, size=(r, r))
        Q, _ = np.linalg.qr(Gmat)
        chi_scale = np.sqrt(rng.chisquare(df=r, size=r))
        blocks.append((Q * chi_scale[None, :]) / sigma_Z)
    W = np.hstack(blocks)[:, :M_pairs]
    b = rng.uniform(0.0, 2.0 * np.pi, size=M_pairs)
    phi = transform_kme_rff(Z, {"W": W, "b": b, "sigma_Z": sigma_Z})
    return {"phi": phi, "W": W, "b": b, "sigma_Z": sigma_Z, "M": phi.shape[1]}


def transform_kme_rff(Z: np.ndarray, rff: dict) -> np.ndarray:
    W, b = rff["W"], rff["b"]
    proj = Z @ W + b[None, :]
    M_pairs = W.shape[1]
    return np.hstack([np.cos(proj), np.sin(proj)]) / np.sqrt(M_pairs)


def gcv_ridge_residual(W: np.ndarray, Y: np.ndarray, device: str = "cpu"):
    """Generalized Cross-Validation (GCV) ridge regression Y ~ [1, W] B via p x p Gram eigh."""
    N = W.shape[0]
    Y2 = Y[:, None].astype(np.float64) if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    col_sc = np.sqrt(np.mean(W_arr ** 2, axis=0))
    keep_c = col_sc > 1e-12
    if np.any(keep_c):
        Ws = W_arr[:, keep_c] / col_sc[keep_c][None, :]
        Wa = np.hstack([np.ones((N, 1), dtype=np.float64), Ws])
    else:
        Wa = np.ones((N, 1), dtype=np.float64)

    use_gpu = (
        device == "cuda"
        and N >= 30_000
        and _HAS_TORCH
        and _torch.cuda.is_available()
        and (N * Wa.shape[1] * 4 <= 1_000_000_000)
    )
    if use_gpu:
        Wa_t = _torch.from_numpy(np.ascontiguousarray(Wa, dtype=np.float32)).cuda()
        G_mat = (Wa_t.T @ Wa_t).to(_torch.float64).cpu().numpy()
        c_blk = max(16, min(Y2.shape[1], int(150_000_000 // max(N, 1))))
        WtY = np.empty((Wa.shape[1], Y2.shape[1]), dtype=np.float64)
        y_norm2 = np.empty(Y2.shape[1], dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Yb_t = _torch.from_numpy(np.ascontiguousarray(Y2[:, j0:j1], dtype=np.float32)).cuda()
            WtY[:, j0:j1] = (Wa_t.T @ Yb_t).to(_torch.float64).cpu().numpy()
            y_norm2[j0:j1] = _torch.sum(Yb_t * Yb_t, dim=0).to(_torch.float64).cpu().numpy()
            del Yb_t
    else:
        G_mat = Wa.T @ Wa
        WtY = Wa.T @ Y2
        y_norm2 = np.sum(Y2 ** 2, axis=0)

    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2 = s2[pos]
    V = V[:, pos]
    s = np.sqrt(s2)

    VtWtY = V.T @ WtY
    UtY = VtWtY / s[:, None]
    UtY2 = UtY ** 2
    perp_norm2 = np.maximum(0.0, y_norm2 - np.sum(UtY2, axis=0))

    alphas = s2_max * np.logspace(-8, 1, 25)
    gcv_vals = np.empty((len(alphas), Y2.shape[1]), dtype=np.float64)
    for ai, a in enumerate(alphas):
        shrink = s2 / (s2 + a)
        df = float(np.sum(shrink))
        denom = max(1.0 - df / N, 1e-3) ** 2
        rss = perp_norm2 + np.sum(((1.0 - shrink)[:, None] ** 2) * UtY2, axis=0)
        gcv_vals[ai] = rss / denom

    best_idx = np.argmin(gcv_vals, axis=0)
    Beta = np.empty((Wa.shape[1], Y2.shape[1]), dtype=np.float64)
    for j in range(Y2.shape[1]):
        a = alphas[best_idx[j]]
        Beta[:, j] = V @ (VtWtY[:, j] / (s2 + a))

    if use_gpu:
        Y_hat = np.empty_like(Y2, dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Y_hat[:, j0:j1] = (Wa_t @ _torch.from_numpy(Beta[:, j0:j1].astype(np.float32)).cuda()).cpu().numpy().astype(np.float64)
        del Wa_t
    else:
        Y_hat = Wa @ Beta
    R = Y2 - Y_hat
    if Y.ndim == 1:
        return R[:, 0], Y_hat[:, 0]
    return R, Y_hat




def ols_orth_residual(W: np.ndarray, Y: np.ndarray, device: str = "cpu"):
    """Exact alpha=0 OLS orthogonal projection Y - W Beta via p x p Gram eigendecomposition (exact FWL)."""
    N = W.shape[0]
    Y2 = Y[:, None].astype(np.float64) if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    col_sc = np.sqrt(np.mean(W_arr ** 2, axis=0))
    keep_c = col_sc > 1e-12
    if np.any(keep_c):
        Ws = W_arr[:, keep_c] / col_sc[keep_c][None, :]
        Wa = np.hstack([np.ones((N, 1), dtype=np.float64), Ws])
    else:
        Wa = np.ones((N, 1), dtype=np.float64)

    use_gpu = (
        device == "cuda"
        and N >= 30_000
        and _HAS_TORCH
        and _torch.cuda.is_available()
        and (N * Wa.shape[1] * 4 <= 1_000_000_000)
    )
    if use_gpu:
        Wa_t = _torch.from_numpy(np.ascontiguousarray(Wa, dtype=np.float32)).cuda()
        G_mat = (Wa_t.T @ Wa_t).to(_torch.float64).cpu().numpy()
        c_blk = max(16, min(Y2.shape[1], int(150_000_000 // max(N, 1))))
        WtY = np.empty((Wa.shape[1], Y2.shape[1]), dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Yb_t = _torch.from_numpy(np.ascontiguousarray(Y2[:, j0:j1], dtype=np.float32)).cuda()
            WtY[:, j0:j1] = (Wa_t.T @ Yb_t).to(_torch.float64).cpu().numpy()
            del Yb_t
    else:
        G_mat = Wa.T @ Wa
        WtY = Wa.T @ Y2

    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2 = s2[pos]
    V = V[:, pos]
    Beta = V @ ((V.T @ WtY) / s2[:, None])

    if use_gpu:
        Y_hat = np.empty_like(Y2, dtype=np.float64)
        for j0 in range(0, Y2.shape[1], c_blk):
            j1 = min(Y2.shape[1], j0 + c_blk)
            Y_hat[:, j0:j1] = (Wa_t @ _torch.from_numpy(Beta[:, j0:j1].astype(np.float32)).cuda()).cpu().numpy().astype(np.float64)
        del Wa_t
    else:
        Y_hat = Wa @ Beta
    R = Y2 - Y_hat
    if Y.ndim == 1:
        return R[:, 0], Y_hat[:, 0]
    return R, Y_hat


def acat_combine(pvals: np.ndarray, weights: np.ndarray | None = None, axis: int = -1) -> np.ndarray:
    """Liu & Xie (2020) weighted Cauchy Combination Test with asymptotic small-p branch."""
    p = np.asarray(pvals, dtype=np.float64)
    p = np.clip(p, 1e-300, 1.0 - 1e-4)
    t_elem = np.where(p < 1e-15, 1.0 / (np.pi * p), np.tan((0.5 - p) * np.pi))
    if weights is None:
        t = np.mean(t_elem, axis=axis)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-15:
            return np.ones_like(np.mean(p, axis=axis))
        t = np.sum(w * t_elem, axis=axis) / w_sum
    out = np.where(t > 1e14, 1.0 / (np.pi * t), 0.5 - np.arctan(t) / np.pi)
    return np.clip(out, 1e-300, 1.0)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def satterthwaite_chi2_pvalue(Q: float, tr1: float, tr2_eff: float) -> float:
    """Satterthwaite-Welch generalized chi^2 tail probability (Var = 2 * tr2_eff)."""
    if tr1 <= 1e-15 or tr2_eff <= 1e-15:
        return 1.0
    a = tr2_eff / tr1
    df = (tr1 ** 2) / tr2_eff
    return float(chi2.sf(max(Q, 0.0) / max(a, 1e-15), df=max(df, 1e-3)))


def gkf_exact_metric_pvalue(
    z_max: float, L_top: float, measure: float, boundary_measure: float, ndim: int = 2, two_sided: bool = True
) -> float:
    """Smooth Expected-Euler-Characteristic (Adler-Taylor GKF) excursion probability in native 2D or 3D."""
    u = abs(float(z_max))
    L0 = 1.0
    if ndim == 3:
        L3 = max(float(L_top), 1.0)
        scale = (L3 / max(measure, 1e-12)) ** (1.0 / 3.0)
        L2 = 0.5 * boundary_measure * (scale ** 2)
        L1 = 2.0 * (L3 ** (1.0 / 3.0))
        p1 = (
            L0 * float(norm.sf(u))
            + (L1 / (2.0 * np.pi)) * np.exp(-0.5 * u * u)
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * np.exp(-0.5 * u * u)
            + (L3 / ((2.0 * np.pi) ** 2.0)) * max(u * u - 1.0, 0.0) * np.exp(-0.5 * u * u)
        )
    else:
        L2 = max(float(L_top), 1.0)
        L1 = 0.5 * boundary_measure * np.sqrt(L2 / max(measure, 1e-12))
        p1 = (
            L0 * float(norm.sf(u))
            + (L1 / (2.0 * np.pi)) * np.exp(-0.5 * u * u)
            + (L2 / ((2.0 * np.pi) ** 1.5)) * u * np.exp(-0.5 * u * u)
        )
    p = 2.0 * p1 if two_sided else p1
    return float(np.clip(p, 1e-300, 1.0 - 1e-4))
