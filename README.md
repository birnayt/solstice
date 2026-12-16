# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf)

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*


`SOLSTICE` (`v0.4.0`) is a unified **zero-tuning** spatial transcriptomics framework built on a **native 2D and 3D Discrete Exterior Calculus (DEC)** spatial operator complex with **zero dataset-specific tuning knobs** and **zero heuristic regime switches**. It jointly solves:

1. **Multi-scale spatial domains and micro-niches (2D & 3D)** — combining exact analytic 1-hop null moments, smooth $C^1$ Wiener Empirical-Bayes gene shrinkage over all non-constant genes, cross-fitted CV optimal smoothing scale selection, Spherical Charbonnier–Huber Ambrosio–Tortorelli ($BV \perp H^1$), one single continuous kurtosis-regularized Gaussian Mixture Model (smoothly spanning tied Mahalanobis covariance on near-Gaussian tissues to isotropic spherical covariance on heavy-tailed bead platforms, achieving **Slide-seqV2 ARI `0.235` / NMI `0.340`** and leading on **6 of 7** real-tissue benchmarks including all 5 Human DLPFC sections), sample-size-invariant Silhouette auto-$K$, and exact zero-drift `transform()` (`ARI 0.9995` under $\times 1000$ scale + $37^\circ$ rotation; `ARI 0.931` on unseen $3\times$-density slides).
2. **Calibrated spatially variable gene (SVG) discovery (2D & 3D)** — unifying broad/mesoscale gradients (Kurtosis-Exact Satterthwaite), rare 0.1% focal micro-niche hotspots (Split-Probe Riemannian 2D/3D Expected-Euler-Characteristic / GKF), and anisotropic periodic/striated patterns (Window-Debiased 2D/3D `rfftn` Whittle Periodogram), achieving **`0/313` false calls on shuffled 167,780-cell Xenium counts** (`p<0.05` & `q<0.05`) and **`0/1,000` on ultra-sparse `Poisson(0.02)` nulls** in both 2D and 3D.
3. **Physics-informed, confounder-controlled causal cell–cell communication (CCC)** — combining **direct exact 3-fold spatial cross-fitted extracellular diffusion** (0.0000 self-leakage), **one single smooth $C^1$ unified dual-channel instrument** $z^* = w_1 \hat{z}_{\text{DiD}} + w_2 \hat{z}_{\text{send}}$ (continuously blending heterogeneous and strictly constant or spatially structured constitutive receptors with zero hard regime cutoffs and zero abstention vetoes), exact unit-variance Marchenko–Pastur bulk-edge ($\tau_{\text{MP}} = \sqrt{N} + \sqrt{G}$) neighborhood composition control, symmetric centered Hill + Blom rank-inverse-normal variance switches, and multiscale-clean 8-tile spatial-block out-of-fold downstream program discovery (`SpOOF`), achieving **`0/20` false calls (`p<0.05` & `q<0.05`, median `p=0.663`) on shuffled 167,780-cell Xenium** under default `include_nonlinear=True`, reducing real 167.8k Xenium non-LR decoys from `12/20` (v0.2) and `9/20` (v0.3) down to **`3/20` (`2/20` with `discover_downstream_program=False`, median `p=0.204–0.240`)**, and recovering **`CXCL12->CXCR4` ($q=2.6\times 10^{-8}$, `74.5 um` paracrine range)**.

---

## Visual Overview

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME
![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs
![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling (100k CPU to 10M GPU) & Generalization Across Real Tissues
![SOLSTICE Multi-Million-Cell Scaling and Generalization](figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install solstice-spatial                     # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"     # with AnnData/Scanpy + CUDA GPU acceleration
```

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; native 2D or 3D coords!
model.fit_anndata(
    adata,
    n_domains=7,                     # omit (None) for N-invariant Silhouette auto-K
    run_svgs=True,                   # kurtosis-exact broad + focal + periodic SVGs (2D & 3D)
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # 8-tile spatial-block out-of-fold downstream target discovery
)

# Zero-retrain, zero-drift projection onto an unseen slide (persists fit normalization state!)
model.transform_anndata(adata_new_slide)
```

Outputs written into `adata`:
- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score
- `adata.obsm["X_solstice"]` & `adata.obsm["X_solstice_h1"]` — sharp $BV$ and continuous $H^1$ spatial embeddings
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — calibrated FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`)
- `adata.uns["solstice_ccc"]` — causal signaling table with physical `length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, `p_val`, `q_val`, and optional Born receptor-shadowing diagnostics

---

## Verified Benchmark Scorecard (`v0.4.0`)

Comparator note: `Scanpy` (textbook `normalize_total(1e4)` -> `log1p` -> `HVG(2000)` -> `PCA(50)` -> `Leiden`, unscaled and scaled), `Squidpy Moran's I`, and `LIANA CellPhoneDB` are run from the installed libraries; `Banksy-style`, `SPARK-X-style`, `CellChat-style`, and `COMMOT-style` are faithful in-house implementations of their published formulations. All single-run scores use `seed=0`. Note: Figure 1A displays the plotted `lambda=0.8` Banksy-style map (`0.33`) on DLPFC `151507`, whereas Table B and Figures 1B/3E report Banksy-style's best of `{0.2, 0.5, 0.8}` (`0.337`).

### A. Multi-Physics Synthetic Ground-Truth Stress Suite (`T1–T9`, including Native 3D)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE `v0.4.0` |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (`0.5/0.8`): ARI `0.143 / 0.136` | **ARI `0.951`**, **Border ARI `0.812`** (`1.83 s`) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density (zero signaling) | CellChat-style `18/24 (75%)` · COMMOT-style OT `24/24 (100%)` ($p<0.05$) | **`3/24 (12.5%)`** at $p<0.05$ · **`0/24 (0.0%)`** at FDR $q<0.05$ |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, heterogeneous & 100%-constitutive $R$, hypoxia null | Cluster methods fail hypoxia & range recovery | **Recall `6/6 (100%)`** (`varR 3/3`, `constR 3/3`), **Hypoxia FPR `0/6 (0%)`** ($p$ & $q$), **Prior-Free Target AUROC `0.999`**, mean error **`1.54-fold`** (log2 err `0.627`) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across $2.6\,h_0$ empty lumen void (zero arrival veto!) | Straight-line kernel: `23.6%` cross-lumen spillover | **`0.017%` spillover**, Geodesic $r = 0.9968$, True $p = 1.5\times 10^{-45}$, Cross-lumen decoy $p = 0.996$ |
| **T5: Zonation + Capillary + Junction** | Simultaneous continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI `0.999`**, **Zonation $R^2$ `0.992`**, **Capillary AUROC `1.000`** |
| **T6a: 0.1% Focal TLS (50,000 cells)** | 50-cell focal hotspot in 50,000 non-uniform-density cells (6 true, 54 null) | SPARK-X-style `0/6` · Squidpy Moran's I `6/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`, `3.16 s` H100) |
| **T6b: Nonlinear Hill ($n=4$) & Bistable** | Saturating Hill switch & zero-mean symmetric fate bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill $p = 2.3\times 10^{-32}$**, **Bistable $p = 2.5\times 10^{-40}$**, **Null FPR `0/6 (0.0%)`** ($p<0.05$ & $q<0.05$) |
| **T7: Invariance & `transform()`** | $\times 1000$ coordinate rescaling + $37^\circ$ rotation + unseen $3\times$-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI `0.9995`** (`GT 0.960`), **Unseen $3\times$-density slide ARI `0.931`** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style `0/6` · Squidpy Moran's I `4/6` | **`6/6 (100%)` recall**, **`0/54` false calls at $q<0.05$** (`1/54` at $p<0.05$) |
| **T9: Native 3D Hollow-Cleft Organoid** (4,968 cells) | Native 3D tetrahedral DEC, 3D cavity no-flux, 3D $z$-layers, 3D focal SVGs & sparse nulls | 2D-projected tools cannot separate $z$-layers or block 3D cavities | **3D $z$-Layer ARI `1.000`**, **3D Cavity Spillover `0.004%`**, **3D Focal SVG `3/3`**, **3D Sparse Null `0/30`** (`1.34 s`) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

All external held-out datasets were originally held out from v0.1 development and reused across v0.2–v0.4 on the frozen default with zero dataset-specific switches; Slide-seqV2 continuous covariance regularization and Xenium real-tissue signaling specificity were explicit v0.4.0 development targets. Across 7 annotated real-tissue domain benchmarks, **`SOLSTICE v0.4.0` is ahead of every comparator on 6 of 7** (all 5 Human DLPFC sections + Slide-seqV2 Hippocampus) and trails expression-only Scanpy on SeqFISH Embryo by `0.009` (`0.390` vs `0.399`).

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE `v0.4.0` | Runtime (H100) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC `151673` (Dev, $K=7$) | 3,611 | `0.220 / 0.229` | `0.304` (best of 0.2/0.5/0.8) | **ARI `0.532` / NMI `0.687`** | `5.12 s` |
| Human DLPFC `151674` (Dev, $K=7$) | 3,635 | `0.245 / 0.205` | `0.282` (best of 0.2/0.5/0.8) | **ARI `0.487` / NMI `0.605`** | `5.03 s` |
| Human DLPFC `151675` (Dev, $K=7$) | 3,566 | `0.205 / 0.215` | `0.332` (best of 0.2/0.5/0.8) | **ARI `0.510` / NMI `0.633`** | `4.20 s` |
| DLPFC Cross-Slide `transform()` (`151673 -> 151674 / 151675`) | 3,635 / 3,566 | — | — | **ARI `0.608 / 0.568` · NMI `0.726 / 0.680`** | `0.52 / 0.46 s` |
| MERFISH Hypothalamus (Dev, 12 slices) | 73,655 | — | — | All 12 slices fitted (`7.36 s`; uncoupled planar slices due to inter-slice Bregma gap); slice 5->6 `transform()` vs refit agreement **ARI `0.583` / NMI `0.697`** | `7.36 s` |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | `0.197` | `0.213` ($\lambda=0.5$) | **ARI `0.235` / NMI `0.340`** | `7.41 s` |
| Visium Mouse Brain Anterior (Dev, 32,285 genes; CCC on 1,500 HVGs) | 2,695 | — | — | Targeted decoys `5/20` ($p$ & $q$); prior-free decoys `5/20` ($p$) / `3/20` ($q$); canonical `4/8` at $p<0.03$ (`Ptn->Ptprz1`, `Cxcl12->Cxcr4`, `Bdnf->Ntrk2`, `Nrg1->Erbb4` all $q=0.054$; `0/8` at $q<0.05$; LIANA reference `43,894` pairs) | `4.35 s` |
| **Held-Out 1:** Human DLPFC `151507` (Donor 1, $K=7$) | 4,221 | `0.176 / 0.204` | `0.337` (best of 0.2/0.5/0.8) | **ARI `0.552` / NMI `0.681`** | `4.44 s` |
| **Held-Out 2:** Human DLPFC `151669` (Donor 2, $K=5$) | 3,636 | `0.204 / 0.205` | `0.281` (best of 0.2/0.5/0.8) | **ARI `0.331` / NMI `0.556`** | `4.60 s` |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, $K=15$) | 19,416 | **`0.399`** | `0.339` ($\lambda=0.5$) | `0.390` / NMI `0.545` (`351/351` SVGs in `3.62 s`) | `5.08 s` |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes; CCC on 1,500 HVGs) | 4,035 | — | — | Targeted decoys `10/20` ($p$) / `5/20` ($q$); prior-free decoys `6/20` ($p$) / `2/20` ($q$); canonical `CCL21->CCR7` $p=0.042$ (`0/7` at $q<0.05$; LIANA reference `30,403` pairs) | `7.27 s` |
| **Held-Out 5:** 10x Xenium Human Breast Cancer Rep1 (313 genes) | **167,780** | — | — | Fit `15.6 s` (`0.44 GB`); **SVGs: `310/313` real (`30.6 s`) vs `0/313` shuffled (`p` & `q`)**; **Shuffled CCC decoys (default `include_nonlinear=True`): `0/20` ($p$) / `0/20` ($q$, med $p=0.663$)**; Canonical prior-free CCC (`67.0 s`): **`CXCL12->CXCR4`** $q=2.6\times 10^{-8}$ (`74.5 um`), `CD86->CTLA4` $q=0.48$, `CD274->PDCD1` $q=0.99$ (real decoys `7/20` at $p<0.05$ / `3/20` at $q<0.05$, med $p=0.204$; `2/20` at $q<0.05$, med $p=0.240$ with `discover_downstream_program=False`) | `15.6 s` fit / `30.6 s` SVG / `67.0 s` CCC |

### C. Fixed-`G = 32` Multi-Million-Cell Domain Scaling (Pure CPU & Single H100 GPU)

All rows run `SOLSTICE.fit()` on a 4-quadrant synthetic tissue at fixed **`G = 32`** genes using the identical 5-scale CV ladder at every size (mixture model fitted on a `15,000`-cell subsample inside `DomainModel.fit()`). Pure CPU execution allocates `0.00 MB` on CUDA.

| Scale | Hardware | Spatial Operator Regime | Wall-Clock `fit()` | Peak GPU VRAM | Domain ARI |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 100,000 cells | Pure CPU (32 cores) | `delaunay_dec_2d` | `65.36 s` | `0.00 MB` | `0.9991` |
| 100,000 cells | 1x NVIDIA H100 | `delaunay_dec_2d` | `6.19 s` | `0.27 GB` | `0.9989` |
| 1,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv_2d` | `45.14 s` | `2.98 GB` | `0.9993` |
| 5,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv_2d` | `240.82 s` | `11.34 GB` | `0.9997` |
| **10,000,000 cells** | **1x NVIDIA H100** | `scale_matched_knn_fv_2d` | **`529.13 s`** | **`15.23 GB`** | **`0.9998`** |

---

## Architecture & Transparent Constant Audit (`v0.4.0`)

`SOLSTICE` exposes **zero tuning knobs** (no dataset-specific tuning or regime switches), while documenting key mathematical and engineering constants openly (additional fixed engineering bounds include `k_pc = 6`, `top-15` OOF genes from a `<= 1,500` pool, `10th`-percentile ligand background, `M_pairs in [16, 48]`, `r_use in [6, 24]`, `tol = 1e-4` [`5e-4` above 500k], and grid `max_dim = 512` 2D / `96` 3D):

| Component | Rule in SOLSTICE `v0.4.0` | Basis & Explicit Fixed Constants |
| :--- | :--- | :--- |
| Spatial complex (`operator="auto"`) | Explicit computational discretization: 2D Gabriel-pruned Delaunay (`delaunay_dec_2d`, $N \le 200\text{k}$); 3D tetrahedral Delaunay with clamped non-negative dihedral stiffness (`delaunay_dec_3d`, $N \le 60\text{k}$, relative flat-3D guard `std(z) <= 1e-6 * max(std(x), std(y))`); large-$N$ symmetric, row-order-invariant continuum-Dirichlet scale-matched void-pruned $k$-NN FV (`k=8` 2D / `k=14` 3D) | Explicit scalability discretization (user-selectable via `operator="delaunay" \| "knn_fv"`); fixed `void_cut = max(1.5*r_char, 2.2*h0)`, Gabriel `0.48`, cotangent clip `[0, 20]`, floor `0.05` |
| Length unit & scale ladder | $h_0 = \text{median 1-NN}$ (8 stratified cell-anchored windows above 200k), $\ell_m = 2^m h_0$, $m = 0 \dots \text{clip}(\lfloor\log_2(L_\Omega / 4h_0)\rfloor, 2, 7)$ | Unit-invariant dyadic octave frame (base $2$); SVG uses first 4 octaves, CCC uses 1-hop + first 5 octaves |
| Gene spatial weighting | Exact analytic 1-hop null $\mu_0 = -1/(N-1)$, $\sigma_0 = \sqrt{\|G_0\|_F^2 + \operatorname{tr}(G_0^2)} / N$ + 64/24/8-probe 2-hop null (by $N$) + smooth $C^1$ Wiener EB shrinkage $w_g = z_+^2 / (z_+^2 + 4)$ over all non-constant genes + soft variance floor `0.5 * med_sd` | Exact sparse == dense parity (`< 1e-10`), zero gene-count fallback cliff |
| Smoothing & partitioning | Single 5-point CV ladder `[0.75, 1.25, 2.0, 3.0, 4.0] * h0`; 2-sweep Charbonnier–Huber AT (`med + 4*(q75 - med)`, floor `1e-2`); ONE smooth kurtosis-regularized tied GMM with $\gamma = \bar{\kappa}_{4+}^2 / (\bar{\kappa}_{4+}^2 + 36)$, `reg_covar = max(1e-6, gamma * mean_var)`, `w_self = lag1_+ + (1 - lag1_+)*gamma`, `lam_post = (1 - gamma) * max(0.1, 1 - lag1_+) * h0`, `<= 24` PCs, `15,000`-cell GMM fit subsample, Silhouette auto-$K \in [2, 12]$ | Single continuous estimator across all kurtosis regimes (zero hard estimator swap) |
| Neighborhood composition & CCC | Exact unit-variance MP bulk edge $\tau_{\text{MP}} = \sqrt{N} + \sqrt{G}$ bounded to `[8, 28]`; direct exact 3-fold cross-fitting; ONE smooth $C^1$ unified dual-channel instrument $z^* = w_1 \hat{z}_{\text{DiD}} + w_2 \hat{z}_{\text{send}}$ ($w_1 \propto w_{\text{het}}^2$, $w_2 \propto (1 - w_{\text{het}})^4$); symmetric centered Hill + Blom RIN $\chi^2_1 - 1$ variance switch; multiscale-clean 8-tile spatial-block OOF (`top-15`, excluding only `{L, R}`); 2x-batched PSD Conley sandwich (`xi in [1, 6]*h0`); Liu–Xie ACAT + BH FDR | Zero hard `0.04` receptor switch, zero `0.03` arrival veto, zero `0.30/15/40` OOF gates, zero `9.0` Winsor cap (qualitative `signaling_mode` display bins `1.5`/`6.5 h0` do not affect inference) |
| SVG pillars & categories | Kurtosis-Exact Satterthwaite (`2 * tr2_eff = 2*tr(A^2) + kappa4*sum(A_ii^2)`), two-sided split-probe Riemannian 2D/3D GKF, 2D/3D `rfftn` Whittle; geometric class by `argmin(p_global, p_focal, p_periodic)` | Zero `0.1`/`0.35` priority cascade; independent of call order |
| AnnData normalization | Persisted from `fit_anndata()` to `transform_anndata()` (explicit `normalize=True/False` or one-time non-negative integer count detection `max > 30` at `fit_anndata`) | Guaranteed identical normalization across `fit` and `transform` |

---

## Honest Limitations & Tradeoffs

- **Real-tissue prior-free single-cell CCC:** On shuffled 167,780-cell Xenium under default `include_nonlinear=True`, `v0.4.0` achieves `0/20` false calls at both $p<0.05$ and $q<0.05$ (median $p=0.663$). On real un-shuffled Xenium, `3/20` non-LR pairs still reach $q<0.05$ (median $p=0.204$; `2/20`, median $p=0.240$ with `discover_downstream_program=False`) due to fine-grained micro-environmental cell-state co-variation beyond 10 domains and MP-rank neighborhood PCs; `CXCL12->CXCR4` is recovered at $q=2.6\times 10^{-8}$ (`74.5 um`), while sparser contact-range `CD86->CTLA4` (`q=0.48`) is not detected in prior-free mode.
- **Coarse multi-cell Visium spots:** Replacing the hard `r_loc_ratio <= 0.04` cutoff with the continuous dual-channel instrument yields `0/8` (Mouse Brain, with 4 canonical pairs at $p<0.03, q=0.054$) and `0/7` (Human Lymph Node, `CCL21->CCR7` $p=0.042$) at FDR 5%, with `2/20`–`3/20` prior-free decoys and `5/20` targeted decoys at $q<0.05$. Interactions confined strictly inside a single 55 $\mu$m capture spot remain fundamentally unidentifiable without sub-spot deconvolution.
- **SeqFISH Mouse Embryo (`19,416` cells, $K=15$):** Under the single continuous kurtosis-regularized estimator, SOLSTICE scores `0.390` vs Banksy-style `0.339` and expression-only Scanpy `0.399` (slightly behind expression-only clustering on fine single-cell germ-layer labels).
- **Tradeoffs vs. `v0.3.0` from removing hard regime switches:** Removing all Bucket-3 hard cutoffs (`r_loc_ratio <= 0.04`, `arrival_ratio < 0.03`, `< 15` spatial-gene fallback, stacked OOF gates, arbitrary `9.0` Winsor cap, `0.1/0.35` SVG cascade, and one-sided `scale_cal` clamp) improved Xenium shuffled/real CCC specificity (`0/20` shuffled, `3/20` real vs. `1/20` and `9/20`), `T3` range error (`1.54×` vs. `1.75×`) and target AUROC (`0.999` vs. `0.984`), `Slide-seqV2` (`0.235` vs. `0.187`), and DLPFC `151673/74` (`0.532/0.487` vs. `0.509/0.408`), while lowering several metrics compared to `v0.3.0`: Visium Mouse Brain (`0/8` vs. `1/8` canonical at $q<0.05$; targeted decoys `5/20` vs. `2/20`, prior-free `3/20` vs. `0/20`), Visium Lymph Node targeted decoys (`10/20 p, 5/20 q` vs. `1/20, 0/20`), Xenium `CD86->CTLA4` (`q=0.48` vs. `8.4e-3`), SeqFISH (`0.390` vs. `0.407`), DLPFC `151507` (`0.552` vs. `0.559`), and raw-$p$ rates on `T2` (`3/24` vs. `2/24`, both `0/24` at $q<0.05$) and `T8a` (`1/54` vs. `0/54`, both `0/54` at $q<0.05$).
- **Null-calibration caveats:** (i) Shuffled-Xenium nulls (`0/313` SVGs, `0/20` CCC) are cell-position permutations that remove spatial autocorrelation; on synthetic independent genes with strong spatial autocorrelation and low local receptor variance ($w_{\text{het}} \le 0.4$), CCC remains anti-conservative (`15–33%` targeted, `33–70%` prior-free at $p<0.05$, improved from `v0.3.0`). (ii) A uniformly constant receptor with tiny pure i.i.d. measurement noise has $w_{\text{het}} \to 1$ (routing weight to Channel 1 rather than Channel 2), unlike a strictly constant or spatially structured constitutive receptor. (iii) Removing the one-sided clamp on split-probe `scale_cal` makes the focal SVG tail moderately anti-conservative on dense pure-Gaussian nulls (`0.37%` at $p<0.001$, false BH calls in `3/6` pure-null replicates at $N=3{,}600, G=6{,}000$), while sparse `Poisson(0.02)` nulls (`0/1,000` in 2D & 3D) and shuffled Xenium (`0/313`) remain clean.
- **Born receptor-depletion shadowing (`test_born_shadowing=True`):** Retained strictly as an optional experimental diagnostic (`p=0.996, t=-2.64` clean and `p=1.0` at 50% mRNA dropout under `v0.4.0`).

---

## Citation

If you use SOLSTICE, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026). Licensed under the MIT License.
