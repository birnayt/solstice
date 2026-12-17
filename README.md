# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

`SOLSTICE` (`v0.6.0`) is a unified **zero-tuning** spatial transcriptomics framework built on a **native 2D, 3D, serial-section 3D, and multi-sample Discrete Exterior Calculus (DEC)** spatial operator complex with **zero dataset-specific tuning knobs** and **zero multi-tier rescue switches**. It jointly solves:

1. **Multi-scale spatial domains and micro-niches (2D, 3D, anisotropic serial sections & multi-sample cohorts)** — combining column-chunked exact analytic 1-hop + 48-probe 2-hop **$N$-invariant** Empirical-Bayes gene weighting (avoiding 7–11× sparse 2-hop fill-in), exact 2D Delaunay up to `2M` cells (`delaunay_dec_2d`), first-class `sample_key` / `samples=` block-diagonal multi-sample centering (zero cross-slide edge leakage even on overlapping `(0, 0)` frames), anisotropic serial-section 3D prism DEC (`serial_section_dec_3d`, exact 3D spacing `h0` with no slice-count cap), **self-stopping uncapped dyadic spatial CV scale selection** (continuing past `4 h0` on sparse sub-cellular grids while returning `K = 1` on pure spatial shuffles), **scale-robust multilevel aggregation AMG-PCG** (`5–17` iters across `1..128 h0` on CPU & CUDA with explicit convergence verification), Spherical Charbonnier–Huber Ambrosio–Tortorelli ($BV \perp H^1$), **full-cell chunked tied GMM EM + self-extending auto-$K$** (up to `K = 48` on a 15,000-cell sketch; ahead of every comparator on **all 7 of 7** annotated real-tissue benchmarks including SeqFISH Mouse Embryo `0.434` vs `0.399`), and exact zero-drift `transform()` supporting any $N_{\text{new}} \ge 1$.
2. **Calibrated spatially variable gene (SVG) discovery (2D, 3D & multi-sample, `N`-adaptive batching)** — unifying broad/mesoscale gradients (Kurtosis-Exact Satterthwaite), rare 0.1% focal hotspots (upper-tail 90th-percentile split-probe Riemannian 2D/3D GKF pairing Rank-Inverse-Normal residuals with Bernstein count-aware focal normalization), and Hermitian-deduplicated 2D/3D Whittle periodograms (2D Welch-tiled at `dx = 0.5 h0` above `max_dim = 512`, coarsened in 3D above `96`) via Liu–Xie ACAT, achieving **`0/313` false calls on shuffled 167,780-cell Xenium counts** (`p<0.05` & `q<0.05`) and **`0/200` on sparse `Poisson(0.05/0.003)` nulls**.
3. **Physics-informed, confounder-controlled causal cell–cell communication (CCC)** — **matrix-free sparse transcriptome state + scale-streamed cross-fitted diffusion + zero-copy BLAS FWL out-of-fold discovery** (`17.2 GB` peak RSS with `discover_downstream_program=False` and `58.2 GB` constant in pair count with default `discover_downstream_program=True` on `1M × 5k` sparse cells), `{L, R}`-excluded collider-free neighborhood PCs (`U_nbr`) and Gram-downdated target PCs (`Y_pc_el`) with FWL-style (GCV ridge) residualization, smooth $C^1$ unified dual-channel causal instrument ($w_{\text{het}} = r_{\text{res}} / (r_{\text{res}} + 0.01)$), **Shared Harville (1974) Profile-REML + 2× zero-padded FFT exact conditional variance + exact 1-hop DEC-graph PSD Conley** across `[0.5 h0, L_omega/2]` (**`9.0×` faster on CPU**: `100.4 -> 11.2 s/pair` at 60k), and **continuous REML-buffered disjoint checkerboard OOF** (evaluated on unmasked REML residuals and column-order-invariant across the full pool). Headline `p_val` / `q_val` strictly measure causal downstream transduction (never OR-gated with co-localization), while `coloc_p_val` / `coloc_q_val` is exposed separately.

---

## Visual Overview

*(Note: Comparison plates below illustrate `v0.5.1` reference renders; `v0.6.0` verified metrics are tabulated in full in Tables A–D below.)*

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME
![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs
![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling (100k CPU to 10M GPU) & Generalization Across All 7 Real Tissues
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

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; 2D, 3D, or multi-sample!
model.fit_anndata(
    adata,
    sample_key="donor_id",           # optional: block-diagonal multi-sample complex + donor centering
    n_domains=None,                  # self-extending auto-K up to 48 (returns K=1 on spatial shuffles!)
    run_svgs=True,                   # kurtosis-exact broad + focal + Hermitian periodic SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # REML-buffered checkerboard 2-half OOF downstream discovery
)

# Zero-retrain, zero-drift projection onto an unseen slide (supports N_new >= 1; persists fit normalization!)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:
- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score
- `adata.obsm["X_solstice"]` & `adata.obsm["X_solstice_h1"]` — sharp $BV$ and continuous $H^1$ spatial embeddings
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — calibrated FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`)
- `adata.uns["solstice_ccc"]` — causal signaling table with physical `length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, separate sender–receiver spatial co-localization diagnostic `coloc_p_val` / `coloc_q_val` (never fused into `p_val`), and optional Born receptor-shadowing diagnostics

---

## Verified Benchmark Scorecard (`v0.6.0`)

Comparator note: `Scanpy` (textbook `normalize_total(1e4)` -> `log1p` -> `HVG(2000)` -> `PCA(50)` -> `Leiden`, unscaled and scaled), `Squidpy Moran's I`, and `LIANA CellPhoneDB` are run from the installed libraries; `Banksy-style`, `SPARK-X-style`, `CellChat-style`, and `COMMOT-style` are faithful in-house implementations of their published formulations. All single-run scores use `seed=0`.

### A. Multi-Physics Synthetic Ground-Truth Stress Suite (`T1–T9`, including Native 3D)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE `v0.6.0` |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (`0.5/0.8`): ARI `0.143 / 0.136` | **ARI `0.952`**, **Border ARI `0.816`** (`1.47 s`) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density (zero signaling) | CellChat-style `18/24 (75%)` · COMMOT-style OT `24/24 (100%)` ($p<0.05$) | **`1/24 (4.2%)`** at $p<0.05$ · **`0/24 (0.0%)`** at FDR $q<0.05$ |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, heterogeneous & 100%-constitutive $R$, hypoxia null (named targets; prior-free AUROC) | Cluster methods fail hypoxia & range recovery | **Recall `6/6 (100%)`** (`varR 3/3`, `constR 3/3`), **Hypoxia FPR `0/6 (0%)`** ($p$ & $q$), **Prior-Free Target AUROC `0.998`**, mean error **`1.52-fold`** (log2 err `0.604`) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across $2.6\,h_0$ empty lumen void | Straight-line kernel: `23.6%` cross-lumen spillover | **`0.017%` spillover**, Geodesic $r = 0.9968$, True $p = 5.4\times 10^{-13}$, Cross-lumen decoy $p = 0.530$ |
| **T5: Zonation + Capillary + Junction** | Simultaneous continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI `0.999`**, **Zonation $R^2$ `0.992`**, **Capillary AUROC `1.000`** |
| **T6a: 0.1% Focal TLS (50,000 cells)** | 50-cell focal hotspot in 50,000 non-uniform-density cells (6 true, 54 null) | SPARK-X-style `0/6` · Squidpy Moran's I `6/6` | **`6/6 (100%)` recall**, **`0/54` false calls (`p` & `q`, `4.62 s`)** |
| **T6b: Nonlinear Hill ($n=4$) & Bistable** | Saturating Hill switch & zero-mean symmetric fate bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill $p = 2.3\times 10^{-15}$**, **Bistable $p = 1.4\times 10^{-22}$**, **Null FPR `0/6 (0.0%)`** ($p$ & $q$) |
| **T7: Invariance & `transform()`** | $\times 1000$ coordinate rescaling + $37^\circ$ rotation + unseen $3\times$-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI `1.000`** (`0.9995`, `GT 0.961`), **Unseen $3\times$-density slide ARI `0.927`** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style `0/6` · Squidpy Moran's I `4/6` | **`6/6 (100%)` recall**, **`0/54` false calls** ($p$ & $q$) |
| **T9: Native 3D Hollow-Cleft Organoid** (4,968 cells) | Native 3D tetrahedral DEC, 3D cavity no-flux, 3D $z$-layers, 3D focal SVGs & sparse nulls | 2D-projected tools cannot separate $z$-layers or block 3D cavities | **3D $z$-Layer ARI `1.000`**, **3D Cavity Spillover `0.004%`**, **3D Focal SVG `3/3`**, **3D Sparse Null `0/30`** (`0.66 s`) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

All external held-out datasets were originally held out from v0.1 development and evaluated on the frozen zero-tuning default. Across all 7 annotated real-tissue domain benchmarks, **`SOLSTICE v0.6.0` is ahead of every comparator on all 7 of 7** (all 5 Human DLPFC sections, Slide-seqV2 Hippocampus `0.228`, and SeqFISH Mouse Embryo **`0.434`** vs Scanpy `0.399`).

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE `v0.6.0` | Runtime (GPU) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC `151673` (Dev, $K=7$) | 3,611 | `0.220 / 0.229` | `0.304` (best of 0.2/0.5/0.8) | **ARI `0.513` / NMI `0.669`** | `5.61 s` |
| Human DLPFC `151674` (Dev, $K=7$) | 3,635 | `0.245 / 0.205` | `0.282` (best of 0.2/0.5/0.8) | **ARI `0.491` / NMI `0.613`** | `5.61 s` |
| Human DLPFC `151675` (Dev, $K=7$) | 3,566 | `0.205 / 0.215` | `0.332` (best of 0.2/0.5/0.8) | **ARI `0.509` / NMI `0.632`** | `5.35 s` |
| DLPFC Cross-Slide `transform()` (`151673 -> 151674 / 151675`) | 3,635 / 3,566 | — | — | **ARI `0.607 / 0.532` · NMI `0.723 / 0.653`** | `0.41 / 0.29 s` |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | **`serial_section_dec_3d`** (`5.66 s`); slice 5->6 `transform()` vs refit agreement **ARI `0.691` / NMI `0.764`** (`+0.049` vs `v0.5.1`) | `5.66 s` |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | `0.197` | `0.213` ($\lambda=0.5$) | **ARI `0.228` / NMI `0.328`** | `9.86 s` |
| Visium Mouse Brain Anterior (Dev, 32,285 genes; CCC on 1,500 HVGs) | 2,695 | — | — | Targeted decoys `1/20` ($p$ & $q$); prior-free decoys `2/20` ($p$) / `1/20` ($q$); canonical `0/8` at $q<0.05$ (`Cxcl12->Cxcr4` $p=0.109$, $q=0.51$) | `4.27 s` |
| **Held-Out 1:** Human DLPFC `151507` (Donor 1, $K=7$) | 4,221 | `0.176 / 0.204` | `0.337` (best of 0.2/0.5/0.8) | **ARI `0.564` / NMI `0.688`** | `6.72 s` |
| **Held-Out 2:** Human DLPFC `151669` (Donor 2, $K=5$) | 3,636 | `0.204 / 0.205` | `0.281` (best of 0.2/0.5/0.8) | **ARI `0.364` / NMI `0.574`** | `5.48 s` |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, $K=15$) | 19,416 | `0.399` | `0.339` ($\lambda=0.5$) | **ARI `0.434` / NMI `0.573`** (`351/351` SVGs in `7.29 s`) | `2.44 s` |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes; CCC on 1,500 HVGs) | 4,035 | — | — | Targeted decoys **`1/20` ($p$) / `0/20` ($q$)**; prior-free decoys **`0/20` ($p$ & $q$)**; canonical `0/7` at $p<0.05$ & $q<0.05$ (`CCL21->CCR7` $p=0.057$, $q=0.40$) | `7.24 s` |
| **Held-Out 5:** 10x Xenium Human Breast Cancer Rep1 (313 genes, `n_domains=10`) | **167,780** | — | — | Fit **`11.40 s`** (`0.41 GB`); **SVGs: `311/313` real (`28.94 s`) vs `0/313` shuffled (`p` & `q`)**; Shuffled CCC decoys: `1/20` $p$ & $q$ (med $p=0.653$); Real non-LR decoys: `4/20` $p$ & $q$ (`med p=0.168`; `4/20` $p$ & $q$, `med p=0.250` without OOF); Canonical causal CCC (`82.59 s`): **`CXCL12->CXCR4`** $q=0.026$ (`8.1 um`), `CD86->CTLA4` $q=0.42$, `CD274->PDCD1` $q=0.77$ | `11.40 s` fit / `28.94 s` SVG / `82.59 s` CCC |

### C. Smooth-GRF & Displaced Multiplexed Tonsil CCC Null Calibration (`v0.6.0`)

Verified on 5-seed × 20-pair (`100` pairs/row) Matérn-3/2 smooth GRFs (`eps = 0.3`, auto-`K`) and all 12 real multiplexed human tonsil crops (`N=5,000, G=25`, `21` pairs/crop = `252` pairs/row):

| Null Regime | `discover_downstream_program=True` | `discover_downstream_program=False` |
| :--- | :---: | :---: |
| Smooth Matérn-3/2 GRF (`ℓ = 30`, `40×40, G=50`, 5×20 pairs, auto-$K$) | `12%` $p$ · `0%` $q$ (`0/5` `any(q)`) | `17%` $p$ · `0%` $q$ (`0/5` `any(q)`) |
| Smooth Matérn-3/2 GRF (`ℓ = 60`, `40×40, G=50`, 5×20 pairs, auto-$K$) | `16%` $p$ · `5%` $q$ (`3/5` `any(q)`) | `21%` $p$ · `5%` $q$ (`3/5` `any(q)`) |
| Smooth Matérn-3/2 GRF (`ℓ = 120`, `40×40, G=50`, 5×20 pairs, auto-$K$) | `19%` $p$ · `2%` $q$ (`1/5` `any(q)`) | `21%` $p$ · `4%` $q$ (`2/5` `any(q)`) |
| Smooth Matérn-3/2 GRF (`ℓ = 40 / 100`, `50×50, G=120`, 5×20 pairs, auto-$K$) | `31% / 33%` $p$ · `7% / 10%` $q$ (`2/5`, `5/5`) | `30% / 30%` $p$ · `8% / 11%` $q$ (`3/5`, `5/5`) |
| Displaced real tonsil crops — bijective (`12` FOVs × `21` pairs) | `11.9%` $p$ · `3/12` `any(q)` (`2.4%` $q$) | `6.3%` $p$ · **`0/12` `any(q)` (`0.0%` $q$)** |
| Shuffled + 20% local-copy tonsil crops (`12` FOVs × `21` pairs) | **`1.6%` $p$ · `0/12` `any(q)` (`0.0%` $q$)** | **`2.4%` $p$ · `0/12` `any(q)` (`0.0%` $q$)** |

### D. Flagship Production Scale & Canonical Upgrades (`v0.6.0` Measured Verification)

| Benchmark / Upgrade | `v0.6.0` Measured Result |
| :--- | :--- |
| **`1,000,000 × 5,000` sparse (`99M` nnz) `fit()` + 5-pair prior-free CCC (`ru_maxrss`)** | **`fit()`:** `15.6–18.5 GB` peak RSS (`ARI 0.9996`, exact `delaunay_dec_2d`); **5-pair CCC (`OOF=False`):** **`17.2 GB`** (`525 s`); **5-pair CCC (default `OOF=True`):** **`58.2 GB`** (`858 s`, constant in pair count via zero-copy BLAS FWL; `v0.5.1` analytical estimate `92–163 GB` fit / `~250 GB` dense CCC) |
| **Fixed-`G = 32` dense domain scaling (`v0.6.0` vs `v0.5.0` ref)** | `100k` CPU (`delaunay_dec_2d`): **`37.2 s`** (`ARI 0.9983`, was `56.9 s`); `100k` GPU (`delaunay_dec_2d`): **`5.4 s`** (`ARI 0.9982`, was `6.05 s`); `1M` GPU (`delaunay_dec_2d`): **`120.3 s`** (`ARI 0.9996`; `v0.5.0` `knn_fv` `5M`/`10M` reference: `243 s`/`480 s`, `11.3`/`15.2 GB` VRAM) |
| **CPU CCC speed (`N=60k, G=300, K=8`, marginal per pair)** | **`11.2 s / pair`** (**`9.0×` faster** than `v0.5.1`'s `100.4 s / pair`) |
| **Long-scale AMG-PCG (`300k` k-NN FV, CUDA, `1..128 h0`)** | `1 h0`: `0.18 s` (`9.0e-5`); `4 h0`: `0.18 s` (`9.1e-5`); `16 h0`: `1.77 s` (`4.8e-5`); `64 h0`: `0.72 s` (`8.8e-5`); `128 h0`: **`0.67 s` (`8.4e-5` residual, `0` warnings)** |
| **Low-UMI sub-cellular grids (uncapped dyadic CV)** | On `100×100, G=2,000` stripes (`0.5 / 1.5 / 3.0 UMI/bin`): CV extends to `32 / 16 / 32 h0`, fixed-`K=4` `ARI = 0.091 / 0.347 / 0.250` (`auto_K = 1`, see Limitations); on simpler `60×60, G=400` 4-stripe unit test (`2.5 UMI/bin`): `lam >= 8 h0`, `ARI > 0.65` |
| **Anisotropic 3D serial sections (MERFISH 73.7k & unit tests)** | **`serial_section_dec_3d`** (exact 3D `h0`, no 64-slice cap, isotropic 3D lattices untouched): MERFISH 12-slice agreement **`0.691`** (`+0.049` vs `v0.5.1` `0.642`) |
| **Multi-sample overlapping `(0, 0)` slides + `+5.0` donor shift** | `samples=` / `sample_key=`: **`0` cross-sample edges**, sample-centered **`ARI > 0.90`** |
| **Raw integer count auto-detector (`fit_anndata`)** | **`True`** on low-max Xenium-5K (`max=8`), Visium HD 2 μm (`max=2`), and MERSCOPE (`max=148`); **`False`** on `log1p` & binary `0/1` |
| **$N$-invariant gene weighting (`1%`-spatial gene across `4k..400k`)** | Relative weight of `1%`-spatial gene stays **`0.493`** at `N = 400k` (`0.671` at `4k`, `0.317` at `40k`) |
| **Self-extending auto-`K` (up to `K = 48` on 15k sketch)** | Exact **`K = 20` (`ARI = 1.0000`)** on 20-block grid; exact **`K = 1`** on shuffled null |
| **Full-tree `h0` & 2D Welch `NyquistGrid`** | `400k` 5×-heterogeneous `h0` seed spread **`1.006×`**; 2D Welch tiling preserves `dx = 0.50 h0` above `max_dim = 512` (see Limitations) |

---

## Architecture & Transparent Constant Audit (`v0.6.0`)

`SOLSTICE` exposes **zero tuning knobs** (no dataset-specific tuning or regime switches), while documenting all fixed mathematical and engineering constants openly (`k_pc = 6`, `k_ybuf = 32`, `top-15` OOF genes from a `<= 1,500` pool, `10th`-percentile ligand background, `M_pairs in [16, 48]`, `r_use in [6, 24]`, `tol = 1e-4` [`5e-4` above 500k], 2D Welch `tile_dim = 256` [up to `16` tiles, `>= 64` cells/tile] when 2D FOV exceeds `max_dim = 512`, 3D grid `max_dim = 96`):

| Component | Rule in SOLSTICE `v0.6.0` | Basis & Explicit Fixed Constants |
| :--- | :--- | :--- |
| Spatial complex (`operator="auto"`) | 2D Gabriel-pruned Delaunay (`delaunay_dec_2d`, $N \le 2\text{M}$); 3D tetrahedral Delaunay (`delaunay_dec_3d`, $N \le 60\text{k}$, `3×3` Gram flat-3D guard `1e-6`); anisotropic serial-section 3D prism DEC (`serial_section_dec_3d`, discrete planes with `>= 4` cells/plane and `median(dz) > 2.2 h0`, using exact 3D `h0` with no plane-count cap); multi-sample block-diagonal complex (`samples=`); ultra-large-$N$ float64-centered void-pruned $k$-NN FV (`k=8` 2D / `k=14` 3D) | Explicit scalability discretization; `void_cut = max(1.5*r_char, 2.2*h0)`, Gabriel `0.48`, cotangent clip `[0, 20]`, floor `0.05`, duplicate-edge floor `max(1e-3*h0, 1e-8)` |
| Solver & dyadic ladder | Pure-SciPy heavy-edge pairwise aggregation AMG-PCG (`max_coarse = 2000`, `omega = 2/3`, `maxiter = 300`, explicit convergence check & `RuntimeWarning` if `rel_res > 5*tol`; short-scale GPU Jacobi-PCG for `lam <= 4 h0` with automatic AMG fallback); full-tree `min(N, 100k)` `h0`, uncapped dyadic ladder `l_m = 2^m h0` up to `L_omega / 4` | Scale-robust $O(1)$ iterations from `1..128+ h0`; zero silent non-convergence |
| Gene spatial weighting | Column-chunked (`chunk_g = clip(2.5e7 // N, 32, 1024)` -> `<= 200 MB`/array below `~780k` cells, `~1.3 GB`/array at `5M`) sample-centered 1-hop analytic + streamed 48-probe 2-hop null moments + $N$-invariant biological effect-size floor `0.04 * r_q75` combined in quadrature with `sd0` + Wiener `sqrt(z^2/(z^2+4))` + `0.5 * med_sd` floor | Eliminates 7–11× sparse 2-hop fill-in OOM and prevents 1%-spatial gene saturation at `400k–5M` cells |
| Smoothing, partitioning & auto-$K$ | Self-stopping CV ladder (`[0.75..4] h0`, doubling while `R^2_cv` increases); `R^2_cv <= 0 -> K=1`; 2-sweep Charbonnier AT (`med + 4*(q75 - med)`, floor `1e-2`); full-cell chunked tied GMM EM (`25k` init sketch + `5` exact full-$N$ sweeps, random `25k` `tr_avg` subsample, kurtosis `36`, `<= 24` PCs); self-extending auto-$K$ (`+6` blocks up to `K = 48` on a `15k` sketch when tail gain `> 15%` of `K=1->2` jump, plateau elbow `< 5%`) | Extends spatial scale past `4 h0` on low-UMI grids and resolves `K > 12` atlases while keeping `K = 1` on pure spatial nulls |
| Causal CCC & REML+FFT variance | Matrix-free sparse transcriptome state (`N * G > 6.4e7`) + scale-streamed diffusion + zero-copy float32 BLAS FWL OOF; `{L, R}`-excluded `U_nbr` (`[8, 28]` MP clip) & Gram-downdated `Y_pc_el`; unified $C^1$ instrument ($w_{\text{het}} = r_{\text{res}}/(r_{\text{res}}+0.01)$, $w_1 \propto w_{\text{het}}^2$, $w_2 \propto (1-w_{\text{het}})^4$); **Shared-$\ell$ Harville (1974) Profile-REML** (`m <= 384` hybrid 2/3 global + 1/3 local subsample, 11 log-spaced scales `[0.5 h0, L_omega/2]`, unmasked OOF REML target) + **2× zero-padded FFT** (`max_dim = 256` 2D / `64` 3D) + **exact 1-hop DEC-graph PSD Conley**; continuous REML-buffered checkerboard OOF (`buf = 0.5 * h2 * max(0, ell - h0)`, margin `<= 0.18`, column-order-invariant across all `Y_pool` columns); separate `coloc_p_val` / `coloc_q_val` | Constant-in-pair-count OOF memory, `9.0×` faster CPU CCC, unmasked OOF REML calibration, zero OR-gate fusion |
| SVGs & AnnData I/O | `N`-adaptive `batch_genes = clip(1.6e8 // N, 16, 256)`, streamed probes, Kurtosis-Exact Satterthwaite + split-probe GKF (RIN + Bernstein count-aware focal bound) + Hermitian-deduplicated Whittle (`k_hi = min(0.45/h0, 0.90*k_nyq)`, 2D Welch-tiled above `512`, 3D coarsened above `96`); zero-`adata.copy()` CP10k+`log1p` with full-array integer count detector (`min >= 0, max >= 2`); opt-in `fill_missing_genes=False` | Caps 5M-cell SVG RAM, fixes Xenium-5K & Visium HD raw-count detection |

---

## Honest Limitations & Tradeoffs

- **Coarse multi-cell Visium spots (`55 um`):** Strictly cross-fitted spatial DiD keeps decoys well controlled (`0/20` Lymph Node, `1/20` Mouse Brain at FDR) but detects `0/8` Mouse Brain and `0/7` Lymph Node canonical pairs at FDR 5% (`CCL21->CCR7` $p=0.057, q=0.40$), reflecting the sub-spot identifiability ceiling when 5–15 sender and receiver cells coexist inside every 55 $\mu$m spot.
- **Single-cell real-tissue Xenium CCC (`167,780` cells, `n_domains=10`) & `v0.5.1 -> v0.6.0` CCC tradeoffs:** `v0.6.0` detects **`CXCL12->CXCR4` ($q=0.026$, `8.1 um`)** with `0/313` shuffled SVGs, while replacing 4-scale iterative graph Conley (`v0.5.1`) with the `9.0×`-faster Harville REML+FFT (`max_dim=256`, `dx ≈ 2.7 h0` on 167.8k) + 1-hop graph Conley increases false calls on the 20 standard real Xenium decoys from `0/20` (`v0.5.1`) to **`4/20` at $q<0.05$** (`med p=0.168` on / `0.250` off; `1/20` on shuffled, `med p=0.653`), and raises nominal $p<0.05$ rates on the 12 bijectively displaced tonsil crops (`2.8% -> 6.3%` with OOF off, though `0/12 any(q)`; `8.3% -> 11.9%` with OOF on, `3/12 any(q)`). On an earlier adversarial test of 18 neighboring-cell-type non-LIANA markers on real Xenium, `6/18` default / `3/18` off passed causal $q<0.05$ (`v0.5.1`).
- **Smooth-GRF calibration & OOF target discovery:** On 5-seed × 20-pair (`100` pairs/row) Matérn-3/2 smooth GRFs under auto-`K`, `v0.6.0` sharply reduces `discover_downstream_program=True` false calls relative to `v0.5.1` (`59–89%` $p<0.05$ in `v0.5.1` -> `12–19%` on `40×40, G=50` and `31–33%` on `50×50, G=120`; `0/5–5/5` `any(q)`), but remains anti-conservative compared to `v0.5.1` with `discover_downstream_program=False` (`9–13%` $p$, `0–1%` $q$ in `v0.5.1` -> `17–30%` $p$, `0–11%` $q$ in `v0.6.0`), and worsens under fixed `n_domains=2` (`50×50, G=120, ℓ=100`: `50%` $p$ / `28%` $q$ on, `37%` $p$ / `27%` $q$ off). On displaced real multiplexed tonsil crops, `discover_downstream_program=False` remains the more conservative setting (`0/12` `any(q)` off vs `3/12` on).
- **Extreme low-UMI sub-cellular bins (`0.5–3.0 UMI/bin`, `G = 2,000`):** Uncapping the dyadic CV ladder lets fixed-`K` fitting smooth past `4 h0` (`16–32 h0`, lifting `1.5 UMI/bin` `ARI_K4` to `0.347`), but automatic domain-count selection (`n_domains=None`) still returns `auto_K = 1` (`ARI = 0.0`) on `0.5–3.0 UMI/bin` when per-bin signal-to-noise is below `R^2_cv = 0`; pass an explicit `n_domains` on ultra-low-UMI sub-cellular grids.
- **2D Welch Whittle coverage & 3D coarsening:** Above `max_dim = 512` in 2D, Welch tiling averages at most 16 populated `256×256` windows (`~22%` cell coverage at 1M, `~6%` at 4M) and tests the averaged spectrum conservatively against `Exp(1)`, so periodic-SVG power does not grow with `N`; in 3D, grids above `max_dim = 96` coarsen `dx` rather than Welch-tiling.
- **Sparse-gene focal SVG power:** The exact Bernstein focal bound preserves `0/200` false calls on ultra-sparse `Poisson(0.05/0.003)` nulls and `0/313` on shuffled Xenium, but remains conservative on weak 1%->5% sparse hotspots (`1/50` fused at $p<0.05$ on a 265-cell disc out of 10,000 cells) because the worst-case $M_\infty$ denominator protects extreme `Poisson(0.003)` single-cell spikes.
- **Born receptor-depletion shadowing (`test_born_shadowing=True`):** Retained strictly as an optional experimental diagnostic.

---

## Citation

If you use SOLSTICE, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026). Licensed under the MIT License.
