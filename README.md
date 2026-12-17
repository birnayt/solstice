# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

`SOLSTICE` (`v0.5.1`) is a unified **zero-tuning** spatial transcriptomics framework built on a **native 2D and 3D Discrete Exterior Calculus (DEC)** spatial operator complex with **zero dataset-specific tuning knobs** and **zero multi-tier rescue switches**. It jointly solves:

1. **Multi-scale spatial domains and micro-niches (2D & 3D)** — combining exact analytic 1-hop null moments, smooth $C^1$ Wiener amplitude Empirical-Bayes gene shrinkage $w_g = \sqrt{z_+^2 / (z_+^2 + 4)}$ over all non-constant genes, cross-fitted CV optimal smoothing scale selection (whose exact zero point $R^2_{\text{cv}} \le 0$ returns $K=1$ on pure spatial shuffles with zero hallucinated domains), Spherical Charbonnier–Huber Ambrosio–Tortorelli ($BV \perp H^1$), one single continuous kurtosis-regularized Gaussian Mixture Model (ahead of every comparator on **6 of 7** annotated real-tissue benchmarks — all 5 Human DLPFC sections and Slide-seqV2 Hippocampus `0.234 / NMI 0.345` — and level with expression-only Scanpy on SeqFISH Mouse Embryo `0.401` vs `0.399`), sample-size-invariant per-cell log-likelihood Kneedle auto-$K$ over $K \in \{1, \dots, 12\}$ (`28/28` exact on synthetic `K=2..10`, `52/52` synthetic & `172/172` real-tissue coordinate shuffles returning `K=1`; on DLPFC: `151673` `K=7/7` [ARI `0.525`], `151507` `6/7` [`0.538`], `151669` `3/5` [`0.392`], `151674` `3/7` [`0.297`], `151675` `4/7` [`0.303`]), and exact zero-drift `transform()` supporting any $N_{\text{new}} \ge 1$ in 2D and 3D (`ARI 1.000` under $\times 1000$ scale + $37^\circ$ rotation; `ARI 0.930` on unseen $3\times$-density slides).
2. **Calibrated spatially variable gene (SVG) discovery (2D & 3D)** — unifying broad/mesoscale gradients (Kurtosis-Exact Satterthwaite), rare 0.1% focal micro-niche hotspots (upper-tail 90th-percentile split-probe Riemannian 2D/3D Expected-Euler-Characteristic / GKF, reducing dense-Gaussian null `p<0.001` tails nearly 3x from `0.37%` to `0.133%`), and anisotropic periodic/striated patterns (Window-Debiased 2D/3D `rfftn` Whittle Periodogram), achieving **`0/313` false calls on shuffled 167,780-cell Xenium counts** (`p<0.05` & `q<0.05`) and **`0/1,000` on ultra-sparse `Poisson(0.02)` nulls** in both 2D and 3D.
3. **Physics-informed, confounder-controlled causal cell–cell communication (CCC)** — combining **direct exact 3-fold spatial cross-fitted extracellular diffusion** (`0.0000` self-leakage), **one single smooth $C^1$ unified dual-channel causal instrument** $z^* = w_1 \hat{z}_{\text{DiD}} + w_2 \hat{z}_{\text{send}}$ weighted by noise-robust relative receptor heterogeneity $r_{\text{res}} = \operatorname{Var}(R_{\text{res}}) / \mathbb{E}[R_{\text{pos}}^2]$ ($w_{\text{het}} = r_{\text{res}} / (r_{\text{res}} + 0.01)$), **$\{L, R\}$-excluded collider-free neighborhood composition control (`U_nbr`) and exact Gram-downdated target PCs (`Y_pc`)** with FWL-style (GCV ridge) residualization on both `W_t_full` and `W_var`, **disjoint spatial checkerboard two-half sample-split OOF downstream program discovery**, and a **Multiscale Unit-Diagonal Guaranteed-PSD Conley + Clifford–Richardson–Hemon-style harmonic-mean spatial effective-df variance envelope** across `dec.lams[:4]` (`1..8 h0`) with Kish/Welch Student-$t$ calibration. Headline `p_val` / `q_val` strictly measure **causal downstream transduction** (never OR-gated with co-localization), while a separate Berkson-free sender–receiver spatial co-localization diagnostic is exposed honestly in `coloc_p_val` / `coloc_q_val`. On the standard decoy panels, `v0.5.1` achieves **`0/20` at FDR $q<0.05$ on BOTH real (`2/20` $p$, med `0.487`; `1/20` $p$, `0/20` $q$, med `0.726` without OOF) AND shuffled (`0/20` $p$ & $q$, med `0.497`) 167,780-cell Xenium** while detecting **`CXCL12->CXCR4` (`causal q = 0.010`, `9.4 um`)**, **`0/20` at FDR $q<0.05$ on all four targeted and prior-free Visium Mouse Brain and Human Lymph Node decoy sets**, and **`1/36` (`2.8%` pair $p<0.05$) on 36 bijectively displaced multiplexed tonsil crops (`discover_downstream_program=False`; `5/36` with OOF on) and `0/36`–`1/36` on shuffled+20%-copy crops** (see Honest Limitations for adversarial adjacent-cell-type marker pairs on real Xenium, where `6/18` default / `3/18` discovery-off pass causal $q<0.05$).

---

## Visual Overview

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

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; native 2D or 3D coords!
model.fit_anndata(
    adata,
    n_domains=None,                  # K=1..12 Kneedle auto-K (returns K=1 on spatial shuffles!)
    run_svgs=True,                   # kurtosis-exact broad + focal + periodic SVGs (2D & 3D)
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # disjoint checkerboard 2-half OOF downstream target discovery
)

# Zero-retrain, zero-drift projection onto an unseen slide (supports N_new >= 1; persists fit normalization!)
model.transform_anndata(adata_new_slide)
```

Outputs written into `adata`:
- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score
- `adata.obsm["X_solstice"]` & `adata.obsm["X_solstice_h1"]` — sharp $BV$ and continuous $H^1$ spatial embeddings
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — calibrated FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`)
- `adata.uns["solstice_ccc"]` — causal signaling table with physical `length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, separate sender–receiver spatial co-localization diagnostic `coloc_p_val` / `coloc_q_val` (never fused into `p_val`), and optional Born receptor-shadowing diagnostics

---

## Verified Benchmark Scorecard (`v0.5.1`)

Comparator note: `Scanpy` (textbook `normalize_total(1e4)` -> `log1p` -> `HVG(2000)` -> `PCA(50)` -> `Leiden`, unscaled and scaled), `Squidpy Moran's I`, and `LIANA CellPhoneDB` are run from the installed libraries; `Banksy-style`, `SPARK-X-style`, `CellChat-style`, and `COMMOT-style` are faithful in-house implementations of their published formulations. All single-run scores use `seed=0`. Note: Figure 1A displays the plotted `lambda=0.8` Banksy-style map (`0.33`) on DLPFC `151507`, whereas Table B and Figures 1B/3E report Banksy-style's best of `{0.2, 0.5, 0.8}` (`0.337`).

### A. Multi-Physics Synthetic Ground-Truth Stress Suite (`T1–T9`, including Native 3D)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE `v0.5.1` |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (`0.5/0.8`): ARI `0.143 / 0.136` | **ARI `0.951`**, **Border ARI `0.812`** (`1.00 s`) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density (zero signaling) | CellChat-style `18/24 (75%)` · COMMOT-style OT `24/24 (100%)` ($p<0.05$) | **`1/24 (4.2%)`** at $p<0.05$ · **`0/24 (0.0%)`** at FDR $q<0.05$ |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, heterogeneous & 100%-constitutive $R$, hypoxia null (named targets; prior-free AUROC) | Cluster methods fail hypoxia & range recovery | **Recall `6/6 (100%)`** (`varR 3/3`, `constR 3/3`), **Hypoxia FPR `0/6 (0%)`** (named targets, $p$ & $q$), **Prior-Free Target AUROC `0.998`**, mean error **`1.52-fold`** (log2 err `0.604`) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across $2.6\,h_0$ empty lumen void (zero arrival veto!) | Straight-line kernel: `23.6%` cross-lumen spillover | **`0.017%` spillover**, Geodesic $r = 0.9968$, True $p = 5.7\times 10^{-11}$, Cross-lumen decoy $p = 0.372$ |
| **T5: Zonation + Capillary + Junction** | Simultaneous continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI `0.999`**, **Zonation $R^2$ `0.992`**, **Capillary AUROC `1.000`** |
| **T6a: 0.1% Focal TLS (50,000 cells)** | 50-cell focal hotspot in 50,000 non-uniform-density cells (6 true, 54 null) | SPARK-X-style `0/6` · Squidpy Moran's I `6/6` | **`6/6 (100%)` recall**, **`0/54` false calls at $q<0.05$** (`1/54` at $p<0.05$, `3.61 s`) |
| **T6b: Nonlinear Hill ($n=4$) & Bistable** | Saturating Hill switch & zero-mean symmetric fate bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill $p = 1.2\times 10^{-13}$**, **Bistable $p = 3.4\times 10^{-18}$**, **Null FPR `0/6 (0.0%)`** ($p<0.05$ & $q<0.05$) |
| **T7: Invariance & `transform()`** | $\times 1000$ coordinate rescaling + $37^\circ$ rotation + unseen $3\times$-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI `1.000`** (`GT 0.961`), **Unseen $3\times$-density slide ARI `0.930`** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style `0/6` · Squidpy Moran's I `4/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`) |
| **T9: Native 3D Hollow-Cleft Organoid** (4,968 cells) | Native 3D tetrahedral DEC, 3D cavity no-flux, 3D $z$-layers, 3D focal SVGs & sparse nulls | 2D-projected tools cannot separate $z$-layers or block 3D cavities | **3D $z$-Layer ARI `1.000`**, **3D Cavity Spillover `0.004%`**, **3D Focal SVG `3/3`**, **3D Sparse Null `0/30`** (`0.84 s`) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

All external held-out datasets were originally held out from v0.1 development and reused across v0.2–v0.5.1 on the frozen default with zero dataset-specific switches. Across all 7 annotated real-tissue domain benchmarks, **`SOLSTICE v0.5.1` is ahead of every comparator on 6 of 7 and level on the 7th** (all 5 Human DLPFC sections, Slide-seqV2 Hippocampus `0.234`, and SeqFISH Embryo `0.401` vs `0.399`).

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE `v0.5.1` | Runtime (GPU) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC `151673` (Dev, $K=7$) | 3,611 | `0.220 / 0.229` | `0.304` (best of 0.2/0.5/0.8) | **ARI `0.525` / NMI `0.678`** | `6.01 s` |
| Human DLPFC `151674` (Dev, $K=7$) | 3,635 | `0.245 / 0.205` | `0.282` (best of 0.2/0.5/0.8) | **ARI `0.488` / NMI `0.612`** | `6.85 s` |
| Human DLPFC `151675` (Dev, $K=7$) | 3,566 | `0.205 / 0.215` | `0.332` (best of 0.2/0.5/0.8) | **ARI `0.582` / NMI `0.683`** | `5.25 s` |
| DLPFC Cross-Slide `transform()` (`151673 -> 151674 / 151675`) | 3,635 / 3,566 | — | — | **ARI `0.604 / 0.546` · NMI `0.721 / 0.663`** | `0.54 / 0.45 s` |
| MERFISH Hypothalamus (Dev, 12 slices) | 73,655 | — | — | All 12 slices fitted (`5.67 s`; uncoupled planar slices due to inter-slice Bregma gap); slice 5->6 `transform()` vs refit agreement **ARI `0.642` / NMI `0.730`** | `5.67 s` |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | `0.197` | `0.213` ($\lambda=0.5$) | **ARI `0.234` / NMI `0.345`** | `5.80 s` |
| Visium Mouse Brain Anterior (Dev, 32,285 genes; CCC on 1,500 HVGs) | 2,695 | — | — | Targeted decoys **`2/20` ($p$) / `0/20` ($q$)**; prior-free decoys **`2/20` ($p$) / `0/20` ($q$)**; canonical `0/8` at $q<0.05$ (`Ptn->Ptprz1` $p=0.150$, $q=0.67$; LIANA reference `43,894` pairs) | `5.94 s` |
| **Held-Out 1:** Human DLPFC `151507` (Donor 1, $K=7$) | 4,221 | `0.176 / 0.204` | `0.337` (best of 0.2/0.5/0.8) | **ARI `0.564` / NMI `0.688`** | `5.50 s` |
| **Held-Out 2:** Human DLPFC `151669` (Donor 2, $K=5$) | 3,636 | `0.204 / 0.205` | `0.281` (best of 0.2/0.5/0.8) | **ARI `0.375` / NMI `0.566`** | `5.37 s` |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, $K=15$) | 19,416 | `0.399` | `0.339` ($\lambda=0.5$) | **ARI `0.401` / NMI `0.548`** (`351/351` SVGs in `4.23 s`) | `2.59 s` |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes; CCC on 1,500 HVGs) | 4,035 | — | — | Targeted decoys **`1/20` ($p$) / `0/20` ($q$)**; prior-free decoys **`1/20` ($p$) / `0/20` ($q$)**; canonical `0/7` at $q<0.05$ (`CCL19->CCR7` $p=0.365$, $q=0.94$; LIANA reference `30,403` pairs) | `10.13 s` |
| **Held-Out 5:** 10x Xenium Human Breast Cancer Rep1 (313 genes, `n_domains=10`) | **167,780** | — | — | Fit `13.0 s` (`0.44 GB`); **SVGs: `311/313` real (`27.1 s`) vs `0/313` shuffled (`p` & `q`)**; **Shuffled CCC decoys (default `include_nonlinear=True`): `0/20` ($p$) / `0/20` ($q$, med $p=0.497$)**; **Real non-LR decoys: `2/20` ($p$) / `0/20` ($q$, med $p=0.487$; `1/20` $p$ / `0/20` $q$, med $p=0.726$ without OOF)**; Canonical prior-free causal CCC (`80.7 s`): **`CXCL12->CXCR4`** $q=0.010$ (`9.4 um`), `CD86->CTLA4` $q=0.70$, `CD274->PDCD1` $q=0.70$ | `13.0 s` fit / `27.1 s` SVG / `80.7 s` CCC |

### C. Multi-Trial CCC Null Calibration (Shuffled, Synthetic Smooth, & Displaced Real Multiplexed Tissue)

Verified across: (i) 5 independent 5,000-cell, 313-gene shuffled/synthetic nulls (`20` pairs/dataset = `100` pairs/row); (ii) 11 independent seeds × 40-pair synthetic smooth-field stress tests (`N=2,500, G=80`, `lam = 4 h0`, auto domains = `440` pairs/row); and (iii) all 12 real multiplexed human tonsil crops (`N=5,000, G=25`, 3 shuffles/crop = `36` datasets × `21` pairs = `756` pairs/row; single-shuffle 12-FOV check also matches `0/12`, `4/12`, `0/12`, `0/12`) under bijective toroidal marker displacement and shuffled + 20% local-neighbor copying:

| Null Regime | `discover_downstream_program=True` (`p<0.05` / `any(q<0.05)`) | `discover_downstream_program=False` (`p<0.05` / `any(q<0.05)`) |
| :--- | :---: | :---: |
| Pure Gaussian (`5k × 313g`, 5×20 pairs) | **`3.0%` / `0/5`** (`med p = 0.551`) | **`2.0%` / `0/5`** (`med p = 0.598`) |
| Heavy-tailed Lognormal (`5k × 313g`, 5×20 pairs) | **`8.0%` / `0/5`** (`med p = 0.556`) | **`4.0%` / `0/5`** (`med p = 0.580`) |
| Shuffled real Xenium (`5k × 313g`, 5×20 pairs) | **`7.0%` / `0/5`** (`med p = 0.620`) | **`4.0%` / `0/5`** (`med p = 0.600`) |
| Smooth `4 h0` + 50% white + positive baseline (`2.5k × 80g`, 11×40 pairs) | `32.7%` $p$ / `5/11` | **`3.0%` $p$ / `0/11`** |
| High-baseline smooth protein `0.8 + 0.08*sm + 0.035*white` (`2.5k × 80g`, 11×40 pairs) | `35.2%` $p$ / `4/11` | `14.3%` $p$ / `3/11` (`8.7%` $p$ / `0/6` at `n_domains=4`) |
| Zero-noise smooth `4 h0` fields (`2.5k × 80g`, 11×40 pairs) | `86.6%` $p$ / `11/11` | `7.5%` $p$ / `1/11` |
| Displaced real tonsil crops — bijective (12 FOVs × 3 shuffles = 36×21 pairs) | `6.6%` $p$ / `5/36` | **`2.8%` $p$ / `1/36`** |
| Shuffled + 20% local-copy tonsil crops (12 FOVs × 3 shuffles = 36×21 pairs) | **`2.1%` $p$ / `0/36`** | **`2.5%` $p$ / `1/36`** |

### D. Fixed-`G = 32` Multi-Million-Cell Domain Scaling (Pure CPU & Single H200 GPU)

All rows run `SOLSTICE.fit()` on a 4-quadrant synthetic tissue at fixed **`G = 32`** genes using the identical 5-scale CV ladder at every size (mixture model fitted on a `15,000`-cell subsample inside `DomainModel.fit()`). Pure CPU execution allocates `0.00 MB` on CUDA.

| Scale | Hardware | Spatial Operator Regime | Wall-Clock `fit()` | Peak GPU VRAM | Domain ARI |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 100,000 cells | Pure CPU (32 cores) | `delaunay_dec_2d` | `56.87 s` | `0.00 MB` | `0.9991` |
| 100,000 cells | 1x NVIDIA H200 | `delaunay_dec_2d` | `6.05 s` | `0.27 GB` | `0.9989` |
| 1,000,000 cells | 1x NVIDIA H200 | `scale_matched_knn_fv_2d` | `41.96 s` | `2.98 GB` | `0.9993` |
| 5,000,000 cells | 1x NVIDIA H200 | `scale_matched_knn_fv_2d` | `242.96 s` | `11.34 GB` | `0.9997` |
| **10,000,000 cells** | **1x NVIDIA H200** | `scale_matched_knn_fv_2d` | **`480.41 s`** | **`15.23 GB`** | **`0.9998`** |

---

## Architecture & Transparent Constant Audit (`v0.5.1`)

`SOLSTICE` exposes **zero tuning knobs** (no dataset-specific tuning or regime switches), while documenting key mathematical and engineering constants openly (additional fixed engineering bounds include `k_pc = 6`, `k_ybuf = 32`, `top-15` OOF genes from a `<= 1,500` pool, `10th`-percentile ligand background, `M_pairs in [16, 48]`, `r_use in [6, 24]`, `tol = 1e-4` [`5e-4` above 500k], and grid `max_dim = 512` 2D / `96` 3D):

| Component | Rule in SOLSTICE `v0.5.1` | Basis & Explicit Fixed Constants |
| :--- | :--- | :--- |
| Spatial complex (`operator="auto"`) | Explicit computational discretization: 2D Gabriel-pruned Delaunay (`delaunay_dec_2d`, $N \le 200\text{k}$); 3D tetrahedral Delaunay with clamped non-negative dihedral stiffness (`delaunay_dec_3d`, $N \le 60\text{k}$, rotation-invariant SVD flat-3D guard `s_val[2] <= 1e-6 * s_val[0]` with isometric 2D projection); large-$N$ symmetric, row-order-invariant continuum-Dirichlet scale-matched void-pruned $k$-NN FV (`k=8` 2D / `k=14` 3D) | Explicit scalability discretization (user-selectable via `operator="delaunay" \| "knn_fv"`); fixed `void_cut = max(1.5*r_char, 2.2*h0)`, Gabriel `0.48`, cotangent clip `[0, 20]`, floor `0.05` |
| Length unit & scale ladder | $h_0 = \text{median 1-NN}$ (8 stratified cell-anchored windows above 200k), $\ell_m = 2^m h_0$, $m = 0 \dots \text{clip}(\lfloor\log_2(L_\Omega / 4h_0)\rfloor, 2, 7)$ | Unit-invariant dyadic octave frame (base $2$); SVG uses first 4 octaves, CCC uses 1-hop + first 5 octaves |
| Gene spatial weighting | Exact analytic 1-hop null $\mu_0 = -1/(N-1)$, $\sigma_0 = \sqrt{\|G_0\|_F^2 + \operatorname{tr}(G_0^2)} / N$ + 64/24/8-probe 2-hop null (by $N$) + smooth $C^1$ Wiener amplitude shrinkage $w_g = \sqrt{z_+^2 / (z_+^2 + 4)}$ over all non-constant genes + soft variance floor `0.5 * med_sd` | Squared weights in $X_w^\top X_w$ equal exact Wiener variance shrinkage; exact sparse == dense parity (`< 1e-10`), zero gene-count cliff |
| Smoothing, partitioning & auto-$K$ | Single 5-point CV ladder `[0.75, 1.25, 2.0, 3.0, 4.0] * h0`; exact spatial-null criterion $R^2_{\text{cv}} \le 0 \implies K=1$; 2-sweep Charbonnier–Huber AT (`med + 4*(q75 - med)`, floor `1e-2`); ONE smooth $C^1$ kurtosis-regularized tied GMM ($\gamma = \bar{\kappa}_{4+}^2 / (\bar{\kappa}_{4+}^2 + 36)$, `<= 24` PCs, `15,000`-cell fit subsample); $N$-invariant per-cell log-likelihood Kneedle over $K \in [1, 12]$ (`<= 5,000`-cell Kneedle subsample) | Single continuous estimator across all kurtosis regimes; zero hallucinated domains on shuffled coordinates; resolves multi-layer real tissues without $K=2$ over-coarsening |
| Neighborhood composition & CCC | Dense integer domain-label encoding (`pd.Categorical`, float, negative `-1`); exact unit-variance MP bulk edge $\tau_{\text{MP}} = \sqrt{N} + \sqrt{G}$ bounded to `[8, 28]` with **$\{L, R\}$-excluded `U_nbr` and exact Gram-downdated target PCs `Y_pc_el`**; direct exact 3-fold cross-fitting; ONE smooth $C^1$ unified dual-channel causal instrument $z^* = w_1 \hat{z}_{\text{DiD}} + w_2 \hat{z}_{\text{send}}$ using $r_{\text{res}} = \operatorname{Var}(R_{\text{res}})/\mathbb{E}[R_{\text{pos}}^2]$ ($w_{\text{het}} = r_{\text{res}} / (r_{\text{res}} + 0.01)$, weights $w_1 \propto w_{\text{het}}^2$, $w_2 \propto (1 - w_{\text{het}})^4$); exact SVD for `G <= 40` (`k_ybuf = 32`); disjoint interleaved spatial checkerboard 2-half OOF (`s_tile = max(4*h0, L_omega/12)`); **FWL-style (GCV ridge) residualization** on `W_t_full` and `W_var`; **Multiscale Unit-Diagonal PSD Conley + Clifford–Richardson–Hemon-style harmonic-mean variance envelope** across `dec.lams[:4]` (`1..8 h0`) with Kish/Welch Student-$t$ calibration; separate Berkson-free sender–receiver spatial co-localization IUT (`coloc_p_val` / `coloc_q_val`, scales `< 8 h0`, background index `4` at `8 h0`, never fused into causal `p_val`) | Eliminates Pearl's `L -> U_nbr <- u_Y <-> Y` collider, `L`-attenuation leakage in `Y_pc`, `r1`-truncated Conley underestimation on smooth+white scores, and non-FWL bias on `W_var`; zero OR-gate fusion into causal `p_val` |
| SVG pillars & categories | Kurtosis-Exact Satterthwaite (`2 * tr2_eff = 2*tr(A^2) + kappa4*sum(A_ii^2)`), upper-tail 90th-percentile split-probe Riemannian 2D/3D GKF (`n_probes=96`), 2D/3D `rfftn` Whittle; geometric class by `argmin(p_global, p_focal, p_periodic)` | Calibrated in the asymptotic upper tail (`p=0.10`) with zero one-sided `max(1.0)` clamp and zero `0.1/0.35` cascade |
| AnnData normalization | Persisted from `fit_anndata()` to `transform_anndata()` (explicit `normalize=True/False` or one-time non-negative integer count detection `max > 30` at `fit_anndata`) | Guaranteed identical normalization across `fit` and `transform` |

---

## Honest Limitations & Tradeoffs

- **Coarse multi-cell Visium spots (`55 um` capture diameter):** Achieving `0/20` false calls (`q<0.05`) on BOTH targeted and prior-free decoys across Visium Mouse Brain and Human Lymph Node exposes a genuine statistical identifiability ceiling on coarse multi-cell Visium spots (`0/8` Mouse Brain and `0/7` Lymph Node canonical pairs at FDR 5%): when 5–15 sender and receiver cells coexist inside every 55 $\mu$m spot, strictly cross-fitted spatial DiD cannot separate within-spot paracrine signaling from shared spot composition without sub-spot deconvolution.
- **Real-tissue prior-free single-cell CCC (`167,780`-cell Xenium, `n_domains=10`):** On the standard 20 non-LR decoy pairs under default `include_nonlinear=True`, `v0.5.1` achieves **`0/20` at FDR $q<0.05$** on both shuffled (`0/20` $p$ & $q$, med `0.497`) and real tissue (`2/20` $p$, `0/20` $q$, med `0.487`; `1/20` $p$, `0/20` $q$, med `0.726` without OOF) while detecting **`CXCL12->CXCR4` ($q=0.010$, `9.4 um`)** purely via causal transduction; sparser contact-range `CD86->CTLA4` (`q=0.70`) is not detected in prior-free mode. However, on an adversarial panel of **18 marker pairs of neighboring cell types** (none a LIANA ligand–receptor pair) tested alongside `CXCL12->CXCR4`, **`6/18`** pass causal $q<0.05$ by default (`LUM->PTPRC` $q=9\times 10^{-6}$, `POSTN->CD4` $1.5\times 10^{-5}$, `ACTA2->PECAM1` $1.5\times 10^{-5}$, `VWF->ACTA2` $2.4\times 10^{-5}$, `CD68->CD3E` $0.009$, `LUM->CD68` $0.013$, ranking `CXCL12->CXCR4` $q=0.011$ sixth of 19) and **`3/18`** pass with `discover_downstream_program=False` ($q=0.018$; `CXCL12->CXCR4` $q=0.030$). The separate `coloc_p_val` / `coloc_q_val` column tests cross-cell spatial sender–receiver adjacency (necessary for paracrine signaling, not evidence of causal transduction) and fires on adjacent non-LR cell-type markers (`PECAM1->CD3E` `coloc_p=4.2e-5` vs causal `p=0.50` default / `0.68` off), which is why it is never fused into causal `p_val` / `q_val`.
- **Null-calibration & power nuances:**
  - *Smooth spatial nulls & OOF target discovery:* Across 11 independent seeds × 40-pair smooth `4 h0` synthetic nulls with `discover_downstream_program=False`, smooth+50%-white stays calibrated (`3.0%` $p<0.05$, `0/11` datasets with any $q<0.05$), zero-noise smooth is mildly anti-conservative (`7.5%` $p<0.05$, `1/11` any-$q$), and high-baseline smooth protein (`0.8 + 0.08*sm + 0.035*white`) shows residual mixed-weight (`w_het ~ 0.3–0.5`) inflation (`14.3%` $p<0.05$, `3/11` any-$q$; `8.7%` $p$ / `0/6` at `n_domains=4`) that worsens on very long-range fields (`N=5,041`, 3 seeds × 40 pairs: `0/120` at `2 h0`, `23/120` $p$ and `2/3` datasets with any-$q$ at `8 h0`, `62/120` $p$ and `52/120` $q<0.05$ at `16 h0`; independent of the 4-scale Conley cap). On 36 real bijectively displaced multiplexed tonsil crops (12 FOVs × 3 shuffles), `discover_downstream_program=False` is well calibrated (`2.8%` pair $p<0.05$, `1/36` any-$q$; shuffled+local-copy `2.5%` $p$, `1/36` any-$q$). With `discover_downstream_program=True`, smooth spatial autocorrelation across checkerboard tile borders inflates synthetic smooth nulls (`32.7%` / `5/11` smooth+50%-white, `35.2%` / `4/11` high-baseline protein, `86.6%` / `11/11` zero-noise) and raises displaced tonsil crops to `6.6%` $p$ / `5/36` any-$q$ (shuffled+local-copy remains `2.1%` $p$ / `0/36`); pass `discover_downstream_program=False` or named `targets` when testing strongly smooth spatially autocorrelated panels. (Earlier half-split OOF null statistics — `sd(z)=1.005`, `4.8%` across `100,800` half-tests, `3.5%` across 200 shuffled nulls — were measured on `v0.5.0` under spatially independent nulls.)
  - *Untargeted `T3` & constitutive-receptor crossover:* On `T3`, `6/6` recall (constitutive-receptor $q = 0.045, 0.016, 0.045$) and `0/6` hypoxia FPR hold in named-target mode (`prior_free=False`); in untargeted prior-free mode, `T3` recovers `1/6` true pairs at $q<0.05$ (`v0.5.0`: `4/6`) with `4/6` hypoxia at $p<0.05$ and `0/6` at $q<0.05$ (`v0.5.0`: `4/6` at $q<0.05$). On synthetic constitutive receptors `R = 2.4 + sigma * z` (`N = 1,600`, named target), Channel 2 recovers the true signal across `sigma = 0..0.1` (`p <= 1.1e-9`), dipping at the crossover `sigma = 0.3` (`w_het = 0.60`, `p = 0.37`) and `sigma = 1.0` (`p = 0.011`); in prior-free mode (`N = 2,500`, 6 downstream genes), `p <= 7.1e-10` for `sigma <= 0.15` and `1e-3` at `0.2`, with a crossover gap at `sigma = 0.3–0.7` (`p = 0.71, 0.76, 0.31`, inherited from `v0.5.0`'s `0.84, 0.88, 0.80`) before recovering at `sigma = 1.0` (`p = 0.013`) and `sigma = 2.0` (`p = 1e-9`).
  - *Dense Gaussian SVG upper tail:* Upper-tail 90th-percentile GKF calibration holds dense pure-Gaussian SVG tail rates to `0.133%` at `p<0.001` (`2/6` false BH calls across 1,000-gene pure-null replicates), while sparse `Poisson(0.02)` (`0/1,000`) and shuffled Xenium (`0/313`) remain `0`.
- **Born receptor-depletion shadowing (`test_born_shadowing=True`):** Retained strictly as an optional experimental diagnostic (not statistically significant on sparse mRNA).

---

## Citation

If you use SOLSTICE, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026). Licensed under the MIT License.
