# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf)

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

`SOLSTICE` (`v0.3.0`) is a unified spatial transcriptomics framework built on a **native 2D and 3D Discrete Exterior Calculus (DEC)** spatial operator complex. It jointly solves:

1. **Multi-scale spatial domains and micro-niches (2D & 3D)** — combining Exact-Null James–Stein Empirical-Bayes gene shrinkage, Cross-Fitted CV optimal smoothing scale selection, Spherical Charbonnier–Huber Ambrosio–Tortorelli ($BV \perp H^1$), and sample-size-invariant Silhouette auto-$K$ (`n_domains=None`), with exact zero-drift out-of-sample `transform()` onto unseen slides (`ARI 0.9995` under $\times 1000$ scale + $37^\circ$ rotation; `ARI 0.923` on unseen $3\times$-density slides).
2. **Calibrated spatially variable gene (SVG) discovery (2D & 3D)** — unifying broad/mesoscale gradients (Kurtosis-Exact Satterthwaite), rare 0.1% focal micro-niche hotspots (Split-Probe Riemannian 2D/3D Expected-Euler-Characteristic / GKF), and anisotropic periodic/striated patterns (Window-Debiased 2D/3D `rfftn` Whittle Periodogram), achieving **`0/313` false calls on shuffled 167,780-cell Xenium counts** and **`0/1,000` on ultra-sparse `Poisson(0.02)` nulls**.
3. **Physics-informed, confounder-controlled causal cell–cell communication (CCC)** — combining **2-fold spatial cross-fitted extracellular diffusion** (exact zero self-leakage), data-driven Marchenko–Pastur rank neighborhood cell-type composition control, symmetric centered Hill + Winsorized bistable switches (reducing shuffled 167.8k Xenium calls from `5/20` to `1/20` at $q<0.05$, `2/20` at $p<0.05$, median $p=0.71$ under default `include_nonlinear=True`), and **2-fold out-of-fold transcriptome-wide downstream target discovery** (`T_oof`).

---

## Visual Overview

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME
![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs
![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling (100k CPU to 10M GPU) & Blind Generalization
![SOLSTICE Multi-Million-Cell Scaling and Blind Generalization](figures/fig3_scaling_and_invariance.png)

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
    prior_free=True,                 # 2-fold out-of-fold downstream target discovery (no prior DB)
)

# Zero-retrain, zero-drift out-of-sample projection onto an unseen slide
model.transform_anndata(adata_new_slide)
```

Outputs written into `adata`:
- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score
- `adata.obsm["X_solstice"]` & `adata.obsm["X_solstice_h1"]` — sharp $BV$ and continuous $H^1$ spatial embeddings
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — calibrated FDR and geometric class (`domain_gradient`, `focal_hotspot`, `periodic_striated`, `boundary_jump`)
- `adata.uns["solstice_ccc"]` — causal signaling table with physical `length_scale`, `length_scale_h0`, `signaling_mode`, `p_val`, `q_val`, and optional Born receptor-shadowing diagnostics

---

## Verified Benchmark Scorecard (`v0.3.0`)

Comparator note: `Scanpy` (textbook `normalize_total(1e4)` -> `log1p` -> `HVG(2000)` -> `PCA(50)` -> `Leiden`, unscaled and scaled), `Squidpy Moran's I`, and `LIANA CellPhoneDB` are run from the installed libraries; `Banksy-style`, `SPARK-X-style`, `CellChat-style`, and `COMMOT-style` are faithful in-house implementations of their published formulations. All single-run scores use `seed=0`.

### A. Multi-Physics Synthetic Ground-Truth Stress Suite (`T1–T9`, including Native 3D)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE `v0.3.0` |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (`0.5/0.8`): ARI `0.143 / 0.136` | **ARI `0.951`**, **Border ARI `0.811`** (`1.71 s`) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density (zero signaling) | CellChat-style `18/24 (75%)` · COMMOT-style OT `24/24 (100%)` ($p<0.05$) | **`2/24 (8.3%)`** at $p<0.05$ · **`0/24 (0.0%)`** at FDR $q<0.05$ |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, heterogeneous & 100%-constitutive $R$, hypoxia null | Cluster methods fail hypoxia & range recovery | **Recall `6/6 (100%)`** (`varR 3/3`, `constR 3/3`), **Hypoxia FPR `0/6 (0%)`** ($q<0.05$; `1/6` at $p<0.05$), **Prior-Free Target AUROC `0.984`**, mean error `1.75-fold` (log2 err `0.81`) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across $2.6\,h_0$ empty lumen void | Straight-line kernel: `23.6%` cross-lumen spillover | **`0.017%` spillover**, Geodesic $r = 0.9968$, True $p = 5.1\times 10^{-41}$, Cross-lumen decoy $p = 0.996$ |
| **T5: Zonation + Capillary + Junction** | Simultaneous continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI `0.999`**, **Zonation $R^2$ `0.991`**, **Capillary AUROC `1.000`** |
| **T6a: 0.1% Focal TLS (50,000 cells)** | 50-cell focal hotspot in 50,000 non-uniform-density cells (6 true, 54 null) | SPARK-X-style `0/6` · Squidpy Moran's I `6/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`, `3.06 s` H100) |
| **T6b: Nonlinear Hill ($n=4$) & Bistable** | Saturating Hill switch & zero-mean symmetric fate bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill $p = 2.2\times 10^{-31}$**, **Bistable $p = 1.7\times 10^{-41}$**, **Null FPR `0/6 (0.0%)`** at $q<0.05$ (`1/6` at $p<0.05$) |
| **T7: Invariance & `transform()`** | $\times 1000$ coordinate rescaling + $37^\circ$ rotation + unseen $3\times$-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI `0.9995`** (`GT 0.963`), **Unseen $3\times$-density slide ARI `0.923`** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style `0/6` · Squidpy Moran's I `4/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`) |
| **T9: Native 3D Hollow-Cleft Organoid** (4,968 cells) | Native 3D tetrahedral DEC, 3D cavity no-flux, 3D $z$-layers, 3D focal SVGs & sparse nulls | 2D-projected tools cannot separate $z$-layers or block 3D cavities | **3D $z$-Layer ARI `1.000`**, **3D Cavity Spillover `0.004%`**, **3D Focal SVG `3/3`**, **3D Sparse Null `0/30`** (`0.98 s`) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

All external held-out datasets were originally held out from v0.1 development and reused across v0.2/v0.3 on the frozen default with zero dataset-specific switches; Xenium signaling calibration was an explicit v0.3.0 development target. Across 7 annotated real-tissue domain benchmarks, **`SOLSTICE v0.3.0` is ahead of the best comparator on 6 of 7** (all 5 Human DLPFC sections + Held-Out SeqFISH Mouse Embryo) and trails on 1 (Slide-seqV2).

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE `v0.3.0` | Runtime (H100) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC `151673` (Dev, $K=7$) | 3,611 | `0.220 / 0.229` | `0.304` (best of 0.2/0.5/0.8) | **ARI `0.509` / NMI `0.669`** | `3.94 s` |
| Human DLPFC `151674` (Dev, $K=7$) | 3,635 | `0.245 / 0.205` | `0.282` (best of 0.2/0.5/0.8) | **ARI `0.408` / NMI `0.521`** | `4.21 s` |
| Human DLPFC `151675` (Dev, $K=7$) | 3,566 | `0.205 / 0.215` | `0.332` (best of 0.2/0.5/0.8) | **ARI `0.508` / NMI `0.635`** | `3.39 s` |
| DLPFC Cross-Slide `transform()` (`151673 -> 151674 / 151675`) | 3,635 / 3,566 | — | — | **ARI `0.620 / 0.555` · NMI `0.738 / 0.674`** | `0.42 / 0.35 s` |
| MERFISH Hypothalamus (Dev, 12 slices) | 73,655 | — | — | All 12 slices fitted (`5.81 s`; uncoupled planar slices due to inter-slice Bregma gap); slice 5->6 `transform()` vs refit agreement **ARI `0.536` / NMI `0.680`** | `5.81 s` |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | `0.197` | **`0.213`** ($\lambda=0.5$) | `0.187` / NMI `0.279` | `6.34 s` |
| Visium Mouse Brain Anterior (Dev, 32,285 genes; CCC on 1,500 HVGs) | 2,695 | — | — | Targeted decoys `2/20` ($p$ & $q$); prior-free decoys **`1/20` ($p$) / `0/20` ($q$)**; canonical detected **`1/8`** (`Bdnf->Ntrk2` $q=1.6\times 10^{-3}$; LIANA CPDB reference `43,894` pairs) | `3.87 s` |
| **Held-Out 1:** Human DLPFC `151507` (Donor 1, $K=7$) | 4,221 | `0.176 / 0.204` | `0.337` (best of 0.2/0.5/0.8) | **ARI `0.559` / NMI `0.687`** | `3.84 s` |
| **Held-Out 2:** Human DLPFC `151669` (Donor 2, $K=5$) | 3,636 | `0.204 / 0.205` | `0.281` (best of 0.2/0.5/0.8) | **ARI `0.330` / NMI `0.563`** | `3.41 s` |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, $K=15$) | 19,416 | `0.399` | `0.339` ($\lambda=0.5$) | **ARI `0.407` / NMI `0.551`** (`351/351` SVGs in `3.44 s`) | `3.43 s` |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes; CCC on 1,500 HVGs) | 4,035 | — | — | Targeted decoys **`1/20` ($p$) / `0/20` ($q$)**; prior-free decoys `4/20` ($p$) / `1/20` ($q$); canonical `CXCL12->CXCR4` $p=0.025$ (`0/7` at $q<0.05$; LIANA reference `30,403` pairs) | `5.54 s` |
| **Held-Out 5:** 10x Xenium Human Breast Cancer Rep1 (313 genes) | **167,780** | — | — | Fit `13.2 s` (`0.44 GB`); **SVGs: `310/313` real (`19.0 s`) vs `0/313` shuffled (`p` & `q`)**; **Shuffled CCC decoys (default `include_nonlinear=True`): `2/20` ($p$) / `1/20` (`5.0%` at $q<0.05$, med $p=0.71$)**; Canonical prior-free CCC (`32.6 s`): **`CXCL12->CXCR4`** $q=3.0\times 10^{-7}$, **`CD86->CTLA4`** $q=8.4\times 10^{-3}$ (`12.1 um` contact), `CD274->PDCD1` $q=0.67$ (real decoys `9/20` at $q<0.05$, med $p=0.031$; see Limitations) | `13.2 s` fit / `19.0 s` SVG / `32.6 s` CCC |

### C. Fixed-`G = 32` Multi-Million-Cell Domain Scaling (Pure CPU & Single H100 GPU)

All rows run `SOLSTICE.fit()` on a 4-quadrant synthetic tissue at fixed **`G = 32`** genes (mixture model fitted on a `15,000`-cell subsample inside `DomainModel.fit()`). Pure CPU execution allocates `0.00 MB` on CUDA.

| Scale | Hardware | Spatial Operator Regime | Wall-Clock `fit()` | Peak GPU VRAM | Domain ARI |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 100,000 cells | Pure CPU (32 cores) | `delaunay_dec_2d` | `44.79 s` | `0.00 MB` | `0.9990` |
| 100,000 cells | 1x NVIDIA H100 | `delaunay_dec_2d` | `5.00 s` | `0.27 GB` | `0.9985` |
| 1,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv_2d` | `27.18 s` | `2.73 GB` | `0.9992` |
| 5,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv_2d` | `132.40 s` | `10.05 GB` | `0.9997` |
| **10,000,000 cells** | **1x NVIDIA H100** | `scale_matched_knn_fv_2d` | **`291.98 s`** | **`12.65 GB`** | **`0.9998`** |

---

## Operator Design & Constant Audit (`v0.3.0`)

`v0.3.0` removes ~10 former heuristic constants (fixed spatial-coherence cutoffs `0.20/0.15/0.05/2.5*se0/30`, empirical scale formula `1.45/sqrt(max(lag1, 0.08))`, discontinuous `kme_w < 0.25` regime branch, and hardcoded `k_z = 8` neighborhood PC cap), replacing them with exact operator-null, cross-validation, and Marchenko–Pastur derivations:

| Component | Rule in SOLSTICE `v0.3.0` | Basis & Explicit Bounds |
| :--- | :--- | :--- |
| Spatial complex (2D & 3D) | 2D ($N \le 200\text{k}$): Gabriel-pruned Delaunay (`delaunay_dec_2d`); 3D ($N \le 60\text{k}$): Gabriel-pruned Delaunay tetrahedralization with 3D FEM dihedral stiffness (`delaunay_dec_3d`); Large-$N$: symmetric, row-order-invariant, $d$-D continuum-Dirichlet scale-matched void-pruned $k$-NN FV ($k=8$ in 2D, $k=14$ in 3D) | Exact topological complex up to 200k (2D) / 60k (3D); continuum identity $(1/d)\sum_e \star_{1,e}\|e\|^2 = \text{Vol}_d(\Omega)$ matches diffusion radius within ~10–13% across the 200k boundary |
| Length unit & scale ladder | $h_0 = \text{median 1-NN}$ (8 stratified cell-anchored windows above 200k), $\ell_m = 2^m h_0$, $m = 0 \dots \text{clip}(\lfloor\log_2(L_\Omega / 4h_0)\rfloor, 2, 7)$ | Unit-invariant dyadic octave frame (base $2$); SVG uses first 4 octaves, CCC uses contact + first 5 octaves |
| Gene spatial weighting | Exact-Null James–Stein Empirical-Bayes shrinkage $w_g^{\text{EB}} = \sqrt{\max(0, 1 - 4/\max(z_{0,g}, z_{2,g})^2)}$ calibrated from Gaussian operator probes + soft variance floor `0.5 * med_sd` | Zero-threshold operator null (exact sparse == dense parity `< 1e-10`) |
| Smoothing scale $\ell^*$ | Out-of-fold Cross-Fitted CV optimal scale $\ell^*_{\text{cv}} = \arg\max_\ell R^2_{\text{cv}}(\ell)$ over geometric ladder $\{0.75, 1.25, 2.0, 3.0, 4.0\}\,h_0$ (`{1, 2, 4}` for $N > 500\text{k}$) | Pure data-driven spatial prediction risk |
| Representation & auto-$K$ | Continuous unified spherical lift $[U_{\text{AT}}, \rho_{\text{lag1}}^2 Z_{\text{sph}}]$ (no hard `kme_w` branch); dimensionless Euclidean Silhouette maximization over $K \in [2, 12]$ on $\le 3{,}000$ subsample | Sample-size invariant across 6k–100k cells |
| Neighborhood composition rank | Gavish–Donoho / Marchenko–Pastur signal rank $r^*_{\text{MP}}$ bounded to `[8, 24]` | Empirical Gavish–Donoho threshold on top-32 spectrum |
| SVG & CCC null calibration | Kurtosis-Exact Satterthwaite, Split-Probe Riemannian 2D/3D GKF, 2D/3D `rfftn` Whittle, 2-fold spatial cross-fitting, symmetric centered Hill + Winsorized (`9.0`) bistable switch, 2-fold OOF downstream target discovery (`top-15` genes, `|r|<0.30`), PSD Conley sandwich, Liu–Xie ACAT + BH FDR | Exact asymptotic & cross-fitting invariants (qualitative display cutoffs `1.5`/`6.5 h0` for `signaling_mode` and `0.1`/`0.35` for SVG categories do not affect inference) |

---

## Honest Limitations & Tradeoffs

- **Real-tissue prior-free single-cell CCC sub-niche co-variation:** `v0.3.0` reduces **shuffled** 167,780-cell Xenium calls under the default `include_nonlinear=True` from `5/20` to `1/20` at $q<0.05$ (`2/20` at $p<0.05$, median $p=0.71$ on the 20-pair shuffle), cuts real-Xenium 20-pair non-LR decoys from `12/20` (median $p=0.003$) to `9/20` (median $p=0.031$), and recovers both `CXCL12->CXCR4` ($q=3.0\times 10^{-7}$) and contact-range `CD86->CTLA4` ($q=8.4\times 10^{-3}$, `12.1 um`). However, on real un-shuffled Xenium, `9/20` non-LR pairs still reach $q<0.05$ in prior-free mode because fine-grained micro-environmental cell-state variation can correlate with non-secreted marker genes beyond 10 macro-domains and MP-rank neighborhood PCs; for strictest specificity on real single-cell slides, targeted pathway testing (`targets=[...]`) or `include_nonlinear=False` is recommended.
- **Coarse multi-cell Visium spot resolution:** Out-of-fold downstream discovery (`T_oof`) improves Mouse Brain canonical signaling from `0/8` to `1/8` at FDR 5% (`Bdnf->Ntrk2` $q=1.6\times 10^{-3}$) while keeping prior-free decoys at `0/20` ($q<0.05$) and Lymph Node targeted decoys at `0/20` ($q<0.05$, `CXCL12->CXCR4` $p=0.025$, `0/7` at $q<0.05$). Most short-range signaling inside 55 $\mu$m multi-cell Visium spots remains masked by within-spot sender/receiver co-occupancy.
- **Bead-mixed hippocampal deconvolution (`Slide-seqV2`):** `v0.3.0` improves Slide-seqV2 anatomical ribbon agreement from `0.162 / NMI 0.221` to `0.187 / NMI 0.279`, still slightly trailing Banksy-style (`0.213`) and Scanpy (`0.197`) on bead labels that mix scattered glia with thin ribbons.
- **Born receptor-depletion shadowing (`test_born_shadowing=True`):** Retained strictly as an optional experimental diagnostic (`p=0.213` clean in `v0.3.0`, `p=1.0` at 50% mRNA dropout).

---

## Citation

If you use SOLSTICE, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026). Licensed under the MIT License.
