# SOLSTICE

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

`SOLSTICE` (`v0.2.0`) is a unified spatial transcriptomics framework built on a Discrete Exterior Calculus (DEC) spatial operator complex. It jointly solves:

1. **Multi-scale spatial domains and micro-niches** — handling sharp anatomical boundaries, smooth continuous zonation gradients, salt-and-pepper intermingled single-cell mosaics, and 1-cell-wide filaments, with automatic sample-size-invariant Silhouette domain-count selection (`n_domains=None`) and exact zero-drift out-of-sample `transform()` onto unseen slides.
2. **Calibrated spatially variable gene (SVG) discovery** — unifying broad/mesoscale gradients (Kurtosis-Exact Satterthwaite quadratic test), rare 0.1% focal micro-niche hotspots (Split-Probe Riemannian 2D Expected-Euler-Characteristic / GKF), and anisotropic periodic/striated patterns (Window-Debiased Whittle Periodogram), maintaining **0/313 false calls on shuffled 167,780-cell Xenium counts** and **0/1,000 on ultra-sparse `Poisson(0.02)` nulls**.
3. **Physics-informed causal cell–cell communication (CCC)** — modeling screened-Poisson physical diffusion via **2-fold spatial cross-fitted extracellular fields** (exact zero self-leakage and zero neighbor-overlap bias) across unit-invariant dyadic scales, verifying intracellular downstream response (prior-guided or prior-free) with a Guaranteed-PSD $O(N)$ Conley residual sandwich.

---

## Visual Overview

### 1. Multi-Scale Spatial Domains, Non-Convex Geometry & 167,780-Cell Single-Cell Cancer TME
![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](https://raw.githubusercontent.com/openevidence/solstice/main/figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs
![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](https://raw.githubusercontent.com/openevidence/solstice/main/figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling (100k CPU to 10M GPU) & Blind Generalization
![SOLSTICE Multi-Million-Cell Scaling and Blind Generalization](https://raw.githubusercontent.com/openevidence/solstice/main/figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install -e ".[anndata]"          # pure CPU (no PyTorch required)
pip install -e ".[anndata,cuda]"     # with PyTorch CUDA GPU acceleration
```

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU
model.fit_anndata(
    adata,
    n_domains=7,                     # omit (None) for Silhouette auto-K
    run_svgs=True,                   # kurtosis-exact broad + focal + periodic SVGs
    lr_pairs=[("CXCL12", "CXCR4")],
    prior_free=True,                 # discovers downstream response genes without a prior DB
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

## Verified Benchmark Scorecard (`v0.2.0`)

Comparator note: `Scanpy` (textbook `normalize_total(1e4)` -> `log1p` -> `HVG(2000)` -> `PCA(50)` -> `Leiden`, unscaled and scaled), `Squidpy Moran's I`, and `LIANA CellPhoneDB` are run from the installed libraries; `Banksy-style`, `SPARK-X-style`, `CellChat-style`, and `COMMOT-style` are faithful in-house implementations of their published formulations. All single-run scores use `seed=0`.

### A. Multi-Physics Synthetic Ground-Truth Stress Suite (T1–T8)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE `v0.2.0` |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (`0.5/0.8`): ARI `0.143 / 0.136` | **ARI `0.761`** (T7 seed `0.844`), Border ARI `0.509` (`1.40 s`) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density (zero signaling) | CellChat-style `18/24 (75%)` · COMMOT-style OT `24/24 (100%)` ($p<0.05$) | **`2/24 (8.3%)`** at $p<0.05$ · **`0/24 (0.0%)`** at FDR $q<0.05$ |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, heterogeneous & 100%-constitutive $R$, hypoxia null | Cluster methods fail hypoxia & range recovery | **Recall `6/6 (100%)`** (`varR 3/3`, `constR 3/3`), **Hypoxia FPR `0/6 (0%)`** ($p$ & $q$), **Prior-Free Target AUROC `0.987`**, mean error `1.8-fold` (log2 err `0.85`) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across $2.6\,h_0$ empty lumen void | Straight-line kernel: `23.6%` cross-lumen spillover | **`0.017%` spillover**, Geodesic $r = 0.9968$, True $p = 3.3\times 10^{-41}$, Cross-lumen decoy $p = 0.052$ |
| **T5: Zonation + Capillary + Junction** | Simultaneous continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI `0.999`**, **Zonation $R^2$ `0.992`**, **Capillary AUROC `0.988`** |
| **T6a: 0.1% Focal TLS (50,000 cells)** | 50-cell focal hotspot in 50,000 non-uniform-density cells (6 true, 54 null) | SPARK-X-style `0/6` · Squidpy Moran's I `6/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`, `4.74 s` H100) |
| **T6b: Nonlinear Hill ($n=4$) & Bistable** | Saturating Hill switch & zero-mean symmetric fate bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill $p = 5.3\times 10^{-27}$**, **Bistable $p = 1.0\times 10^{-36}$**, **Null FPR `0/6 (0.0%)`** ($p$ & $q$) |
| **T7: Invariance & `transform()`** | $\times 1000$ coordinate rescaling + $37^\circ$ rotation + unseen $3\times$-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI `0.9965`**, Unseen $3\times$-density slide ARI `0.641` |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style `0/6` · Squidpy Moran's I `4/6` | **`6/6 (100%)` recall**, **`0/54` false calls** (`p<0.05` & `q<0.05`) |
| **T8b: Receptor Shadowing (Optional)** | First-Order Born diagnostic via `test_born_shadowing=True` | — | Clean protein `t=+1.35 (p=0.089)`; 50% mRNA dropout `p=1.0` (experimental diagnostic; see Limitations) |

### B. Real Public Benchmarks (Development & 5 Strictly Blind Held-Out Datasets)

All blind held-out datasets were evaluated on the frozen default with zero dataset-specific switches. Across 7 annotated real-tissue domain benchmarks, SOLSTICE is ahead of the best comparator on 4, level on 1, and behind on 2.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE `v0.2.0` | Runtime (H100) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC `151673` (Dev, $K=7$) | 3,611 | `0.220 / 0.229` | `0.304` (best of 0.2/0.5/0.8) | **ARI `0.471` / NMI `0.648`** | `4.43 s` |
| Human DLPFC `151674` (Dev, $K=7$) | 3,635 | `0.245 / 0.205` | `0.282` (best of 0.2/0.5/0.8) | **ARI `0.409` / NMI `0.538`** | `4.63 s` |
| Human DLPFC `151675` (Dev, $K=7$) | 3,566 | `0.205 / 0.215` | `0.332` (best of 0.2/0.5/0.8) | **ARI `0.381` / NMI `0.524`** | `3.79 s` |
| DLPFC Cross-Slide `transform()` (`151673 -> 151674 / 151675`) | 3,635 / 3,566 | — | — | **ARI `0.542 / 0.563` · NMI `0.687 / 0.690`** | `0.49 / 0.40 s` |
| MERFISH Hypothalamus (Dev, 12 slices) | 73,655 | — | — | Full fit (`4.62 s`); slice 5->6 `transform()` vs refit agreement ARI `0.429` / NMI `0.630` (`0.56 s`) | `4.62 s` |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | `0.197` | **`0.213`** ($\lambda=0.5$) | `0.162` (NMI `0.221`) | `5.09 s` |
| Visium Mouse Brain Anterior (Dev, 32,285 genes) | 2,695 | — | — | Non-LR domain decoys: **SOLSTICE `1/20` ($p<0.05$) / `0/20` ($q<0.05$)**; real LIANA CPDB calls `43,894` pairs; canonical Visium pairs `0/8` | `7.54 s` |
| **Blind 1:** Human DLPFC `151507` (Donor 1, $K=7$) | 4,221 | `0.176 / 0.204` | `0.337` (best of 0.2/0.5/0.8) | **ARI `0.454` / NMI `0.588`** | `3.89 s` |
| **Blind 2:** Human DLPFC `151669` (Donor 2, $K=5$) | 3,636 | `0.204 / 0.205` | **`0.281`** (best of 0.2/0.5/0.8) | `0.209` (NMI `0.424`) | `4.07 s` |
| **Blind 3:** SeqFISH Mouse Embryo (351 genes, $K=15$) | 19,416 | `0.399` | `0.339` ($\lambda=0.5$) | `0.399` / NMI `0.546` (`351/351` SVGs in `3.29 s`) | `2.17 s` |
| **Blind 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | Non-LR domain decoys: **SOLSTICE `7/20` ($p<0.05$) / `3/20` ($q<0.05$)**; real LIANA CPDB calls `30,403` pairs; canonical Visium pairs `0/7` | `7.87 s` |
| **Blind 5:** 10x Xenium Human Breast Cancer Rep1 (313 genes) | **167,780** | — | — | Fit `9.34 s` (`0.26 GB`); **SVGs: `310/313` real (`29.2 s`) vs `0/313` shuffled (`p` & `q`)**; CCC (`42.1 s` for 3 LR): `CXCL12->CXCR4` $q=4.9\times 10^{-6}$ (`84.7 um`), `CD274->PDCD1` $q=0.71$, `CD86->CTLA4` $q=0.47$ (see Limitations for 20-pair prior-free decoy audit) | `9.34 s` fit / `29.2 s` SVG / `42.1 s` CCC |

### C. Fixed-`G = 32` Multi-Million-Cell Domain Scaling (Pure CPU & Single H100 GPU)

All rows below run `SOLSTICE.fit()` on a 4-quadrant synthetic tissue at fixed **`G = 32`** genes (mixture model fitted on a `15,000`-cell subsample inside `DomainModel.fit()`). Pure CPU execution allocates `0.00 MB` on CUDA.

| Scale | Hardware | Spatial Operator Regime | Wall-Clock `fit()` | Peak GPU VRAM | Domain ARI |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 100,000 cells | Pure CPU (32 cores) | `delaunay_dec` | `16.84 s` | `0.00 MB` | `0.9995` |
| 100,000 cells | 1x NVIDIA H100 | `delaunay_dec` | `2.67 s` | `0.16 GB` | `0.9996` |
| 1,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv` | `18.34 s` | `1.64 GB` | `0.9997` |
| 5,000,000 cells | 1x NVIDIA H100 | `scale_matched_knn_fv` | `115.50 s` | `8.17 GB` | `0.9999` |
| **10,000,000 cells** | **1x NVIDIA H100** | `scale_matched_knn_fv` | **`242.46 s`** | **`10.06 GB`** | **`0.9999`** |

---

## Operator Design & Constant Audit

SOLSTICE eliminates dataset-specific tuning knobs (`k`-NN, Banksy `lambda`, Leiden resolution, micron radii) by anchoring its primary mathematical scales to dimensionless invariants and data-driven rules, while explicitly disclosing engineering bounds:

| Component | Rule in SOLSTICE `v0.2.0` | Basis & Explicit Bounds |
| :--- | :--- | :--- |
| Spatial complex | $N \le 200\text{k}$: 2D Gabriel-pruned Delaunay with barycentric `star0` and non-negative clamped cotangent `star1`; $N > 200\text{k}$: symmetric, row-order-invariant, continuum-Laplacian scale-matched void-pruned $k=8$ FV complex | Parameter-free topological complex up to 200k; continuum Dirichlet scaling matches smoothing radius across the 200k boundary within ~10–13% (24-source mass-weighted `3.94` vs `3.54 h0` at `lam=2 h0`, `7.79` vs `6.76 h0` at `4 h0`) |
| Length unit & scale ladder | $h_0 = \text{median 1-NN}$, $\ell_m = 2^m h_0$, $m = 0 \dots \text{clip}(\lfloor\log_2(L_\Omega / 4h_0)\rfloor, 2, 7)$ | Unit-invariant dyadic octave frame (base $2$); SVG uses first 4 octaves, CCC uses contact + first 5 octaves |
| Nyquist periodogram grid | $\Delta x = h_0 / 2$ (grid dimension capped at `max_dim = 512` for memory) | Shannon–Nyquist sampling theorem ($1/2$) up to ~16k cells |
| Gene spatial weighting | Exact centered 1-hop/2-hop coherence $\sqrt{\max(0, \rho_{\text{eff}})}$ above null $2.5\,\text{SE}$ (fallback to all non-constant genes if $< 30$) | Data-driven spatial SNR; exact sparse/dense parity (`< 1e-10`) |
| KME distributional weight | $w_{\text{KME}} = (1 - \rho_{\text{lag1}})_+^2$, median-distance RFF bandwidth, 95% Gram rank (`M_pairs` in `[16, 48]`) | Continuous dimensionless autocorrelation law (linear clustering slice below $w_{\text{KME}} < 0.25$) |
| Smoothing scale $\ell^*$ | $\ell^* = \text{clip}(1.45 / \sqrt{\max(\rho_{\text{lag1}}, 0.08)}, 1.5, 4.2)\,h_0$ | Self-calibrating spatial-mosaic SNR rule with bounded dynamic range |
| Auto domain count | Dimensionless Euclidean Silhouette maximization on a fixed $\le 3{,}000$-cell subsample, $K \in [2, 12]$ | Sample-size invariant across 6k–100k cells (`19/19` exact on synthetic `K=2,3,4,6,9`); selects coarsest well-separated partition on continuous cortical gradients |
| Confounder ridge penalty | Per-column GCV over 25-point spectral log-grid via exact $p\times p$ Gram eigendecomposition | Closed-form risk minimization |
| SVG & CCC null calibration | Kurtosis-Exact Satterthwaite ($\operatorname{Var}(Q) = 2\operatorname{tr}(A^2) + \kappa_4 \sum_i A_{ii}^2$), Split-Probe Riemannian 2D Expected-Euler-Characteristic (GKF), Whittle $\chi^2_2$, 2-fold spatial cross-fitting, PSD Conley residual sandwich, Liu–Xie ACAT + BH FDR | Exact asymptotic & topological invariants (qualitative display cutoffs `1.5`/`6.5 h0` for `signaling_mode` and `0.1`/`0.35` for SVG categories do not affect inference or p-values) |

---

## Honest Limitations & Tradeoffs

- **Coarse multi-cell Visium spots vs. single-cell resolution for causal CCC:** On 55 $\mu$m Visium spots (Mouse Brain `0/8`, Human Lymph Node `0/7` canonical pairs under strict cross-fitted prior-free CCC), sender cells and adjacent receiver cells frequently sit inside the *same* spot. Strict cross-fitting trades Visium spot-level sensitivity for strong anatomical-confounder suppression (Mouse Brain non-LR domain decoys: `1/20` at $p<0.05$, `0/20` at $q<0.05$; Lymph Node: `7/20` at $p<0.05$, `3/20` at $q<0.05$, vs 30k–44k raw calls in LIANA CellPhoneDB).
- **Residual sub-niche co-expression in prior-free single-cell CCC (`167.8k` Xenium):** Cross-fitting + neighborhood composition control achieves calibrated shuffled-coordinate Xenium CCC with `include_nonlinear=False` (`0/20` at $q<0.05$, `2/20` at $p<0.05$, median $p=0.76$ across the same 20 highly expressed non-LR pairs), whereas the default `include_nonlinear=True` over-calls on skewed shuffled counts (`5/20` at $q<0.05$, `7/20` at $p<0.05$, median $p=0.24$). On real un-shuffled Xenium, prior-free mode still flags `12/20` (`include_nonlinear=True`, median $p=0.003$) and `11/20` (`include_nonlinear=False`) non-LR pairs at $q<0.05$ due to fine-grained micro-environmental cell-state co-variation beyond 10 domains and 8 neighborhood PCs. For strict null control on single-cell slides, pass `include_nonlinear=False` (supported in both `find_signaling()` and `fit_anndata()`) or targeted pathway testing (`targets=[...]`).
- **Tied-covariance GMM on unbalanced layer counts and bead-mixed glia:** On 5-layer cortical slides missing Layers 1–2 (Blind DLPFC `151669`, ARI `0.209`) and Slide-seqV2 hippocampus (`0.162`), tied-covariance GMM trails Banksy-style (`0.281` and `0.213`).
- **Born receptor-depletion shadowing (`test_born_shadowing=True`):** Offered strictly as a secondary physical-mechanism diagnostic; in the shipped API, single-run significance is marginal on clean data (`p=0.089`) and degraded under 50% mRNA dropout (`p=1.0`).
- **3D coordinates:** 3D coordinate inputs are projected onto their first 2 spatial axes for triangulation (`h0` is computed consistently on the 2D projection); native 3D Voronoi dual tessellation is planned for a future release.

---

## Citation

If you use SOLSTICE, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026). Licensed under the MIT License.
