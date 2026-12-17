# SOLSTICE v0.6.0

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (`solstice-spatial`) is a spatial transcriptomics framework with zero tuning knobs. It builds one Discrete Exterior Calculus (DEC) operator complex that works natively in 2D, 3D, serial-section 3D and multi-sample cohorts, and uses it to solve three problems jointly:

1. **Spatial domains and micro-niches:** ahead of every comparator on all 7 of 7 annotated real-tissue benchmarks, with automatic domain count and zero-drift `transform()` onto new slides.
2. **Calibrated spatially variable genes (SVGs):** broad gradients, rare 0.1% focal hotspots and periodic patterns in one test, with 0/313 false calls on shuffled 167,780-cell Xenium counts.
3. **Causal cell–cell communication (CCC):** confounder-controlled ligand–receptor signaling with a physical length scale; causal `p_val` is never mixed with co-localization (`coloc_p_val`).

## What's new in v0.6.0

- **Million-cell scale:** a 1,000,000 × 5,000 sparse `fit()` runs in 15.6–18.5 GB, with exact 2D Delaunay up to 2M cells.
- **9.0× faster CPU CCC:** 100.4 → 11.2 s per pair at 60k cells.
- **Better smooth-null calibration:** false calls with downstream discovery on fall from 59–89% to 12–33% on smooth Gaussian random fields.
- **Multi-sample and serial-section 3D:** first-class `sample_key`, and MERFISH 12-slice agreement rises from 0.642 to 0.691.
- **7 of 7 real tissues:** N-invariant gene weighting lifts SeqFISH Mouse Embryo to 0.434 (Scanpy 0.399).

Full release notes are in [CHANGELOG.md](CHANGELOG.md).

## Visual overview

Plates below are v0.5.1 renders; v0.6.0 numbers are in the tables further down.

![SOLSTICE domains, non-convex geometry, and Xenium breast cancer TME](figures/fig1_domains_and_tme.png)

![SOLSTICE causal CCC, length-scale recovery, and calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

![SOLSTICE multi-million-cell scaling and generalization](figures/fig3_scaling_and_invariance.png)

## Installation

```bash
pip install solstice-spatial                     # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"     # with AnnData/Scanpy + CUDA GPU acceleration
```

## Quick start

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # CUDA GPU or pure CPU; 2D, 3D, or multi-sample
model.fit_anndata(
    adata,
    sample_key="donor_id",           # optional: multi-sample complex + donor centering
    n_domains=None,                  # automatic K up to 48 (K=1 on spatial shuffles)
    run_svgs=True,                   # broad + focal + periodic SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # out-of-fold downstream program discovery
)

# Zero-retrain, zero-drift projection onto an unseen slide (N_new >= 1)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `obs["solstice_domain"]`: multi-scale spatial domains.
- `obs["solstice_niche_score"]`: focal micro-niche score.
- `obsm["X_solstice"]`, `obsm["X_solstice_h1"]`: sharp and smooth spatial embeddings.
- `var["solstice_svg_qval"]`, `var["solstice_svg_category"]`: SVG FDR and pattern (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `uns["solstice_ccc"]`: CCC table with `length_scale`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, and separate `coloc_p_val` / `coloc_q_val`.

## Benchmarks

Scanpy (textbook `normalize_total(1e4)` → `log1p` → `HVG(2000)` → `PCA(50)` → Leiden, unscaled and scaled), Squidpy Moran's I and LIANA CellPhoneDB run from the installed libraries. Banksy-, SPARK-X-, CellChat- and COMMOT-style baselines are in-house implementations of the published methods. All single runs use `seed=0`.

### Real tissues: spatial domains

All five external datasets were held out from development and run on the frozen default.

| Dataset (split) | Cells | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE ARI / NMI | Runtime (GPU) |
|---|---:|:---:|:---:|:---:|---:|
| DLPFC 151673 (dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **0.513 / 0.669** | 5.61 s |
| DLPFC 151674 (dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **0.491 / 0.613** | 5.61 s |
| DLPFC 151675 (dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **0.509 / 0.632** | 5.35 s |
| DLPFC 151507 (held-out, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **0.564 / 0.688** | 6.72 s |
| DLPFC 151669 (held-out, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **0.364 / 0.574** | 5.48 s |
| Slide-seqV2 Hippocampus (dev) | 41,786 | 0.197 | 0.213 | **0.228 / 0.328** | 9.86 s |
| SeqFISH Mouse Embryo (held-out, K=15) | 19,416 | 0.399 | 0.339 | **0.434 / 0.573** | 2.44 s |
| DLPFC 151673 → 151674 / 151675 `transform()` | 3,635 / 3,566 | — | — | **0.607 / 0.532** ARI | 0.41 / 0.29 s |
| MERFISH Hypothalamus, 12 serial slices (dev) | 73,655 | — | — | **0.691 / 0.764** transform vs refit | 5.66 s |

Banksy-style DLPFC scores are the best of λ = 0.2, 0.5 and 0.8 (λ = 0.5 on Slide-seqV2 and SeqFISH).

### Real tissues: SVGs and CCC

| Dataset | Result |
|---|---|
| Xenium Human Breast Cancer, 167,780 cells (held-out) | Fit 11.40 s (0.41 GB); **311/313 real SVGs vs 0/313 shuffled** (28.94 s); **`CXCL12→CXCR4` q = 0.026** (8.1 µm); CCC 82.59 s |
| Visium Human Lymph Node (held-out) | Decoys: 1/20 targeted (p), 0/20 (q), 0/20 prior-free; canonical pairs 0/7 at q < 0.05 |
| Visium Mouse Brain Anterior (dev) | Decoys: 1/20 targeted, 2/20 (p) / 1/20 (q) prior-free; canonical pairs 0/8 at q < 0.05 |

Coarse 55 µm Visium spots mix several cell types, so canonical pairs are not recovered there; see Limitations.

### Synthetic ground-truth suite

| Benchmark | Baseline | SOLSTICE |
|---|---|---|
| T1 Salt-and-pepper cortex (4,800 cells) | Banksy-style ARI 0.143 / 0.136 | **ARI 0.952**, border ARI 0.816 (1.47 s) |
| T2 24 confounder null traps | CellChat-style 18/24; COMMOT-style 24/24 (p < 0.05) | **1/24** at p < 0.05; **0/24** at q < 0.05 |
| T3 Curved tumor–stroma PDE | Cluster methods miss hypoxia and range | **6/6 recall**, hypoxia FPR 0/6, prior-free target AUROC 0.998, mean error 1.52-fold |
| T4 Folded gut crypt lumen (1,347 cells) | Straight-line kernel: 23.6% spillover | **0.017% spillover**, geodesic r = 0.9968 |
| T5 Zonation + capillary + junction | Isotropic smoothing trades borders for zonation | Junction ARI 0.999, zonation R² 0.992, capillary AUROC 1.000 |
| T6a 0.1% focal TLS (50,000 cells) | SPARK-X-style 0/6; Moran's I 6/6 | **6/6 recall, 0/54 false calls** (4.62 s) |
| T6b Hill (n = 4) and bistable switches | Linear interaction misses bistability | Hill p = 2.3 × 10⁻¹⁵, bistable p = 1.4 × 10⁻²², null FPR 0/6 |
| T7 ×1000 rescale + 37° rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | ARI 1.000; unseen slide ARI 0.927 |
| T8a Periodic / striated SVGs | SPARK-X-style 0/6; Moran's I 4/6 | **6/6 recall, 0/54 false calls** |
| T9 Native 3D hollow-cleft organoid (4,968 cells) | 2D-projected tools cannot separate z-layers | 3D z-layer ARI 1.000, cavity spillover 0.004%, focal SVGs 3/3, sparse null 0/30 (0.66 s) |

### CCC null calibration

Each cell gives the p < 0.05 rate / q < 0.05 rate, with seeds or crops showing any q < 0.05 call in brackets. Smooth Matérn-3/2 fields use 5 seeds × 20 pairs with automatic K; tonsil rows use all 12 multiplexed crops × 21 pairs.

| Null regime | Downstream discovery on | Downstream discovery off |
|---|:---:|:---:|
| Smooth field, ℓ = 30 (40×40, G=50) | 12% / 0% (0/5) | 17% / 0% (0/5) |
| Smooth field, ℓ = 60 (40×40, G=50) | 16% / 5% (3/5) | 21% / 5% (3/5) |
| Smooth field, ℓ = 120 (40×40, G=50) | 19% / 2% (1/5) | 21% / 4% (2/5) |
| Smooth field, ℓ = 40 (50×50, G=120) | 31% / 7% (2/5) | 30% / 8% (3/5) |
| Smooth field, ℓ = 100 (50×50, G=120) | 33% / 10% (5/5) | 30% / 11% (5/5) |
| Displaced real tonsil crops | 11.9% / 2.4% (3/12) | 6.3% / **0.0% (0/12)** |
| Shuffled + 20% local-copy tonsil crops | **1.6% / 0.0% (0/12)** | **2.4% / 0.0% (0/12)** |

### Scale and speed

| Workload | v0.6.0 result |
|---|---|
| 1,000,000 × 5,000 sparse (99M nnz) `fit()` | 15.6–18.5 GB peak RSS, ARI 0.9996 |
| Same, plus 5-pair prior-free CCC | 17.2 GB (525 s) with out-of-fold discovery off; 58.2 GB (858 s) with it on, constant in pair count |
| Dense domains, G = 32 | 100k CPU 37.2 s (was 56.9 s); 100k GPU 5.4 s; 1M GPU 120.3 s |
| CPU CCC (N = 60k, G = 300, K = 8) | 11.2 s per pair, 9.0× faster than v0.5.1 (100.4 s) |

<details><summary>More v0.6.0 measurements</summary>

| Measurement | Result |
|---|---|
| Domain-scaling accuracy | 100k CPU ARI 0.9983, 100k GPU ARI 0.9982 (was 6.05 s), 1M GPU ARI 0.9996; v0.5.0 `knn_fv` reference: 5M / 10M cells in 243 s / 480 s at 11.3 / 15.2 GB VRAM |
| Memory before v0.6.0 | v0.5.1 analytical estimate: 92–163 GB fit, ~250 GB dense CCC at 1M × 5,000 |
| Long-scale AMG-PCG (300k cells, CUDA) | 1 h0: 0.18 s (9.0e-5); 4 h0: 0.18 s (9.1e-5); 16 h0: 1.77 s (4.8e-5); 64 h0: 0.72 s (8.8e-5); 128 h0: 0.67 s (8.4e-5 residual, 0 warnings) |
| Low-UMI sub-cellular grids (100×100, G = 2,000; 0.5 / 1.5 / 3.0 UMI per bin) | CV extends to 32 / 16 / 32 h0; fixed K=4 ARI 0.091 / 0.347 / 0.250 (automatic K = 1); simpler 60×60, G = 400 grid at 2.5 UMI per bin: λ ≥ 8 h0, ARI > 0.65 |
| Serial-section 3D (MERFISH 73.7k) | `serial_section_dec_3d` with exact 3D h0 and no slice cap: 0.691 (+0.049 vs v0.5.1's 0.642) |
| Overlapping (0, 0) slides with +5.0 donor shift | 0 cross-sample edges; sample-centered ARI > 0.90 |
| Raw-count detector (`fit_anndata`) | True on Xenium-5K (max 8), Visium HD 2 µm (max 2), MERSCOPE (max 148); False on `log1p` and binary 0/1 |
| N-invariant gene weighting (1%-spatial gene, 4k to 400k cells) | Relative weight 0.671 at 4k, 0.317 at 40k, 0.493 at 400k |
| Automatic K (up to 48 on a 15k sketch) | Exact K = 20 (ARI 1.0000) on a 20-block grid; exact K = 1 on a shuffled null |
| h0 estimate and 2D Welch grid | 400k-cell 5×-heterogeneous h0 seed spread 1.006×; Welch tiling keeps dx = 0.50 h0 above `max_dim = 512` |

</details>

## Limitations

- Coarse 55 µm Visium spots: decoys stay controlled, but canonical pairs are not detected at 5% FDR (0/8 Mouse Brain, 0/7 Lymph Node).
- Real Xenium decoys rose from 0/20 (v0.5.1) to 4/20 at q < 0.05, the price of the 9.0× faster variance estimate.
- Smooth-field nulls are still anti-conservative (12–33% at p < 0.05); turn downstream discovery off for the more conservative test.
- On ultra-low-UMI sub-cellular grids, automatic domain count returns K = 1; pass `n_domains` explicitly.
- Periodic-SVG power does not grow with N above 2D `max_dim = 512`, and weak sparse focal hotspots are detected conservatively.

<details><summary>Full limitations</summary>

- **Coarse multi-cell Visium spots (55 µm):** cross-fitted spatial DiD keeps decoys controlled (0/20 Lymph Node, 1/20 Mouse Brain at FDR) but detects 0/8 Mouse Brain and 0/7 Lymph Node canonical pairs at 5% FDR (`CCL21→CCR7` p = 0.057, q = 0.40; `Cxcl12→Cxcr4` p = 0.109, q = 0.51). This reflects the identifiability ceiling when 5–15 sender and receiver cells share every spot.
- **Xenium CCC tradeoffs from v0.5.1 to v0.6.0:** v0.6.0 detects `CXCL12→CXCR4` (q = 0.026, 8.1 µm) with 0/313 shuffled SVGs; `CD86→CTLA4` q = 0.42 and `CD274→PDCD1` q = 0.77. Replacing the 4-scale graph Conley variance with the 9.0×-faster REML+FFT (`max_dim=256`, dx ≈ 2.7 h0 on 167.8k) plus 1-hop graph Conley raises false calls on the 20 real Xenium decoys from 0/20 to 4/20 at q < 0.05 (median p 0.168 with out-of-fold discovery, 0.250 without; 1/20 on shuffled, median p 0.653). On displaced tonsil crops, nominal p < 0.05 rates rose from 2.8% to 6.3% (off, 0/12 with any q call) and from 8.3% to 11.9% (on, 3/12). In an earlier adversarial test of 18 neighboring-cell-type markers, 6/18 (default) and 3/18 (off) passed q < 0.05 in v0.5.1.
- **Smooth-field calibration:** v0.6.0 cuts false calls with downstream discovery on from 59–89% (v0.5.1) to 12–19% (40×40, G=50) and 31–33% (50×50, G=120). With discovery off it is less conservative than v0.5.1 (9–13% p and 0–1% q in v0.5.1, now 17–30% p and 0–11% q), and worse under fixed `n_domains=2` (50×50, G=120, ℓ=100: 50% p / 28% q on, 37% p / 27% q off). On displaced tonsil crops, discovery off stays more conservative (0/12 vs 3/12 crops with any q call).
- **Ultra-low-UMI sub-cellular bins (0.5–3.0 UMI per bin, G = 2,000):** fixed-K fitting now smooths to 16–32 h0 (1.5 UMI per bin K=4 ARI 0.347), but `n_domains=None` still returns K = 1 (ARI 0.0) when per-bin signal falls below R²_cv = 0.
- **2D Welch and 3D coarsening:** above 2D `max_dim = 512`, Welch averaging covers at most 16 windows of 256×256 (~22% of cells at 1M, ~6% at 4M) and tests conservatively against Exp(1); 3D grids above `max_dim = 96` coarsen dx instead.
- **Sparse focal SVG power:** the Bernstein focal bound keeps 0/200 false calls on `Poisson(0.05/0.003)` nulls and 0/313 on shuffled Xenium, but detects weak 1%→5% sparse hotspots conservatively (1/50 at p < 0.05 on a 265-cell disc in 10,000 cells).
- **Born receptor-depletion shadowing** (`test_born_shadowing=True`) is an optional experimental diagnostic only.

</details>

<details><summary>Fixed internal constants</summary>

SOLSTICE has zero tuning knobs: no dataset-specific settings or regime switches. Headline fixed constants: `k_pc = 6`, `k_ybuf = 32`, top-15 out-of-fold genes from a pool of ≤ 1,500, 10th-percentile ligand background, `M_pairs in [16, 48]`, `r_use in [6, 24]`, `tol = 1e-4` (`5e-4` above 500k), 2D Welch `tile_dim = 256` (up to 16 tiles, ≥ 64 cells per tile) above 2D `max_dim = 512`, and 3D `max_dim = 96`.

| Component | Rule | Fixed constants |
|---|---|---|
| Spatial complex (`operator="auto"`) | 2D Gabriel-pruned Delaunay (`delaunay_dec_2d`, N ≤ 2M); 3D tetrahedral Delaunay (`delaunay_dec_3d`, N ≤ 60k, 3×3 Gram flat-3D guard `1e-6`); serial-section 3D prism DEC (`serial_section_dec_3d`, ≥ 4 cells per plane and `median(dz) > 2.2 h0`); multi-sample block-diagonal complex (`samples=`); void-pruned k-NN FV above that (k = 8 in 2D, 14 in 3D) | `void_cut = max(1.5*r_char, 2.2*h0)`, Gabriel 0.48, cotangent clip `[0, 20]`, floor 0.05, duplicate-edge floor `max(1e-3*h0, 1e-8)` |
| Solver and dyadic ladder | Pairwise-aggregation AMG-PCG (`max_coarse = 2000`, `omega = 2/3`, `maxiter = 300`, `RuntimeWarning` if `rel_res > 5*tol`); GPU Jacobi-PCG for `lam <= 4 h0` with AMG fallback; full-tree `min(N, 100k)` h0; uncapped ladder `l_m = 2^m h0` up to `L_omega / 4` | Scale-robust iteration counts from 1 to 128+ h0, no silent non-convergence |
| Gene spatial weighting | Column-chunked (`chunk_g = clip(2.5e7 // N, 32, 1024)`; ≤ 200 MB per array below ~780k cells, ~1.3 GB at 5M) 1-hop analytic + 48-probe 2-hop null moments + N-invariant effect-size floor `0.04 * r_q75`, Wiener `sqrt(z^2/(z^2+4))`, `0.5 * med_sd` floor | Avoids 7–11× 2-hop fill-in and 1%-spatial gene saturation at 400k–5M cells |
| Smoothing, partitioning and automatic K | CV ladder from 0.75 to 4 h0, doubling while `R^2_cv` rises (`R^2_cv <= 0` gives K=1); 2-sweep Charbonnier Ambrosio–Tortorelli (`med + 4*(q75 - med)`, floor `1e-2`); chunked tied GMM EM (25k init sketch + 5 full sweeps, 25k `tr_avg` subsample, kurtosis 36, ≤ 24 PCs); automatic K grows by 6 blocks up to K = 48 on a 15k sketch when tail gain > 15% of the K=1→2 jump (plateau elbow < 5%) | Resolves K > 12 atlases while keeping K = 1 on spatial nulls |
| Causal CCC and REML+FFT variance | Matrix-free sparse state above `N * G > 6.4e7`; `{L, R}`-excluded neighborhood PCs (`[8, 28]` MP clip); instrument `w_het = r_res / (r_res + 0.01)`, `w_1 ∝ w_het^2`, `w_2 ∝ (1 - w_het)^4`; shared-ℓ Harville (1974) profile-REML (`m <= 384`, 2/3 global + 1/3 local, 11 log-spaced scales from 0.5 h0 to `L_omega/2`); 2× zero-padded FFT (`max_dim = 256` 2D / 64 3D); exact 1-hop DEC-graph PSD Conley; buffered checkerboard OOF (`buf = 0.5 * h2 * max(0, ell - h0)`, margin ≤ 0.18) | Constant-in-pair-count memory and separate `coloc_p_val` / `coloc_q_val` |
| SVGs and AnnData I/O | `batch_genes = clip(1.6e8 // N, 16, 256)`; Satterthwaite + split-probe GKF + Hermitian-deduplicated Whittle (`k_hi = min(0.45/h0, 0.90*k_nyq)`, 2D Welch above 512, 3D coarsened above 96); in-place CP10k + `log1p` with integer-count detector (`min >= 0, max >= 2`); `fill_missing_genes=False` | Bounds 5M-cell SVG memory; fixes Xenium-5K and Visium HD raw-count detection |

</details>

## Citation

If you use SOLSTICE, please cite [`CITATION.cff`](CITATION.cff) (Alexander Tarashansky, OpenEvidence, 2026):

```bibtex
@software{tarashansky2026solstice,
  author  = {Tarashansky, Alexander},
  title   = {SOLSTICE: Unified Zero-Tuning Spatial Operator Learning for Tissue Domains, Spatially Variable Genes, and Causal Cell-Cell Signaling},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/openevidence/solstice},
  license = {MIT}
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
