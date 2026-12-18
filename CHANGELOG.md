# Changelog

All notable changes to SOLSTICE (`solstice-spatial`).

## v0.7.0 — 2026-12-17

- **Full-nuisance Harville REML & matrix-free all-gene CCC:** Exact α = 0 OLS FWL orthogonalization, full-nuisance Harville profile-REML on unprojected targets with 95% CI variance maximization, Nyquist-hybrid SPDE–DEC / 2× FFT quadrature, shift-invariant `w_het`, direct `G0` contact fields, and a matrix-free all-gene ACAT score test cutting 1M × 5k sparse default CCC peak RSS from 58.18 GB to 19.91 GB and cutting 1,600–2,500-cell smooth-GRF false positives to 1.5–2.2% (0.3% at FDR).
- **Sparse focal SVGs & streaming Welch Whittle:** Outlier-resistant leave-self-out binary-indicator Bennett focal scoring on the pole-free resolvent (19/50 vs 1/50 fused power on weak 1% → 5% sparse hotspots; 313/313 Xenium SVGs), exact sparse O(nnz log nnz) Blom RIN, per-connected-component `ker(K)` coarsest-band centering, and streaming all-tile 2D Welch Whittle with Gamma–Satterthwaite probe-variance calibration.
- **Community fixes integrated:** Per-sample centering in `DomainModel.transform()` (#6, @kvnloo), per-sample SVG standardization, Blom RIN, trace-weighting, and absent-donor Whittle skipping (#8, @birnayt), and two-pass full-tile Welch quadrant counting (#9, @birnayt), plus dimensional `h0^2 / dz` serial-section prism conductance floor.

## v0.6.0 — 2026-12-17

- **Sparse million-cell fit and matrix-free CCC:** column-chunked sparse `fit()` handles 1M × 5,000 cells in 15.6–18.5 GB, with exact 2D Delaunay up to 2M cells. CPU CCC is 9.0× faster (11.2 s per pair, from 100.4 s).
- **CCC calibration:** shared Harville profile-REML, 2× zero-padded FFT variance and continuous REML-buffered out-of-fold discovery cut smooth-field false calls with discovery on from 59–89% to 12–33%.
- **Multi-sample and serial sections:** first-class `sample_key` and anisotropic serial-section 3D DEC; MERFISH 73.7k agreement rises from 0.642 to 0.691.
- **N-invariant gene weighting:** SeqFISH Mouse Embryo rises from 0.401 to 0.434, putting SOLSTICE ahead on all 7 of 7 real tissues.
- Also: AMG-PCG preconditioner, uncapped dyadic CV ladder, automatic K up to 48, 2D Welch Nyquist grid, and Bernstein count-aware focal SVGs.
- Known tradeoff: real Xenium non-ligand–receptor decoys rise from 0/20 to 4/20 at q < 0.05 (see README Limitations).

## v0.5.1 — 2026-12-17

- Fixes collider bias and target-PC attenuation leakage in causal CCC (Issue #1 tonsil smooth-null false positives cut from 99.8% to 2.8%, 0.0% shuffled-nearest).
- Adds multiscale PSD Conley and Clifford–Richardson–Hémon spatial VIF (Xenium 167k real non-ligand–receptor decoys 3/20 → 0/20 at q; 0/20 across all 4 Visium decoy sets; 0/30 Issue #1 synthetic nulls).
- Exposes sender–receiver co-localization separately as `coloc_p_val` / `coloc_q_val`, never mixed into causal `p_val`.
- No regressions across all 7 real-tissue domain benchmarks and T1–T9.

## v0.5.0 — 2026-12-16

- Exact Wiener amplitude EB shrinkage with no losses across all 7 real-tissue benchmarks (DLPFC 151675 0.582, 151507 0.564, 151669 0.375, Slide-seqV2 0.234, SeqFISH Embryo 0.401, MERFISH cross-slice `transform()` 0.642).
- Exact spatial-null K = 1 (224/224 synthetic and real-tissue shuffles) and N-invariant automatic K from 1 to 12 (DLPFC 151673 K = 7/7, Lymph Node K = 6).
- `transform()` supports N_new ≥ 1.
- Disjoint spatial checkerboard out-of-fold CCC with a Kish/Welch Student-t sandwich, fixing Issue #1 (sd(z) 1.45 → 1.005 across 100,800 half-tests; Lymph Node decoys 0/20 at q; 168k Xenium 0/20 shuffled and 1/20 real decoys; `CXCL12→CXCR4` q = 3.5e-3).
- Upper-tail split-probe GKF SVGs; 10M cells in 480 s (ARI 0.9998).

## v0.4.0 — 2026-12-16

- Persisted fit→transform AnnData normalization.
- A single smooth dual-channel CCC instrument, smooth Wiener EB gene shrinkage and a kurtosis-regularized tied GMM (Slide-seqV2 0.187 → 0.235; DLPFC 151674 +7.9 points; 168k Xenium shuffled decoys 0/20 and real non-ligand–receptor decoys 9/20 → 3/20, with `CXCL12→CXCR4` q = 2.6e-8; 10M cells ARI 0.9998).
- 4:33 explainer video added to the README.

## v0.3.0 — 2026-12-15

- Native 2D and 3D Gabriel–Delaunay / finite-volume DEC operator, exact-null James–Stein gene shrinkage and out-of-fold spatial CV scale selection (ahead on 6/7 real tissues, including DLPFC 151669 0.330, DLPFC 151507 0.559, SeqFISH embryo 0.407).
- Calibrated single-cell Xenium CCC (1/20 shuffled decoys; recovers the `CD86→CTLA4` 12.1 µm synapse) and Visium out-of-fold program CCC (recovers `Bdnf→Ntrk2` at 0/20 decoys).
- Matrix-free randomized SVD and 10M-cell GPU scaling.

## v0.2.0 — 2026-12-15

- First release: unified spatial operator framework for domains, calibrated SVGs and causal cell–cell signaling.
