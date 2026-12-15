"""
Seamless AnnData / Scanpy integration for SOLSTICE.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .geometry import SpatialComplex
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .ccc import find_signaling, CCCResult


class SOLSTICE:
    """Unified parameter-free spatial transcriptomics analyzer."""

    def __init__(self, device: str = "auto", seed: int = 0):
        self.device = device
        self.seed = seed
        self.complex_: SpatialComplex | None = None
        self.domain_model_: DomainModel | None = None
        self.domain_result_: DomainResult | None = None
        self.svg_result_: SVGResult | None = None
        self.ccc_result_: CCCResult | None = None
        self.gene_names_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray,
        n_domains: int | None = None,
        gene_names: list[str] | np.ndarray | None = None,
    ) -> DomainResult:
        self.complex_ = SpatialComplex(coords, device=self.device, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        self.domain_result_ = self.domain_model_.fit(self.complex_, X, n_domains=n_domains)
        self.gene_names_ = np.asarray(gene_names) if gene_names is not None else None
        return self.domain_result_

    def transform(self, X_new: np.ndarray | sp.spmatrix, coords_new: np.ndarray) -> DomainResult:
        if self.domain_model_ is None:
            raise RuntimeError("Call fit() before transform().")
        dec_new = SpatialComplex(coords_new, device=self.device, seed=self.seed)
        return self.domain_model_.transform(dec_new, X_new)

    def find_svgs(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        condition_on_state: bool = False,
        n_probes: int = 48,
    ) -> SVGResult:
        if coords is not None:
            self.complex_ = SpatialComplex(coords, device=self.device, seed=self.seed)
        elif self.complex_ is None:
            raise ValueError("Provide coords or call fit() first.")
        gn = gene_names if gene_names is not None else self.gene_names_
        state_basis = None
        if condition_on_state and self.domain_result_ is not None and self.domain_result_.embedding_h1.shape[0] == X.shape[0]:
            state_basis = self.domain_result_.embedding_h1
        edge_int = (
            self.domain_result_.edge_integrity
            if (self.domain_result_ is not None and len(self.domain_result_.edge_integrity) == self.complex_.E)
            else None
        )
        self.svg_result_ = find_svgs(
            self.complex_, X, gene_names=gn, state_basis=state_basis,
            edge_integrity=edge_int, n_probes=n_probes, seed=self.seed,
        )
        return self.svg_result_

    def find_signaling(
        self,
        X: np.ndarray | sp.spmatrix,
        lr_pairs: list[dict | tuple],
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        prior_free: bool = False,
        include_nonlinear: bool = True,
        test_born_shadowing: bool = False,
        control_neighborhood_composition: bool = True,
    ) -> CCCResult:
        if self.complex_ is None or self.domain_result_ is None:
            if coords is None:
                raise ValueError("Provide coords or call fit() first.")
            self.fit(X, coords, gene_names=gene_names)
        gn = gene_names if gene_names is not None else self.gene_names_
        self.ccc_result_ = find_signaling(
            self.complex_, X, self.domain_result_.domains, lr_pairs,
            gene_names=gn, prior_free=prior_free, include_nonlinear=include_nonlinear,
            test_born_shadowing=test_born_shadowing,
            control_neighborhood_composition=control_neighborhood_composition,
            seed=self.seed,
        )
        return self.ccc_result_

    def fit_anndata(
        self,
        adata,
        spatial_key: str = "spatial",
        layer: str | None = None,
        n_domains: int | None = None,
        run_svgs: bool = False,
        lr_pairs: list[dict | tuple] | None = None,
        prior_free: bool = False,
        include_nonlinear: bool = True,
        auto_normalize: bool = True,
    ):
        X = adata.layers[layer] if layer is not None else adata.X
        if auto_normalize:
            max_val = float(X.max()) if not sp.issparse(X) else float(X.data.max()) if X.nnz > 0 else 0.0
            if max_val > 30.0:
                import scanpy as sc
                a_tmp = adata.copy()
                if layer is not None:
                    a_tmp.X = a_tmp.layers[layer].copy()
                sc.pp.normalize_total(a_tmp, target_sum=1e4)
                sc.pp.log1p(a_tmp)
                X = a_tmp.X

        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        gene_names = np.asarray(adata.var_names)
        res = self.fit(X, coords, n_domains=n_domains, gene_names=gene_names)
        adata.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        adata.obsm["X_solstice_h1"] = res.embedding_h1.astype(np.float32)
        adata.uns["solstice_meta"] = {
            "h0": float(self.complex_.h0),
            "operator_mode": self.complex_.operator_mode,
            "lam_ratio": float(res.lam_ratio),
            "lag1_coherence": float(res.lag1_coherence),
            "n_domains": int(res.n_domains),
        }
        if run_svgs:
            svg = self.find_svgs(X, gene_names=gene_names)
            adata.var["solstice_svg_score"] = svg.scores.astype(np.float32)
            adata.var["solstice_svg_pval"] = svg.pvals.astype(np.float64)
            adata.var["solstice_svg_qval"] = svg.qvals.astype(np.float64)
            adata.var["solstice_svg_category"] = svg.categories.astype(str)
        if lr_pairs is not None and len(lr_pairs) > 0:
            ccc = self.find_signaling(X, lr_pairs, gene_names=gene_names, prior_free=prior_free, include_nonlinear=include_nonlinear)
            adata.uns["solstice_ccc"] = ccc.table
        return self

    def transform_anndata(self, adata_new, spatial_key: str = "spatial", layer: str | None = None, auto_normalize: bool = True):
        if self.gene_names_ is not None:
            adata_aligned = adata_new[:, self.gene_names_]
        else:
            adata_aligned = adata_new
        X = adata_aligned.layers[layer] if layer is not None else adata_aligned.X
        if auto_normalize:
            max_val = float(X.max()) if not sp.issparse(X) else float(X.data.max()) if X.nnz > 0 else 0.0
            if max_val > 30.0:
                import scanpy as sc
                a_tmp = adata_aligned.copy()
                if layer is not None:
                    a_tmp.X = a_tmp.layers[layer].copy()
                sc.pp.normalize_total(a_tmp, target_sum=1e4)
                sc.pp.log1p(a_tmp)
                X = a_tmp.X
        coords = np.asarray(adata_new.obsm[spatial_key], dtype=np.float64)
        res = self.transform(X, coords)
        adata_new.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata_new.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata_new.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        return res
