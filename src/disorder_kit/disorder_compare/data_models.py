from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr


class OMD_BINNING:
    def __init__(self, scale: int):
        self.bins = [0, 0.1 * scale, 0.3 * scale, 1 * scale]
        self.labels = [
            'Structured proteins<br>(< 10% disorder)',
            'Moderately disordered proteins<br>(10–30% disorder)',
            'Highly disordered proteins<br>(> 30% disorder)',
        ]
        self.bar_colors = ['#2B5375', '#A8BEDC', '#E18181']
        self.scatter_colors = ['#2B5375', '#789AD1', '#EB3B3B']

class Correlation(NamedTuple):
    matrix: NDArray[np.float64]
    p_value: NDArray[np.float64]
    labels: list[str]

    def to_df(self) -> pd.DataFrame:
        r_str = np.char.mod('%.3f', self.matrix)
        p_str = np.char.mod(' (p=%.2e)', self.p_value)
        combined = np.where(np.eye(len(self.labels), dtype=bool), '1.000', np.char.add(r_str, p_str))
        return pd.DataFrame(combined, index=self.labels, columns=self.labels)

class _Disorder(NamedTuple):
    method: str
    values: list[float]
    counts: list[int]

class _AggregatedDisorder:
    def __init__(self, metric_abr: str, metric_full: str, lengths:dict, aiupred: dict, plddt: dict,rsa: dict, meta: dict, scale: float, unit: str, fmt: str):
        self._scale = scale
        self.unit = unit
        self.fmt = fmt
        self.metric_abr = metric_abr
        self.metric_full = metric_full
        self.binning = OMD_BINNING(scale=self._scale)

        self.common_genes = list(aiupred.keys() & plddt.keys() & rsa.keys() & meta.keys())

        self.lengths = [lengths[gene] for gene in self.common_genes]
        self.log_lengths = np.log10(self.lengths).tolist()
        
        self.aiupred = self._build_data('AIUPred', aiupred)
        self.plddt = self._build_data('pLDDT', plddt)
        self.rsa = self._build_data('RSA', rsa)
        self.meta = self._build_data('MetaPredictor', meta)

        bin_indices = np.digitize(self.meta.values, bins=self.binning.bins[1:-1])
        self.colors = [self.binning.scatter_colors[idx] for idx in bin_indices]

    @property
    def methods(self) -> list[_Disorder]:
        return [self.aiupred, self.plddt, self.rsa]

    @property
    def paired_methods(self) -> list[tuple[_Disorder, _Disorder]]:
        return list(combinations(self.methods, 2))

    @property
    def correlation(self) -> Correlation:
        methods = self.methods
        labels = [m.method for m in methods]
        data_matrix = np.vstack([m.values for m in methods])
        corr_matrix, p_value = spearmanr(data_matrix, axis=1)
        return Correlation(matrix=corr_matrix, p_value=p_value, labels=labels)

    def _build_data(self, method: str, gene_scores: dict) -> _Disorder:
        values = [gene_scores[gene] * self._scale for gene in self.common_genes]
        counts, _ = np.histogram(values, bins=self.binning.bins)
        return _Disorder(method=method, values=values, counts=counts.tolist())

    def to_df(self) -> pd.DataFrame:
        methods = self.methods + [self.meta] 
        data = {f'{self.metric_abr}-{m.method}': m.values for m in methods}
        df = pd.DataFrame(data, index=self.common_genes)
        df.index.name = 'Gene'

        ranks = df.rank(pct=True) * 100.0
        ranks.columns = [f'{col}_percentile' for col in df.columns]
        return pd.concat([df, ranks], axis=1)

class PPDR(_AggregatedDisorder):
    def __init__(self, lengths: dict, aiupred: dict, plddt: dict, rsa: dict, meta: dict):
        super().__init__('PPDR', 'Percentage of Protein Disorder Residues', lengths, aiupred, plddt, rsa, meta, scale=100.0, unit='%', fmt='.1f')

class ADS(_AggregatedDisorder):
    def __init__(self, lengths: dict, aiupred: dict, plddt: dict, rsa: dict, meta: dict):
        super().__init__('ADS', 'Average Disorder Score', lengths, aiupred, plddt, rsa, meta, scale=1.0, unit='', fmt='.3f')