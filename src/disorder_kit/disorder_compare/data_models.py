from itertools import combinations
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr


class OMD_BINNING:
    def __init__(self, scheme: Literal['PPDR', 'ADS', 'STD']):
        if scheme == 'PPDR':
            self.bins = [0, 10, 30, 100]
            self.labels = [
                'Structured proteins<br>(< 10% disorder)',
                'Moderately disordered proteins<br>(10–30% disorder)',
                'Highly disordered proteins<br>(> 30% disorder)',
            ]
        elif scheme == 'ADS':
            self.bins = [0, 0.25, 0.5, 1]
            self.labels = [
                'Structured proteins<br>(< 0.25 disorder)',
                'Moderately disordered proteins<br>(0.25–0.5 disorder)',
                'Highly disordered proteins<br>(> 0.5 disorder)',
            ]
        elif scheme == 'STD':
            self.bins = [0, 0.15, 0.3, 0.5]
            self.labels = [
                'Uniform proteins<br>(STD < 0.15)',
                'Moderately heterogeneous<br>(STD 0.15–0.3)',
                'Mosaic / domain-linker<br>(STD > 0.3)',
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
    colors: list[str]

class _AggregatedDisorder:
    def __init__(self, metric_abr: str, metric_full: str, lengths:dict, aiupred: dict, plddt: dict,rsa: dict, meta: dict, scheme: Literal['PPDR', 'ADS'], unit: str, fmt: str):
        self.scheme = scheme
        self.unit = unit
        self.fmt = fmt
        self.metric_abr = metric_abr
        self.metric_full = metric_full
        self.binning = OMD_BINNING(scheme=self.scheme)
        self.common_genes = list(aiupred.keys() & plddt.keys() & rsa.keys() & meta.keys())

        self.lengths = [lengths[gene] for gene in self.common_genes]
        self.common_genes = [gene for gene in self.common_genes if lengths[gene]]
        self.log_lengths = np.log10(self.lengths).tolist()
        
        self.aiupred = self._build_data('AIUPred', aiupred)
        self.plddt = self._build_data('pLDDT', plddt)
        self.rsa = self._build_data('RSA', rsa)
        self.meta = self._build_data('MetaPredictor', meta)

    @property
    def methods(self) -> list[_Disorder]:
        return [self.aiupred, self.plddt, self.rsa, self.meta]

    @property
    def paired_methods(self) -> list[tuple[_Disorder, _Disorder]]:
        return list(combinations(self.methods[0:-1], 2))

    @property
    def correlation(self) -> Correlation:
        methods = self.methods
        labels = [m.method for m in methods]
        data_matrix = np.vstack([m.values for m in methods])
        corr_matrix, p_value = spearmanr(data_matrix, axis=1)
        return Correlation(matrix=corr_matrix, p_value=p_value, labels=labels)

    def _build_data(self, method: str, gene_scores: dict) -> _Disorder:
        values = [gene_scores[gene] for gene in self.common_genes]
        counts, _ = np.histogram(values, bins=self.binning.bins)
        bin_indices = np.digitize(values, bins=self.binning.bins[1:-1])
        colors = [self.binning.scatter_colors[idx] for idx in bin_indices]
        return _Disorder(method=method, values=values, counts=counts.tolist(), colors=colors)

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
        super().__init__('PPDR', 'Percentage of Protein Disorder Residues', lengths, aiupred, plddt, rsa, meta, scheme='PPDR', unit='%', fmt='.1f')

class ADS(_AggregatedDisorder):
    def __init__(self, lengths: dict, aiupred: dict, plddt: dict, rsa: dict, meta: dict):
        super().__init__('ADS', 'Average Disorder Score', lengths, aiupred, plddt, rsa, meta, scheme='ADS', unit='', fmt='.3f')

class STD(_AggregatedDisorder):
    def __init__(self, lengths: dict, aiupred: dict, plddt: dict, rsa: dict, meta: dict):
        super().__init__('STD', 'Standard Deviation of Disorder Score', lengths, aiupred, plddt, rsa, meta, scheme='STD', unit='', fmt='.3f')