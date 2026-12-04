from collections.abc import Callable
from pathlib import Path

import numpy as np
import typer
from aiupred import AIUPred
from numpy.typing import NDArray
from pandas import read_csv
from scipy.stats import pearsonr, spearmanr

from .. import fetcher
from ..disorder_profile import core


def cache_dict_to_npz(path: Path, disorder_function: Callable[[], dict[str, NDArray]], msg: str) -> dict[str, NDArray]:
    typer.echo(msg)
    cached = disorder_function()
    np.savez(path, **cached)
    typer.echo(f'└── Done ({len(cached)} items)\n')
    return cached

def load_npz_to_dict(path: Path, msg: str) -> dict[str, NDArray]:
    typer.echo(msg)
    with np.load(path) as data:
        loaded = {key: data[key] for key in data.files}
    typer.echo(f'└── Loaded {len(loaded)} items from cache\n')
    return loaded

def cache_or_load_npz(path: Path, disorder_function: Callable[[], dict[str, NDArray]], compute_msg: str, load_msg: str) -> dict[str, NDArray]:
    if not path.exists():
        return cache_dict_to_npz(path=path, disorder_function=disorder_function, msg=compute_msg)
    return load_npz_to_dict(path=path, msg=load_msg)

def gene_to_uid(tsv: Path) -> dict[str, str]:
    tsv = read_csv(tsv, sep = '\t').dropna(subset = ['Uniprot'])
    return {gene: uid for gene, uid in zip(tsv['Gene'], tsv['Uniprot'])}

def highlight_genes(tsv: Path) -> list[str]:
    tsv = read_csv(tsv, sep = '\t').dropna(subset = ['Gene'])
    return [gene for gene, highlight in zip(tsv['Gene'], tsv['Highlight']) if highlight == '+']

def gene_to_aiupred(gene_seq: dict[str, str]) -> dict[str, NDArray]:
    predictor = AIUPred()
    with typer.progressbar(gene_seq.items(), length = len(gene_seq)) as progress:
        return {gene: predictor.predict_disorder(seq) for gene, seq in progress}

def gene_to_plddt(gene_uid: dict[str, str], window: int) -> dict[str, NDArray]:
    with typer.progressbar(gene_uid.items(), length = len(gene_uid)) as progress:
        return {
            gene: core.plddt_predictor(plddt, window=window).score 
            for gene, uid in progress if (plddt := fetcher.get_pLDDT(uid)) is not None and len(plddt) > 0
        }

def gene_to_rsa(gene_uid: dict[str, str], window: int) -> dict[str, NDArray]:
    with typer.progressbar(gene_uid.items(), length = len(gene_uid)) as progress:
        return {
            gene: core.rsa_predictor(raw_pdb=raw_pdb, window=window).score 
            for gene, uid in progress if (raw_pdb := fetcher.get_raw_pdb(uid)) is not None
        }    

def gene_to_metapredictor(gene_aiupred: dict[str, NDArray], gene_plddt: dict[str, NDArray], gene_rsa: dict[str, NDArray]) -> dict[str, NDArray]:
    common_genes = gene_aiupred.keys() & gene_plddt.keys() & gene_rsa.keys()
    with typer.progressbar(common_genes, length=len(common_genes)) as progress:
        return {
            gene: np.mean(
                np.vstack([gene_aiupred[gene], gene_plddt[gene], gene_rsa[gene]]),
                axis=0,
            )
            for gene in progress
        }

def gene_to_ppdr(gene_disorder: dict[str, NDArray], threshold: float) -> dict[str, np.floating]:
    with typer.progressbar(gene_disorder.items(), length=len(gene_disorder)) as progress:
        return {gene: np.mean(score > threshold) * 100 for gene, score in progress}

def gene_to_ads(gene_disorder: dict[str, NDArray]) -> dict[str, np.floating]:
    with typer.progressbar(gene_disorder.items(), length=len(gene_disorder)) as progress:
        return {gene: np.mean(score) for gene, score in progress}