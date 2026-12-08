import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import typer
from aiupred import AIUPred
from numpy.typing import NDArray
from pandas import read_csv

from ..disorder_profile import core


def cache_dict_to_json(path: Path, fetch_function: Callable[[], dict[str, Any]], msg: str) -> dict[str, Any]:
    typer.echo(msg)
    cached = fetch_function()
    with open(path, 'wt') as f:
        json.dump(cached, f)
    typer.echo(f"└── Done ({len(cached)} items)\n")
    return cached

def load_json_to_dict(path: Path, msg: str) -> dict[str, Any]:
    typer.echo(msg)
    with open(path, 'rt') as f:
        loaded = json.load(f)
    typer.echo(f"└── Loaded {len(loaded)} items from cache\n")
    return loaded

def cache_or_load_json(path: Path, fetch_function: Callable[[], dict[str, Any]], compute_msg: str, load_msg: str) -> dict[str, Any]:
  if not path.exists():
    return cache_dict_to_json(path=path, fetch_function=fetch_function, msg=compute_msg)
  return load_json_to_dict(path=path, msg=load_msg)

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
    return {gene: uid.split()[0] for gene, uid in zip(tsv['Gene'], tsv['Uniprot'])}

def highlight_genes(tsv: Path) -> list[str]:
    tsv = read_csv(tsv, sep = '\t').dropna(subset = ['Gene'])
    return [gene for gene, highlight in zip(tsv['Gene'], tsv['Highlight']) if highlight == '+']

def gene_to_aiupred(gene_seq: dict[str, str]) -> dict[str, NDArray]:
    predictor = AIUPred()
    with typer.progressbar(gene_seq.items(), length = len(gene_seq)) as progress:
        return {gene: predictor.predict_disorder(seq) for gene, seq in progress}

def gene_to_plddt_disorder(gene_plddt: dict[str, list[float]], window: int) -> dict[str, NDArray]:
    with typer.progressbar(gene_plddt.items(), length = len(gene_plddt)) as progress:
        return {gene: core.plddt_predictor(plddt, window=window).score for gene, plddt in progress}

def gene_to_rsa_disorder(gene_pdb: dict[str, str], window: int, max_workers: int = 8) -> dict[str, NDArray]:
    result: dict[str, NDArray] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(core.rsa_predictor, raw_pdb=pdb, window=window): gene for gene, pdb in gene_pdb.items() if pdb}
        with typer.progressbar(length=len(futures)) as progress:
            for future in as_completed(futures):
                gene = futures[future]
                try:
                    result[gene] = future.result().score
                except Exception:
                    typer.echo(f"\nWARNING: {gene}") 
                progress.update(1)
    return result

def gene_to_metapredictor(gene_aiupred: dict[str, NDArray], gene_plddt: dict[str, NDArray], gene_rsa: dict[str, NDArray]) -> dict[str, NDArray]:
    common_genes = gene_aiupred.keys() & gene_plddt.keys() & gene_rsa.keys()
    result = {}
    with typer.progressbar(common_genes, length=len(common_genes)) as progress:
        for gene in progress:
            aiupred, plddt, rsa = gene_aiupred[gene], gene_plddt[gene], gene_rsa[gene]
            if not (aiupred.shape == plddt.shape == rsa.shape):
                continue

            result[gene] = np.mean(np.vstack([aiupred, plddt, rsa]), axis=0)
    return result

def gene_to_ppdr(gene_disorder: dict[str, NDArray], threshold: float) -> dict[str, np.floating]:
    with typer.progressbar(gene_disorder.items(), length=len(gene_disorder)) as progress:
        return {gene: np.mean(score > threshold) * 100 for gene, score in progress}

def gene_to_ads(gene_disorder: dict[str, NDArray]) -> dict[str, np.floating]:
    with typer.progressbar(gene_disorder.items(), length=len(gene_disorder)) as progress:
        return {gene: np.mean(score) for gene, score in progress}

def gene_to_std(gene_disorder: dict[str, np.ndarray]) -> dict[str, np.floating]:
    return {gene: np.std(scores) for gene, scores in gene_disorder.items()}