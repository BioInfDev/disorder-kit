import tempfile
import warnings
from typing import NamedTuple

import numpy as np
from aiupred import AIUPred
from Bio.PDB import DSSP, PDBParser
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d


class MetaPredictor(NamedTuple):
    aiupred_score: NDArray
    plddt_score: NDArray
    rsa_score: NDArray
    mean_score: NDArray
    min_score: NDArray
    max_score: NDArray

class Predictor(NamedTuple):
    predictor: str
    score: NDArray

def smooth_disorder(disorder_score:  list[float] | NDArray, window: int) -> NDArray:
    return uniform_filter1d(disorder_score, size=window, mode="mirror")

def aiupred_predictor(sequence: str) -> Predictor:
    predictor = AIUPred()
    return Predictor( 
        predictor='AIUPred',
        score=predictor.predict_disorder(sequence)
    )

def plddt_predictor(plddt: list[float], window: int) -> Predictor:
    disorder_score = [1 - score/100 for score in plddt]
    return Predictor(
        predictor='pLDDT',
        score=smooth_disorder(disorder_score=disorder_score, window=window)
    )

def rsa_predictor(raw_pdb: str, window: int) -> Predictor:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb") as tmp_file:
        tmp_file.write(raw_pdb)
        tmp_file.flush()

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('', tmp_file.name)[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dssp = DSSP(structure, tmp_file.name, dssp='mkdssp', file_type='PDB')
            dssp_dict = dict(dssp)

    rsa = []
    for residue in structure.get_residues():
        rsa.append(float(dssp_dict.get((residue.get_full_id()[2], residue.id))[3]))
    return Predictor(
        predictor='RSA',
        score=smooth_disorder(disorder_score=rsa, window=window)
    )

def meta_predictor(sequence: str, plddt: list[float], raw_pdb: str, window: int) -> MetaPredictor:
    aiupred_score = aiupred_predictor(sequence=sequence).score
    plddt_score = plddt_predictor(plddt=plddt, window=window).score
    rsa_score = rsa_predictor(raw_pdb=raw_pdb, window=window).score
    scores = np.vstack([aiupred_score, plddt_score, rsa_score])
    return MetaPredictor(
        aiupred_score=aiupred_score, 
        plddt_score=plddt_score, 
        rsa_score=rsa_score, 
        mean_score=np.mean(scores, axis=0),
        min_score=np.min(scores, axis=0),
        max_score=np.max(scores, axis=0)
    )
