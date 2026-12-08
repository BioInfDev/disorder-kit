import time

import requests
import typer


SESSION = requests.Session()

def _get_with_retry(url: str, params: dict = None, retries: int = 5, delay: float = 0.5) -> requests.Response | None:
    for attempt in range(retries):
        try:
            response = SESSION.get(url, params=params,timeout=15)
            time.sleep(delay)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None

def get_protein_sequence(uid: str) -> str:
    '''
    Download protein FASTA sequence from UniPrtot.
    '''
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
    response = requests.get(url)
    return "".join(response.text.splitlines()[1:])

def get_pLDDT(uid: str) -> list[float] | None:
    '''
    Download pLDDT from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-confidence_v6.json'
    response = _get_with_retry(url)
    return response.json().get('confidenceScore') if response is not None else None

def get_protein_structure(uid: str) -> str | None:
    '''
    Download PDB from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb'
    response = _get_with_retry(url)
    return response.text if response is not None else None

def get_protein_sequences(gene_uid: dict[str, str], chunk_size: int = 250) -> dict[str, str]:
    """
    Download protein sequences from UniProt.
    """
    uids = list(gene_uid.values())
    uid_gene = {uid: gene for gene, uid in gene_uid.items()}
    url = "https://rest.uniprot.org/uniprotkb/accessions"
    result: dict[str, str] = {}
    chunks = [uids[i:i + chunk_size] for i in range(0, len(uids), chunk_size)]
    with typer.progressbar(chunks) as progress:
        for chunk in progress:
            params = {"accessions": ",".join(chunk), "format": "tsv", "fields": "accession,sequence"}
            response = _get_with_retry(url=url, params=params)
            for line in response.text.splitlines()[1:]:
                acc, seq = line.split("\t", 1)
                if acc in uid_gene:
                    result[uid_gene[acc]] = seq
    return result

def get_pLDDTs(gene_uid: dict[str, str]) -> dict[str, list[float]]:
    '''
    Download pLDDT from AlphaFold.
    '''
    result = {}
    with typer.progressbar(gene_uid.items()) as progress:
        for gene, uid in progress:
            plddt = get_pLDDT(uid=uid)
            if plddt:
                result[gene] = plddt
    return result

def get_protein_structures(gene_uid: dict[str, str]) -> dict[str, str]:
    '''
    Download PDB from AlphaFold.
    '''
    result = {}
    with typer.progressbar(gene_uid.items()) as progress:
        for gene, uid in progress:
            pdb = get_protein_structure(uid=uid)
            if pdb:
                result[gene] = get_protein_structure(uid=uid)
    return result