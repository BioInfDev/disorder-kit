import time

import requests

import time
import requests

SESSION = requests.Session()

def _get_with_retry(url: str, retries: int = 5, delay: float = 0.5) -> requests.Response | None:
    for attempt in range(retries):
        try:
            response = SESSION.get(url, timeout=15)
            time.sleep(delay)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))  # Ждём 2с, 4с, 6с... при сбое DNS/сети
    return None

def get_raw_pdb(uid: str) -> str | None:
    '''
    Download PDB from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb'
    response = _get_with_retry(url)
    return response.text if response is not None else None


def get_pLDDT(uid: str) -> list[float] | None:
    '''
    Download pLDDT from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-confidence_v6.json'
    response = _get_with_retry(url)
    return response.json().get('confidenceScore') if response is not None else None

def get_protein_sequence(uid: str) -> str:
    '''
    Download protein FASTA sequence from UniPrtot.
    '''
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
    response = requests.get(url)
    return "".join(response.text.splitlines()[1:])


def get_protein_sequences(uids: list, chunk_size: int = 500) -> str:
    '''
    Download protein FASTA sequences from UniPrtot.
    '''
    url = f"https://rest.uniprot.org/uniprotkb/accessions"
    result = {}
    for i in range(0, len(uids), 500):
        chunk = uids[i:i + chunk_size]
        response = requests.get(url = url, params = {'accessions': ','.join(chunk), 'format': 'tsv', 'fields': 'gene_primary, sequence'})
        for line in response.text.splitlines()[1:]:
            gene, seq = line.split("\t", 1)
            result[gene] = seq
    return result