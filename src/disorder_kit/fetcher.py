import time

import requests

def get_raw_pdb(uid: str) -> str:
    '''
    Download PDB from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb'
    response = requests.get(url = url)
    return response.text

def get_pLDDT(uid: str) -> list:
    '''
    Download pLDDT from AlphaFold.
    '''
    url = f'https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-confidence_v6.json'
    response = requests.get(url = url)
    return response.json()['confidenceScore']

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