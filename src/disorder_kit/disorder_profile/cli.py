from typing import Annotated

import typer

from .. import fetcher
from . import core, figure


app = typer.Typer()

GeneArgument = Annotated[str, typer.Argument(help='Gene symbol')]
UidArgument = Annotated[str, typer.Argument(help='UniProt accession ID')]
WindowOption = Annotated[int, typer.Option('-w', '--window', help='Smoothing window size in residues')]

@app.command('aiupred')
def aiupred_disorder(gene: GeneArgument, uid: UidArgument):
    sequence = fetcher.get_protein_sequence(uid=uid)
    predictor = core.aiupred_predictor(sequence=sequence)
    fig = figure.figure_disorder(gene=gene, predictor=predictor)
    fig.write_html(f'{gene}_{predictor.predictor}_disorder.html')

@app.command('plddt')
def plddt_disorder(gene: GeneArgument, uid: UidArgument, window: WindowOption = 25):    
    plddt_score = fetcher.get_pLDDT(uid=uid)
    predictor = core.plddt_predictor(plddt=plddt_score, window=window)
    fig = figure.figure_disorder(gene=gene, predictor=predictor)
    fig.write_html(f'{gene}_{predictor.predictor}_disorder.html')

@app.command('rsa')
def rsa_disorder(gene: GeneArgument, uid: UidArgument, window: WindowOption = 25):
    raw_pdb = fetcher.get_protein_structure(uid=uid)
    predictor = core.rsa_predictor(raw_pdb=raw_pdb, window=window)
    fig = figure.figure_disorder(gene=gene, predictor=predictor)
    fig.write_html(f'{gene}_{predictor.predictor}_disorder.html')

@app.command('meta')
def meta_disorder(gene: GeneArgument, uid: UidArgument, window: WindowOption = 25):
    sequence = fetcher.get_protein_sequence(uid=uid)
    plddt_score = fetcher.get_pLDDT(uid=uid)
    raw_pdb = fetcher.get_protein_structure(uid=uid)

    metapredictor = core.meta_predictor(sequence=sequence, plddt=plddt_score, raw_pdb=raw_pdb, window=window)
    fig = figure.figure_metadisorder(gene=gene, metapredictor=metapredictor)
    fig.write_html(f'{gene}_MetaPredictor_disorder.html')


if __name__ == '__main__':
    app()