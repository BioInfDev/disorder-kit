import json
from pathlib import Path
from typing import Annotated

import typer

from .. import fetcher
from . import core, data_models, figure

app = typer.Typer()


@app.command()
def compare(
    tsv: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help='Path to the TSV with Gene and Uniprot columns')],
    output: Annotated[Path, typer.Argument(dir_okay=True, help='Path to output folder')],
    window: Annotated[int, typer.Option('-w', '--window', help='Smoothing window size in residues')] = 25
):
    output_cache = output / 'cache'   
    for folder in (output, output_cache):
        folder.mkdir(parents=True, exist_ok=True)
     
    seqs_json = output_cache / f'{tsv.stem}_seqs.json'
    pdbs_json = output_cache / f'{tsv.stem}_pdbs.json'
    plddt_json = output_cache / f'{tsv.stem}_plddts.json'

    aiupred_npz = output_cache / f'{tsv.stem}_aiupred.npz'
    ppdr_aiupred_npz = output_cache / f'{tsv.stem}_ppdr_aiupred.npz'
    ads_aiupred_npz = output_cache / f'{tsv.stem}_ads_aiupred.npz'
    plddt_npz = output_cache / f'{tsv.stem}_plddt.npz'
    ppdr_plddt_npz = output_cache / f'{tsv.stem}_ppdr_plddt.npz'
    ads_plddt_npz = output_cache / f'{tsv.stem}_ads_plddt.npz'
    rsa_npz = output_cache / f'{tsv.stem}_rsa.npz'
    ppdr_rsa_npz = output_cache / f'{tsv.stem}_ppdr_rsa.npz'
    ads_rsa_npz = output_cache / f'{tsv.stem}_ads_rsa.npz'
    meta_npz = output_cache / f'{tsv.stem}_metascore.npz'
    ppdr_meta_npz = output_cache / f'{tsv.stem}_ppdr_metascore.npz'
    ads_meta_npz = output_cache / f'{tsv.stem}_ads_metascore.npz'

    '''
    Profiler
    '''
    typer.echo('Retrieving UniProt identifiers...')
    gene_uid = core.gene_to_uid(tsv)
    typer.echo(f'└── {len(gene_uid)} UniProt identifiers were obtained.\n')

    # Download
    gene_seq = core.cache_or_load_json(
        path=seqs_json,
        fetch_function=lambda: fetcher.get_protein_sequences(gene_uid),
        compute_msg="Downloading protein sequences from the UniProt database...",
        load_msg="Cache detected for protein sequences. Loading from cache...",
    )
    gene_plddt = core.cache_or_load_json(
        plddt_json, lambda: fetcher.get_pLDDTs(gene_uid),
        'Downloading pLDDT scores from AlphaFold DB...', 'Cache detected for pLDDT scores. Loading from cache...'
    )
    gene_pdb = core.cache_or_load_json(
        pdbs_json, lambda: fetcher.get_protein_structures(gene_uid),
        'Downloading protein structures from AlphaFold DB...', 'Cache detected for protein structures. Loading from cache...',
    )

    # AIUPred
    gene_aiupred = core.cache_or_load_npz(
        aiupred_npz, lambda: core.gene_to_aiupred(gene_seq),
        'Processing AIUPred...', 'AIUPred cache detected. Loading from cache...'
    )
    gene_aiupred_ppdr = core.cache_or_load_npz(
        ppdr_aiupred_npz, lambda: core.gene_to_ppdr(gene_aiupred, 0.5),
        'Calculating disorder percentage based on AIUPred...', 'Disorder percentage based on AIUPred cache detected. Loading from cache...',
    )
    gene_aiupred_ads = core.cache_or_load_npz(
        ads_aiupred_npz, lambda: core.gene_to_ads(gene_aiupred),
        'Calculating average disorder score based on AIUPred...', 'Average disorder score based on AIUPred cache detected. Loading from cache...'
    )

    # pLDDT
    gene_plddt_disorder = core.cache_or_load_npz(
        plddt_npz, lambda: core.gene_to_plddt_disorder(gene_plddt, window=window),
        'Processing pLDDT-predictor...', 'pLDDT-predictor cache detected. Loading from cache...'
    )
    gene_plddt_disorder_ppdr = core.cache_or_load_npz(
        ppdr_plddt_npz, lambda: core.gene_to_ppdr(gene_plddt_disorder, 0.312),
        'Calculating disorder percentage based on pLDDT...', 'Disorder percentage based on pLDDT cache detected. Loading from cache...'
    )
    gene_plddt_disorder_ads = core.cache_or_load_npz(
        ads_plddt_npz, lambda: core.gene_to_ads(gene_plddt_disorder),
        'Calculating average disorder score based on pLDDT...', 'Average disorder score based on pLDDT cache detected. Loading from cache...'
    )

    # RSA
    gene_rsa_disorder = core.cache_or_load_npz(
        rsa_npz, lambda: core.gene_to_rsa_disorder(gene_pdb, window=window),
        'Processing RSA-predictor...', 'RSA-predictor cache detected. Loading from cache...'
    )
    gene_rsa_disorder_ppdr = core.cache_or_load_npz(
        ppdr_rsa_npz, lambda: core.gene_to_ppdr(gene_rsa_disorder, 0.581),
        'Calculating disorder percentage based on RSA...', 'Disorder percentage based on RSA cache detected. Loading from cache...'
    )
    gene_rsa_disorder_ads = core.cache_or_load_npz(
        ads_rsa_npz, lambda: core.gene_to_ads(gene_rsa_disorder),
        'Calculating average disorder score based on RSA...', 'Average disorder score based on RSA cache detected. Loading from cache...',
    )

    # MetaPredictor
    gene_meta = core.cache_or_load_npz(
        meta_npz, lambda: core.gene_to_metapredictor(gene_aiupred, gene_plddt_disorder, gene_rsa_disorder),
        'Processing MetaPredictor...', 'MetaPredictor cache detected. Loading from cache...'
    )
    gene_meta_ppdr = core.cache_or_load_npz(
        ppdr_meta_npz, lambda: core.gene_to_ppdr(gene_meta, 0.5),
        'Calculating disorder percentage based on MetaPredictor...', 'Disorder percentage based on MetaPredictor cache detected. Loading from cache...'
    )
    gene_meta_ads = core.cache_or_load_npz(
        ads_meta_npz, lambda: core.gene_to_ads(gene_meta),
        'Calculating average disorder score based on MetaPredictor...', 'Average disorder score based on MetaPredictor cache detected. Loading from cache...'
    )

    # STD
    gene_aiupred_std = core.gene_to_std(gene_aiupred)
    gene_plddt_disorder_std = core.gene_to_std(gene_plddt_disorder)
    gene_rsa_disorder_std = core.gene_to_std(gene_rsa_disorder)
    gene_meta_std = core.gene_to_std(gene_meta)

    '''
    Figure
    '''
    gene_lengths = {gene: len(seq) for gene, seq in gene_seq.items()}

    highlight_genes = core.highlight_genes(tsv)
    ppdr = data_models.PPDR(lengths=gene_lengths, aiupred=gene_aiupred_ppdr, plddt=gene_plddt_disorder_ppdr, rsa=gene_rsa_disorder_ppdr, meta=gene_meta_ppdr)
    ads = data_models.ADS(lengths=gene_lengths, aiupred=gene_aiupred_ads, plddt=gene_plddt_disorder_ads, rsa=gene_rsa_disorder_ads, meta=gene_meta_ads)
    std = data_models.STD(lengths=gene_lengths, aiupred=gene_aiupred_std, plddt=gene_plddt_disorder_std, rsa=gene_rsa_disorder_std, meta=gene_meta_std)
    
    fig = figure.bar_disorder_grid(disorder=ppdr)
    fig.write_html(output / 'BAR_PPDR.html')
    fig = figure.scatter_disorder_grid(disorder=ppdr, target_genes=highlight_genes)
    fig.write_html(output / 'SCATTER_PPDR.html')
    fig = figure.scatter_disorder_length_grid(disorder=ppdr, target_genes=highlight_genes)
    fig.write_html(output / 'SCATTER_PPDR_LogL.html')
    fig = figure.heatmap_disorder_length_grid(disorder=ppdr, target_genes=highlight_genes)
    fig.write_html(output / 'HEATMAP_PPDR_LogL.html')

    fig = figure.bar_disorder_grid(disorder=ads)
    fig.write_html(output / 'BAR_ADS.html')
    fig = figure.scatter_disorder_grid(disorder=ads, target_genes=highlight_genes)
    fig.write_html(output / 'SCATTER_ADS.html')
    fig = figure.scatter_disorder_length_grid(disorder=ads, target_genes=highlight_genes)
    fig.write_html(output / 'SCATTER_ADS_LogL.html')
    fig = figure.heatmap_disorder_length_grid(disorder=ads, target_genes=highlight_genes)
    fig.write_html(output / 'HEATMAP_ADS_LogL.html')
    fig = figure.scatter_ads_std_grid(ads, std, target_genes=highlight_genes)
    fig.write_html(output / 'SCATTER_ADS_STD.html')
    fig = figure.heatmap_ads_std_grid(ads, std, target_genes=highlight_genes)
    fig.write_html(output / 'HEATMAP_ADS_STD.html')

    ppdr_corr = ppdr.correlation.to_df()
    ads_corr = ads.correlation.to_df()
    ppdr_corr.to_csv(output / 'PPDR_CORR')
    ads_corr.to_csv(output / 'ADS_CORR')

    ppdr_df = ppdr.to_df()
    ads_df = ads.to_df()
    ppdr_df.to_csv(output / 'PPDR_SUMMARY')
    ads_df.to_csv(output / 'ADS_SUMMARY')

    
if __name__ == '__main__':
    app()