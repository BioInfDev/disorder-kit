import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from .data_models import _Disorder, OMD_BINNING, _AggregatedDisorder, Correlation


def _bar_disorder(disorder: _Disorder, binning: OMD_BINNING) -> go.Bar:
    return go.Bar(
        x=binning.labels,
        y=disorder.counts,
        text=disorder.counts,
        textposition='outside',
        textfont=dict(size=14, color='#333', weight='bold'),
        marker=dict(color=binning.bar_colors),
        width=0.7,
        name=disorder.method,
        hoverinfo='skip',
        showlegend = False
    )

def bar_disorder_grid(disorder: _AggregatedDisorder) -> go.Figure:
    fig = make_subplots(rows=2, cols=3, subplot_titles=[f'<b>{m.method}</b>' for m in disorder.methods])
    for idx, ppdr_data in enumerate(disorder.methods):
        row, col = idx // 3 + 1, idx % 3 + 1

        trace = _bar_disorder(ppdr_data, binning=disorder.binning)
        fig.add_trace(trace, row=row, col=col)
    
    fig.update_traces(marker_cornerradius=25)
    fig.update_yaxes(visible=False)
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(size=12, color='#666'))
    fig.update_layout(
        title=dict(text=f"<span style='font-size: 20px'><b>Distribution of proteins by {disorder.metric_abr} ({disorder.metric_full})</b></span>"),
        plot_bgcolor='white',
    )
    return fig

def _scatter_disorder(x_disorder: _Disorder, y_disorder: _Disorder, colors: list[str], genes: list[str], target_genes: list[str] | None, unit: str, fmt: str) -> list[go.Scatter]:
    # Main trace
    main_trace = go.Scatter(
        x=x_disorder.values,
        y=y_disorder.values,
        mode='markers',
        marker=dict(color=colors, opacity=0.5),
        text=genes,
        hovertemplate=(
            '<b>%{text}</b><br>'
            f'{x_disorder.method}: %{{x:{fmt}}}{unit}<br>'
            f'{y_disorder.method}: %{{y:{fmt}}}{unit}'
            '<extra></extra>'
        ),
        showlegend=False,
    )
    traces = [main_trace]

    # Target trace
    target_indices = [i for i, g in enumerate(genes) if g in target_genes] if target_genes else []
    if target_indices:
        target_trace = go.Scatter(
            x=[x_disorder.values[i] for i in target_indices],
            y=[y_disorder.values[i] for i in target_indices],
            mode='markers+text',
            marker=dict(
                size=12,
                color=[colors[i] for i in target_indices],
                line=dict(width=1, color='white'),
                symbol='circle',
            ),
            text=[genes[i] for i in target_indices],
            textposition='top center',
            textfont=dict(size=14, color='#333'),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{x_disorder.method}: %{{x:.1f}}%<br>"
                f"{y_disorder.method}: %{{y:.1f}}%"
                "<extra></extra>"
            ),
            showlegend=False,
        )
        traces.append(target_trace)
    return traces

def _correlation_heatmap(correlation: Correlation) -> go.Heatmap:
    return go.Heatmap(
        z=correlation.matrix,
        x=correlation.labels,
        y=correlation.labels,
        colorscale='Blues', 
        customdata=correlation.p_value,   
        zmin=0,
        zmax=1,
        text=np.round(correlation.matrix, 2),
        texttemplate='<b>%{text}</b>',
        textfont=dict(size=14),
        showscale=False,       
        hovertemplate=(
            '%{x} vs %{y}<br>'
            'Spearman: <b>%{z:.3f}</b><br>'
            'p-value: <b>%{customdata:.2e}</b>'
            '<extra></extra>'
        )
    )

def scatter_disorder_grid(disorder: _AggregatedDisorder, target_genes: list[str] | None) -> go.Figure:
    subplot_titles = [f'<b>{m1.method} vs {m2.method}</b>' for m1, m2 in disorder.paired_methods] + ['<b>Spearman Correlation</b>']
    fig = make_subplots(rows=2, cols=2, subplot_titles=subplot_titles)
    for idx, (ppdr1, ppdr2) in enumerate(disorder.paired_methods):
        row, col = idx // 2 + 1, idx % 2 + 1

        traces = _scatter_disorder(
            x_disorder=ppdr1,
            y_disorder=ppdr2,
            colors=disorder.colors,
            genes=disorder.common_genes,
            target_genes=target_genes,
            unit=disorder.unit,
            fmt=disorder.fmt
        )
        for trace in traces:
            fig.add_trace(trace, row=row, col=col)

        fig.update_xaxes(title_text=f"<b>{disorder.metric_abr}</b>-{ppdr1.method}", row=row, col=col, range=[-5, 105] if disorder.unit else [-0.05, 1.05])
        fig.update_yaxes(title_text=f"<b>{disorder.metric_abr}</b>-{ppdr2.method}", row=row, col=col, range=[-5, 105] if disorder.unit else [-0.05, 1.05])
    fig.add_trace(_correlation_heatmap(disorder.correlation), row=2, col=2)
    fig.update_yaxes(autorange='reversed', row=2, col=2)
    
    # Legend
    for label, color in zip(disorder.binning.labels, disorder.binning.scatter_colors):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='markers',
                marker=dict(size=10, color=color),
                name=label,
                showlegend=True,
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        title=dict(text=f"<span style='font-size: 20px'><b>Distribution of proteins by {disorder.metric_abr} ({disorder.metric_full})</b></span>"),
        legend=dict(title=dict(text='<b>MetaPredictor:</b>', font=dict(size=14)), y=0.5),
        template='plotly_white'
    )
    return fig

def _scatter_disorder_length(disorder: _Disorder, log_lengths: list[float], lengths: list[int], colors: list[str], genes: list[str], target_genes: list[str] | None, metric_abr: str, unit: str, fmt: str) -> list[go.Scatter]:
    # Main trace
    main_trace = go.Scatter(
        x=log_lengths,
        y=disorder.values,
        mode='markers',
        marker=dict(color=colors, opacity=0.5),
        text=genes,
        customdata=lengths,
        hovertemplate=(
            '<b>%{text}</b><br>'
            '<b>Length:</b>: %{customdata} aa<br>'
            '<b>LogL</b>: %{x:.2f}<br>'
            f'<b>{disorder.method}: %{{y:{fmt}}}{unit}'
            '<extra></extra>'
        ),
        showlegend=False,
    )
    traces = [main_trace]

    # Target trace
    target_indices = [i for i, g in enumerate(genes) if g in target_genes] if target_genes else []
    if target_indices:
        target_trace = go.Scatter(
            x=[log_lengths[i] for i in target_indices],
            y=[disorder.values[i] for i in target_indices],
            mode='markers+text',
            marker=dict(
                size=12,
                color=[colors[i] for i in target_indices],
                line=dict(width=1, color='white'),
                symbol='circle',
            ),
            text=[genes[i] for i in target_indices],
            customdata=[lengths[i] for i in target_indices],
            textposition='top center',
            textfont=dict(size=14, color='#333'),
            hovertemplate=(
                '<b>%{text}</b><br>'
                '<b>Length:</b>: %{customdata} aa<br>'
                '<b>LogL</b>: %{x:.2f}<br>'
                f'<b>{disorder.method}: %{{y:{fmt}}}{unit}'
                '<extra></extra>'
            ),
            showlegend=False,
        )
        traces.append(target_trace)
    return traces

def scatter_disorder_length_grid(disorder: _AggregatedDisorder, target_genes: list[str] | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f'<b>{m.method}</b>' for m in disorder.methods])
    for idx, method_data in enumerate(disorder.methods):
        row, col = idx // 2 + 1, idx % 2 + 1

        traces = _scatter_disorder_length(
            disorder=method_data,
            log_lengths=disorder.log_lengths,
            lengths=disorder.lengths,
            colors=disorder.colors,
            genes=disorder.common_genes,
            metric_abr=disorder.metric_abr,
            unit=disorder.unit,
            fmt=disorder.fmt,
            target_genes=target_genes,
        )
        for trace in traces:
            fig.add_trace(trace, row=row, col=col)

        fig.update_xaxes(title_text='<b>log10(Length)</b>', row=row, col=col)
        fig.update_yaxes(title_text=f'<b>{disorder.metric_abr}</b>-{method_data.method}', row=row, col=col, range=[-5, 105] if disorder.unit else [-0.05, 1.05])

    # Legend
    for label, color in zip(disorder.binning.labels, disorder.binning.scatter_colors):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='markers',
                marker=dict(size=10, color=color),
                name=label,
                showlegend=True,
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        title=dict(text=(f"<span style='font-size: 20px'><b>Distribution of proteins by {disorder.metric_abr} and sequence length</b></span><br>")),
        legend=dict(title=dict(text='<b>MetaPredictor:</b>', font=dict(size=14)), y=0.5),
        template='plotly_white'
    )
    return fig