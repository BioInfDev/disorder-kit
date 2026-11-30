import plotly.graph_objects as go

from .core import MetaPredictor, Predictor


def figure_metadisorder(gene: str, metapredictor: MetaPredictor) -> go.Figure:
    x = list(range(1, len(metapredictor.mean_score) + 1))
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=metapredictor.min_score,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=metapredictor.max_score,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(31, 119, 180, 0.25)',
            name='Min-Max Range',
            hoverinfo='skip',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=metapredictor.mean_score,
            mode='lines',
            line=dict(color='#165582', width=2),
            name='Mean Disorder Score',
            hovertemplate=f'Gene: {gene}<br>Position: %{{x}}<br>Disorder Score: %{{y:.3f}}<extra></extra>',
        )
    )

    fig.update_layout(
        title=dict(text='<span style="font-size:24px"><b>MetaPredictor Disorder Score</b></span>'),
        xaxis_title=gene,
        yaxis_title='Disorder Score',
        template='plotly_white',
    )
    return fig

def figure_disorder(gene: str, predictor: Predictor) -> go.Figure:
    fig = go.Figure(go.Scatter(
            x=list(range(1, len(predictor.score) + 1)),
            y=predictor.score,
            mode='lines',
            line=dict(color='#165582', width=2),
            hovertemplate=f'Gene: {gene}<br>Position: %{{x}}<br>Disorder Score: %{{y:.3f}}<extra></extra>',
        )
    )

    fig.update_layout(
        title=dict(text=f'<span style="font-size:24px"><b>{predictor.predictor} Disorder Score</b></span>'),
        xaxis_title=gene,
        yaxis_title='Disorder Score',
        template='plotly_white',
    )
    return fig