import plotly.graph_objects as go

from contracts import Axis, TargetSpec, TasteVector, finite_nonnegative


LABELS = {
    Axis.SWEET: "단맛",
    Axis.SALTY: "짠맛",
    Axis.SOUR: "신맛",
    Axis.BITTER: "쓴맛",
    Axis.UMAMI: "감칠맛",
}
REFERENCE_AXES = (Axis.SOUR, Axis.BITTER)


def target_ratios(original: TasteVector, target: TargetSpec) -> dict[Axis, float | None]:
    return {
        axis: None if ratio is None else finite_nonnegative(ratio * (1 + target.changes.get(axis, 0)))
        for axis, ratio in original.normalized().ratios.items()
    }


def radar_chart(
    original: TasteVector, target: TargetSpec | None, revised: TasteVector | None
) -> go.Figure:
    labels = list(LABELS.values())
    closed_labels = labels + labels[:1]
    figure = go.Figure()
    figure.add_scatterpolar(
        r=[1] * 6, theta=closed_labels, name="기준 1.0",
        mode="lines", line=dict(color="#85968D", dash="dot", width=1), hoverinfo="skip",
    )
    series = [
        ("기존 레시피", original.normalized().ratios, "#557499", "rgba(85,116,153,0.14)"),
    ]
    if revised is not None:
        series.append(("조정 결과", revised.normalized().ratios, "#087457", "rgba(8,116,87,0.14)"))
    if target is not None:
        series.append(("입력한 목표", target_ratios(original, target), "#A35423", None))

    for name, ratios, color, fill in series:
        values = [ratios.get(axis) for axis in LABELS]
        figure.add_scatterpolar(
            r=values + values[:1], theta=closed_labels, name=name,
            mode="lines+markers" if fill else "lines",
            line=dict(color=color, width=2, dash="solid" if fill else "dash"),
            marker=dict(color=["#85968D" if axis in REFERENCE_AXES else color
                               for axis in [*LABELS, next(iter(LABELS))]], size=6),
            fill="toself" if fill and all(value is not None for value in values) else "none",
            fillcolor=fill,
            hovertemplate="%{theta} %{r:.2f}<extra>%{fullData.name}</extra>",
        )
    maximum = max(value for trace in figure.data for value in trace.r if value is not None)
    figure.update_layout(
        height=385, margin=dict(l=48, r=48, t=26, b=16),
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="#F7FAF8",
            radialaxis=dict(range=[0, max(1.5, maximum + 0.15)], gridcolor="#DCE6E0"),
            angularaxis=dict(
                categoryorder="array", categoryarray=labels, direction="clockwise",
                rotation=90, gridcolor="#DCE6E0",
                tickvals=labels, ticktext=[
                    f'<span style="color:#64736B">{label}</span>' if axis in REFERENCE_AXES
                    else label for axis, label in LABELS.items()
                ],
            ),
        ),
    )
    return figure
