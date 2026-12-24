from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from experiments.summary import (
    cal,
    groups,
    models,
    policies,
    summary,
    numerics,
    calibration,
    metrics,
)

colors = ["#233959", "#ce653c", "#758b19", "#048980", "#7453b5", "#c34373"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": colors[0],
        "axes.labelcolor": colors[0],
        "font.size": 11,
        "axes.prop_cycle": plt.cycler(color=colors),
    }
)
days = np.array(cal["days"])
x = np.log(np.array(cal["strikes"]))
y = np.broadcast_to(np.log10(days[:, None]), x.shape)
surfaces = {"SSVI target": np.array(cal["target"])}
for model in models:
    surfaces[model] = np.mean([r["iv"][model] for r in cal["runs"]], 0)


def save(name):
    plt.savefig(f"reports/figures/{name}.png", dpi=160, bbox_inches="tight")
    plt.close()


def static():
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(
        x,
        y,
        100 * surfaces["SSVI target"],
        cmap="viridis",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set(
        xlabel="Log strike",
        ylabel="Days (log)",
        zlabel="IV (%)",
        yticks=np.log10(days),
        yticklabels=days,
        title="Synthetic SSVI quotes",
    )
    ax.view_init(24, 40)
    save("surface")
    skew = numerics["skew"]
    d = np.array(skew["days"])
    values = np.mean([r[0] for r in skew["runs"]], 0)
    plt.figure(figsize=(7, 4))
    plt.loglog(d, values, "o", label="Conditional MC")
    plt.loglog(d, values[0] * (d / d[0]) ** (-0.4), "--", label="Asymptotic slope −0.4")
    plt.xlabel("Days to expiry")
    plt.ylabel("Absolute ATM skew")
    plt.legend()
    save("skew")
    plt.figure(figsize=(8, 4))
    for policy in ["Delta", "Fixed band", "Entropic", "CVaR99"]:
        counts = np.sum([r["hist"] for r in groups["Call", 30, policy]], 0)
        plt.stairs(counts / 60000, np.linspace(-0.2, 0.2, 121), label=policy)
    plt.xlim(-0.10, 0.06)
    plt.xlabel("Net P&L per call at 30 bp")
    plt.ylabel("Probability per bin")
    plt.legend()
    save("pnl")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    costs = [0, 5, 15, 30]
    for ax, m, title in zip(axes, [6, 5], ["Unchanged position (%)", "Mean turnover"]):
        for p in ["Delta", "Fixed band", "Entropic", "CVaR99"]:
            values = np.array([summary(("Call", bp, p))[m, 0] for bp in costs])
            ax.plot(costs, values * (100 if m == 6 else 1), "o-", label=p)
        ax.set(xlabel="Cost (bp)", xticks=costs, title=title)
    axes[0].legend(fontsize=8, ncol=2)
    save("band")


def panel(fig, labels, div_id, cdn=False):
    buttons = [
        dict(
            label=str(label),
            method="update",
            args=[{"visible": [i == j for j in range(len(labels))]}],
        )
        for i, label in enumerate(labels)
    ]
    fig.update_layout(
        template="plotly_white",
        height=440,
        margin=dict(l=65, r=35, b=70, t=65),
        font=dict(color=colors[0], size=13),
        updatemenus=(
            [dict(buttons=buttons, x=0, xanchor="left", y=1.18)] if buttons else []
        ),
    )
    return fig.to_html(
        include_plotlyjs="cdn" if cdn else False,
        full_html=False,
        div_id=div_id,
        config={"displaylogo": False, "responsive": True},
    )


def dashboard():
    surface = go.Figure()
    for name, v in surfaces.items():
        surface.add_surface(
            x=x.tolist(),
            y=y.tolist(),
            z=(100 * v).tolist(),
            visible=name == "SSVI target",
            colorscale="Viridis",
            colorbar_title="IV %",
            customdata=np.broadcast_to(days[:, None], x.shape).tolist(),
            hovertemplate="Log strike %{x:.3f}<br>%{customdata} days<br>IV %{z:.2f}%<extra></extra>",
        )
    surface.update_layout(
        scene=dict(
            xaxis_title="Log strike",
            yaxis=dict(
                title="Days", tickvals=np.log10(days).tolist(), ticktext=days.tolist()
            ),
            zaxis_title="IV (%)",
        )
    )
    errors = go.Figure()
    for name, color in zip(models, colors):
        errors.add_scatter(
            x=days.tolist(),
            y=calibration(name)[:-1, 0].tolist(),
            name=name,
            line_color=color,
        )
    errors.update_layout(
        xaxis=dict(type="log", tickvals=days.tolist(), title="Days"),
        yaxis_title="IV RMSE (bp)",
        legend=dict(orientation="h", y=1.25),
    )
    hedge = go.Figure()
    labels = []
    for claim in ["Call", "Asian", "Barrier"]:
        for bp in [30, 15, 5, 0]:
            stats = np.array([summary((claim, bp, p)) for p in policies])
            for j in [3, 2, 0, 1, 4, 5, 6, 7]:
                labels.append(f"{claim} · {bp} bp · {metrics[j]}")
                mean, low, high = stats[:, j, :].T
                hedge.add_bar(
                    x=policies,
                    y=mean.tolist(),
                    visible=len(labels) == 1,
                    marker_color=colors,
                    error_y=dict(
                        type="data",
                        array=(high - mean).tolist(),
                        arrayminus=(mean - low).tolist(),
                    ),
                )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Derivatives lab</title>
 <style>body{margin:0 auto;padding:3vw;max-width:1350px;background:#f0f4f6;color:#193451;font:16px system-ui}h1{font-size:clamp(26px,4vw,52px);letter-spacing:-.045em;margin:.2em 0}section{background:white;border-radius:14px;min-width:0;padding:12px}h2,p{margin:12px}p{color:#486279;line-height:1.5}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:18px;margin:26px 0}b{color:#007869}</style>
 <b>QUANTITATIVE RESEARCH / SYNTHETIC DATA</b><h1>Volatility &amp; hedge risk</h1>
 Six maturities · Eleven strikes per expiry · Three seeds
 <main><section><h2>Implied volatility</h2>"""
    html += (
        panel(surface, surfaces, "surface", True)
        + "</section><section><h2>Calibration error</h2>"
        + panel(errors, [], "errors")
        + "</section></main>"
    )
    html += (
        "<section><h2>Discrete hedging</h2><p>Select claim, cost and metric. Bars show seed means with 95% bootstrap intervals. CVaR measures loss. Stay is the fraction of active rebalances without a trade.</p>"
        + panel(hedge, labels, "hedges")
        + "</section></html>"
    )
    assert len(html.encode()) < 300000
    Path("dashboard/index.html").write_text(html)


if __name__ == "__main__":
    static()
    dashboard()
