"""Grafico generico de series temporais: um SVG por coluna, com regressao linear e Mann-Kendall."""
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from pymannkendall import original_test
from sklearn.linear_model import LinearRegression

import style  # noqa: F401  (aplica o estilo global)


def _readable_y_axis(ax, values) -> None:
    """
    Eixo y legivel. Sem isso, o matplotlib da' zoom de +-5% numa serie constante: 2 instancias
    viram ticks "1.950 ... 2.000" (lido como dois mil) e um 0% ganha ticks negativos.
    """
    low, high = values.min(), values.max()
    if high - low < 1e-9:  # constante: escala de 0 ate' um pouco acima do valor
        top = abs(high) * 1.2 if high else 1
        ax.set_ylim(min(0, low * 1.2), max(top, 0) or 1)
    elif low >= 0 and ax.get_ylim()[0] < 0:  # metrica nao negativa: sem ticks negativos
        ax.set_ylim(bottom=0)
    if ((values % 1) == 0).all():  # contagens: so' ticks inteiros
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def plot(df, folder, title, ylabel=None, highlight=None) -> int:
    """
    Um grafico por coluna de `df` (indice = date_time), em <folder>/plots_img/<title>-<coluna>.svg.

    :param ylabel: rotulo do eixo y: dict {coluna: rotulo}, ou texto com "{col}" (padrao: o nome da coluna).
    :param highlight: faixas [(inicio, fim, cor, alpha)] com datetimes (fim None = ate' o ultimo dado),
                      ver phases.highlight_intervals.
    """
    if df is None or df.empty:
        return 0
    print(f"Plotting {title}")
    t0 = df.index[0]
    df = df.fillna(0)
    df.index = (df.index - t0).total_seconds() / 3600
    hours = lambda moment: df.index[-1] if moment is None else (moment - t0).total_seconds() / 3600

    for col in df.columns:
        label = ylabel.get(col, col) if isinstance(ylabel, dict) else (ylabel or "{col}").format(col=col)
        ax = df.plot(y=col, legend=False, ylabel=label, figsize=(10, 10), style="k", linewidth=5)
        ax.set_xlabel("Time(h)", labelpad=15)

        if highlight:  # as faixas nao mudam os limites do eixo x
            x_limits = ax.get_xlim()
            for start, end, color, alpha in highlight:
                ax.axvspan(hours(start), hours(end), color=color, alpha=alpha)
            ax.set_xlim(x_limits)

        _readable_y_axis(ax, df[col])
        x = df.index.to_numpy().reshape((-1, 1))
        ax.plot(x, LinearRegression().fit(x, df[col]).predict(x), color="red", linewidth=5)
        trend = original_test(df[col])
        ax.text(0.95, 0.05, f"trend: {trend.trend}\np-value: {trend.p:.4f}\nz: {trend.z:.4f}", transform=ax.transAxes,
                fontsize=25, verticalalignment="bottom", horizontalalignment="right",
                bbox=dict(boxstyle="round", alpha=0.8, color="white"))

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        ax.get_figure().savefig(folder.joinpath("plots_img", f"{title}-{col}.svg"), bbox_inches="tight", dpi=300,
                                format="svg")
        plt.close("all")
    return 1


def plot_bars(df, folder, title, ylabel, xlabel) -> int:
    """
    Barras agrupadas (uma por coluna numerica de `df`, um grupo por linha), em <folder>/plots_img/<title>.svg.
    Para resumos com poucos pontos (por periodo de stress, por aplicacao), sem regressao nem Mann-Kendall.
    """
    if df is None or df.empty:
        return 0
    values = df.select_dtypes("number")
    if values.empty:
        return 0
    print(f"Plotting {title}")
    ax = values.plot.bar(figsize=(12, 10), rot=0, edgecolor="black")
    ax.set_xlabel(xlabel, labelpad=15)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%g", fontsize=14)
    ax.get_figure().savefig(folder.joinpath("plots_img", f"{title}.svg"), bbox_inches="tight", dpi=300, format="svg")
    plt.close("all")
    return 1


OVERHEAD_PANELS = [  # (coluna, titulo do painel, nome na tabela, como na Tabela VI do artigo)
    ("cpu", "Monitoring CPU (% of one core)", "CPU (%)"),
    ("mem", "Collector memory (% of RAM)", "Memory %"),
    ("rss", "Collector physical memory (MB)", "Memory (MB)"),
    ("swap", "Collector swap used (MB)", "Swap (MB)"),
]


def plot_monitoring_overhead(df, folder, highlight=None) -> int:
    """
    Resumo do custo do monitoramento numa figura (como a Figura 16 e a Tabela VI do artigo): CPU total
    e por parte, memoria do coletor e uma tabela com media, desvio e Mann-Kendall. Tambem grava a
    tabela em <folder>/monitoring_overhead.csv.
    """
    if df is None or df.empty:
        return 0
    print("Plotting Monitoring overhead")
    t0 = df.index[0]
    hours = (df.index - t0).total_seconds() / 3600
    end = hours[-1]
    to_h = lambda moment: end if moment is None else (moment - t0).total_seconds() / 3600

    def bands(ax):
        x_limits = ax.get_xlim()
        for start, stop, color, alpha in highlight or []:
            ax.axvspan(to_h(start), to_h(stop), color=color, alpha=alpha)
        ax.set_xlim(x_limits)

    panels = [panel for panel in OVERHEAD_PANELS if panel[0] in df]
    fig, axes = plt.subplots(2, 3, figsize=(30, 18))
    axes = list(axes.flat)
    slots = [axes[0], axes[2], axes[3], axes[4]]
    for ax in slots[len(panels):]:  # ex.: resultados antigos sem o swap do coletor
        ax.axis("off")
    rows = []
    for ax, (col, title, short) in zip(slots, panels):
        values = df[col].fillna(0)
        ax.plot(hours, values, "k", linewidth=3)
        x = hours.to_numpy().reshape((-1, 1))
        ax.plot(hours, LinearRegression().fit(x, values).predict(x), color="red", linewidth=3)
        trend = original_test(values)
        ax.set_title(title)
        ax.set_xlabel("Time(h)")
        _readable_y_axis(ax, values)
        bands(ax)
        ax.text(0.95, 0.05, f"trend: {trend.trend}\nz: {trend.z:.2f}", transform=ax.transAxes, fontsize=20,
                verticalalignment="bottom", horizontalalignment="right",
                bbox=dict(boxstyle="round", alpha=0.8, color="white"))
        rows.append({"metric": short, "mean": values.mean(), "std": values.std(), "min": values.min(),
                     "max": values.max(), "trend": trend.trend, "z": trend.z, "p": trend.p})

    parts = [col for col in df.columns if col.startswith("cpu_")]
    ax = axes[1]  # CPU por parte, empilhada
    ax.stackplot(hours, *[df[col].fillna(0) for col in parts], labels=[col.removeprefix("cpu_") for col in parts])
    ax.set_title("Monitoring CPU by part (% of one core)")
    ax.set_xlabel("Time(h)")
    ax.legend(fontsize=16, loc="upper right")
    _readable_y_axis(ax, df["cpu"].fillna(0))
    bands(ax)

    table = pd.DataFrame(rows)
    table.to_csv(folder.joinpath("monitoring_overhead.csv"), sep=";", index=False, float_format="%.4f")
    ax = axes[5]
    ax.axis("off")
    cells = [[row["metric"], f"{row['mean']:.2f} ± {row['std']:.2f}", f"{row['max']:.2f}",
              f"{row['trend']} (z={row['z']:.2f})"] for row in rows]
    tab = ax.table(cellText=cells, colLabels=["Metric", "Mean ± Std", "Max", "Mann-Kendall"], loc="center",
                   cellLoc="center", colWidths=[0.22, 0.26, 0.14, 0.38])
    tab.auto_set_font_size(False)
    tab.set_fontsize(20)
    tab.scale(1, 4)
    ax.set_title("Summary (as Table VI of the paper)")
    for spine_ax in axes:
        for spine in spine_ax.spines.values():
            spine.set_linewidth(1.5)
    fig.suptitle(f"Monitoring overhead - {folder.name}")
    fig.tight_layout()
    fig.savefig(folder.joinpath("plots_img", "Monitoring overhead.svg"), bbox_inches="tight", dpi=300, format="svg")
    plt.close("all")
    return 1
