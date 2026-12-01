"""
Estilo e primitivas de figura.

Paleta validada para daltonismo (deuteranopia/protanopia/tritanopia) com o
validador do guia de dataviz. Os 4 grupos clínicos usam os slots 1/2/3/7, que
passam em *todos* os pares (pior par CVD ΔE 9.2, visão normal ΔE 16.3) — e não
os 4 primeiros slots, porque amarelo ao lado de laranja reprova.

Figuras são light-mode por decisão: o destino é publicação impressa.
Aqua tem contraste 2.74:1 contra o fundo claro, abaixo de 3:1 — por isso toda
figura categórica carrega rótulo visível (legenda ou rótulo direto), nunca cor
sozinha.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .config import CLASSIFICATION_ORDER, FIGURES, STIMULATION_ORDER

# ─────────────────────────────────────────────────────────────────────────────
# Paleta
# ─────────────────────────────────────────────────────────────────────────────

#: Ordem categórica fixa. Nunca cicle — a partir do 9º nível, agrupe em "Other".
CATEGORICAL = [
    "#2a78d6",  # 1 azul
    "#eb6834",  # 2 laranja
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 amarelo
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 verde
    "#4a3aa7",  # 7 violeta
    "#e34948",  # 8 vermelho
]

#: Slots 1/2/3/7 — validados para todos os pares.
CLASSIFICATION_COLORS = dict(zip(
    CLASSIFICATION_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
))

STIMULATION_COLORS = dict(zip(STIMULATION_ORDER, ["#2a78d6", "#eb6834"]))

SEVERITY_COLORS = {
    "CRITICAL": "#d03b3b",
    "MAJOR": "#ec835a",
    "MINOR": "#fab219",
    "INFO": "#0ca30c",
}

INK = {
    "surface": "#fcfcfb",
    "primary": "#0b0b0b",
    "secondary": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
}

#: Sequencial: um único matiz (azul), claro→escuro.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)

#: Divergente: azul ↔ vermelho com cinza neutro no meio.
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red",
    ["#0d366b", "#256abf", "#86b6ef", "#f0efec", "#ec9a9a", "#d03b3b", "#7d1f1f"],
)


def apply_style() -> None:
    """rcParams do projeto. Chame uma vez no topo de cada notebook."""
    mpl.rcParams.update({
        "figure.facecolor": INK["surface"],
        "axes.facecolor": INK["surface"],
        "savefig.facecolor": INK["surface"],
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",

        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,

        "axes.edgecolor": INK["axis"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "text.color": INK["primary"],
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "xtick.labelcolor": INK["secondary"],
        "ytick.labelcolor": INK["secondary"],

        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": INK["grid"],
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "pdf.fonttype": 42,   # texto editável no Illustrator/Inkscape
        "ps.fonttype": 42,
    })
    # cor por entidade, nunca por rank: o ciclo é só fallback
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=CATEGORICAL)


def savefig(fig, stage: str, name: str, *, description: str, source: str,
            formats: tuple[str, ...] = ("pdf", "png")) -> list[Path]:
    """Salva a figura em FIGURES/<stage>/ e registra no manifesto."""
    from .versioning import _register

    outdir = FIGURES / stage
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = outdir / f"{name}.{ext}"
        fig.savefig(p, format=ext)
        paths.append(p)

    _register(stage=stage, name=f"fig_{name}", kind="figure", path=paths[0],
              description=description, source=source,
              extra={"formats": list(formats),
                     "all_paths": [str(p) for p in paths]})
    return paths


def categorical_colors(levels, palette: dict | None = None) -> dict:
    """Mapa nível→cor estável. Cor segue a entidade, não a posição no gráfico."""
    levels = list(levels)
    if palette:
        missing = [l for l in levels if l not in palette]
        if not missing:
            return {l: palette[l] for l in levels}
    if len(levels) > len(CATEGORICAL):
        raise ValueError(
            f"{len(levels)} níveis para {len(CATEGORICAL)} slots. Agrupe os menores "
            f"em 'Other', use small multiples ou rótulos diretos sobre os dados."
        )
    return dict(zip(levels, CATEGORICAL))


# ─────────────────────────────────────────────────────────────────────────────
# Formas recorrentes
# ─────────────────────────────────────────────────────────────────────────────

def forest_plot(df: pd.DataFrame, *, effect="effect", lo="ci_low", hi="ci_high",
                label="label", pval="adjusted_p", ax=None, alpha=0.05,
                xlabel="Efeito (log-ratio CLR)", title=None,
                null_line: float = 0.0, sort_by_effect: bool = True):
    """Forest plot com IC. Significância entra por cor + marcador + rótulo,
    nunca por cor sozinha."""
    d = df.copy()
    if sort_by_effect:
        d = d.sort_values(effect)
    y = np.arange(len(d))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(2.5, 0.42 * len(d) + 1.2)))

    sig = d[pval] < alpha if pval in d else pd.Series(False, index=d.index)

    ax.axvline(null_line, color=INK["axis"], lw=1.2, ls="--", zorder=1)
    for i, (_, row) in enumerate(d.iterrows()):
        is_sig = bool(sig.iloc[i])
        color = "#d03b3b" if is_sig else INK["muted"]
        ax.plot([row[lo], row[hi]], [i, i], color=color, lw=2.0,
                solid_capstyle="round", zorder=2)
        ax.plot([row[effect]], [i], marker="o" if is_sig else "s",
                ms=9 if is_sig else 7, color=color,
                markeredgecolor=INK["surface"], markeredgewidth=1.5, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(d[label], fontsize=9)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left")
    ax.grid(axis="x", color=INK["grid"], lw=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(d) - 0.3)

    if pval in d:
        xmax = ax.get_xlim()[1]
        for i, (_, row) in enumerate(d.iterrows()):
            txt = "n.s." if not sig.iloc[i] else f"FDR={row[pval]:.3f}"
            ax.text(xmax, i, "  " + txt, va="center", ha="left",
                    fontsize=8, color=INK["secondary"])
        ax.set_xlim(right=xmax + (xmax - ax.get_xlim()[0]) * 0.28)
    return ax


def composition_bars(prop: pd.DataFrame, *, ax=None, colors: dict | None = None,
                     xlabel="", ylabel="Proporção de células", title=None,
                     legend_title="Tipo celular"):
    """Barras empilhadas de composição. `prop`: linhas = amostras, colunas = tipos.

    Gap de 2px de superfície entre segmentos, conforme spec de marcas.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 0.5 * len(prop) + 3), 4.5))

    cmap = colors or categorical_colors(prop.columns)
    bottom = np.zeros(len(prop))
    x = np.arange(len(prop))
    for col in prop.columns:
        v = prop[col].to_numpy(dtype=float)
        ax.bar(x, v, bottom=bottom, width=0.78, color=cmap[col], label=col,
               edgecolor=INK["surface"], linewidth=1.2)
        bottom += v

    ax.set_xticks(x)
    ax.set_xticklabels(prop.index, rotation=45, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, bottom.max() * 1.001)
    if title:
        ax.set_title(title, loc="left")
    ax.grid(axis="y", color=INK["grid"], lw=0.7)
    ax.legend(title=legend_title, bbox_to_anchor=(1.01, 1), loc="upper left",
              frameon=False, fontsize=8, title_fontsize=9)
    return ax


def volcano(df: pd.DataFrame, *, lfc="log2FoldChange", padj="padj", gene="gene",
            ax=None, lfc_thr=0.5, padj_thr=0.05, n_label=12, title=None):
    """Volcano com rótulos diretos apenas nos extremos (nunca rótulo em tudo)."""
    d = df.dropna(subset=[lfc, padj]).copy()
    d["_y"] = -np.log10(d[padj].clip(lower=1e-300))

    up = (d[lfc] >= lfc_thr) & (d[padj] < padj_thr)
    dn = (d[lfc] <= -lfc_thr) & (d[padj] < padj_thr)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5))

    ax.scatter(d.loc[~(up | dn), lfc], d.loc[~(up | dn), "_y"], s=8,
               color=INK["muted"], alpha=0.35, linewidths=0, zorder=1)
    ax.scatter(d.loc[dn, lfc], d.loc[dn, "_y"], s=16, color="#2a78d6",
               linewidths=0.5, edgecolors=INK["surface"], zorder=2,
               label=f"Down (n={int(dn.sum())})")
    ax.scatter(d.loc[up, lfc], d.loc[up, "_y"], s=16, color="#d03b3b",
               linewidths=0.5, edgecolors=INK["surface"], zorder=2,
               label=f"Up (n={int(up.sum())})")

    ax.axhline(-np.log10(padj_thr), color=INK["axis"], ls="--", lw=1)
    for v in (-lfc_thr, lfc_thr):
        ax.axvline(v, color=INK["axis"], ls="--", lw=1)

    top = d[up | dn].nlargest(n_label, "_y")
    for _, r in top.iterrows():
        ax.annotate(r[gene], (r[lfc], r["_y"]), fontsize=8,
                    color=INK["primary"], xytext=(3, 3),
                    textcoords="offset points")

    ax.set_xlabel("log$_2$ fold change")
    ax.set_ylabel("$-$log$_{10}$ FDR")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(color=INK["grid"], lw=0.7)
    return ax


def annotate_n(ax, text: str, *, loc="upper right"):
    """Carimbo de n na figura — toda figura estatística deve declarar seu n."""
    xy = {"upper right": (0.99, 0.99, "right", "top"),
          "upper left": (0.01, 0.99, "left", "top"),
          "lower right": (0.99, 0.01, "right", "bottom")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3],
            fontsize=8, color=INK["secondary"])
    return ax
