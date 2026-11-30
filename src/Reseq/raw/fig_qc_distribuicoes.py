# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Distribuições de QC antes e depois do pré-processamento
#
# Versão atual da figura `A01_preprocessamento/qc_e_limiares` (que mostrava o pipeline antigo: piso
# de 500 UMIs e limite inferior por MAD). Para cada biblioteca, duas linhas:
#
# * **antes:** as células chamadas pelo Cell Ranger, sem filtro;
# * **depois:** as 30.933 CD4 finais (QC + doublets + limpeza de clusters).
#
# As métricas são as do QC (contagens brutas, antes do SoupX), nos dois casos, para que a comparação
# seja só do efeito dos filtros. Limiares do pipeline atual (P03):
#
# * UMIs: piso fixo de 200 e limite superior de 5 MADs (log);
# * genes: limite superior de 5 MADs (log); sem limite inferior próprio;
# * % mitocondrial: sai acima de 3 MADs (logit) **e** acima de 8 % → limiar efetivo = máx(MAD, 8 %).

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from functions import config, fmt as F, io, plotting

plotting.apply_style()
NB = "fig_qc_distribuicoes"
INK = plotting.INK
LIBS = config.LIBRARIES
COR_ANTES, COR_DEPOIS, COR_LIM = INK["muted"], plotting.ACCENT, plotting.CATEGORICAL[1]

q = pd.read_parquet(config.DATA_OUT / "P03_qc_best_practices" / "qc_candidatos__v4.parquet")
antes = q[q["cellranger"]][["library_id", "total_counts", "n_genes_by_counts", "pct_counts_mt"]]
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
depois = ad.read_h5ad(OBJ, backed="r").obs[["library_id", "total_counts", "n_genes_by_counts", "pct_counts_mt"]].copy()
depois["library_id"] = depois["library_id"].astype(str)
lim = pd.read_csv(config.TABLES / "P03_qc_best_practices" / "limiares.csv", index_col=0).reindex(LIBS)
lim["mt_efetivo"] = np.maximum(lim["referencia_mt_max"], 8.0)
print(f"antes: {F.n(len(antes))} células · depois: {F.n(len(depois))}")

# %%
METRICAS = [("total_counts", "UMIs por célula", "referencia_umis_max", True),
            ("n_genes_by_counts", "genes por célula", "referencia_genes_max", True),
            ("pct_counts_mt", "% de UMIs mitocondriais", "mt_efetivo", False)]
OFF = {"antes": 0.19, "depois": -0.19}
fig, axes = plt.subplots(1, 3, figsize=(15, 8.2), sharey=True)
y0 = np.arange(len(LIBS))[::-1]
linhas = []
for ax, (col, titulo, lcol, logx) in zip(axes, METRICAS):
    for yi, lib in zip(y0, LIBS):
        if yi % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#f4f3f0", lw=0, zorder=0)
        for fase, df, cor in (("antes", antes, COR_ANTES), ("depois", depois, COR_DEPOIS)):
            v = df.loc[df["library_id"] == lib, col].to_numpy(float)
            p01, p25, p50, p75, p99 = np.percentile(v, [1, 25, 50, 75, 99])
            linhas.append({"library_id": lib, "metrica": col, "fase": fase, "n": len(v), "p01": p01, "p25": p25,
                           "p50": p50, "p75": p75, "p99": p99, "max": v.max(), "limiar_sup": lim.loc[lib, lcol]})
            yy = yi + OFF[fase]
            ax.plot([p01, p99], [yy, yy], color=plotting.CONTEXT, lw=1.5, zorder=1, solid_capstyle="round")
            ax.plot([p25, p75], [yy, yy], color=cor, lw=4.2, zorder=2, solid_capstyle="round", alpha=0.55)
            ax.plot(p50, yy, "o", ms=6.5, mfc=cor, mec=INK["surface"], mew=1.2, zorder=4)
        ax.plot(lim.loc[lib, lcol], yi, marker="|", ms=17, mew=2.2, color=COR_LIM, zorder=3, ls="")
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000, 3000, 10000, 30000, 100000] if col == "total_counts"
                      else [100, 300, 1000, 3000, 10000])
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.n(v)))
    else:
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.f(v, 0) + "%"))
        ax.set_xlim(left=0)
    ax.set_title(titulo, fontsize=10.5, loc="left")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(LIBS) - 0.4)
axes[0].set_xlim(80, 200000)
axes[1].set_xlim(80, 30000)
axes[0].axvline(config.QC_MIN_UMIS, color=COR_LIM, lw=1.2, ls=(0, (4, 3)), zorder=3)
axes[0].annotate(f"piso fixo\n({config.QC_MIN_UMIS} UMIs)", (config.QC_MIN_UMIS, 1.0), xycoords=("data", "axes fraction"),
                 textcoords="offset points", xytext=(4, -4), ha="left", va="top", fontsize=7.5, color=INK["secondary"])
axes[2].axvline(8, color=INK["axis"], lw=1, ls=":", zorder=0)
axes[2].annotate("8 %", (8, 1.0), xycoords=("data", "axes fraction"), textcoords="offset points", xytext=(3, -4),
                 ha="left", va="top", fontsize=7.5, color=INK["secondary"])
n_a = antes.groupby("library_id").size().reindex(LIBS)
n_d = depois.groupby("library_id").size().reindex(LIBS)
axes[0].set_yticks(y0, [f"{L}  ({F.n(n_a[L])} → {F.n(n_d[L])})" for L in LIBS], fontsize=8.8)
for t, L in zip(axes[0].get_yticklabels(), LIBS):
    t.set_color(plotting.stim_color(L))

handles = [
    mpl.lines.Line2D([], [], marker="o", ls="", ms=7, mfc=COR_ANTES, mec=INK["surface"], label="antes: células do Cell Ranger"),
    mpl.lines.Line2D([], [], marker="o", ls="", ms=7, mfc=COR_DEPOIS, mec=INK["surface"], label="depois: CD4 finais"),
    mpl.lines.Line2D([], [], color=INK["muted"], lw=4.2, alpha=0.55, label="quartis (25–75 %)"),
    mpl.lines.Line2D([], [], color=plotting.CONTEXT, lw=1.6, label="percentis 1–99"),
    mpl.lines.Line2D([], [], marker="|", ls="", ms=12, mew=2.2, color=COR_LIM, label="limiar superior (MAD; % mito: máx(MAD, 8 %))"),
]
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.955), fontsize=8.5, frameon=False)
fig.suptitle(f"Distribuições de QC antes e depois do pré-processamento: {F.n(len(antes))} → {F.n(len(depois))} células",
             x=0.01, y=0.99, ha="left", fontsize=12, fontweight="bold")
plotting.note(fig, f"{plotting.N_DESIGN}. Métricas nas contagens brutas (antes do SoupX). Mediana = ponto. Limiares por "
                   "biblioteca, calculados nas células do Cell Ranger. O filtro de % mitocondrial exige as duas condições "
                   "(3 MADs em logit e > 8 %). Também entram no QC: top-20 genes e fração intrônica (não mostrados).", y=0.02)
plotting.savefig(fig, NB, "qc_antes_depois", description="Distribuições de UMIs, genes e % mito antes e depois do pré-processamento",
                 data=pd.DataFrame(linhas), data_index=False)
plt.show()
