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
# # Funil do QC: da chamada do Cell Ranger às 30.933 CD4
#
# Figura de apresentação. Conta, etapa por etapa, quantas células cada regra tirou, no total e por
# biblioteca. As regras do QC (P03) se sobrepõem — a mesma célula pode falhar em UMIs, genes e top-20 —,
# então são aplicadas **em sequência**, na ordem da figura: cada degrau conta só as células que ainda
# não tinham saído. Outra ordem muda quanto cada degrau tira, não o total.
#
# O **SoupX não remove células**: subtrai de cada célula as contagens que vêm do RNA ambiente. Na figura
# ele aparece como degrau sem perda de células, com a fração de UMIs removida.
#
# Fontes: `dataReseq/P03_qc_best_practices/qc_candidatos__v4.parquet` (flags por barcode),
# `P04_ambiente_e_doublets/celulas_aprovadas.h5ad` (SoupX: `layers["counts_raw"]` × `X`; doublets) e
# `tables/P09_cd4_limpo/celulas_removidas.csv`.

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
NB = "fig_funil_qc"
INK = plotting.INK
LIBS = config.LIBRARIES
COR_SAI, COR_ENTRA, COR_NEUTRO = plotting.CATEGORICAL[0], plotting.CATEGORICAL[2], INK["muted"]

# %% [markdown]
# ## 1. Cascata do QC sobre as células do Cell Ranger

# %%
q = pd.read_parquet(config.DATA_OUT / "P03_qc_best_practices" / "qc_candidatos__v4.parquet")
cr = q[q["cellranger"]].copy()
REGRAS = [  # (rótulo, máscara de "sai")
    ("MAD: UMIs (acima de 5 MADs)", cr["log1p_total_counts"] > cr["ref_max_umis"]),
    ("MAD: genes (acima de 5 MADs)", cr["log1p_n_genes_by_counts"] > cr["ref_max_genes"]),
    ("MAD: % nos 20 genes mais altos", cr["ref_fora_top20"]),
    ("MAD: % mitocondrial (+ > 8 %)", cr["ref_fora_mt"]),
    ("MAD: fração intrônica (núcleo)", cr["intronica_alta"]),
]
vivo = pd.Series(True, index=cr.index)
saidas = {}
for nome, m in REGRAS:
    s = vivo & m.fillna(False).astype(bool)
    saidas[nome] = s.groupby(cr["library_id"]).sum().reindex(LIBS).fillna(0).astype(int)
    vivo &= ~s
n_cr = cr.groupby("library_id").size().reindex(LIBS)
resgate = q[q["passa"] & ~q["cellranger"]].groupby("library_id").size().reindex(LIBS).fillna(0).astype(int)
assert int(vivo.sum()) == int((q["passa"] & q["cellranger"]).sum()), "cascata não reproduz o P03"

# %% [markdown]
# ## 2. SoupX, doublets e limpeza do P09

# %%
a = ad.read_h5ad(config.HEAVY_OUT / "P04_ambiente_e_doublets" / "celulas_aprovadas.h5ad")
libc = a.obs["library_id"].astype(str).to_numpy()
bruto = np.asarray(a.layers["counts_raw"].sum(axis=1)).ravel()
corr = np.asarray(a.X.sum(axis=1)).ravel()
soup = pd.Series({L: 1 - corr[libc == L].sum() / bruto[libc == L].sum() for L in LIBS})
soup_total = 1 - corr.sum() / bruto.sum()
dbl = a.obs.groupby("library_id", observed=True)["doublet_removido"].sum().reindex(LIBS).astype(int)
assert (n_cr - sum(saidas.values()) + resgate).sum() == a.n_obs
p09 = pd.read_csv(config.TABLES / "P09_cd4_limpo" / "celulas_removidas.csv", index_col=0).reindex(LIBS)
del a

ETAPAS = (["Cell Ranger"] + [n for n, _ in REGRAS] + ["resgate: barcodes fora do Cell Ranger com perfil de célula",
          "SoupX: RNA ambiente", "doublets (scDblFinder + T·B)", "clusters de baixa qualidade",
          "contaminantes (B, monócito, …)"])
delta = pd.DataFrame(index=LIBS)
delta["Cell Ranger"] = n_cr
for nome, _ in REGRAS:
    delta[nome] = -saidas[nome]
delta["resgate: barcodes fora do Cell Ranger com perfil de célula"] = resgate
delta["SoupX: RNA ambiente"] = 0
delta["doublets (scDblFinder + T·B)"] = -dbl
delta["clusters de baixa qualidade"] = -p09["baixa qualidade"].astype(int)
delta["contaminantes (B, monócito, …)"] = -p09["contaminante"].astype(int)
restante = delta.cumsum(axis=1)
assert (restante.iloc[:, -1] == p09["mantida"].astype(int)).all()
tab = pd.DataFrame({"variação": delta.sum(), "células": restante.sum()})
tab.loc["SoupX: RNA ambiente", "UMIs removidas (%)"] = soup_total * 100
io.save_table(tab.reset_index(names="etapa"), NB, "funil_total", index=False,
              description="Células por etapa do QC (soma das bibliotecas), regras em sequência")
io.save_table(delta.assign(**{"SoupX: % UMIs removidas": (soup * 100).round(2)}), NB, "funil_por_biblioteca",
              description="Células que saem (−) ou entram (+) em cada etapa, por biblioteca")
print(tab.to_string())

# %% [markdown]
# ## 3. Figura

# %%
GRUPO = ["início"] + ["QC"] * 6 + ["RNA ambiente", "doublets", "limpeza CD4", "limpeza CD4"]
CURTO = ["Cell Ranger", "UMIs", "genes", "top-20", "% mito", "intrônica", "resgate", "SoupX",
         "doublets", "baixa\nqualidade", "contami-\nnantes"]

fig = plt.figure(figsize=(13.5, 13.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.28)

# ---- painel A: total por etapa -------------------------------------------------------------
ax = fig.add_subplot(gs[0])
tot, var = tab["células"].to_numpy(), tab["variação"].to_numpy()
ys = np.arange(len(ETAPAS))
ax.plot(tot, ys, color=INK["axis"], lw=1.2, zorder=1)
for y, (et, t, v) in enumerate(zip(ETAPAS, tot, var)):
    if y == 0:
        cor, mfc = INK["primary"], INK["primary"]
    elif et.startswith("SoupX"):
        cor, mfc = COR_NEUTRO, INK["surface"]
    else:
        cor = COR_ENTRA if v > 0 else COR_SAI
        mfc = cor
    ax.plot(t, y, "o", ms=9, mfc=mfc, mec=cor if mfc == INK["surface"] else INK["surface"], mew=1.6, zorder=3)
    if y == 0:
        txt = f"{F.n(t)} células"
    elif et.startswith("SoupX"):
        txt = f"{F.n(t)} · 0 células; −{F.pct(soup_total, 1)} das UMIs"
    else:
        txt = f"{F.n(t)} · {'+' if v > 0 else '−'}{F.n(abs(v))}"
    ax.annotate(txt, (t, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8.8,
                color=INK["primary"] if y in (0, len(ETAPAS) - 1) else INK["secondary"],
                fontweight="bold" if y in (0, len(ETAPAS) - 1) else "normal")
ax.set_yticks(ys, ETAPAS, fontsize=9)
ax.set_ylim(len(ETAPAS) - 0.5, -0.5)
lo = tot.min()
ax.set_xlim(lo - 1500, tot.max() + 6500)
plotting.thousands(ax, "x")
ax.set_xlabel("células restantes (soma das 14 bibliotecas; eixo não começa em zero)")
ax.grid(axis="y", visible=False)
# faixas das fases
ini = 0
for k in range(1, len(GRUPO) + 1):
    if k == len(GRUPO) or GRUPO[k] != GRUPO[ini]:
        if GRUPO[ini] in ("QC", "doublets"):
            ax.axhspan(ini - 0.5, k - 0.5, color="#f0efec", lw=0, zorder=0)
        ax.text(1.0, (ini + k - 1) / 2, GRUPO[ini], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.5, color=INK["muted"], style="italic")
        ini = k
ax.set_title(f"Do Cell Ranger às CD4 analisadas: {F.n(tot[0])} → {F.n(tot[-1])} células "
             f"({F.pct(tot[-1] / tot[0] - 1, 0, True)})", loc="left", fontsize=12, color=INK["primary"])

# ---- painel B: por biblioteca --------------------------------------------------------------
bx = fig.add_subplot(gs[1])
cols = ETAPAS[1:]
frac = delta[cols].div(n_cr, axis=0)
ESC = 1500  # área (pt²) para 100 % da biblioteca
for j, et in enumerate(cols):
    for i, L in enumerate(LIBS):
        if et.startswith("SoupX"):
            bx.text(j, i, F.pct(soup[L], 1), ha="center", va="center", fontsize=7.6, color=INK["secondary"])
            continue
        v, f = delta.loc[L, et], abs(frac.loc[L, et])
        if v == 0:
            bx.plot(j, i, ".", ms=2, color=INK["grid"])
            continue
        cor = COR_ENTRA if v > 0 else COR_SAI
        bx.scatter(j, i, s=max(f * ESC, 6), color=cor, edgecolors=INK["surface"], lw=0.8, zorder=3, alpha=0.9)
        if abs(v) >= 20:
            r = np.sqrt(max(f * ESC, 6) / np.pi)
            bx.annotate(F.n(abs(v)), (j, i), xytext=(0, -(r + 1.5)), textcoords="offset points",
                        ha="center", va="top", fontsize=6.8, color=INK["secondary"])
bx.set_xticks(range(len(cols)), CURTO[1:], fontsize=8.8)
bx.xaxis.tick_top()
bx.set_yticks(range(len(LIBS)), [f"{L}  ({F.n(n_cr[L])} → {F.n(restante.loc[L].iloc[-1])})" for L in LIBS],
              fontsize=8.6)
for t, L in zip(bx.get_yticklabels(), LIBS):
    t.set_color(plotting.stim_color(L))
bx.set_xlim(-0.6, len(cols) - 0.4)
bx.set_ylim(len(LIBS) - 0.4, -0.7)
bx.grid(False)
bx.tick_params(length=0)
for s in bx.spines.values():
    s.set_visible(False)
for j in (5.5, 6.5, 7.5):
    bx.axvline(j, color=INK["grid"], lw=1)
for i in range(1, len(LIBS), 2):
    bx.axhspan(i - 0.5, i + 0.5, color="#f4f3f0", lw=0, zorder=0)
bx.set_title("Por biblioteca: quanto cada etapa tira (azul) ou acrescenta (verde)", loc="left", fontsize=11,
             color=INK["primary"], pad=34)
hand = [bx.scatter([], [], s=p * ESC, color=COR_SAI, edgecolors=INK["surface"], label=f"{int(p * 100)} %")
        for p in (0.01, 0.05, 0.1, 0.3)]
hand.append(bx.scatter([], [], s=0.05 * ESC, color=COR_ENTRA, edgecolors=INK["surface"], label="entra (5 %)"))
bx.legend(handles=hand, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=5, fontsize=8, frameon=False,
          title="área do ponto = fração das células do Cell Ranger da biblioteca; número = células; "
                "coluna SoupX = % das UMIs removidas", title_fontsize=8, columnspacing=2.6, handletextpad=1.2,
          borderpad=1.0, alignment="left")

plotting.note(fig, "Regras do QC aplicadas em sequência (cada uma conta só quem ainda não tinha saído); limiares MAD por "
                   "biblioteca, calculados nas células do Cell Ranger. O SoupX não remove células: corrige as contagens. "
                   "Nome da biblioteca: azul = não estimulada (NS), laranja = estimulada (ML).", y=0.018)
fig.subplots_adjust(left=0.27, right=0.97, top=0.95, bottom=0.10)
plotting.savefig(fig, NB, "funil_qc", description="Funil do QC: células por etapa, total e por biblioteca",
                 data=delta.reset_index(names="library_id"), data_index=False)
plt.show()
