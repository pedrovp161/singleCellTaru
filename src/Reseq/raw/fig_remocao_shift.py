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
# # Por que a "shift Tnaive/Tcm" foi removida
#
# Figura-resumo da seção 3b do P14b e da remoção que gerou o `reseq_cd4_final_v3.h5ad`:
#
# * **A.** Onde a shift estava na UMAP das CD4 (v2), com os 3 subclusters (Leiden 0,3 no subgrafo, como no P14b).
# * **B.** Profundidade: os 3 subclusters têm menos UMIs e genes que as Tnaive, as Tcm e o resto das CD4.
# * **C.** Ribossomo: o nº **absoluto** de UMIs ribossomais é o mesmo; o que falta é o resto do
#   transcriptoma. Por isso a fração ribossomal parece alta.
# * **D.** Identidade: o subcluster 1 é naive e os 0 e 2 são memória. A shift não é um estado
#   intermediário; é um agrupamento de células rasas de dois tipos.
# * **E.** UMAP refeita no v3 (sem a shift e sem o contaminante γδ T / NK).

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
import scanpy as sc
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from functions import config, fmt as F, io, plotting

plotting.apply_style()
NB = "fig_remocao_shift"
INK = plotting.INK
DIR = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes"
SHIFT = "shift Tnaive/Tcm"
REF = {"Tnaive": ["Tnaive"], "Tcm": ["Tcm (Tfh)", "Tcm (Th1)", "Tcm (Th2)", "Tcm (Th17)", "Tcm (Th0)", "Tcm"]}
NAIVE_SCORE = ["CCR7", "SELL", "LEF1", "TCF7", "SATB1", "FHIT", "TSHZ2", "NOSIP"]
MEM_SCORE = ["S100A4", "ANXA1", "KLRB1", "AQP3", "LGALS1", "S100A11", "CRIP1", "IL7R"]
COR_SUB = dict(zip(["shift 0", "shift 1", "shift 2"], plotting.CATEGORICAL[:3]))
ORD = ["Tnaive", "Tcm", "outras CD4", "shift 0", "shift 1", "shift 2"]

# %% [markdown]
# ## Dados: v2 (antes) e subclusters da shift

# %%
a = sc.read_h5ad(DIR / "reseq_cd4_final_v2.h5ad")
a.var_names = pd.Index(ad.utils.make_index_unique(pd.Index(a.var["gene_symbol"].astype(str))))
rot = a.obs["anotacaoFinal_v2"].astype(str)

# subclusters: mesmo procedimento do P14b §3b (subgrafo, componente principal, Leiden 0,3 semente 0,
# fragmentos < 10 células absorvidos pelo vizinho mais conectado)
b = a[(rot == SHIFT).to_numpy()].copy()
_, comp = connected_components(b.obsp["connectivities"], directed=False)
b = b[comp == np.bincount(comp).argmax()].copy()
b.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances", "params": {"method": "umap"}}
sc.tl.leiden(b, resolution=0.3, random_state=0, key_added="sub", flavor="igraph", n_iterations=2, directed=False)
lab = b.obs["sub"].astype(str).to_numpy().copy()
tam = pd.Series(lab).value_counts()
grandes = tam.index[tam >= 10].tolist()
peq = ~np.isin(lab, grandes)
if peq.any():
    onehot = np.stack([(lab == g).astype(float) for g in grandes], axis=1)
    lab[peq] = np.array(grandes)[np.asarray(b.obsp["connectivities"].tocsr()[np.where(peq)[0]] @ onehot).argmax(axis=1)]
novos = {g: str(i) for i, g in enumerate(pd.Series(lab).value_counts().index)}
sub = pd.Series([f"shift {novos[x]}" for x in lab], index=b.obs_names)
print(sub.value_counts().to_dict())
assert sub.value_counts().to_dict() == {"shift 0": 1166, "shift 1": 865, "shift 2": 531}, "subclusters diferentes do P14b"

grupo = pd.Series("outras CD4", index=a.obs_names, dtype=object)
for k, rs in REF.items():
    grupo[rot.isin(rs).to_numpy()] = k
grupo[(rot == SHIFT).to_numpy()] = "shift (isolada)"
grupo.loc[sub.index] = sub
grupo[rot.str.startswith("contami").to_numpy()] = "contaminante"

# QC (contagens brutas, como no P03) e ribossomo (contagens do SoupX)
X = a.layers["counts"]
X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
RP = [g for g in a.var_names if (g.startswith(("RPL", "RPS")) and g[3:4].isdigit()) or g in ("RPLP0", "RPLP1", "RPLP2", "RPSA")]
tot = np.asarray(X.sum(axis=1)).ravel()
rp = np.asarray(X[:, a.var_names.get_indexer(RP)].sum(axis=1)).ravel()
sc.tl.score_genes(a, NAIVE_SCORE, score_name="naive", random_state=0)
sc.tl.score_genes(a, MEM_SCORE, score_name="memoria", random_state=0)
d = pd.DataFrame({"grupo": grupo, "UMIs": a.obs["total_counts"].to_numpy(float), "genes": a.obs["n_genes_by_counts"].to_numpy(float),
                  "UMIs ribossomais": rp, "UMIs não ribossomais": tot - rp, "% ribossomo": 100 * rp / tot,
                  "escore naive": a.obs["naive"].to_numpy(), "escore memória": a.obs["memoria"].to_numpy()}, index=a.obs_names)
d = d[d.grupo.isin(ORD)]
res = d.groupby("grupo").median().reindex(ORD)
res.insert(0, "células", d.grupo.value_counts().reindex(ORD))
io.save_table(res.round(3), NB, "resumo", description="Medianas por grupo: profundidade, ribossomo e escores naive/memória")
print(res.round(2).to_string())

# %% [markdown]
# ## Figura

# %%
COR = {"Tnaive": INK["muted"], "Tcm": INK["muted"], "outras CD4": plotting.CONTEXT, **COR_SUB}
fig = plt.figure(figsize=(17, 11))
gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1], hspace=0.42, wspace=0.55)
axA, axE = fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])
axB1, axB2, axC, axD = (fig.add_subplot(gs[1, i:j]) for i, j in [(0, 1), (1, 2), (2, 4), (4, 6)])

# A — UMAP antes
um = a.obsm["X_umap"]
axA.scatter(um[:, 0], um[:, 1], s=1.2, c=plotting.CONTEXT, lw=0, rasterized=True)
for k, cor in COR_SUB.items():
    m = (grupo == k).to_numpy()
    axA.scatter(um[m, 0], um[m, 1], s=2.5, c=cor, lw=0, rasterized=True, label=f"{k} (n={F.n(m.sum())})")
mc = rot.str.startswith("contami").to_numpy()
axA.scatter(um[mc, 0], um[mc, 1], s=5, c=INK["primary"], lw=0, rasterized=True, label=f"contaminante γδ T / NK (n={mc.sum()})")
axA.legend(loc="lower left", fontsize=8.5, frameon=False, markerscale=4, handletextpad=0.3)
axA.set_title(f"A. Antes (v2, {F.n(a.n_obs)} células): onde estavam a shift e o contaminante", loc="left", fontsize=10.5)

# E — UMAP depois
v3 = sc.read_h5ad(DIR / "reseq_cd4_final_v3.h5ad", backed="r")
um3 = v3.obsm["X_umap"]
r3 = v3.obs["anotacaoFinal_v2"].astype(str)
fam = r3.str.replace(r" \(.*", "", regex=True).replace({"eTreg": "Treg"})
FAM = ["Tnaive", "Tcm", "Tem", "Temra", "Tact", "Treg"]
cores_fam = dict(zip(FAM, plotting.CATEGORICAL[3:3 + len(FAM)] if len(plotting.CATEGORICAL) >= 9 else plotting.CATEGORICAL[:len(FAM)]))
for f in FAM:
    m = (fam == f).to_numpy()
    axE.scatter(um3[m, 0], um3[m, 1], s=1.2, c=cores_fam[f], lw=0, rasterized=True, label=f"{f} (n={F.n(m.sum())})")
axE.legend(loc="center left", bbox_to_anchor=(0.98, 0.5), fontsize=8.5, frameon=False, markerscale=5, handletextpad=0.3)
axE.set_title(f"E. Depois (v3, {F.n(v3.n_obs)} células): vizinhos e UMAP refeitos", loc="left", fontsize=10.5)
for ax in (axA, axE):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# B/D — faixas de distribuição
def faixa(ax, col, titulo, logx=False, ordem=ORD):
    y = np.arange(len(ordem))[::-1]
    for yi, g in zip(y, ordem):
        v = d.loc[d.grupo == g, col].to_numpy(float)
        p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        ax.plot([p10, p90], [yi, yi], color=plotting.CONTEXT, lw=1.5, zorder=1, solid_capstyle="round")
        ax.plot([p25, p75], [yi, yi], color=COR[g], lw=5, alpha=0.55, zorder=2, solid_capstyle="round")
        ax.plot(p50, yi, "o", ms=7, mfc=COR[g], mec=INK["surface"], zorder=3)
    ax.set_yticks(y, ordem)
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.n(v)))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_title(titulo, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.axhline(2.5, color=INK["axis"], lw=0.8)


faixa(axB1, "UMIs", "B. UMIs por célula", logx=True)
axB1.set_xticks([2000, 10000])
faixa(axB2, "genes", "genes por célula", logx=True)
axB2.set_xticks([1000, 2000, 4000])
axB2.set_yticklabels([])

# C — ribossomal × não ribossomal (medianas)
y = np.arange(len(ORD))[::-1]
rib, nrib = res["UMIs ribossomais"], res["UMIs não ribossomais"]
axC.barh(y, rib, color=INK["secondary"], height=0.62, label="UMIs ribossomais (RPL/RPS)")
axC.barh(y, nrib, left=rib + 60, color=[COR[g] for g in ORD], height=0.62, alpha=0.75, label="UMIs não ribossomais")
for yi, g in zip(y, ORD):
    axC.text(rib[g] / 2, yi, F.n(rib[g]), ha="center", va="center", fontsize=8, color=INK["surface"])
    axC.text(rib[g] + nrib[g] + 150, yi, f"{F.n(nrib[g])} · {F.f(res.loc[g, '% ribossomo'], 0)} % ribo", ha="left",
             va="center", fontsize=8, color=INK["primary"])
axC.set_yticks(y, ORD)
axC.set_xlim(0, (rib + nrib).max() * 1.45)
axC.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.n(v)))
axC.axhline(2.5, color=INK["axis"], lw=0.8)
axC.grid(axis="y", visible=False)
axC.tick_params(axis="y", length=0)
axC.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, fontsize=8, frameon=False)
axC.set_title("C. UMIs ribossomais iguais; falta o resto (medianas)", loc="left", fontsize=10)

# D — escores naive e memória (medianas)
for yi, g in zip(y, ORD):
    n_, m_ = res.loc[g, "escore naive"], res.loc[g, "escore memória"]
    axD.plot([n_, m_], [yi, yi], color=plotting.CONTEXT, lw=1.4, zorder=1)
    axD.plot(n_, yi, "o", ms=8, mfc=INK["surface"], mec=COR[g] if g in COR_SUB else INK["secondary"], mew=2, zorder=3)
    axD.plot(m_, yi, "s", ms=7.5, mfc=COR[g] if g in COR_SUB else INK["secondary"], mec=INK["surface"], zorder=3)
axD.set_yticks(y, ORD)
axD.axhline(2.5, color=INK["axis"], lw=0.8)
axD.axvline(0, color=INK["axis"], lw=0.8)
axD.grid(axis="y", visible=False)
axD.tick_params(axis="y", length=0)
axD.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", ms=8, mfc=INK["surface"], mec=INK["secondary"], mew=2, label="escore naive"),
                    mpl.lines.Line2D([], [], marker="s", ls="", ms=7.5, mfc=INK["secondary"], mec=INK["surface"], label="escore memória")],
           loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=8, frameon=False, ncol=2)
axD.set_title("D. 1 é naive; 0 e 2 são memória (medianas)", loc="left", fontsize=10)

fig.suptitle("Remoção da \"shift Tnaive/Tcm\": um agrupamento técnico de células rasas, não um estado intermediário",
             x=0.01, y=0.985, ha="left", fontsize=13, fontweight="bold")
plotting.note(fig, f"{plotting.N_DESIGN}. Shift = 2.574 células; subclusters por Leiden 0,3 no subgrafo (P14b §3b; 12 isoladas fora). "
                   "Tcm = todos os Tcm da anotacaoFinal_v2. B: contagens brutas; C: contagens do SoupX. "
                   f"Escores (score_genes, lognorm): naive {', '.join(NAIVE_SCORE)}; memória {', '.join(MEM_SCORE)}. "
                   "Também removido: contaminante γδ T / NK (102 células; TRDC, TYROBP, KLRF1, sem CD4/TRAC).", y=0.005)
plotting.savefig(fig, NB, "remocao_shift", data=res.reset_index(), data_index=False,
                 description="Justificativa da remoção da shift Tnaive/Tcm: UMAP antes/depois, profundidade, ribossomo e identidade")
plt.show()
