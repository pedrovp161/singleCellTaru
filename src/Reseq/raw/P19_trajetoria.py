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
# # P19 — Trajetória: pseudotempo a partir das Tnaive (DPT + PAGA)
#
# **Pergunta.** Ordenando as CD4 num eixo de diferenciação que começa nas Tnaive (as menos
# diferenciadas), a ordem das populações da `anotacaoFinal_v2` é a esperada (naive → transição → Tcm →
# Tem → Temra; naive → Treg naive → Treg ativada → eTreg)? Que genes mudam ao longo do eixo?
#
# **Método.**
# * **Grafo:** o de 15 vizinhos no embedding do ComBat só nas CD4 (P09), já no objeto; nada é
#   reintegrado.
# * **Pseudotempo de difusão** (DPT; Haghverdi et al. 2016, *Nat Methods* 13:845): mapa de difusão
#   com 15 componentes e DPT com 10. **Raiz:** entre as células "Tnaive", a mais extrema, no sentido
#   naive, do componente de difusão mais correlacionado com o escore naive (CCR7, SELL, LEF1, TCF7,
#   SATB1). É a regra do artigo do DPT, sem escolher a célula à mão.
# * **PAGA** (Wolf et al. 2019, *Genome Biol* 20:59): conectividade entre populações, para ver os
#   caminhos possíveis sem impor uma árvore.
# * **Sensibilidades:** (a) 10 raízes alternativas entre as Tnaive de escore naive mais alto; (b) DPT
#   só nas células NS, porque o estímulo cria um estado de ativação (Tact) que não é diferenciação;
#   (c) concordância com o CD45RO imputado do P16.
#
# **Limites.**
# * Pseudotempo é uma ordem de similaridade transcricional, não tempo nem linhagem comprovada. As
#   células são de sangue periférico, sem marcação de linhagem.
# * **RNA velocity não é possível:** precisa das contagens spliced/unspliced, e o Cell Ranger rodou sem
#   BAM.
# * O ComBat corrige a biblioteca; o eixo pode carregar resíduo de paciente (PB21 = 41 % das células).

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from IPython.display import display
from scipy.stats import spearmanr

from functions import config, io, issues, plotting
from functions import fmt as F

plotting.apply_style()
sc.settings.verbosity = 0
NB = "P19_trajetoria"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
ROT = "anotacaoFinal_v2"
log = issues.IssueLog(NB)
pd.set_option("display.width", 220)
SEED = 0

FAMILIAS = ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tem", "Temra", "Tact", "Treg"]
NAIVE = ["CCR7", "SELL", "LEF1", "TCF7", "SATB1"]
GENES = {
    "naive": ["CCR7", "SELL", "LEF1", "TCF7", "SATB1"],
    "memória": ["IL7R", "S100A4", "ANXA1", "CD27", "CD28"],
    "efetora / citotóxica": ["GZMK", "GZMA", "GZMB", "PRF1", "GNLY", "CX3CR1", "KLRG1"],
    "Treg": ["FOXP3", "IL2RA", "IKZF2", "CTLA4", "HLA-DRA"],
    "ativação": ["CD69", "TNFRSF4", "MIR155HG", "IFNG"],
}
LINHAGENS = {                                   # por família
    "efetora": ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tem", "Temra"],
    "Treg": ["Tnaive", "Treg"],
    "ativação": ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tact"],
}


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    if r.startswith("contami"):
        return "Temra"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Objeto leve: grafo, embeddings e os genes do painel

# %%
a = ad.read_h5ad(OBJ, backed="r")
sym = pd.Series(a.var["gene_symbol"].astype(str).to_numpy())
todos = sorted({g for gs in GENES.values() for g in gs} | set(NAIVE))
idx = {g: int(np.where(sym == g)[0][0]) for g in todos if (sym == g).any()}
X = a.X[:]                                   # lognorm (SoupX), esparsa
expr = pd.DataFrame(X[:, list(idx.values())].toarray(), index=a.obs_names, columns=list(idx))
del X
b = ad.AnnData(obs=a.obs[["cell_key", "library_id", "patient", "estimulo", ROT]].copy())
for c in b.obs.columns:
    b.obs[c] = b.obs[c].astype(str)
b.obs.loc[b.obs[ROT].str.startswith("contami"), ROT] = "Temra (Th1)"   # como no P15–P18
b.obs["familia"] = pd.Categorical(b.obs[ROT].map(familia), categories=FAMILIAS)
b.obsm["X_umap"] = np.asarray(a.obsm["X_umap"])
b.obsm["X_emb_combat"] = np.asarray(a.obsm["X_emb_combat"])
b.obsp["connectivities"] = a.obsp["connectivities"]
b.obsp["distances"] = a.obsp["distances"]
b.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                      "params": {"method": "umap", "n_neighbors": 15, "use_rep": "X_emb_combat"}}
a.file.close()
z = (expr[NAIVE] - expr[NAIVE].mean()) / expr[NAIVE].std()
b.obs["escore_naive"] = z.mean(axis=1).to_numpy()
from scipy.sparse.csgraph import connected_components
n_comp, comp = connected_components(b.obsp["connectivities"], directed=False)
print(f"{F.n(b.n_obs)} células; {n_comp} componente(s) conexo(s) no grafo; maior = {F.n(np.bincount(comp).max())}")

# %% [markdown]
# ## 2. Mapa de difusão, raiz e pseudotempo

# %%
sc.tl.diffmap(b, n_comps=15)
dc = b.obsm["X_diffmap"]
cors = [spearmanr(dc[:, k], b.obs["escore_naive"]).statistic for k in range(1, dc.shape[1])]
k_best = int(np.argmax(np.abs(cors))) + 1
sinal = np.sign(cors[k_best - 1])
print(f"componente de difusão mais ligado ao escore naive: DC{k_best} (ρ = {cors[k_best - 1]:.2f})")
cand = np.where(b.obs[ROT].to_numpy() == "Tnaive")[0]
root = int(cand[np.argmax(sinal * dc[cand, k_best])])
b.uns["iroot"] = root
sc.tl.dpt(b, n_dcs=10)
pt = b.obs["dpt_pseudotime"].replace(np.inf, np.nan)
b.obs["dpt_pseudotime"] = pt
print(f"raiz: {b.obs_names[root]} ({b.obs[ROT].iat[root]}, {b.obs['library_id'].iat[root]}); "
      f"escore naive {b.obs['escore_naive'].iat[root]:.2f} (percentil "
      f"{100 * (b.obs['escore_naive'] < b.obs['escore_naive'].iat[root]).mean():.0f}); "
      f"{pt.isna().sum()} células sem pseudotempo (fora do componente da raiz)")

ordem = (b.obs.groupby(ROT)["dpt_pseudotime"].median().sort_values())
res = pd.DataFrame({"mediana": ordem, "IQR": b.obs.groupby(ROT)["dpt_pseudotime"].apply(
    lambda s: s.quantile(0.75) - s.quantile(0.25)).reindex(ordem.index),
    "n": b.obs[ROT].value_counts().reindex(ordem.index), "família": [familia(r) for r in ordem.index]})
io.save_table(res.round(4), NB, "pseudotempo_por_populacao", description="Pseudotempo (DPT, raiz Tnaive) por população")
display(res.round(3))
fam_ord = b.obs.groupby("familia", observed=True)["dpt_pseudotime"].median().sort_values()
print("famílias pela mediana:", " → ".join(fam_ord.index))

# %% [markdown]
# ## 3. Figuras: UMAP, distribuição por população

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
plotting.umap_continuous(axes[0], b.obsm["X_umap"], b.obs["dpt_pseudotime"].fillna(np.nanmax(pt)),
                         label="pseudotempo (DPT)")
axes[0].scatter(*b.obsm["X_umap"][root], marker="*", s=260, c="#d62728", edgecolor="white", lw=1, zorder=5)
axes[0].set_title("Pseudotempo a partir das Tnaive (★ = raiz)")
pal = dict(zip(FAMILIAS, plotting.CATEGORICAL[:len(FAMILIAS)]))
for f_ in FAMILIAS:
    m = (b.obs["familia"] == f_).to_numpy()
    axes[1].scatter(*b.obsm["X_umap"][m].T, s=1, c=pal[f_], lw=0, rasterized=True, label=f_)
axes[1].legend(markerscale=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
plotting._umap_axes(axes[1]); axes[1].set_title("Famílias")
fig.tight_layout()
plotting.savefig(fig, NB, "umap_pseudotempo", description="UMAP pelo pseudotempo e pelas famílias",
                 data=b.obs[["familia", ROT, "dpt_pseudotime"]])
plt.show()

fig, ax = plt.subplots(figsize=(9, 0.34 * len(ordem) + 1.6))
vals = [b.obs.loc[b.obs[ROT] == r, "dpt_pseudotime"].dropna().to_numpy() for r in ordem.index]
bp = ax.boxplot(vals, vert=False, widths=0.6, showfliers=False, patch_artist=True)
for patch, r in zip(bp["boxes"], ordem.index):
    patch.set(facecolor=pal[familia(r)], alpha=0.8, edgecolor=plotting.INK["muted"])
for m_ in bp["medians"]:
    m_.set(color=plotting.INK["primary"])
ax.set_yticks(range(1, len(ordem) + 1), [f"{r} (n={F.n(res.at[r, 'n'])})" for r in ordem.index])
ax.set_xlabel("pseudotempo (DPT, raiz Tnaive)")
ax.set_title("Populações ordenadas pela mediana do pseudotempo")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=pal[f_]) for f_ in FAMILIAS], FAMILIAS, frameon=False,
          loc="lower right", fontsize=8)
fig.tight_layout()
plotting.savefig(fig, NB, "pseudotempo_por_populacao", description="Distribuição do pseudotempo por população", data=res)
plt.show()

# %% [markdown]
# ## 4. PAGA: que populações se conectam

# %%
b.obs[ROT] = pd.Categorical(b.obs[ROT], categories=list(ordem.index))
for col, nome in [("familia", "familias"), (ROT, "populacoes")]:
    sc.tl.paga(b, groups=col)
    con = pd.DataFrame(b.uns["paga"]["connectivities"].toarray(), index=b.obs[col].cat.categories,
                       columns=b.obs[col].cat.categories)
    io.save_table(con.round(4), NB, f"paga_conectividade_{nome}", description=f"Conectividade PAGA entre {nome}")
    med = b.obs.groupby(col, observed=True)["dpt_pseudotime"].median().reindex(b.obs[col].cat.categories)
    fig, ax = plt.subplots(figsize=(8, 6.5) if nome == "familias" else (11, 9))
    sc.pl.paga(b, color="dpt_pseudotime", threshold=0.1, node_size_scale=1.6 if nome == "familias" else 1.0,
               fontsize=9 if nome == "familias" else 7, edge_width_scale=0.8, cmap="viridis", ax=ax, show=False,
               frameon=False, colorbar=True, random_state=SEED)
    ax.set_title(f"PAGA ({nome}); cor = pseudotempo médio; arestas com conectividade ≥ 0,1")
    plotting.savefig(fig, NB, f"paga_{nome}", description=f"Grafo PAGA de {nome}", data=con)
    plt.show()

# %% [markdown]
# ## 5. Genes ao longo do pseudotempo, por linhagem
#
# Para cada linhagem, só as células das populações dela; média da lognorm em 25 faixas de
# pseudotempo de mesmo número de células, escalonada 0–1 por gene.

# %%
tendencias = []
fig, axes = plt.subplots(len(LINHAGENS), len(GENES), figsize=(4 * len(GENES), 3.1 * len(LINHAGENS)), sharex="row")
for i, (lin, fams) in enumerate(LINHAGENS.items()):
    m = b.obs["familia"].astype(str).isin(fams) & b.obs["dpt_pseudotime"].notna()
    t = b.obs.loc[m, "dpt_pseudotime"]
    faixa = pd.qcut(t.rank(method="first"), 25, labels=False)
    for j, (bloco, gs) in enumerate(GENES.items()):
        ax = axes[i, j]
        for g_ in [g for g in gs if g in expr.columns]:
            y = expr.loc[t.index, g_].groupby(faixa.to_numpy()).mean()
            x = t.groupby(faixa.to_numpy()).median()
            yy = (y - y.min()) / (y.max() - y.min() + 1e-9)
            ax.plot(x, yy, lw=1.6, label=g_)
            tendencias.append(pd.DataFrame({"linhagem": lin, "gene": g_, "pseudotempo": x, "media": y}))
        ax.set_title(f"{lin} · {bloco}", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, ncol=2)
        if j == 0:
            ax.set_ylabel("expressão (0–1)")
        if i == len(LINHAGENS) - 1:
            ax.set_xlabel("pseudotempo")
fig.suptitle("Genes ao longo do pseudotempo, por linhagem", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
plotting.savefig(fig, NB, "genes_ao_longo_do_pseudotempo", description="Tendência de genes por linhagem",
                 data=pd.concat(tendencias), data_index=False)
plt.show()

# %% [markdown]
# ## 6. Sensibilidades

# %%
# (a) raízes alternativas: 10 Tnaive entre as 1 % de maior escore naive
rng = np.random.default_rng(SEED)
top = cand[np.argsort(-b.obs["escore_naive"].to_numpy()[cand])[: max(10, len(cand) // 100)]]
alt = []
for r_ in rng.choice(top, 10, replace=False):
    c = b.copy(); c.uns["iroot"] = int(r_); sc.tl.dpt(c, n_dcs=10)
    p2 = c.obs["dpt_pseudotime"].replace(np.inf, np.nan)
    ok = pt.notna() & p2.notna()
    med2 = c.obs.groupby(ROT, observed=True)["dpt_pseudotime"].median().reindex(ordem.index)
    alt.append({"raiz": b.obs_names[r_], "ρ células": spearmanr(pt[ok], p2[ok]).statistic,
                "ρ ordem das populações": spearmanr(ordem.to_numpy(), med2.to_numpy()).statistic})
alt = pd.DataFrame(alt)
io.save_table(alt.round(4), NB, "sensibilidade_raiz", index=False, description="DPT com 10 raízes alternativas")
display(alt.describe().round(3))

# (b) só NS: o estímulo cria ativação, não diferenciação
ns = (b.obs["estimulo"] == "nao estimulado").to_numpy()
c = b[ns].copy()
c.uns["neighbors"] = b.uns["neighbors"]
sc.tl.diffmap(c, n_comps=15)
dcn = c.obsm["X_diffmap"]
cn = [spearmanr(dcn[:, k], c.obs["escore_naive"]).statistic for k in range(1, dcn.shape[1])]
kn = int(np.argmax(np.abs(cn))) + 1
cand_n = np.where(c.obs[ROT].astype(str).to_numpy() == "Tnaive")[0]
c.uns["iroot"] = int(cand_n[np.argmax(np.sign(cn[kn - 1]) * dcn[cand_n, kn])])
sc.tl.dpt(c, n_dcs=10)
c.obs["dpt_pseudotime"] = c.obs["dpt_pseudotime"].replace(np.inf, np.nan)
med_ns = c.obs.groupby(ROT, observed=True)["dpt_pseudotime"].median()
comp_ns = pd.DataFrame({"todas": ordem, "só NS": med_ns.reindex(ordem.index)}).dropna()
rho_ns = spearmanr(comp_ns["todas"], comp_ns["só NS"]).statistic
io.save_table(comp_ns.round(4), NB, "sensibilidade_so_NS", description="Pseudotempo mediano por população: todas × só NS")
print(f"ordem das populações, todas × só NS: ρ = {rho_ns:.2f}")
display(comp_ns.rank().astype(int))

# (c) CD45RO imputado (P16)
try:
    cd45 = io.load_data("P16_cd45_imputado", "cd45_imputado").set_index("cell")
    j = b.obs.join(cd45[["CD45RA", "CD45RO"]])
    okc = j["dpt_pseudotime"].notna()
    r_ro = spearmanr(j.loc[okc, "dpt_pseudotime"], j.loc[okc, "CD45RO"]).statistic
    r_ra = spearmanr(j.loc[okc, "dpt_pseudotime"], j.loc[okc, "CD45RA"]).statistic
    print(f"pseudotempo × CD45RO imputado: ρ = {r_ro:.2f}; × CD45RA: ρ = {r_ra:.2f}")
except Exception as e:  # o P16 é opcional para este passo
    r_ro = r_ra = np.nan
    print("P16 indisponível:", e)

# %% [markdown]
# ## 7. Saída

# %%
out = b.obs[["cell_key", "dpt_pseudotime"]].copy()
out["dpt_pseudotime_so_NS"] = c.obs["dpt_pseudotime"].reindex(out.index)
out["diffmap_DC_naive"] = dc[:, k_best]
io.save_data(out.reset_index(names="cell"), NB, "pseudotempo",
             description="DPT com raiz nas Tnaive (todas as células e só NS); componente de difusão ligado ao escore naive")

# %% [markdown]
# ## Problemas encontrados

# %%
log.add("INFO", "geral", "pseudotempo não é tempo nem linhagem",
        evidence="DPT sobre o grafo de vizinhos do ComBat; sangue periférico sem marcação de linhagem",
        impact="a ordem é de similaridade transcricional", recommendation="ler como eixo de diferenciação, não como trajetória comprovada")
log.add("INFO", "geral", "RNA velocity indisponível", evidence="Cell Ranger com no_bam = true",
        impact="sem direção intrínseca; a raiz é imposta (Tnaive)", recommendation="refazer o count com BAM se a direção importar")
issues.show(log.save())
