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
# # P16 — CD45RA e CD45RO imputados pela referência CITE-seq do Azimuth
#
# **Pergunta.** As populações da `anotacaoFinal_v2` têm o fenótipo de proteína esperado? Em especial,
# naive e Temra devem ser CD45RA⁺ e Tcm/Tem CD45RO⁺.
#
# **Por que imputar.** As bibliotecas são 10x 3' v3 e foram processadas sem BAM. O RA e o RO diferem
# pelos éxons 4–6 do PTPRC, perto do 5' do mRNA, onde a química 3' quase não tem reads. A matriz
# por gene não separa as isoformas.
#
# **Método.** É o núcleo do `Azimuth::RunAzimuth` reproduzido no Seurat 5.5, sem o pacote Azimuth
# ([functions/azimuth_adt.R](../functions/azimuth_adt.R)):
#
# * referência PBMC do Azimuth (Hao et al. 2021, Cell 184:3573; Zenodo 4546839): 36.433 células
#   com RNA + 228 proteínas;
# * SCTransform da consulta com o modelo SCT da referência → `FindTransferAnchors` no `refDR` (spca,
#   50 dimensões) → `TransferData` dos rótulos (l1/l2/l3) e do ADT (`impADT`) → `MappingScore`;
# * consulta = contagens SoupX (`layers["counts"]`) das 30.933 CD4 do P14b.
#
# **O que o número é e o que não é.** O ADT imputado de cada célula é a média ponderada do ADT
# medido nas células da referência que são vizinhas dela no espaço do RNA. É uma **validação
# externa da anotação** (outra coorte, proteína medida), não uma medida de proteína nestas células.
# Se a anotação e a referência concordam, os rótulos ficam mais fortes. Uma célula Temra recebe o RA
# das Temra da referência; isso não prova que ela seja RA⁺. A referência é sangue sem estímulo, então
# as células ML ativadas podem cair em vizinhos ruins (seção 3, mapping score). O painel de ADT não
# tem CCR7 nem CD62L; a Temra fica definida como CD45RA⁺ CD27⁻ CD28⁻ CD57⁺.
#
# **Rótulos.** `anotacaoFinal_v2` com o "contaminante (γδ T / NK)" → Temra (Th1), como no P15.
# Nada é filtrado pelo rótulo do Azimuth ([[sem-filtro-azimuth]]).

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from functions import config, io, issues, plotting
from functions import fmt as F
from functions.droplets import run_r

plotting.apply_style()
NB = "P16_cd45_imputado"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
W = config.HEAVY_OUT / NB
REF = config.HEAVY_OUT / "azimuth_pbmc"          # ref.Rds + idx.annoy (Zenodo 4546839)
ROT = "anotacaoFinal_v2"
log = issues.IssueLog(NB)
pd.set_option("display.width", 230)

FAMILIAS = ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tem", "Temra", "Tact", "Treg"]
PAINEL = {
    "isoformas CD45": ["CD45RA", "CD45RO", "CD45RB"],
    "diferenciação": ["CD27", "CD28", "CD95", "CD127", "CD57", "CX3CR1"],
    "ativação": ["CD25", "CD69", "HLA-DR", "CD38-1", "CD279", "CD278"],
    "migração / Th": ["CD194", "CD196", "CD185", "CD161"],
    "Treg / inibitórios": ["TIGIT", "CD39", "CD152"],
}
NOME_PROT = {"CD279": "PD-1 (CD279)", "CD278": "ICOS (CD278)", "CD194": "CCR4 (CD194)", "CD196": "CCR6 (CD196)",
             "CD185": "CXCR5 (CD185)", "CD152": "CTLA-4 (CD152)", "CD38-1": "CD38", "CD127": "IL-7R (CD127)",
             "CD25": "IL-2RA (CD25)", "CD161": "CD161 (KLRB1)"}
PROTS = [p for g in PAINEL.values() for p in g]
REF_CD4 = ["CD4 Naive", "CD4 TCM", "CD4 TEM", "CD4 CTL", "Treg"]


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Células e rótulos

# %%
a = ad.read_h5ad(OBJ, backed="r")
obs = a.obs[["library_id", "patient", "estimulo", ROT]].copy()
for c in obs.columns:
    obs[c] = obs[c].astype(str)
n_cont = int(obs[ROT].str.startswith("contami").sum())
obs.loc[obs[ROT].str.startswith("contami"), ROT] = "Temra (Th1)"
obs["familia"] = obs[ROT].map(familia)
umap = np.asarray(a.obsm["X_umap"])
n_t = obs[ROT].value_counts()
ORD = sorted(n_t.index, key=lambda r: (FAMILIAS.index(familia(r)), -n_t[r]))
print(f"{len(obs):,} células · {obs.library_id.nunique()} bibliotecas · {obs.patient.nunique()} pacientes · "
      f"{n_cont} contaminantes → Temra (Th1)".replace(",", "."))

# %% [markdown]
# ## 2. Mapeamento na referência (R)
#
# Exporta as contagens SoupX (CSR binário) e roda `azimuth_adt.R`. Só roda se a saída não existe.

# %%
SAIDA = W / "saida"
if not (SAIDA / "impADT.csv.gz").exists():
    ent = W / "entrada"; ent.mkdir(parents=True, exist_ok=True)
    X = a.layers["counts"][:].tocsr(); X.sort_indices()
    sym = pd.Index(ad.utils.make_index_unique(pd.Index(a.var["gene_symbol"].astype(str)))).str.replace("_", "-")
    (ent / "dims.txt").write_text(f"{X.shape[1]} {X.shape[0]} {X.nnz}\n")
    (ent / "genes.txt").write_text("\n".join(sym) + "\n")
    (ent / "cells.txt").write_text("\n".join(a.obs_names) + "\n")
    X.indptr.astype("<i4").tofile(ent / "indptr.bin")
    X.indices.astype("<i4").tofile(ent / "indices.bin")
    X.data.astype("<f4").tofile(ent / "data.bin")
    del X
    # símbolos antigos do HGNC (prev, depois alias) → símbolo atual no objeto; o R usa só os que faltam na ref
    hg = REF / "hgnc_complete_set.txt"
    if not hg.exists():
        import urllib.request
        urllib.request.urlretrieve("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/"
                                   "hgnc_complete_set.txt", hg)
    h = pd.read_csv(hg, sep="\t", dtype=str, usecols=["symbol", "prev_symbol", "alias_symbol", "ensembl_gene_id"])
    ens2sym = pd.Series(sym, index=a.var_names.astype(str))
    h["atual"] = h["ensembl_gene_id"].map(ens2sym).fillna(h["symbol"].where(h["symbol"].isin(set(sym))))
    h = h.dropna(subset=["atual"])
    ren = pd.concat([h[["prev_symbol", "atual"]].rename(columns={"prev_symbol": "antigo"}),
                     h[["alias_symbol", "atual"]].rename(columns={"alias_symbol": "antigo"})]).dropna()
    ren = ren.assign(antigo=ren["antigo"].str.split("|")).explode("antigo")
    ren.to_csv(ent / "renomear.tsv", sep="\t", index=False)
    r = run_r("azimuth_adt.R", [ent, REF, SAIDA], timeout=7200)
    (W / "log_R.txt").write_text(r.stdout + "\n" + r.stderr)

meta = pd.read_csv(SAIDA / "azimuth_meta.csv.gz", index_col="cell").reindex(obs.index)
adt = pd.read_csv(SAIDA / "impADT.csv.gz", index_col="cell").reindex(obs.index)
ref_l2 = pd.read_csv(SAIDA / "ref_ADT_medio_l2.csv", index_col="proteina")
assert meta.notna().all().all() and adt.notna().all().all(), "célula sem resultado do mapeamento"
faltam = [p for p in PROTS if p not in adt.columns]
assert not faltam, faltam

delta = pd.concat([obs[["library_id"]], meta, adt[PROTS]], axis=1)
delta.index.name = "cell"
io.save_data(delta.reset_index(), NB, "cd45_imputado",
             description="Azimuth PBMC (CITE-seq): rótulos previstos, mapping score e ADT imputado do painel; "
                         "o ADT completo (228) está em HEAVY_OUT/P16_cd45_imputado/saida/impADT.csv.gz")
d = obs.join(meta).join(adt)

# %% [markdown]
# ## 3. Qualidade do mapeamento
#
# O `mapping.score` (0–1) mede quanto da vizinhança da célula na consulta é preservada na
# referência. Abaixo de ~0,5 a imputação dessa célula vale pouco. Esperado: ML pior que NS (a
# referência não tem células estimuladas) e Tact pior que tudo.

# %%
ms = (d.groupby(["familia", "estimulo"])["mapping.score"].median().unstack()
        .reindex(FAMILIAS)[["nao estimulado", "estimulado"]])
ms["% < 0,5 (todas)"] = d.groupby("familia")["mapping.score"].apply(lambda s: 100 * (s < 0.5).mean())
io.save_table(ms, NB, "mapping_score_familia", description="Mapping score mediano por família e estímulo")
display(ms.round(3))

fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(ORD) + 1.6))
pos = np.arange(len(ORD))
for k, (est, off) in enumerate([("nao estimulado", -0.18), ("estimulado", 0.18)]):
    vals = [d.loc[(d[ROT] == r) & (d.estimulo == est), "mapping.score"].to_numpy() for r in ORD]
    bp = ax.boxplot(vals, positions=pos + off, vert=False, widths=0.3, showfliers=False, patch_artist=True)
    cor = plotting.STIMULATION_COLORS["nao_estimulado" if k == 0 else "estimulado"]
    for b in bp["boxes"]:
        b.set(facecolor=cor, alpha=0.75, edgecolor=cor)
    for m_ in bp["medians"]:
        m_.set(color=plotting.INK["primary"])
ax.set_yticks(pos, [f"{r} (n={F.n(n_t[r])})" for r in ORD])
ax.invert_yaxis(); ax.axvline(0.5, color=plotting.INK["muted"], lw=0.8, ls="--")
ax.set_xlabel("mapping score (Azimuth)")
ax.set_title("Qualidade do mapeamento na referência PBMC CITE-seq, por população")
plotting.stim_legend(ax, loc="lower left")
plotting.note(fig, f"{F.n(len(d))} células CD4 · {plotting.N_DESIGN}. Linha tracejada: 0,5.", y=0.0)
fig.tight_layout()
plotting.savefig(fig, NB, "mapping_score", description="Mapping score por população e estímulo",
                 data=d.groupby([ROT, "estimulo"])["mapping.score"].describe())
plt.show()

# %% [markdown]
# **Rótulo previsto pela referência (l2) × anotação.** Só como régua: o Azimuth já chamou CD4
# citotóxica de CD8 TEM antes.

# %%
ct = pd.crosstab(d[ROT], d["predicted.celltype.l2"], normalize="index").reindex(ORD) * 100
cols = [c for c in ct.columns if ct[c].max() >= 2]
ct = ct[sorted(cols, key=lambda c: -ct[c].sum())]
io.save_table(ct.round(2), NB, "anotacao_x_azimuth_l2", description="% de cada população por rótulo l2 previsto")
fig, ax = plt.subplots(figsize=(0.55 * len(cols) + 4, 0.32 * len(ORD) + 2))
plotting.heatmap(ax, ct, vmin=0, vmax=100, fmt=".0f", annotate_above=10, cbar_label="% da população")
ax.set_yticks(range(len(ORD)), [f"{r} (n={F.n(n_t[r])})" for r in ORD])
ax.set_title("Anotação × rótulo l2 previsto pelo Azimuth (% da linha; tipos ≥ 2 % em alguma linha)")
fig.tight_layout()
plotting.savefig(fig, NB, "anotacao_x_azimuth_l2", description="Concordância anotação × Azimuth l2", data=ct)
plt.show()

# %% [markdown]
# ## 4. Fenótipo de proteína imputado por população
#
# Média do ADT imputado (escala CLR da referência) por população; a cor é o z-score de cada proteína
# entre as populações, o número é a média. Embaixo, as médias do ADT **medido** nos tipos CD4 da
# referência, na mesma escala, como régua.

# %%
med = d.groupby(ROT)[PROTS].mean().reindex(ORD)
refm = ref_l2.loc[PROTS, REF_CD4].T
refm.index = [f"ref · {i}" for i in refm.index]
io.save_table(pd.concat([med, refm]).round(3), NB, "adt_imputado_medio",
              description="ADT imputado médio por população + ADT medido médio nos CD4 da referência")
z = (med - med.mean()) / med.std(ddof=0).replace(0, 1)
zr = (refm - med.mean()) / med.std(ddof=0).replace(0, 1)

fig, axes = plt.subplots(2, 1, figsize=(0.5 * len(PROTS) + 4.5, 0.3 * (len(ORD) + len(REF_CD4)) + 3),
                         gridspec_kw={"height_ratios": [len(ORD), len(REF_CD4)], "hspace": 0.08})
for ax, zz, vv, rows, cbar in [(axes[0], z, med, ORD, True), (axes[1], zr, refm, list(refm.index), False)]:
    im = ax.imshow(zz.to_numpy(), aspect="auto", cmap=plotting.DIVERGING, vmin=-2.5, vmax=2.5)
    for i in range(zz.shape[0]):
        for j in range(zz.shape[1]):
            ax.text(j, i, f"{vv.iat[i, j]:.1f}".replace(".", ","), ha="center", va="center", fontsize=6.3,
                    color="white" if abs(zz.iat[i, j]) > 1.6 else plotting.INK["primary"])
    ax.set_yticks(range(len(rows)), [f"{r} (n={F.n(n_t[r])})" if r in n_t else r for r in rows])
    ax.set_xticks(range(len(PROTS)), [NOME_PROT.get(p, p) for p in PROTS] if ax is axes[1] else [""] * len(PROTS),
                  rotation=60, ha="right")
    ax.grid(False)
    x0 = 0
    for g, ps in PAINEL.items():
        if ax is axes[0]:
            ax.text(x0 + len(ps) / 2 - 0.5, -0.9, g, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if x0:
            ax.axvline(x0 - 0.5, color="white", lw=2)
        x0 += len(ps)
    fam = [familia(r) for r in rows] if ax is axes[0] else None
    if fam:
        for i in range(1, len(rows)):
            if fam[i] != fam[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=2)
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
cb.set_label("z-score entre as populações da consulta"); plotting._style_colorbar(cb)
axes[0].set_title("Proteína imputada (Azimuth PBMC CITE-seq) por população · média na escala CLR", pad=22)
plotting.note(fig, f"{F.n(len(d))} células CD4 · {plotting.N_DESIGN}. Imputação = média do ADT dos vizinhos "
                   "na referência (não é medida nestas células). Painel inferior: ADT medido na referência.", y=0.0)
plotting.savefig(fig, NB, "heatmap_adt_imputado", description="ADT imputado médio por população",
                 data=pd.concat([med, refm]))
plt.show()

# %% [markdown]
# ## 5. CD45RA × CD45RO como numa citometria
#
# Um painel por família: todas as células em cinza, a família em destaque, e as médias medidas dos
# tipos CD4 da referência marcadas. A imputação suaviza (cada célula é uma média de vizinhos), então
# as nuvens ficam mais compactas que numa citometria real.

# %%
rng = np.random.default_rng(0)
bg = rng.choice(len(d), min(len(d), 15000), replace=False)
fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True, sharey=True)
for ax, fam in zip(axes.flat, FAMILIAS + [None]):
    if fam is None:
        ax.axis("off"); continue
    ax.scatter(d["CD45RA"].iloc[bg], d["CD45RO"].iloc[bg], s=1.5, c=plotting.CONTEXT, lw=0, rasterized=True)
    m = (d["familia"] == fam).to_numpy()
    ax.scatter(d.loc[m, "CD45RA"], d.loc[m, "CD45RO"], s=2, c=plotting.ACCENT, lw=0, alpha=0.5, rasterized=True)
    for t in REF_CD4:
        ax.scatter(ref_l2.at["CD45RA", t], ref_l2.at["CD45RO", t], marker="X", s=70,
                   c=plotting.INK["primary"], edgecolor="white", lw=0.8, zorder=5)
        ax.annotate(t.replace("CD4 ", ""), (ref_l2.at["CD45RA", t], ref_l2.at["CD45RO", t]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7, color=plotting.INK["primary"])
    ax.set_title(f"{fam}  (n={F.n(m.sum())})", fontsize=10)
for ax in axes[:, 0]:
    ax.set_ylabel("CD45RO imputado")
for ax in axes[-1, :]:
    ax.set_xlabel("CD45RA imputado")
fig.suptitle("CD45RA × CD45RO imputados, por família · ✕ = média medida dos CD4 da referência",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
plotting.savefig(fig, NB, "ra_x_ro_familias", description="CD45RA × CD45RO imputados por família",
                 data=d[["familia", ROT, "CD45RA", "CD45RO"]])
plt.show()

# %% [markdown]
# ## 6. UMAP colorido pela proteína imputada

# %%
d["RA − RO"] = d["CD45RA"] - d["CD45RO"]
mostrar = ["CD45RA", "CD45RO", "RA − RO", "CD27", "CD28", "CD57"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8.6))
for ax, p in zip(axes.flat, mostrar):
    v = d[p].to_numpy()
    if p == "RA − RO":
        lim = np.nanpercentile(np.abs(v), 99)
        plotting.umap_continuous(ax, umap, v, label="RA − RO", cmap=plotting.DIVERGING, vmin=-lim, vmax=lim)
    else:
        plotting.umap_continuous(ax, umap, v, label=f"{p} imputado",
                                 vmin=np.nanpercentile(v, 1), vmax=np.nanpercentile(v, 99))
    ax.set_title(p)
fig.suptitle("Proteína imputada no UMAP das CD4", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
plotting.savefig(fig, NB, "umap_adt_imputado", description="UMAP colorido por CD45RA/RO, CD27, CD28, CD57 imputados")
plt.show()

# %% [markdown]
# ## 7. Chamada por limiares da referência
#
# Limiar de cada proteína = ponto médio entre as médias **medidas** de dois tipos CD4 da
# referência que a separam:
#
# * CD45RA e CD45RO: CD4 Naive × CD4 TCM;
# * CD27 e CD28: CD4 Naive × CD4 CTL;
# * CD57: CD4 TCM × CD4 CTL.
#
# Fenótipos: **RA⁺RO⁻**, **RA⁻RO⁺**, duplo-positivo e duplo-negativo; e "TEMRA-like" = RA⁺RO⁻ CD27⁻
# CD28⁻ (com CD57⁺ à parte). Descritivo: com valores suavizados, a proporção depende do limiar.

# %%
def meio(p, t1, t2):
    return (ref_l2.at[p, t1] + ref_l2.at[p, t2]) / 2

LIM = {"CD45RA": meio("CD45RA", "CD4 Naive", "CD4 TCM"), "CD45RO": meio("CD45RO", "CD4 Naive", "CD4 TCM"),
       "CD27": meio("CD27", "CD4 Naive", "CD4 CTL"), "CD28": meio("CD28", "CD4 Naive", "CD4 CTL"),
       "CD57": meio("CD57", "CD4 TCM", "CD4 CTL")}
print("limiares:", {k: round(v, 2) for k, v in LIM.items()})
pos_ = {p: d[p] > LIM[p] for p in LIM}
d["fenótipo CD45"] = np.select(
    [pos_["CD45RA"] & ~pos_["CD45RO"], ~pos_["CD45RA"] & pos_["CD45RO"], pos_["CD45RA"] & pos_["CD45RO"]],
    ["RA⁺RO⁻", "RA⁻RO⁺", "RA⁺RO⁺"], default="RA⁻RO⁻")
d["TEMRA-like"] = (d["fenótipo CD45"] == "RA⁺RO⁻") & ~pos_["CD27"] & ~pos_["CD28"]
fen = pd.crosstab(d[ROT], d["fenótipo CD45"], normalize="index").reindex(ORD)[
    ["RA⁺RO⁻", "RA⁺RO⁺", "RA⁻RO⁺", "RA⁻RO⁻"]] * 100
fen["TEMRA-like (RA⁺RO⁻ CD27⁻ CD28⁻)"] = d.groupby(ROT)["TEMRA-like"].mean().reindex(ORD) * 100
fen["CD57⁺"] = pos_["CD57"].groupby(d[ROT]).mean().reindex(ORD) * 100
fen.insert(0, "n", n_t.reindex(ORD))
io.save_table(fen.round(2), NB, "fenotipo_cd45_por_populacao",
              description="% de células por fenótipo CD45 (limiares da referência) em cada população")
display(fen.round(1))

fig, ax = plt.subplots(figsize=(9.5, 0.32 * len(ORD) + 1.8))
cores = {"RA⁺RO⁻": plotting.CATEGORICAL[0], "RA⁺RO⁺": plotting.CATEGORICAL[4],
         "RA⁻RO⁺": plotting.CATEGORICAL[1], "RA⁻RO⁻": plotting.CONTEXT}
plotting.stacked_barh(ax, fen[list(cores)] / 100, [cores[c] for c in cores])
ax.set_yticks(range(len(ORD)), [f"{r} (n={F.n(n_t[r])})" for r in ORD])
ax.set_xlabel("% das células da população"); plotting.percent(ax, "x")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=cores[c]) for c in cores], list(cores),
          loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="CD45 imputado")
ax.set_title("Fenótipo CD45 imputado por população (limiares = ponto médio Naive × TCM da referência)")
fig.tight_layout()
plotting.savefig(fig, NB, "fenotipo_cd45_barras", description="Fenótipo CD45 imputado por população", data=fen)
plt.show()

# %% [markdown]
# **O estímulo muda o RA/RO imputado dentro da população?** Se o mapeamento das células ML piora,
# a imputação delas pode mudar sem mudança biológica. Média por população × estímulo:

# %%
est = d.groupby([ROT, "estimulo"])[["CD45RA", "CD45RO", "mapping.score"]].mean().unstack().reindex(ORD)
io.save_table(est.round(3), NB, "cd45_por_estimulo", description="CD45RA/RO imputados e mapping score por população e estímulo")
display(est.round(2))

# %% [markdown]
# ## Problemas encontrados

# %%
log.add("MAJOR", "geral", "CD45RA/RO não são medidos: são imputados pela vizinhança de RNA na referência",
        evidence="10x 3' v3 sem BAM; RA/RO diferem nos éxons 4–6 do PTPRC, sem cobertura em 3'",
        impact="valida a anotação contra uma referência externa, mas não prova o fenótipo",
        recommendation="confirmar por citometria (CD45RA, CD45RO, CCR7, CD27, CD57) se houver PBMC guardado")
log.add("MINOR", "seção 3", "referência sem células estimuladas",
        evidence="mapping score por estímulo na seção 3", impact="imputação menos confiável nas células ML/Tact",
        recommendation="ler Tact com cautela")
log.add("INFO", "geral", "painel da referência sem CCR7 e CD62L",
        evidence="228 ADT do Hao et al. 2021", impact="Temra definida por CD45RA⁺ CD27⁻ CD28⁻ CD57⁺",
        recommendation="nenhuma")
issues.show(log.save())
