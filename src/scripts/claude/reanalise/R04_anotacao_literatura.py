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
# # R04 — Anotação convencional da literatura CD4⁺
#
# ## Objetivo
#
# Anotar os clusters no esquema **clássico** da literatura de células T CD4⁺:
# eixo de diferenciação/memória cruzado com polarização funcional (TH1, TH2,
# TH17, TH9, TFH, Treg, CD4-CTL) e estados transversais. É a linguagem em que a
# imunologia de hanseníase está escrita, e serve de ponte com a literatura
# existente.
#
# A anotação modular do consenso vem em R05 — **as duas convivem**, em camadas
# separadas, e nenhuma substitui a outra.
#
# ## Pergunta biológica
#
# Quais programas efetores de CD4⁺ estão presentes em PBMC de hanseníase, e
# como se distribuem pelos clusters? Em particular: existe polarização TH1
# (associada a formas paucibacilares, com contenção da infecção) e TH2/Treg
# (associadas a formas multibacilares, com resposta permissiva)? Esse é o eixo
# clássico do espectro clínico da hanseníase.
#
# ## Dados utilizados
#
# Base corrigida (R01) + scores de R03. Clustering de referência escolhido em
# R02.
#
# ## Metodologia
#
# 1. Perfil de score por cluster, padronizado entre clusters.
# 2. Atribuição com **margem mínima** para o segundo colocado — cluster ambíguo
#    fica "não classificado" em vez de receber rótulo frágil.
# 3. Evidência ortogonal: marcadores de DE por cluster, CellTypist, e a fração
#    de células positivas para as citocinas recuperadas.
# 4. Análise de sensibilidade excluindo os doublets remarcados (C06).
# 5. Comparação com a anotação original.
#
# ## Decisões importantes
#
# * A anotação é **por cluster**, não por célula. Com scores ruidosos por
#   célula, rótulo célula a célula daria falsa precisão.
# * O eixo de memória é declarado como **não equivalente** ao da citometria:
#   CD45RA/CD45RO não são mensuráveis (R03).
# * Rótulos não inferíveis (GC-TFH, MZ-TFH, tTreg/pTreg) não entram no
#   vocabulário desta anotação.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

from functions import annotation, config, plotting, signatures, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
sc.settings.verbosity = 1

STAGE = "R04_anotacao_literatura"
SOURCE = "reanalise/R04_anotacao_literatura.ipynb"
RS = config.RANDOM_STATE
log = IssueLog()

BASE = config.DATA_OUT / "R01_base" / "adata_reanalise_base.h5ad"
adata = ad.read_h5ad(BASE)
versioning.attach_obs(adata, "R03_assinaturas", "signature_scores")
CLUSTER = versioning.load_table("R02_resolucao", "chosen_resolution").columns[0]

print(f"base   : {adata.n_obs:,} × {adata.n_vars:,}")
print(f"cluster: {CLUSTER} ({adata.obs[CLUSTER].nunique()} clusters)")

# %% [markdown]
# ## 1. Perfil de polarização por cluster

# %%
pol_cols = [c for c in adata.obs.columns if c.startswith("lit_pol_")]
perfil_pol = annotation.cluster_profile(
    adata, cluster_key=CLUSTER, score_cols=pol_cols, strip_prefix="lit_pol_")
perfil_pol.round(2)

# %%
atrib_pol = annotation.assign_by_cluster(perfil_pol, min_z=0.5, min_margin=0.3)
atrib_pol.round(2)

# %% [markdown]
# ## 2. Perfil de diferenciação por cluster
#
# Reconstruído sem CD45RA/CD45RO. Duas consequências, ambas declaradas:
#
# 1. **Naive e memória central estão fundidos em `Tn_Tcm`.** O que os separa na
#    citometria é exatamente CD45RA vs CD45RO. Uma primeira versão deste
#    notebook tentou separá-los assim mesmo e obteve margens de 0,06 a 0,14
#    entre os dois níveis — ou seja, repetiu em código o erro que a auditoria
#    apontou. Fundir é a leitura honesta do que o dado sustenta.
# 2. O rótulo `Tem` significa "perfil transcricional de memória efetora", não o
#    `CD45RO⁺CCR7⁻` da citometria.

# %%
mem_cols = [c for c in adata.obs.columns if c.startswith("lit_mem_")]
perfil_mem = annotation.cluster_profile(
    adata, cluster_key=CLUSTER, score_cols=mem_cols, strip_prefix="lit_mem_")
atrib_mem = annotation.assign_by_cluster(perfil_mem, min_z=0.3, min_margin=0.2)
perfil_mem.round(2)

# %%
atrib_mem.round(2)

# %% [markdown]
# ## 3. Estados transversais
#
# Proliferação, resposta a interferon, ativação e estresse não são subtipos —
# são estados que se sobrepõem a qualquer polarização. Entram como colunas
# próprias, não competem pelo rótulo.

# %%
st_cols = [c for c in adata.obs.columns if c.startswith("lit_st_")]
perfil_st = annotation.cluster_profile(
    adata, cluster_key=CLUSTER, score_cols=st_cols, strip_prefix="lit_st_")
estados = (perfil_st >= 1.0)
print("Clusters com estado transversal marcado (z ≥ 1,0):")
for est in estados.columns:
    cls = list(estados.index[estados[est]])
    print(f"  {est:16s} {cls if cls else '—'}")
perfil_st.round(2)

# %% [markdown]
# ## 4. Evidência ortogonal
#
# ### 4.1 Marcadores de expressão diferencial por cluster

# %%
sub = ad.AnnData(
    X=adata.layers["log"][:, adata.var["highly_variable"].to_numpy()],
    obs=pd.DataFrame({"_c": adata.obs[CLUSTER].astype(str).astype("category").values},
                     index=adata.obs_names),
    var=pd.DataFrame(index=adata.var_names[adata.var["highly_variable"].to_numpy()]),
)
sc.tl.rank_genes_groups(sub, groupby="_c", method="wilcoxon", use_raw=False)

top_markers = {}
res = sub.uns["rank_genes_groups"]
for g in res["names"].dtype.names:
    nomes = np.asarray(res["names"][g][:12])
    lfc = np.asarray(res["logfoldchanges"][g][:12], dtype=float)
    padj = np.asarray(res["pvals_adj"][g][:12], dtype=float)
    top_markers[g] = ", ".join(nomes[(padj < 0.05) & (lfc > 0.5)][:8])

marcadores_df = pd.DataFrame({
    "cluster": list(top_markers),
    "top_marcadores": list(top_markers.values()),
}).set_index("cluster")
marcadores_df

# %% [markdown]
# ### 4.2 CellTypist, como classificador independente

# %%
ct = pd.crosstab(adata.obs[CLUSTER].astype(str),
                 adata.obs["cell_type_lvl2"].astype(str), normalize="index")
(ct * 100).round(1)

# %% [markdown]
# ### 4.3 Citocinas recuperadas (evidência por cluster)

# %%
citocinas = list(adata.var_names[adata.var["recovered_from_raw"]])
positividade = signatures.cluster_positivity(
    adata, citocinas, cluster_key=CLUSTER, layer="counts")
(positividade.drop(columns="n_celulas") * 100).round(2)

# %% [markdown]
# ## 5. Anotação final

# %%
anotacao = pd.DataFrame(index=perfil_pol.index)
anotacao["polarizacao"] = atrib_pol["label"]
anotacao["polarizacao_confianca"] = atrib_pol["confianca"]
anotacao["polarizacao_margem"] = atrib_pol["margem"].round(2)
anotacao["diferenciacao"] = atrib_mem["label"]
anotacao["diferenciacao_confianca"] = atrib_mem["confianca"]

# estados transversais como sufixo, não como rótulo principal
sufixos = []
for cl in anotacao.index:
    marcados = [c for c in perfil_st.columns if perfil_st.loc[cl, c] >= 1.0]
    sufixos.append("+".join(marcados) if marcados else "")
anotacao["estado"] = sufixos

anotacao["n_celulas"] = adata.obs[CLUSTER].value_counts().reindex(anotacao.index).values
anotacao["marcadores"] = marcadores_df["top_marcadores"].reindex(anotacao.index).values

def rotulo_final(r):
    """Compõe o rótulo no formato usual da literatura de scRNA-seq de CD4⁺.

    A ordem importa e não é arbitrária: o eixo de diferenciação é o que a
    maioria das células CD4 de PBMC exibe de forma decidida, enquanto a
    polarização efetora só é detectável numa minoria. Liderar pela polarização
    (como a primeira versão fazia) jogava 57% das células em "indefinido" — o
    que não é achado, é artefato de composição de rótulo.

    Treg é linhagem, não polarização, e por isso sobrepõe o eixo de memória.
    """
    dif = r["diferenciacao"]
    pol = r["polarizacao"]

    if pol == "Treg":
        base = "CD4-Treg"
    elif dif != "não classificado" and pol not in ("não classificado",):
        base = f"CD4-{dif}-{pol}"
    elif dif != "não classificado":
        base = f"CD4-{dif}"
    elif pol != "não classificado":
        base = f"CD4-{pol}"
    else:
        base = "CD4-indefinido"
    return f"{base} ({r['estado']})" if r["estado"] else base

anotacao["celltype_literature"] = anotacao.apply(rotulo_final, axis=1)
anotacao[["celltype_literature", "polarizacao", "polarizacao_confianca",
          "polarizacao_margem", "diferenciacao", "estado", "n_celulas"]]

# %%
adata.obs["celltype_literature"] = (
    adata.obs[CLUSTER].astype(str).map(anotacao["celltype_literature"]).astype("category"))
adata.obs["literature_confidence"] = (
    adata.obs[CLUSTER].astype(str).map(anotacao["polarizacao_confianca"]).astype("category"))

print(adata.obs["celltype_literature"].value_counts().to_string())
print()
print(adata.obs["literature_confidence"].value_counts().to_string())

# %% [markdown]
# ## 6. Sensibilidade aos doublets remarcados
#
# 02A deixou 1.349 células marcadas como prováveis doublets, sem removê-las. Se
# um rótulo depender delas, é artefato. O teste: refazer o perfil de polarização
# excluindo essas células e ver se a atribuição muda.

# %%
sem_dbl = adata[~adata.obs["doublet_flag_by_rate"].values].copy()
perfil_sd = annotation.cluster_profile(
    sem_dbl, cluster_key=CLUSTER, score_cols=pol_cols, strip_prefix="lit_pol_")
atrib_sd = annotation.assign_by_cluster(perfil_sd, min_z=0.5, min_margin=0.3)

sens = pd.DataFrame({
    "com_doublets": atrib_pol["label"],
    "sem_doublets": atrib_sd["label"],
})
sens["mudou"] = sens["com_doublets"] != sens["sem_doublets"]
print(f"clusters cujo rótulo muda ao excluir doublets: {int(sens['mudou'].sum())} "
      f"de {len(sens)}")
sens

# %%
if sens["mudou"].any():
    log.add(Issue(
        problem=f"{int(sens['mudou'].sum())} cluster(s) mudam de rótulo ao excluir "
                f"as células marcadas como doublet",
        location="R04 anotação de polarização",
        severity="MAJOR",
        impact="o rótulo desses clusters depende de células provavelmente "
               "artefatuais e não deve ser reportado como achado.",
        correction="rebaixar a confiança desses clusters e reportar os dois "
                   "resultados.",
        validation="perfil de polarização com e sem os doublets remarcados.",
    ))
    for cl in sens.index[sens["mudou"]]:
        anotacao.loc[cl, "polarizacao_confianca"] = "baixa (sensível a doublets)"
else:
    print("✓ nenhum rótulo depende das células marcadas como doublet")

# %% [markdown]
# ## 7. Comparação com a anotação original

# %%
corresp = annotation.agreement_matrix(
    adata.obs["Celltypes"], adata.obs["celltype_literature"], normalize="index")
(corresp * 100).round(1)

# %%
resumo_comp = pd.DataFrame({
    "anotação original (Celltypes)": adata.obs["Celltypes"].value_counts(),
}).join(pd.DataFrame({
    "anotação literatura (R04)": adata.obs["celltype_literature"].value_counts(),
}), how="outer").fillna(0).astype(int)
resumo_comp

# %% [markdown]
# ## 8. Visualizações

# %%
fig = plt.figure(figsize=(16.5, 11))
gs = fig.add_gridspec(3, 3, hspace=0.5, wspace=0.32, height_ratios=[1.25, 1, 1])

U = np.asarray(adata.obsm["X_umap_fix"])

# (a) UMAP com a anotação nova
ax = fig.add_subplot(gs[0, 0])
labs = adata.obs["celltype_literature"].astype(str)
cats = sorted(labs.unique())
cmap = plt.get_cmap("tab20")
for i, c in enumerate(cats):
    m = (labs == c).values
    ax.scatter(U[m, 0], U[m, 1], s=1.2, color=cmap(i % 20), linewidths=0,
               rasterized=True)
    ax.text(np.median(U[m, 0]), np.median(U[m, 1]), c, fontsize=6.5,
            ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("(a) Anotação da literatura (R04)", loc="left", fontsize=11)

# (b) UMAP com a anotação original
ax = fig.add_subplot(gs[0, 1])
labs_o = adata.obs["Celltypes"].astype(str)
for i, c in enumerate(sorted(labs_o.unique())):
    m = (labs_o == c).values
    ax.scatter(U[m, 0], U[m, 1], s=1.2, color=cmap(i % 20), linewidths=0,
               rasterized=True)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("(b) Anotação original (no UMAP corrigido)", loc="left", fontsize=11)
ax.text(0.02, 0.02, "sem rótulos diretos: os 11 rótulos\nnão formam grupos "
        "coerentes neste espaço", transform=ax.transAxes, fontsize=8,
        color=plotting.INK["secondary"], va="bottom")

# (c) confiança
ax = fig.add_subplot(gs[0, 2])
conf = anotacao["polarizacao_confianca"].value_counts()
cores_conf = {"alta": plotting.SEVERITY_COLORS["INFO"],
              "média": plotting.SEVERITY_COLORS["MINOR"],
              "baixa": plotting.SEVERITY_COLORS["CRITICAL"]}
ax.bar(range(len(conf)), conf.values,
       color=[cores_conf.get(str(i).split(" ")[0], plotting.INK["muted"])
              for i in conf.index], width=0.65)
for i, v in enumerate(conf.values):
    ax.text(i, v + 0.05, str(v), ha="center", fontweight="bold")
ax.set_xticks(range(len(conf)))
ax.set_xticklabels(conf.index, fontsize=8, rotation=15, ha="right")
ax.set_ylabel("Clusters")
ax.set_title("(c) Confiança da atribuição", loc="left", fontsize=11)

# (d) heatmap de polarização
ax = fig.add_subplot(gs[1, :2])
im = ax.imshow(perfil_pol.T.values, cmap=plotting.DIVERGING, aspect="auto",
               vmin=-2, vmax=2)
ax.set_xticks(range(len(perfil_pol.index)))
ax.set_xticklabels([f"{c}\n{anotacao.loc[c,'celltype_literature']}"
                    for c in perfil_pol.index], fontsize=6.5)
ax.set_yticks(range(perfil_pol.shape[1]))
ax.set_yticklabels(perfil_pol.columns, fontsize=9)
ax.set_title("(d) Polarização funcional por cluster (z entre clusters)",
             loc="left", fontsize=11)
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.02, label="z-score")

# (e) margem da atribuição
ax = fig.add_subplot(gs[1, 2])
m = atrib_pol.sort_values("margem")
cores_m = [plotting.SEVERITY_COLORS["CRITICAL"] if v < 0.3
           else plotting.SEVERITY_COLORS["MINOR"] if v < 0.7
           else plotting.SEVERITY_COLORS["INFO"] for v in m["margem"]]
ax.barh(range(len(m)), m["margem"], color=cores_m, height=0.7)
ax.axvline(0.3, color=plotting.INK["muted"], ls="--", lw=1.2)
ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=8)
ax.set_xlabel("margem para o 2º programa")
ax.set_title("(e) Quão decidido é cada cluster", loc="left", fontsize=11)
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (f) composição por grupo clínico
ax = fig.add_subplot(gs[2, :2])
comp = pd.crosstab(adata.obs["library_id"], adata.obs["celltype_literature"],
                   normalize="index")
ordem_amostras = (adata.obs[["library_id", "classification"]].drop_duplicates()
                  .sort_values(["classification", "library_id"])["library_id"].tolist())
comp = comp.loc[ordem_amostras]
cores_ct = {c: cmap(i % 20) for i, c in enumerate(cats)}
plotting.composition_bars(comp, ax=ax, colors=cores_ct,
                          ylabel="Proporção de células",
                          title="(f) Composição por amostra — DESCRITIVO, sem teste",
                          legend_title="Tipo (R04)")
for i, s in enumerate(ordem_amostras):
    k = config.PATIENT_CLASSIFICATION[s.rsplit("_", 1)[0]]
    ax.get_xticklabels()[i].set_color(plotting.CLASSIFICATION_COLORS[k])

# (g) síntese
ax = fig.add_subplot(gs[2, 2]); ax.axis("off")
txt = f"""SINTESE

clusters anotados     {len(anotacao)}
rotulos distintos     {adata.obs['celltype_literature'].nunique()}

CONFIANCA
{conf.to_string()}

SENSIBILIDADE A DOUBLETS
rotulos que mudam     {int(sens['mudou'].sum())} de {len(sens)}

EIXO DE MEMORIA
reconstruido sem CD45RA/RO
-> nao equivalente ao da
   citometria de fluxo

NAO USADOS (nao inferiveis)
 GC-TFH, MZ-TFH, tTreg, pTreg"""
ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("R04 — Anotação convencional da literatura CD4⁺",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "R04_anotacao_literatura",
                 description="Anotação convencional: UMAP anotado, confiança e "
                             "margem por cluster, heatmap de polarização e "
                             "composição por amostra.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 9. Interpretação
#
# _(os números concretos aparecem nas tabelas acima; o texto abaixo comenta o
# que eles significam)_
#
# A anotação convencional é atribuída **por cluster e com margem declarada**.
# Clusters cuja margem para o segundo programa é pequena ficam com confiança
# baixa — informação que a anotação original descartava, porque usava
# `idxmax` sem verificar se havia máximo real.
#
# O eixo de diferenciação carrega uma ressalva que precisa acompanhar qualquer
# uso destes rótulos: ele **não é** o eixo da citometria. CD45RA e CD45RO não
# são mensuráveis nesta tecnologia (R03), e o que chamamos aqui de TCM/TEM é um
# perfil transcricional correlacionado, não a definição operacional clássica.
#
# ## 10. Limitações
#
# * Anotação por cluster herda toda a incerteza da escolha de resolução (R02),
#   que foi sensível ao critério e ficou documentada como tal.
# * As citocinas efetoras têm 0,1–0,7% de detecção. Elas confirmam ou refutam um
#   rótulo em nível de cluster, mas não o sustentam sozinhas.
# * A composição por amostra (painel f) é **descritiva**. Com MB e NP em n=1
#   paciente, nenhum teste de diferença entre grupos é feito aqui — isso vem em
#   R06, e apenas para os contrastes que 01B habilitou.
# * CellTypist foi treinado majoritariamente em coortes saudáveis; concordância
#   parcial com ele não é evidência forte contra a anotação.
#
# ## 11. Conclusão
#
# `celltype_literature` e `literature_confidence` ficam versionadas como camada
# própria, ao lado de `Celltypes` (original) — nenhuma sobrescreve a outra. A
# camada modular vem em R05.

# %% [markdown]
# ## Versionamento da etapa

# %%
versioning.save_obs(
    adata, STAGE, "literature_annotation",
    columns=["celltype_literature", "literature_confidence"],
    description="Anotação convencional da literatura CD4⁺ por cluster, com "
                "confiança baseada na margem para o segundo programa. Camada "
                "independente: não substitui Celltypes nem a anotação modular.",
    source=SOURCE, inputs=[str(BASE)],
    params={"cluster_key": CLUSTER, "min_z": 0.5, "min_margin": 0.3,
            "eixo_memoria": "reconstruído sem CD45RA/CD45RO",
            "rotulos_excluidos": ["GC_TFH", "MZ_TFH", "tTreg", "pTreg"]})

versioning.save_table(
    anotacao.reset_index(), STAGE, "cluster_annotation_table",
    description="Tabela de anotação por cluster: polarização, diferenciação, "
                "estado transversal, confiança, margem, nº de células e "
                "marcadores de DE.",
    source=SOURCE)

versioning.save_table(perfil_pol.reset_index(), STAGE, "polarization_profile",
                      description="Perfil z-score de polarização por cluster.",
                      source=SOURCE)
versioning.save_table(perfil_mem.reset_index(), STAGE, "differentiation_profile",
                      description="Perfil z-score de diferenciação por cluster.",
                      source=SOURCE)
versioning.save_table(perfil_st.reset_index(), STAGE, "state_profile",
                      description="Perfil z-score dos estados transversais por cluster.",
                      source=SOURCE)
versioning.save_table(sens.reset_index(), STAGE, "doublet_sensitivity",
                      description="Sensibilidade do rótulo à exclusão dos doublets "
                                  "remarcados em 02A.",
                      source=SOURCE)
versioning.save_table((corresp * 100).round(1).reset_index(), STAGE,
                      "agreement_with_original",
                      description="Correspondência entre a anotação original e a "
                                  "anotação da literatura (% por linha).",
                      source=SOURCE)
versioning.save_table(log.to_frame().drop(columns="evidence"), STAGE, "issues",
                      description="Problemas identificados na anotação.",
                      source=SOURCE)

print(log.summary().to_string())
