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
# # R02 — Escolha da resolução de clustering
#
# ## Objetivo
#
# Escolher a resolução do Leiden por **critério multicritério explícito**
# (seção 12), no espaço corrigido, e justificar a escolha — em vez de aceitar
# a resolução herdada (0.7) ou o máximo de silhouette.
#
# ## Pergunta biológica
#
# Quantos estados funcionais distintos de CD4⁺ este dado sustenta? Não "quantos
# clusters o algoritmo produz", mas quantos deles têm **identidade própria**:
# marcadores exclusivos, presença em vários pacientes e reprodutibilidade sob
# reamostragem. Um cluster que só aparece com uma semente, ou só num paciente,
# não é um estado celular — é uma partição de ruído.
#
# ## Dados utilizados
#
# `data/claude/R01_base/adata_reanalise_base.h5ad` — base corrigida de R01.
# Clustering avaliado sobre `X_emb_harmony_fix` e o grafo `harmony_fix`.
#
# ## Metodologia
#
# Cinco critérios independentes por resolução:
#
# | critério | o que mede | por que importa |
# |---|---|---|
# | estabilidade (ARI entre 5 sementes) | a partição se reproduz? | clusters instáveis são cortes num contínuo |
# | fração de clusters com marcadores **exclusivos** | cada cluster tem identidade própria? | um cluster cujos marcadores fortes também são fortes em outro é metade de um cluster partido |
# | separação de marcadores (1 − Jaccard) | os clusters são distintos entre si? | sobreposição alta = cluster partido |
# | silhouette | compacidade geométrica | critério do pipeline original, mantido com peso baixo |
# | cobertura por paciente | o cluster existe em vários indivíduos? | com n=7 e batch aninhado, cluster de 1 paciente é armadilha |
# | coerência biológica | quantos programas canônicos de CD4⁺ ganham cluster próprio? | uma resolução que não separa Treg de TFH não serve para anotar subtipos |
#
# ## Decisões importantes
#
# * A silhouette entra com peso **0,10**, não como critério único. Ela premia
#   sistematicamente poucos clusters grandes, e foi o que sustentou a escolha
#   original.
# * Os pesos são declarados no código e versionados. São uma priorização, não
#   uma verdade — quem discordar pode recalcular com outros pesos.
# * A avaliação roda no espaço **corrigido**. A resolução original (0.7, 17
#   clusters) é avaliada em paralelo no espaço antigo, para comparação.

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

from functions import clustering, config, plotting, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 60)
sc.settings.verbosity = 1

STAGE = "R02_resolucao"
SOURCE = "reanalise/R02_resolucao.ipynb"
RS = config.RANDOM_STATE
log = IssueLog()

BASE = config.DATA_OUT / "R01_base" / "adata_reanalise_base.h5ad"
adata = ad.read_h5ad(BASE)
print(f"base corrigida: {adata.n_obs:,} células × {adata.n_vars:,} genes")

RESOLUTIONS = [round(r, 1) for r in np.arange(0.1, 1.0, 0.1)]

# %% [markdown]
# ## 1. Por que a lógica original não funcionou aqui
#
# O código original (`classificaModular_updated.ipynb`, `_compute_plateau_mask`)
# procura uma região de platô na curva de número de clusters e, dentro dela,
# pega a maior silhouette. Se o platô tiver menos de 2 pontos, cai para um
# cotovelo geométrico e, por fim, para a maior silhouette global.
#
# Vale reproduzir a curva e ver em qual ramo a decisão caiu.

# %%
n_clusters_orig = [adata.obs[f"leiden_0_{i}"].nunique() for i in range(1, 10)]
n_clusters_fix = [adata.obs[f"leiden_fix_0_{i}"].nunique() for i in range(1, 10)]

curva = pd.DataFrame({
    "resolução": RESOLUTIONS,
    "n_clusters_original": n_clusters_orig,
    "n_clusters_corrigido": n_clusters_fix,
})
curva["Δ_original"] = curva["n_clusters_original"].diff()
curva["Δ_corrigido"] = curva["n_clusters_corrigido"].diff()
curva

# %%
growth = np.diff(n_clusters_orig) / np.diff(RESOLUTIONS)
max_rate = growth.max()
total_clusters = max(n_clusters_orig)
res_range = RESOLUTIONS[-1] - RESOLUTIONS[0]
elbow_threshold = min(0.20 * max_rate, 0.20 * (total_clusters / res_range))

plateau = np.zeros(len(n_clusters_orig), dtype=bool)
for i in range(1, len(n_clusters_orig) - 1):
    if growth[i - 1] <= elbow_threshold and growth[i] <= elbow_threshold:
        plateau[i] = True

print(f"taxa de crescimento (clusters por unidade de resolução): "
      f"{np.round(growth, 1)}")
print(f"limiar de platô calculado : {elbow_threshold:.2f}")
print(f"pontos classificados como platô: {int(plateau.sum())}")
print(f"\n→ platô com ≥2 pontos? {bool(plateau.sum() >= 2)}")

# %% [markdown]
# **Não há platô.** O número de clusters cresce de forma praticamente linear
# (taxa entre 10 e 30 clusters por unidade de resolução, sem região plana), e o
# detector encontra menos de 2 pontos de platô. A decisão original caiu, portanto,
# no fallback — **maior silhouette global** — sem o critério estrutural que o
# código pretendia aplicar.
#
# Isso não torna a resolução 0.7 errada. Torna-a **não justificada**: ela veio de
# um critério que se anunciava composto e operou como simples.

# %%
log.add(Issue(
    problem="a seleção de resolução caiu no fallback 'maior silhouette' porque "
            "não existe platô na curva de número de clusters",
    location="classificaModular_updated.ipynb, _select_plateau_silhouette",
    severity="MAJOR",
    impact="a resolução 0.7, sobre a qual toda a anotação foi construída, foi "
           "escolhida por um único critério geométrico, não pelo critério "
           "composto que o código anunciava. Silhouette isolada premia poucos "
           "clusters grandes e não mede identidade biológica.",
    correction="avaliação multicritério explícita neste notebook, com pesos "
               "declarados e versionados.",
    validation="reprodução da máscara de platô sobre a curva real: menos de 2 "
               "pontos classificados como platô.",
))

# %% [markdown]
# ## 2. Avaliação multicritério no espaço corrigido
#
# Cinco critérios, cada um calculado de forma independente. A estabilidade roda
# o Leiden novamente com 5 sementes por resolução — é a parte cara, e a mais
# informativa.

# %%
# Marcadores avaliados sobre os HVGs: mesma base de genes em todas as
# resoluções, o que é o necessário para comparar — e ~9x mais rápido.
GENE_MASK = adata.var["highly_variable"].to_numpy()
print(f"genes usados na avaliação de marcadores: {int(GENE_MASK.sum()):,}\n")

eval_fix = clustering.evaluate_resolutions(
    adata, resolutions=RESOLUTIONS, use_rep="X_emb_harmony_fix",
    cluster_prefix="leiden_fix_",
    neighbors_key="harmony_fix", layer="log", patient_col="patient",
    seeds=(0, 1, 2, 3, 4), random_state=RS, gene_mask=GENE_MASK)

# %%
eval_fix[["resolution", "n_clusters", "silhouette", "stability_ari_mean",
          "stability_ari_min", "frac_clusters_with_markers",
          "program_separation", "programas_colidindo", "clusters_suficientes",
          "n_exclusive_markers_median", "n_exclusive_markers_min",
          "marker_jaccard_mean", "smallest_cluster", "n_clusters_under_50",
          "clusters_single_patient", "median_patients_per_cluster"]].round(3)

# %% [markdown]
# **Nota metodológica sobre este critério.** A primeira versão contava apenas se
# cada cluster tinha algum gene diferencialmente expresso — e devolvia 100% para
# todas as resoluções, o que a tornava inútil como critério de escolha (com
# 2.000 HVGs e Wilcoxon sobre milhares de células, qualquer partição produz
# genes significativos). A versão usada aqui exige **exclusividade**: um gene só
# conta se for marcador forte (padj < 0,05 e log2FC > 1) daquele cluster e de
# nenhum outro. É essa exigência que distingue um cluster com identidade de
# metade de um cluster partido em dois.

# %% [markdown]
# ## 3. Ranking

# %%
PESOS = {
    "stability_ari_mean": 0.25,
    "frac_clusters_with_markers": 0.25,
    "program_separation": 0.25,          # coerência biológica (seção 12)
    "marker_separation": 0.15,
    "silhouette": 0.05,
    "patient_coverage": 0.05,
}
ranked = clustering.rank_resolutions(eval_fix, weights=PESOS)
ranked[["rank", "resolution", "n_clusters", "score", "stability_ari_mean",
        "frac_clusters_with_markers", "program_separation",
        "programas_colidindo", "clusters_suficientes",
        "marker_separation", "silhouette",
        "patient_coverage"]].round(3)

# %%
# Que programa canônico cada resolução consegue isolar, e em qual cluster
prog = pd.DataFrame([
    {"resolução": r["resolution"], "n_clusters": int(r["n_clusters"]),
     **{k: v for k, v in r["mapa_programa_cluster"].items()}}
    for _, r in eval_fix.iterrows()
]).set_index("resolução")
prog

# %%
# ── Condição necessária antes do escore ────────────────────────────────────
#
# O escore composto é uma média ponderada e, como toda média, pode compensar
# uma falha grave com boas notas em outros critérios. Para este projeto há uma
# condição que NÃO é compensável: se a resolução funde programas canônicos
# distintos (Treg com interferon, TFH com proliferação), ela não sustenta a
# nomenclatura de subtipos, por mais estável que seja.
#
# Aplicamos essa condição como filtro, e o escore decide apenas entre as
# resoluções que a satisfazem.
elegiveis = ranked[(ranked["clusters_suficientes"]) &
                   (ranked["programas_colidindo"] == 0)]
print("Resoluções elegíveis (clusters suficientes E nenhum programa fundido):")
print(elegiveis[["resolution", "n_clusters", "score", "stability_ari_mean",
                 "frac_clusters_with_markers"]].round(3).to_string(index=False))

if len(elegiveis) == 0:
    raise RuntimeError("nenhuma resolução separa os programas canônicos")

melhor = float(elegiveis.iloc[0]["resolution"])
melhor_key = f"leiden_fix_{str(melhor).replace('.', '_')}"
print(f"\nresolução escolhida: {melhor}  →  "
      f"{int(elegiveis.iloc[0]['n_clusters'])} clusters")
print(f"coluna: {melhor_key}")
print(f"\nsem o filtro, o escore escolheria: {ranked.iloc[0]['resolution']} "
      f"({int(ranked.iloc[0]['n_clusters'])} clusters, "
      f"{int(ranked.iloc[0]['programas_colidindo'])} programas fundidos)")

# sensibilidade aos pesos: e se silhouette dominasse, como no original?
alt = clustering.rank_resolutions(eval_fix, weights={"silhouette": 1.0})
print(f"\nse a escolha fosse só por silhouette: "
      f"{alt.iloc[0]['resolution']} ({int(alt.iloc[0]['n_clusters'])} clusters)")
alt2 = clustering.rank_resolutions(eval_fix, weights={"stability_ari_mean": 1.0})
print(f"se fosse só por estabilidade        : "
      f"{alt2.iloc[0]['resolution']} ({int(alt2.iloc[0]['n_clusters'])} clusters)")

# %% [markdown]
# ## 4. Comparação com a resolução herdada

# %%
comp = pd.DataFrame([
    {"espaço": "original", "resolução": 0.7,
     "n_clusters": int(adata.obs["leiden_0_7"].nunique())},
    {"espaço": "corrigido", "resolução": 0.7,
     "n_clusters": int(adata.obs["leiden_fix_0_7"].nunique())},
    {"espaço": "corrigido", "resolução": melhor,
     "n_clusters": int(adata.obs[melhor_key].nunique())},
])

# critérios do espaço ORIGINAL na resolução 0.7, para comparação justa
orig_eval = clustering.evaluate_resolutions(
    adata, resolutions=[0.7], use_rep="X_emb_harmony",
    cluster_prefix="leiden_", neighbors_key=None,
    layer="log", patient_col="patient", seeds=(0, 1, 2), random_state=RS,
    gene_mask=GENE_MASK)

lado_a_lado = pd.concat([
    orig_eval.assign(espaço="original (X_emb_harmony)"),
    eval_fix[eval_fix["resolution"] == 0.7].assign(espaço="corrigido (res 0.7)"),
    eval_fix[eval_fix["resolution"] == melhor].assign(espaço=f"corrigido (res {melhor})"),
])[["espaço", "resolution", "n_clusters", "silhouette", "stability_ari_mean",
    "frac_clusters_with_markers", "marker_jaccard_mean",
    "clusters_single_patient", "smallest_cluster"]]
lado_a_lado.round(3)

# %% [markdown]
# ## 5. Visualizações

# %%
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)

x = eval_fix["resolution"]

# (a) ausência de platô
ax = fig.add_subplot(gs[0, 0])
ax.plot(curva["resolução"], curva["n_clusters_original"], marker="o",
        color=plotting.SEVERITY_COLORS["CRITICAL"], label="espaço original")
ax.plot(curva["resolução"], curva["n_clusters_corrigido"], marker="s",
        color=plotting.CATEGORICAL[2], label="espaço corrigido")
ax.set_xlabel("Resolução"); ax.set_ylabel("Nº de clusters")
ax.set_title("(a) Não há platô a detectar", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (b) estabilidade
ax = fig.add_subplot(gs[0, 1])
ax.plot(x, eval_fix["stability_ari_mean"], marker="o",
        color=plotting.CATEGORICAL[0], label="ARI médio entre sementes")
ax.fill_between(x, eval_fix["stability_ari_min"], eval_fix["stability_ari_mean"],
                color=plotting.CATEGORICAL[0], alpha=0.15)
ax.plot(x, eval_fix["stability_ari_min"], ls="--", lw=1.2,
        color=plotting.CATEGORICAL[0], label="ARI mínimo")
ax.axvline(melhor, color=plotting.CATEGORICAL[2], lw=2, ls="-")
ax.set_xlabel("Resolução"); ax.set_ylabel("Concordância entre 5 sementes")
ax.set_ylim(0, 1.02)
ax.set_title("(b) Estabilidade", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower left")

# (c) marcadores
ax = fig.add_subplot(gs[0, 2])
ax.plot(x, eval_fix["frac_clusters_with_markers"], marker="o",
        color=plotting.CATEGORICAL[1], label="clusters com marcadores exclusivos")
ax.plot(x, 1 - eval_fix["marker_jaccard_mean"], marker="s",
        color=plotting.CATEGORICAL[3], label="separação de marcadores (1−Jaccard)")
ax.axvline(melhor, color=plotting.CATEGORICAL[2], lw=2)
ax.set_xlabel("Resolução"); ax.set_ylabel("Fração")
ax.set_ylim(0, 1.02)
ax.set_title("(c) Identidade dos clusters", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower left")

# (d) silhouette vs escore composto
ax = fig.add_subplot(gs[1, 0])
r_sorted = ranked.sort_values("resolution")
ax.plot(r_sorted["resolution"], r_sorted["score"] / r_sorted["score"].max(),
        marker="o", color=plotting.CATEGORICAL[2], label="escore multicritério")
sil_norm = ((eval_fix["silhouette"] - eval_fix["silhouette"].min()) /
            (eval_fix["silhouette"].max() - eval_fix["silhouette"].min()))
ax.plot(x, sil_norm, marker="s", color=plotting.SEVERITY_COLORS["CRITICAL"],
        label="silhouette (critério original)")
ax.axvline(melhor, color=plotting.CATEGORICAL[2], lw=2)
ax.axvline(0.7, color=plotting.SEVERITY_COLORS["CRITICAL"], lw=1.5, ls="--")
ax.set_xlabel("Resolução"); ax.set_ylabel("Escore normalizado")
ax.set_title("(d) Os dois critérios discordam?", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower left")

# (e) risco: clusters pequenos e de um só paciente
ax = fig.add_subplot(gs[1, 1])
w = 0.35
xi = np.arange(len(x))
ax.bar(xi - w/2, eval_fix["n_clusters_under_50"], w,
       color=plotting.SEVERITY_COLORS["MINOR"], label="clusters < 50 células")
ax.bar(xi + w/2, eval_fix["clusters_single_patient"], w,
       color=plotting.SEVERITY_COLORS["CRITICAL"], label="clusters de 1 paciente")
ax.set_xticks(xi); ax.set_xticklabels([f"{v:.1f}" for v in x])
ax.set_xlabel("Resolução"); ax.set_ylabel("Nº de clusters")
ax.set_title("(e) Clusters de risco", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (f) UMAP na resolução escolhida
ax = fig.add_subplot(gs[1, 2])
U = np.asarray(adata.obsm["X_umap_fix"])
labels = adata.obs[melhor_key].astype(str)
cats = sorted(labels.unique(), key=lambda v: int(v))
cmap = plt.get_cmap("tab20")
for i, c in enumerate(cats):
    m = (labels == c).values
    ax.scatter(U[m, 0], U[m, 1], s=1.2, color=cmap(i % 20), linewidths=0,
               rasterized=True)
    ax.text(np.median(U[m, 0]), np.median(U[m, 1]), c, fontsize=9,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title(f"(f) Resolução escolhida: {melhor} — {len(cats)} clusters",
             loc="left", fontsize=11)

fig.suptitle("R02 — Escolha da resolução por critério multicritério",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "R02_selecao_resolucao",
                 description="Seleção de resolução: ausência de platô, estabilidade "
                             "entre sementes, identidade dos clusters, comparação com "
                             "o critério original e UMAP da resolução escolhida.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 6. Interpretação
#
# _(preenchido a partir dos números acima na execução)_

# %%
best = elegiveis.iloc[0]          # a escolha filtrada, não o topo do escore bruto
res07 = eval_fix[eval_fix["resolution"] == 0.7].iloc[0]

print(f"""
RESOLUÇÃO ESCOLHIDA: {melhor}  ({int(best['n_clusters'])} clusters)

  estabilidade (ARI médio entre 5 sementes) : {best['stability_ari_mean']:.3f}
  clusters com marcadores próprios          : {best['frac_clusters_with_markers']:.0%}
  separação de marcadores (1 − Jaccard)     : {1 - best['marker_jaccard_mean']:.3f}
  silhouette                                : {best['silhouette']:+.3f}
  menor cluster                             : {int(best['smallest_cluster'])} células
  clusters de um só paciente                : {int(best['clusters_single_patient'])}
  programas canônicos fundidos              : {int(best['programas_colidindo'])}

COMPARAÇÃO COM A RESOLUÇÃO HERDADA (0.7, espaço corrigido)

  estabilidade                              : {res07['stability_ari_mean']:.3f}
  clusters com marcadores próprios          : {res07['frac_clusters_with_markers']:.0%}
  clusters de um só paciente                : {int(res07['clusters_single_patient'])}
  menor cluster                             : {int(res07['smallest_cluster'])} células
""")

# %% [markdown]
# ## 7. Limitações
#
# * Os pesos do escore são uma priorização declarada, não uma verdade. A tabela
#   de sensibilidade mostra qual resolução venceria sob cada critério isolado —
#   se a escolha muda muito com os pesos, ela é frágil, e isso fica visível.
# * A estabilidade é medida entre sementes do Leiden, não entre subamostras de
#   células. É a forma mais barata de instabilidade de detectar; bootstrap de
#   células seria mais rigoroso e não foi feito por custo.
# * `marker_quality` usa Wilcoxon célula a célula, que é anticonservador com
#   milhares de células. Aqui ele é usado apenas de forma **comparativa entre
#   resoluções**, nunca para afirmar que um gene é marcador — para isso, R06
#   usa pseudobulk.
# * Um cluster presente em vários pacientes ainda pode ser artefato técnico
#   compartilhado. Cobertura por paciente descarta o modo de falha mais óbvio,
#   não todos.
#
# ## 8. Conclusão
#
# A resolução escolhida e a coluna correspondente ficam versionadas e passam a
# ser o particionamento de referência da reanálise. A resolução 0.7 original
# continua no objeto e pode ser comparada a qualquer momento.

# %% [markdown]
# ## Versionamento da etapa

# %%
versioning.save_table(
    eval_fix, STAGE, "resolution_metrics",
    description="Avaliação multicritério de cada resolução no espaço corrigido: "
                "estabilidade entre sementes, qualidade e especificidade de "
                "marcadores, silhouette, tamanho de clusters e cobertura por paciente.",
    source=SOURCE, inputs=[str(BASE)],
    params={"resolutions": RESOLUTIONS, "seeds": [0, 1, 2, 3, 4],
            "use_rep": "X_emb_harmony_fix", "random_state": RS})

versioning.save_table(
    ranked, STAGE, "resolution_ranking",
    description="Ranking das resoluções pelo escore composto, com os pesos usados.",
    source=SOURCE, params={"pesos": PESOS})

versioning.save_table(
    lado_a_lado, STAGE, "comparison_with_inherited",
    description="Comparação lado a lado: espaço original em 0.7, espaço corrigido "
                "em 0.7 e espaço corrigido na resolução escolhida.",
    source=SOURCE)

versioning.save_obs(
    adata, STAGE, "chosen_resolution",
    columns=[melhor_key],
    description=f"Particionamento de referência da reanálise: {melhor_key} "
                f"({int(adata.obs[melhor_key].nunique())} clusters).",
    source=SOURCE, params={"resolution": melhor, "column": melhor_key,
                           "criterio": "escore multicritério", "pesos": PESOS})

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas identificados na seleção de resolução.",
    source=SOURCE)

print(log.summary().to_string())
log.show()
