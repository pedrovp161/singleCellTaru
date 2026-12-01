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
# # R01 — Base corrigida da reanálise
#
# ## Objetivo
#
# Construir **um único objeto de trabalho** que aplica todas as correções
# validadas na auditoria (01A–02B) e preserva tudo que foi auditado e
# considerado correto. Deste objeto sai toda a reanálise: resolução, anotação,
# nomenclatura modular, composição, vias e benchmark.
#
# O objeto original nunca é tocado. O corrigido é um arquivo novo, e cada
# representação original continua presente ao lado da corrigida, para que
# qualquer comparação seja possível a qualquer momento.
#
# ## Pergunta biológica
#
# Nenhuma ainda — esta é a etapa que torna as perguntas biológicas respondíveis.
# A pergunta operacional é: *qual é o menor conjunto de correções que torna este
# dado apto a sustentar as análises seguintes, sem inventar dado que não existe?*
#
# ## Dados utilizados
#
# | fonte | uso |
# |---|---|
# | `data/adata_harmony_subset_T_no8_.h5ad` | objeto principal (somente leitura) |
# | `data/claude/02_processing_audit/*.npy` | PCA, Harmony e UMAP corrigidos |
# | `data/claude/02_processing_audit/leiden_fix.parquet` | clusterings corrigidos |
# | `data/claude/02_doublet_audit/high_doublet_score_flags.parquet` | doublets remarcados |
# | `data/raw_h5ad/*.h5ad` | recuperação das citocinas filtradas |
# | `data/raw/CTH92_ML/features.tsv.gz` | referência de símbolos do dataset |
#
# ## Metodologia
#
# Aplicar, na ordem, as decisões do registro de correções
# (`functions.corrections`), verificando cada uma após aplicá-la.
#
# ## Decisões importantes
#
# * **Nenhuma célula é removida.** Doublets remarcados e células B contaminantes
#   entram como *flags*, não como exclusão. Remover exigiria refazer embedding,
#   grafo e clustering — e a decisão de excluir pertence a cada análise, não à
#   base.
# * As representações originais (`X_pca`, `X_emb_harmony`, `X_umap`) e os
#   `leiden_0_*` continuam no objeto. As corrigidas ganham sufixo `_fix`.
# * Os genes recuperados são marcados em `var['recovered_from_raw']`. Nenhuma
#   análise deve usá-los sem saber que vieram por essa rota.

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

from functions import (config, corrections, design, plotting, recovery,
                       validation, versioning)
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 70)
sc.settings.verbosity = 1

STAGE = "R01_base"
SOURCE = "reanalise/R01_base_corrigida.ipynb"
RS = config.RANDOM_STATE
log = IssueLog()

AUDIT_PROC = "02_processing_audit"
AUDIT_DBL = "02_doublet_audit"

# %% [markdown]
# ## 1. O que esta reanálise corrige e o que mantém
#
# O registro abaixo é a resposta explícita a "corrigir os erros e manter os que
# foram considerados corretos". Toda linha `MANTIDO` é uma decisão defendida,
# não uma omissão.

# %%
reg = corrections.registry()
print(corrections.summary().to_string())
print()
reg[["id", "severidade", "decisao", "achado", "onde"]]

# %%
reg[reg["decisao"].isin(["CORRIGIDO", "MARCADO"])][["id", "decisao", "acao", "onde"]]

# %% [markdown]
# ## 2. Objeto de partida

# %%
adata = ad.read_h5ad(config.ADATA_MAIN)
print(f"objeto original: {adata.n_obs:,} células × {adata.n_vars:,} genes")
print(f"layers : {list(adata.layers.keys())}")
print(f"obsm   : {list(adata.obsm.keys())}")

n_obs_inicial, n_vars_inicial = adata.shape
obs_cols_originais = set(adata.obs.columns)

# %% [markdown]
# ## 3. C01 — Classificação clínica corrigida
#
# HNP44 é hanseníase neural pura, e a regra original (`else "MB"`) o colocou em
# multibacilar. A nova coluna vem de um mapa explícito paciente→classe; a
# original é preservada.

# %%
adata = design.derive_design(adata, inplace=True)

print(pd.crosstab(adata.obs["classificacao"], adata.obs["classification"]))
print()
print("pacientes por grupo:")
print(adata.obs[["patient", "classification"]].drop_duplicates()
      .groupby("classification", observed=False).size().to_string())

assert (adata.obs.groupby("patient", observed=True)["classification"]
        .nunique() == 1).all(), "classificação varia dentro de paciente"
print("\n✓ classificação é fixa por paciente")

# %% [markdown]
# ## 4. C02 — Representações corrigidas
#
# PCA sobre matriz lognorm escalonada, Harmony sobre ela, e grafo/UMAP/clustering
# reconstruídos (feito em 02B). Aqui apenas anexamos, mantendo as originais.

# %%
X_pca_fix = versioning.load_array(AUDIT_PROC, "X_pca_fix")
X_emb_fix = versioning.load_array(AUDIT_PROC, "X_emb_harmony_fix")
X_umap_fix = versioning.load_array(AUDIT_PROC, "X_umap_fix")

for name, arr in [("X_pca_fix", X_pca_fix), ("X_emb_harmony_fix", X_emb_fix),
                  ("X_umap_fix", X_umap_fix)]:
    assert arr.shape[0] == adata.n_obs, f"{name}: {arr.shape[0]} ≠ {adata.n_obs}"
    adata.obsm[name] = arr
    print(f"  {name:20s} {arr.shape}")

print(f"\nobsm agora: {list(adata.obsm.keys())}")

# %%
# clusterings corrigidos, alinhados pela chave library_id|barcode
leiden_fix = versioning.load_table(AUDIT_PROC, "leiden_fix")
key_atual = versioning.cell_key(adata.obs["library_id"], adata.obs_names)

leiden_fix = leiden_fix.set_index("cell_key")
assert pd.Index(key_atual).isin(leiden_fix.index).all(), "chaves não batem"
leiden_fix = leiden_fix.loc[key_atual]

res_cols = [c for c in leiden_fix.columns if c.startswith("leiden_fix_")]
for c in res_cols:
    adata.obs[c] = pd.Categorical(leiden_fix[c].values)

print(f"clusterings corrigidos anexados: {len(res_cols)}")
pd.DataFrame({
    "resolução": [c.replace("leiden_fix_", "").replace("_", ".") for c in res_cols],
    "n_clusters_corrigido": [adata.obs[c].nunique() for c in res_cols],
    "n_clusters_original": [adata.obs[f"leiden_0_{c[-1]}"].nunique() for c in res_cols],
})

# %%
# grafo de vizinhança sobre o embedding corrigido, sem apagar o original
sc.pp.neighbors(adata, use_rep="X_emb_harmony_fix", n_pcs=15,
                key_added="harmony_fix", random_state=RS)
print(f"obsp: {list(adata.obsp.keys())}")
print(f"uns['harmony_fix']: {adata.uns['harmony_fix']['params']}")

# %% [markdown]
# ## 5. C06 — Doublets remarcados (sem remoção)
#
# O threshold automático do Scrublet falhou; a remarcação usa threshold
# calibrado pela taxa esperada do 10x por amostra. As células **não** são
# removidas: cada análise decide se as exclui, e 03/04 usam isso como
# sensibilidade.

# %%
flags = versioning.load_table(AUDIT_DBL, "high_doublet_score_flags")
flags = flags.loc[key_atual]

adata.obs["doublet_score_rerun"] = flags["doublet_score_rerun"].values
adata.obs["doublet_flag_by_rate"] = flags["doublet_flag_by_rate"].values
adata.obs["doublet_top5pct"] = flags["doublet_top5pct"].values

print(f"marcadas por taxa calibrada : {int(adata.obs['doublet_flag_by_rate'].sum()):,} "
      f"({adata.obs['doublet_flag_by_rate'].mean():.2%})")
print(f"marcadas pelo top 5%        : {int(adata.obs['doublet_top5pct'].sum()):,}")
print(f"removidas pelo pipeline original (não estão aqui): 38")

print("\ndistribuição das marcadas por grupo clínico:")
print(pd.crosstab(adata.obs["classification"], adata.obs["doublet_flag_by_rate"],
                  normalize="index").round(3).to_string())

# %% [markdown]
# ## 6. C09 — Células B contaminantes marcadas

# %%
is_b = adata.obs["cell_type_lvl2"].astype(str).str.contains("B cells").values
adata.obs["contaminant_bcell"] = is_b

print(f"células B marcadas: {int(is_b.sum())}")
print("\nonde estão nos clusterings:")
print(pd.DataFrame({
    "leiden_0_7 (original)": adata.obs.loc[is_b, "leiden_0_7"].value_counts().head(3),
}).to_string())
print()
print(adata.obs.loc[is_b, "leiden_fix_0_7"].value_counts().head(3).to_string())
print("\nrótulo que receberam na anotação original:")
print(adata.obs.loc[is_b, "Celltypes"].value_counts().to_string())

# %% [markdown]
# No clustering corrigido elas continuam agrupadas, o que é um bom sinal sobre o
# novo espaço: uma contaminação real deve formar seu próprio grupo. Elas
# receberam o rótulo `TFR` na anotação original — um cluster de células B
# anotado como T folicular regulatória.

# %% [markdown]
# ## 7. C12 — Tradução de símbolos: verificação e rebaixamento
#
# Em 01A registrei como MAJOR que 2.314 genes permanecem em Ensembl ID. A
# verificação contra a referência do próprio dataset mostra que a severidade
# estava alta demais.

# %%
features = pd.read_csv(config.DATA_IN / "raw" / "CTH92_ML" / "features.tsv.gz",
                       sep="\t", header=None, names=["gene_id", "symbol", "type"])
ref_map = features.set_index("gene_id")["symbol"]

ensg = pd.Index(adata.var_names)[pd.Index(adata.var_names).str.startswith("ENSG")]
sym = ref_map.reindex(ensg)
sem_simbolo_na_ref = sym.astype(str).str.startswith("ENSG")

print(f"genes em Ensembl ID no objeto        : {len(ensg):,}")
print(f"presentes na referência 10x          : {int(sym.notna().sum()):,}")
print(f"que a própria referência nomeia ENSG : {int(sem_simbolo_na_ref.sum()):,} "
      f"({sem_simbolo_na_ref.mean():.1%})")
print(f"realmente recuperáveis               : "
      f"{int((~sem_simbolo_na_ref & sym.notna()).sum())}")
print("\nexemplos dos recuperáveis:")
print(sym[~sem_simbolo_na_ref & sym.notna()].head(8).to_string())

# %% [markdown]
# **2.249 dos 2.314 não têm símbolo HGNC na própria referência do experimento** —
# não há o que traduzir. Os 65 restantes são lncRNA, antisense e pseudogenes.
# Nenhum marcador canônico de célula T está escondido aí.
#
# A severidade original (MAJOR, sob a hipótese de que assinaturas perderiam
# genes) estava errada. O problema real de cobertura de assinatura é outro, e
# está na próxima seção.

# %%
adata.var["symbol_from_ref"] = ref_map.reindex(adata.var_names).values
adata.var["no_hgnc_symbol"] = (
    pd.Index(adata.var_names).str.startswith("ENSG") &
    pd.Series(ref_map.reindex(adata.var_names).values, index=adata.var_names)
      .astype(str).str.startswith("ENSG").values
)
print(f"var['no_hgnc_symbol'] marcados: {int(adata.var['no_hgnc_symbol'].sum()):,}")

# %% [markdown]
# ## 8. C08 — Recuperação das citocinas que definem os subtipos
#
# Este é o problema real de cobertura. As citocinas efetoras que **definem** TH2,
# TH9, TH17, TFH e Treg não estão no objeto — não por falha de tradução, mas
# porque o filtro de genes por amostra as removeu antes da interseção entre as
# 14 bibliotecas.
#
# São genes expressos por 0,1–0,6% das células, o que é o comportamento normal
# de citocina em scRNA-seq: transcrito transiente e de baixa abundância.

# %%
ausentes = [g for g in recovery.MISSING_SIGNATURE_GENES if g not in adata.var_names]
print(f"genes de assinatura ausentes: {ausentes}\n")

# Fator de tamanho do objeto ANTES de anexar nada. É o denominador que define a
# escala de layers['log'] e precisa ficar gravado: recalculá-lo depois incluiria
# os genes novos e deslocaria todos os valores.
adata.obs["size_factor_base"] = recovery.size_factors(adata)

counts_rec, log_rec, rec_report = recovery.recover_genes(
    adata, config.PER_SAMPLE_DIRS["raw"], genes=ausentes,
    size_factor=adata.obs["size_factor_base"].to_numpy())

# %%
rec_report.round(3)

# %% [markdown]
# A coluna `uso_recomendado` é o ponto metodológico: com 50–237 células
# positivas em 34.660, esses genes **não sustentam um score por célula**. Um
# `score_genes` com IL9 daria essencialmente zero para todas as células e ruído
# para meia dúzia. O uso legítimo é como **evidência por cluster**: a fração de
# células positivas dentro de cada cluster, comparada entre clusters.
#
# É assim que serão usados em R03.

# %%
adata = recovery.append_genes(adata, counts_rec, log_rec)

print(f"objeto: {adata.n_obs:,} células × {adata.n_vars:,} genes "
      f"(+{adata.n_vars - n_vars_inicial} recuperados)")
print(f"marcados em var['recovered_from_raw']: "
      f"{int(adata.var['recovered_from_raw'].sum())}")
print()
for g in ausentes:
    if g in adata.var_names:
        v = adata[:, g].layers["counts"]
        n_pos = int((v.toarray() > 0).sum())
        print(f"  {g:8s} {n_pos:>5,} células positivas no objeto final")

# %% [markdown]
# ### 8.1 Verificação de consistência da normalização
#
# Os genes recuperados foram normalizados com o fator de tamanho gravado em
# `obs['size_factor_base']`. A verificação recomputa a lognorm de genes que já
# existiam e compara com a layer original — se a fórmula e o fator estiverem
# certos, a diferença tem de ser numérica, não estrutural.

# %%
sf = adata.obs["size_factor_base"].to_numpy()

for g_teste in ["IFNG", "FOXP3", "TBX21"]:
    c = np.asarray(adata[:, g_teste].layers["counts"].todense()).ravel()
    l_gravado = np.asarray(adata[:, g_teste].layers["log"].todense()).ravel()
    l_recomputado = np.log1p(c / sf * 1e4)
    d = np.abs(l_gravado - l_recomputado).max()
    print(f"  {g_teste:7s} max |diferença| = {d:.3e}   confere = "
          f"{np.allclose(l_gravado, l_recomputado, atol=1e-4)}")

# %% [markdown]
# Nota sobre o denominador: `obs['size_factor_base']` soma as contagens dos
# **17.648 genes originais**. Depois de anexar os 10 recuperados,
# `layers['counts'].sum(axis=1)` passa a ser ligeiramente maior para as células
# que expressam alguma citocina. É por isso que o fator fica gravado em `obs`:
# qualquer código a jusante que precise da escala deve usar essa coluna, não
# recalcular a soma.

# %%
sf_pos = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
delta = sf_pos - sf
print(f"células cujo total mudou ao anexar: {int((delta > 0).sum()):,}")
print(f"aumento mediano nessas células    : {np.median(delta[delta > 0]):.1f} contagens "
      f"({np.median(delta[delta > 0] / sf[delta > 0]) * 100:.3f}% do total)")

# %% [markdown]
# ## 9. Validação da base construída

# %%
log.extend(validation.validate_adata(
    adata, roles=config.OBS_ROLES, counts_layer="counts", lognorm_layer="log"))
log.extend(validation.validate_groups(
    adata, group_col="classification", sample_col="patient",
    min_samples_per_group=3))
log.extend(validation.validate_sample_balance(
    adata, sample_col="library_id", min_cells=200))

print(log.summary().to_string())

# %%
checks = {
    "nenhuma célula perdida": adata.n_obs == n_obs_inicial,
    "nenhuma coluna de obs original removida":
        obs_cols_originais.issubset(set(adata.obs.columns)),
    "representações originais preservadas":
        all(k in adata.obsm for k in ["X_pca", "X_emb_harmony", "X_umap"]),
    "representações corrigidas presentes":
        all(k in adata.obsm for k in ["X_pca_fix", "X_emb_harmony_fix", "X_umap_fix"]),
    "clusterings originais preservados":
        all(f"leiden_0_{i}" in adata.obs for i in range(1, 10)),
    "clusterings corrigidos presentes":
        all(f"leiden_fix_0_{i}" in adata.obs for i in range(1, 10)),
    "counts continua inteiro":
        bool(np.allclose(adata.layers["counts"].data[:100000],
                         np.round(adata.layers["counts"].data[:100000]))),
    "grafo corrigido presente": "harmony_fix_connectivities" in adata.obsp,
    "genes recuperados marcados": bool(adata.var["recovered_from_raw"].any()),
    "colunas de var preservadas":
        {"highly_variable", "gene_ids", "mt", "rps", "rpl"}.issubset(set(adata.var.columns)),
    "HVGs ainda marcados": int(adata.var["highly_variable"].sum()) == 2000,
}
for k, v in checks.items():
    print(f"  {'✓' if v else '✗'}  {k}")
assert all(checks.values()), "verificação da base falhou"

# %% [markdown]
# ## 10. Visualizações

# %%
fig = plt.figure(figsize=(16, 9.5))
gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.28)

U_old = np.asarray(adata.obsm["X_umap"])
U_new = np.asarray(adata.obsm["X_umap_fix"])

# (a,b) UMAPs por grupo clínico corrigido
for j, (U, ttl) in enumerate([(U_old, "(a) UMAP original"),
                              (U_new, "(b) UMAP corrigido")]):
    ax = fig.add_subplot(gs[0, j])
    for k in config.CLASSIFICATION_ORDER:
        m = (adata.obs["classification"] == k).values
        ax.scatter(U[m, 0], U[m, 1], s=1.0,
                   color=plotting.CLASSIFICATION_COLORS[k], label=f"{k} (n={m.sum():,})",
                   linewidths=0, rasterized=True, alpha=0.65)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"{ttl} — grupo clínico", loc="left", fontsize=11)
    if j == 1:
        ax.legend(fontsize=7.5, markerscale=8, loc="upper right")

# (c) doublets remarcados no UMAP corrigido
ax = fig.add_subplot(gs[0, 2])
m = adata.obs["doublet_flag_by_rate"].values
ax.scatter(U_new[~m, 0], U_new[~m, 1], s=1.0, color=plotting.INK["grid"],
           linewidths=0, rasterized=True)
ax.scatter(U_new[m, 0], U_new[m, 1], s=2.5,
           color=plotting.SEVERITY_COLORS["CRITICAL"], linewidths=0,
           rasterized=True, label=f"doublet remarcado (n={int(m.sum()):,})")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("(c) Doublets remarcados", loc="left", fontsize=11)
ax.legend(fontsize=8, markerscale=5, loc="upper right")

# (d) detecção das citocinas recuperadas
ax = fig.add_subplot(gs[1, 0])
r = rec_report.sort_values("n_celulas_detectadas")
cores = [plotting.SEVERITY_COLORS["CRITICAL"] if n < 50
         else plotting.SEVERITY_COLORS["MINOR"] if n < 200
         else plotting.SEVERITY_COLORS["INFO"]
         for n in r["n_celulas_detectadas"]]
ax.barh(range(len(r)), r["n_celulas_detectadas"], color=cores, height=0.7)
ax.axvline(50, color=plotting.INK["muted"], ls="--", lw=1.2)
ax.axvline(200, color=plotting.INK["muted"], ls="--", lw=1.2)
ax.set_yticks(range(len(r))); ax.set_yticklabels(r["gene"], fontsize=9)
ax.set_xlabel("Células positivas (de 34.660)")
ax.set_title("(d) Citocinas recuperadas do bruto", loc="left", fontsize=11)
ax.text(52, -0.4, "evidência\npor cluster", fontsize=7.5, color=plotting.INK["secondary"])
ax.text(205, -0.4, "score por\ncélula", fontsize=7.5, color=plotting.INK["secondary"])
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (e) decisões da reanálise
ax = fig.add_subplot(gs[1, 1])
s = corrections.summary()["n"]
cores_dec = {"CORRIGIDO": plotting.CATEGORICAL[2], "MANTIDO": plotting.CATEGORICAL[0],
             "MARCADO": plotting.SEVERITY_COLORS["MINOR"],
             "IRRECUPERAVEL": plotting.SEVERITY_COLORS["CRITICAL"],
             "NAO_PROBLEMA": plotting.INK["muted"]}
ax.bar(range(len(s)), s.values, color=[cores_dec[i] for i in s.index], width=0.7)
for i, v in enumerate(s.values):
    ax.text(i, v + 0.1, str(v), ha="center", fontweight="bold")
ax.set_xticks(range(len(s)))
ax.set_xticklabels([i.replace("_", " ").capitalize() for i in s.index],
                   fontsize=8, rotation=30, ha="right")
ax.set_ylabel("Achados")
ax.set_ylim(0, s.max() * 1.25)
ax.set_title("(e) Decisões da reanálise", loc="left", fontsize=11)

# (f) resumo
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
txt = f"""BASE CORRIGIDA

celulas          {adata.n_obs:>10,}   (inalterado)
genes            {adata.n_vars:>10,}   (+{adata.n_vars-n_vars_inicial} recuperados)
pacientes        {adata.obs['patient'].nunique():>10d}
bibliotecas      {adata.obs['library_id'].nunique():>10d}

CORRIGIDO
 C01 classificacao NP separada de MB
 C02 PCA/Harmony/grafo/UMAP/clusters
 C08 10 citocinas recuperadas
 C11 n_pcs explicito (R02)

MARCADO (sem remocao)
 C06 {int(adata.obs['doublet_flag_by_rate'].sum()):,} doublets
 C09 {int(is_b.sum())} celulas B contaminantes

MANTIDO
 M02 HVG seurat_v3 + batch_key
 M03 normalizacao lognorm 1e4
 M04 remocao MT/RPS/RPL
 M05 remocao do cluster 8
 M06 library_id como batch

IRRECUPERAVEL
 C05 data/filtered_h5ad destruido"""
ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("R01 — Base corrigida da reanálise", fontsize=14,
             fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "R01_base_corrigida",
                 description="Base corrigida: UMAPs original vs corrigido por grupo "
                             "clínico, doublets remarcados, citocinas recuperadas e "
                             "balanço das decisões da reanálise.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 11. Interpretação
#
# A base aplica **quatro correções** e preserva **seis decisões** do pipeline
# original que sobreviveram à auditoria.
#
# A correção de maior consequência é a C02: o espaço em que as células são
# agrupadas deixou de ser dominado por profundidade de sequenciamento. Isso
# muda o clustering de forma substancial (ARI 0,088 na resolução 0.7), e é por
# isso que a anotação precisa ser refeita em vez de renomeada.
#
# A C08 é a que mais muda o que é *possível afirmar*: os subtipos TH2, TH9,
# TH17, TFH e Treg foram originalmente anotados **sem nenhuma das citocinas que
# os definem**. Com elas de volta — ainda que em 0,1–0,6% das células — passa a
# existir evidência independente dos fatores de transcrição para confirmar ou
# refutar cada rótulo. É pouca evidência, e o notebook R03 vai tratá-la como
# tal, mas antes não havia nenhuma.
#
# ### O contraste entre os painéis (a) e (b) exige leitura cuidadosa
#
# No UMAP original os grupos clínicos aparecem **segregados** — controle à
# esquerda, PB à direita. No corrigido eles se **misturam**. A leitura ingênua
# seria "a correção destruiu a diferença entre os grupos". Ela está errada, mas
# a leitura oposta — "agora está certo" — também não se sustenta sozinha.
#
# O que se sabe com segurança, de 02B: a segregação do painel (a) acompanha a
# profundidade de sequenciamento (|ρ| de 0,70/0,67/0,51 nos três primeiros
# eixos), e profundidade difere sistematicamente entre bibliotecas. Ou seja,
# parte substancial daquela separação era técnica.
#
# O que **não** se sabe: quanto da mistura no painel (b) é correção legítima de
# batch e quanto é remoção de biologia real. `library_id` está perfeitamente
# aninhado no grupo clínico (01B), então Harmony, ao homogeneizar bibliotecas,
# necessariamente homogeneíza grupos. Os dois efeitos são matematicamente
# inseparáveis com este desenho.
#
# Consequência prática, e ela é séria: **o UMAP não é evidência sobre diferença
# entre grupos clínicos**, nem antes nem depois. Diferença entre grupos será
# avaliada onde o batch não precisa ser corrigido — composição por amostra e
# pseudobulk (R05, R06) —, e o custo da correção de batch é quantificado no
# benchmark (R08).
#
# Duas decisões merecem destaque por serem **não-ações deliberadas**:
#
# * Doublets remarcados não são removidos. A remoção invalidaria tudo que foi
#   reconstruído; e o painel (c) mostra que eles não formam um bloco isolado no
#   UMAP, o que é consistente com a leitura de 02A de que a marcação mistura
#   doublets reais com singlets de alta profundidade.
# * As 29 células B não são excluídas do objeto, apenas marcadas. Elas continuam
#   agrupadas no espaço corrigido, o que é evidência de que o novo espaço
#   preserva estrutura real.
#
# ## 12. Limitações
#
# * A base herda todas as limitações de desenho de 01B: 7 pacientes, MB e NP com
#   n=1, `library_id` aninhado no grupo clínico.
# * As citocinas recuperadas passaram pelo filtro de QC de célula do
#   pré-processamento original, mas não pelo filtro de gene. Elas são
#   comparáveis entre células do objeto, não com um pipeline que as tivesse
#   mantido desde o início.
# * A remoção de MT/RPS/RPL antes da normalização (M04) faz o fator de tamanho
#   excluir esses genes. Os genes recuperados usam o mesmo fator, por coerência
#   interna — não porque seja o denominador "certo" em abstrato.
# * O grafo corrigido usa 15 PCs por herança da comparação em 02B. Esse número
#   é reavaliado em R02.
#
# ## 13. Conclusão
#
# A base está pronta e é auditável: cada diferença em relação ao objeto original
# tem um identificador no registro de correções, e o original continua ao lado
# para comparação. As análises seguintes usam `X_emb_harmony_fix`,
# `leiden_fix_*` e `layer="log"`, e declaram explicitamente quando excluem
# doublets marcados ou células B.

# %% [markdown]
# ## Versionamento da etapa

# %%
versioning.save_table(
    reg, STAGE, "corrections_registry",
    description="Registro de decisões da reanálise: o que foi corrigido, mantido, "
                "marcado, é irrecuperável ou foi descartado como não-problema.",
    source=SOURCE)

versioning.save_table(
    rec_report, STAGE, "recovered_genes_report",
    description="Cobertura dos genes de citocina recuperados de data/raw_h5ad, "
                "com uso recomendado por nível de detecção.",
    source=SOURCE, inputs=[str(config.PER_SAMPLE_DIRS['raw'])])

versioning.save_obs(
    adata, STAGE, "base_annotations",
    columns=["patient", "classification", "stimulation", "size_factor_base",
             "doublet_score_rerun", "doublet_flag_by_rate", "doublet_top5pct",
             "contaminant_bcell"] + res_cols,
    description="Anotações da base corrigida: desenho experimental, marcação de "
                "doublets e de contaminação, e clusterings corrigidos.",
    source=SOURCE)

# %%
path = versioning.save_h5ad(
    adata, STAGE, "adata_reanalise_base",
    description="Objeto de trabalho da reanálise. Aplica C01 (classificação NP), "
                "C02 (PCA/Harmony/grafo/UMAP/clustering corrigidos), C06 (doublets "
                "remarcados sem remoção), C08 (10 citocinas recuperadas), C09 "
                "(células B marcadas). Preserva todas as representações e "
                "clusterings originais lado a lado. Nenhuma célula removida.",
    source=SOURCE,
    inputs=[str(config.ADATA_MAIN),
            f"{AUDIT_PROC}/X_emb_harmony_fix.npy",
            f"{AUDIT_PROC}/leiden_fix.parquet",
            f"{AUDIT_DBL}/high_doublet_score_flags.parquet",
            str(config.PER_SAMPLE_DIRS["raw"])],
    params={"correcoes_aplicadas": ["C01", "C02", "C06", "C08", "C09"],
            "decisoes_mantidas": ["M01", "M02", "M03", "M04", "M05", "M06", "C07", "C14"],
            "celulas_removidas": 0,
            "genes_recuperados": ausentes,
            "neighbors_key": "harmony_fix",
            "n_pcs_neighbors": 15,
            "random_state": RS})

print(f"\nbase gravada em: {path}")
print(f"tamanho: {path.stat().st_size / 1e9:.2f} GB")

# %%
versioning.latest(STAGE)[["name", "kind", "shape", "bytes", "description"]]
