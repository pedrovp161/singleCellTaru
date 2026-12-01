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
# # R05B — Objeto anotado consolidado
#
# ## Objetivo
#
# Reunir num único `.h5ad` a base corrigida (R01) com **todas as camadas de
# anotação** produzidas até aqui: scores de assinatura (R03), anotação
# convencional da literatura (R04) e anotação modular (R05). É o objeto que
# alimenta as análises seguintes e o que deve ser aberto para inspecionar
# resultados.
#
# ## Dados utilizados
#
# | fonte | o que traz |
# |---|---|
# | `R01_base/adata_reanalise_base.h5ad` | matrizes, representações corrigidas, desenho, doublets, citocinas recuperadas |
# | `R03_assinaturas/signature_scores` | 35 scores de assinatura (literatura + modular + amplos) |
# | `R04_anotacao_literatura/literature_annotation` | `celltype_literature`, `literature_confidence` |
# | `R05_anotacao_modular/modular_annotation` | módulos, confianças e rótulo composto |
#
# ## Metodologia
#
# Anexar os deltas de `obs` por chave, verificar integridade, gravar e **reler
# o arquivo** para confirmar que tudo sobreviveu ao round-trip.
#
# ## Decisões importantes
#
# * Nada é sobrescrito. O objeto original em `data/` continua intocado, e
#   `R01_base` também permanece — este é um arquivo novo.
# * As três camadas de anotação convivem: `Celltypes` (original do usuário),
#   `celltype_literature` (R04) e `mod_*` (R05).
# * Um CSV com as anotações por célula é exportado junto, para uso fora do
#   Python (R, Seurat, planilha).

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd

from functions import config, versioning

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

STAGE = "R05B_objeto_anotado"
SOURCE = "reanalise/R05B_objeto_anotado.ipynb"

BASE = config.DATA_OUT / "R01_base" / "adata_reanalise_base.h5ad"
adata = ad.read_h5ad(BASE)
print(f"base R01: {adata.n_obs:,} células × {adata.n_vars:,} genes")
n_obs_cols_inicial = adata.obs.shape[1]

# %% [markdown]
# ## 1. Anexar as camadas de anotação

# %%
for stage, name, rotulo in [
    ("R03_assinaturas", "signature_scores", "scores de assinatura"),
    ("R04_anotacao_literatura", "literature_annotation", "anotação da literatura"),
    ("R05_anotacao_modular", "modular_annotation", "anotação modular"),
]:
    antes = adata.obs.shape[1]
    versioning.attach_obs(adata, stage, name)
    print(f"  {rotulo:24s} +{adata.obs.shape[1] - antes:2d} colunas  ({stage}/{name})")

print(f"\nobs: {n_obs_cols_inicial} → {adata.obs.shape[1]} colunas")

# %% [markdown]
# ## 2. Registrar a proveniência dentro do próprio objeto
#
# Quem abrir este arquivo daqui a seis meses precisa saber o que cada coluna é
# sem ter os notebooks à mão.

# %%
adata.uns["reanalise"] = {
    "descricao": "Objeto anotado da reanálise — base corrigida + 3 camadas de anotação",
    "objeto_de_origem": str(config.ADATA_MAIN),
    "celulas_removidas": 0,
    "notebooks": ["R01_base_corrigida", "R02_resolucao", "R03_assinaturas",
                  "R04_anotacao_literatura", "R05_anotacao_modular",
                  "R05B_objeto_anotado"],
    "correcoes_aplicadas": ["C01 classificacao NP", "C02 PCA/Harmony/clustering",
                            "C04 broad_signatures", "C06 doublets remarcados",
                            "C08 citocinas recuperadas", "C09 celulas B marcadas"],
    "camadas_anotacao": {
        "Celltypes": "anotacao original do usuario (classificaModular) - PRESERVADA",
        "celltype_literature": "R04 - esquema convencional da literatura CD4",
        "mod_modular_label": "R05 - rotulo modular composto (uso humano; ~1900 niveis)",
        "mod_lineage": "R05 - modulo de linhagem (Tconv/Treg/indeterminado)",
        "mod_differentiation": "R05 - modulo N/A/M/X/G",
        "mod_migration": "R05 - modulo S/D",
        "mod_function": "R05 - modulo funcional multirrotulo",
    },
    "representacoes": {
        "X": "lognorm (identico a layers['log'])",
        "layers/counts": "contagens UMI inteiras",
        "obsm/X_emb_harmony": "embedding ORIGINAL - contaminado por profundidade",
        "obsm/X_emb_harmony_fix": "embedding CORRIGIDO - usar este",
        "obsm/X_umap_fix": "UMAP corrigido",
        "obsp/harmony_fix_*": "grafo sobre o embedding corrigido",
    },
    "clustering_referencia": "leiden_fix_0_8 (14 clusters, escolhido em R02)",
    "nao_determinavel": ["contexto antigenico", "residencia tecidual",
                         "ontogenia tTreg/pTreg", "posicao em centro germinativo",
                         "clonalidade"],
    "limitacoes_desenho": ("7 pacientes; MB e NP com n=1; library_id aninhado no "
                           "grupo clinico; HNP44_NS com 76 celulas"),
}
for k, v in adata.uns["reanalise"].items():
    if isinstance(v, dict):
        print(f"{k}:")
        for kk, vv in v.items():
            print(f"    {kk:28s} {vv}")
    else:
        print(f"{k}: {v}")

# %% [markdown]
# ## 3. Verificação antes de gravar

# %%
esperadas = {
    "Celltypes": "anotação original",
    "celltype_literature": "anotação R04",
    "literature_confidence": "confiança R04",
    "mod_lineage": "módulo linhagem",
    "mod_differentiation": "módulo diferenciação",
    "mod_migration": "módulo migração",
    "mod_function": "módulo função",
    "mod_modular_label": "rótulo modular composto",
    "patient": "desenho",
    "classification": "desenho (NP corrigido)",
    "stimulation": "desenho",
    "doublet_flag_by_rate": "doublets remarcados",
    "contaminant_bcell": "contaminação B",
    "leiden_fix_0_8": "clustering de referência",
}
faltando = [c for c in esperadas if c not in adata.obs.columns]
print("colunas esperadas:")
for c, d in esperadas.items():
    ok = c in adata.obs.columns
    n = adata.obs[c].nunique() if ok else 0
    print(f"  {'✓' if ok else '✗'} {c:24s} {d:28s} {n:>5} níveis" if ok
          else f"  ✗ {c:24s} {d}")
assert not faltando, f"colunas ausentes: {faltando}"

n_scores = sum(1 for c in adata.obs.columns
               if c.startswith(("lit_", "mod_lineage_", "mod_differentiation_",
                                "mod_migration_", "mod_function_TH", "broad_")))
print(f"\ncolunas de score: {n_scores}")
print(f"NAs em celltype_literature : {int(adata.obs['celltype_literature'].isna().sum())}")
print(f"NAs em mod_modular_label   : {int(adata.obs['mod_modular_label'].isna().sum())}")

# %% [markdown]
# ## 4. Resumo das três camadas

# %%
resumo = pd.DataFrame({
    "camada": ["Celltypes (original)", "celltype_literature (R04)",
               "mod_lineage (R05)", "mod_differentiation (R05)",
               "mod_migration (R05)", "mod_function (R05)",
               "mod_modular_label (R05)"],
    "n_niveis": [adata.obs["Celltypes"].nunique(),
                 adata.obs["celltype_literature"].nunique(),
                 adata.obs["mod_lineage"].nunique(),
                 adata.obs["mod_differentiation"].nunique(),
                 adata.obs["mod_migration"].nunique(),
                 adata.obs["mod_function"].nunique(),
                 adata.obs["mod_modular_label"].nunique()],
    "nivel_mais_frequente": [
        adata.obs[c].value_counts().index[0] for c in
        ["Celltypes", "celltype_literature", "mod_lineage", "mod_differentiation",
         "mod_migration", "mod_function", "mod_modular_label"]],
    "n_no_mais_frequente": [
        int(adata.obs[c].value_counts().iloc[0]) for c in
        ["Celltypes", "celltype_literature", "mod_lineage", "mod_differentiation",
         "mod_migration", "mod_function", "mod_modular_label"]],
})
resumo

# %%
print("celltype_literature (R04):")
print(adata.obs["celltype_literature"].value_counts().to_string())
print("\nmod_function (R05) — top 10:")
print(adata.obs["mod_function"].value_counts().head(10).to_string())

# %% [markdown]
# ## 5. Gravar

# %%
caminho = versioning.save_h5ad(
    adata, STAGE, "adata_reanalise_anotado",
    description="Objeto anotado consolidado: base corrigida (R01) + scores de "
                "assinatura (R03) + anotação convencional da literatura (R04) + "
                "anotação modular (R05). Três camadas de anotação convivendo, "
                "nenhuma célula removida, objeto original intocado.",
    source=SOURCE,
    inputs=[str(BASE), "R03_assinaturas/signature_scores",
            "R04_anotacao_literatura/literature_annotation",
            "R05_anotacao_modular/modular_annotation"],
    params={"n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars),
            "n_obs_columns": int(adata.obs.shape[1]),
            "clustering_referencia": "leiden_fix_0_8",
            "camadas": ["Celltypes", "celltype_literature", "mod_*"]})

print(f"gravado : {caminho}")
print(f"tamanho : {caminho.stat().st_size / 1e9:.2f} GB")

# %% [markdown]
# ## 6. Round-trip: reler e conferir
#
# Gravar sem verificar a releitura é como não ter gravado. Categóricas e
# colunas com NA são onde o round-trip costuma falhar.

# %%
recarregado = ad.read_h5ad(caminho, backed="r")

checks = {
    "shape preservado": recarregado.shape == adata.shape,
    "todas as colunas de obs": set(adata.obs.columns) == set(recarregado.obs.columns),
    "camadas de anotação presentes": all(c in recarregado.obs.columns for c in esperadas),
    "representações corrigidas": all(
        k in recarregado.obsm for k in ["X_pca_fix", "X_emb_harmony_fix", "X_umap_fix"]),
    "grafo corrigido": "harmony_fix_connectivities" in recarregado.obsp,
    "layers": set(recarregado.layers.keys()) == {"counts", "log"},
    "uns['reanalise'] presente": "reanalise" in recarregado.uns,
    "celltype_literature idêntico": bool(
        (recarregado.obs["celltype_literature"].astype(str).values ==
         adata.obs["celltype_literature"].astype(str).values).all()),
    "mod_modular_label idêntico": bool(
        (recarregado.obs["mod_modular_label"].astype(str).values ==
         adata.obs["mod_modular_label"].astype(str).values).all()),
    "genes recuperados presentes": int(recarregado.var["recovered_from_raw"].sum()) == 10,
}
for k, v in checks.items():
    print(f"  {'✓' if v else '✗'}  {k}")
assert all(checks.values()), "round-trip falhou"
print("\n✓ round-trip íntegro")

# %% [markdown]
# ## 7. Export tabular, para uso fora do Python

# %%
colunas_export = (["library_id", "patient", "classification", "stimulation",
                   "leiden_fix_0_8", "leiden_0_7",
                   "Celltypes", "BroadCelltypes",
                   "celltype_literature", "literature_confidence",
                   "mod_lineage", "mod_differentiation", "mod_migration",
                   "mod_function", "mod_function_n_programas", "mod_modular_label",
                   "doublet_flag_by_rate", "contaminant_bcell"])
export = adata.obs[[c for c in colunas_export if c in adata.obs.columns]].copy()
export.index.name = "cell_barcode"

versioning.save_table(
    export.reset_index(), STAGE, "anotacoes_por_celula",
    description="Anotações por célula em formato tabular (CSV + parquet), para uso "
                "em R/Seurat ou planilha: desenho experimental, clustering e as "
                "três camadas de anotação.",
    source=SOURCE)

print(f"exportado: {export.shape[0]:,} linhas × {export.shape[1]} colunas")
export.head(8)

# %% [markdown]
# ## 8. Onde está o quê

# %%
print(f"""
OBJETO ANOTADO
  {caminho}
  {caminho.stat().st_size / 1e9:.2f} GB · {adata.n_obs:,} células × {adata.n_vars:,} genes

COMO ABRIR
  import anndata as ad
  a = ad.read_h5ad("{caminho}")
  a.uns["reanalise"]            # proveniência e mapa das camadas

O QUE USAR
  expressão            a.layers["log"]   (ou a.X, idêntico)
  contagens            a.layers["counts"]
  embedding            a.obsm["X_emb_harmony_fix"]     ← corrigido
  UMAP                 a.obsm["X_umap_fix"]            ← corrigido
  clusters             a.obs["leiden_fix_0_8"]
  anotação literatura  a.obs["celltype_literature"]
  anotação modular     a.obs["mod_lineage" | "mod_differentiation" |
                              "mod_migration" | "mod_function"]
  anotação original    a.obs["Celltypes"]              ← preservada

NÃO USAR SEM SABER
  a.obsm["X_emb_harmony"]   embedding original, contaminado por profundidade
  a.obs["modular_state"]    anotação modular original, degenerada (1 nível)
  a.obs["classificacao"]    classificação original, com HNP44 rotulado MB

TABELA PLANA
  {config.DATA_OUT / STAGE / 'anotacoes_por_celula.csv'}
""")
