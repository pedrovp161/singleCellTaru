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
# # R05 — Anotação modular (consenso de nomenclatura de células T)
#
# ## Objetivo
#
# Produzir a anotação **modular**: em vez de forçar cada célula a um subtipo
# idealizado, descrever propriedades biológicas independentes — linhagem,
# estado de diferenciação, migração e programa funcional — cada uma com sua
# própria confiança, e declarando explicitamente o que **não é determinável**
# a partir deste dado.
#
# Esta camada convive com a anotação convencional de R04. Nenhuma substitui a
# outra: elas respondem a perguntas diferentes.
#
# ## Pergunta biológica
#
# A pergunta que o esquema modular permite e o convencional não: **uma célula
# pode ser duas coisas ao mesmo tempo?** Uma Treg com programa citotóxico, uma
# célula TH1-like que também é folicular — no esquema convencional isso vira
# uma disputa por rótulo único; no modular, vira duas propriedades verdadeiras
# simultâneas. Em hanseníase, onde o espectro clínico é justamente um contínuo,
# essa diferença é substantiva.
#
# ## Dados utilizados
#
# Base corrigida (R01) + scores modulares de R03 + anotação convencional de R04.
#
# ## Metodologia
#
# 1. Atribuição **por célula** de cada módulo, com confiança pela margem.
# 2. Módulo funcional em **multirrótulo**: uma célula pode ser positiva para
#    vários programas.
# 3. Rótulo modular composto, omitindo módulos indeterminados em vez de
#    preenchê-los com palpite.
# 4. Declaração explícita dos módulos não determináveis.
# 5. Camadas de anotação (seção 19) e comparação entre os três esquemas.
#
# ## Decisões importantes
#
# * O artigo do consenso está atrás de paywall. Módulos (linhagem, função,
#   migração, diferenciação, contexto antigênico) e os códigos N/A/M/X/G e D/D_R
#   foram verificados por fontes secundárias; o restante vem da transcrição do
#   usuário. Marcadores e limiares são **implementação deste pipeline**.
# * Módulos não determináveis são **listados**, não omitidos. Silenciar a
#   diferença entre "medimos e deu negativo" e "não é mensurável" é o erro que
#   este esquema existe para evitar.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functions import annotation, config, plotting, signatures, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

STAGE = "R05_anotacao_modular"
SOURCE = "reanalise/R05_anotacao_modular.ipynb"
RS = config.RANDOM_STATE
log = IssueLog()

BASE = config.DATA_OUT / "R01_base" / "adata_reanalise_base.h5ad"
adata = ad.read_h5ad(BASE)
versioning.attach_obs(adata, "R03_assinaturas", "signature_scores")
versioning.attach_obs(adata, "R04_anotacao_literatura", "literature_annotation")
CLUSTER = versioning.load_table("R02_resolucao", "chosen_resolution").columns[0]

print(f"base: {adata.n_obs:,} células")
print(f"módulos disponíveis: {list(signatures.MODULES)}")

# %% [markdown]
# ## 1. O que o esquema modular declara como não determinável
#
# Esta tabela vem antes dos resultados de propósito. Ela define a fronteira do
# que pode ser afirmado.

# %%
nao_det = pd.DataFrame([{"propriedade": k, "por que não é determinável": v}
                        for k, v in signatures.MODULES_NOT_DETERMINABLE.items()])
nao_det

# %% [markdown]
# ## 2. Atribuição por módulo, por célula

# %%
mod = annotation.assign_modules_per_cell(
    adata, signatures.MODULES, prefix="mod_",
    min_z=0.5, min_margin=0.25, multilabel_modules=("function",),
    multilabel_z=0.5)

for m in signatures.MODULES:
    if m in mod.columns:
        print(f"\n### módulo: {m}")
        print(mod[m].value_counts().head(8).to_string())

# %% [markdown]
# ### 2.1 Confiança por módulo

# %%
conf_cols = [c for c in mod.columns if c.endswith("_confianca")]
resumo_conf = annotation.annotation_confidence_summary(mod, conf_cols)
resumo_conf

# %% [markdown]
# ## 3. O que o esquema modular revela e o convencional esconde
#
# O módulo funcional é **multirrótulo**: nada impede que uma célula seja
# positiva para mais de um programa. No esquema convencional isso é invisível —
# a célula recebe o rótulo do programa vencedor e a coexistência some.

# %%
n_prog = mod["function_n_programas"]
print("Número de programas funcionais simultâneos por célula:")
print(n_prog.value_counts().sort_index().to_string())
print(f"\ncélulas com ≥ 2 programas: {int((n_prog >= 2).sum()):,} "
      f"({(n_prog >= 2).mean():.1%})")

# %%
combos = mod.loc[n_prog >= 2, "function"].value_counts().head(12)
print("Combinações mais frequentes de programas funcionais:")
combos.to_frame("n_células")

# %% [markdown]
# ## 4. Rótulo modular composto

# %%
mod["modular_label"] = annotation.compose_modular_label(
    mod, ordem=("lineage", "differentiation", "migration", "function"))

top_labels = mod["modular_label"].value_counts().head(20)
top_labels.to_frame("n_células")

# %%
print(f"rótulos modulares distintos: {mod['modular_label'].nunique()}")
print(f"cobertos pelos 20 mais frequentes: "
      f"{top_labels.sum()/len(mod):.1%} das células")

# %% [markdown]
# **O rótulo composto não serve como variável categórica.** Com quase 1.900
# níveis e os 20 mais frequentes cobrindo pouco mais de um quarto das células,
# ele é ilegível para qualquer análise a jusante — composição, teste, figura.
#
# Isso não é um defeito da implementação: é uma propriedade do esquema modular,
# e vale explicitar. O ponto do consenso é justamente **não** produzir um rótulo
# único; é descrever propriedades independentes. O rótulo composto existe para
# leitura humana de casos individuais, não para agrupar células.
#
# As análises seguintes usam **os módulos separadamente** (`mod_lineage`,
# `mod_differentiation`, `mod_migration`, `mod_function`), que têm 3 a 6 níveis
# cada e são estatisticamente utilizáveis. Quando um rótulo único for
# necessário — composição por amostra, por exemplo —, a camada apropriada é
# `celltype_literature` de R04.

# %% [markdown]
# ## 5. Camadas de anotação (seção 19)
#
# Todas convivem. Nenhuma sobrescreve a anterior.

# %%
for c in ["lineage", "differentiation", "migration", "function",
          "lineage_confianca", "differentiation_confianca",
          "migration_confianca", "function_confianca",
          "function_n_programas", "modular_label"]:
    if c in mod.columns:
        adata.obs[f"mod_{c}" if not c.startswith("mod") else c] = (
            pd.Categorical(mod[c]) if mod[c].dtype == object else mod[c].values)

camadas = pd.DataFrame({
    "camada": ["celltype_original", "celltype_literature", "modular_label",
               "mod_lineage", "mod_differentiation", "mod_migration",
               "mod_function"],
    "origem": ["anotação do usuário (classificaModular)",
               "R04 — esquema convencional da literatura",
               "R05 — rótulo modular composto",
               "R05 — módulo de linhagem",
               "R05 — módulo de diferenciação (N/A/M/X/G)",
               "R05 — módulo de migração (S/D)",
               "R05 — módulo funcional (multirrótulo)"],
    "n_niveis": [adata.obs["Celltypes"].nunique(),
                 adata.obs["celltype_literature"].nunique(),
                 mod["modular_label"].nunique(),
                 mod["lineage"].nunique(), mod["differentiation"].nunique(),
                 mod["migration"].nunique(), mod["function"].nunique()],
})
camadas

# %% [markdown]
# ## 6. Comparação entre os três esquemas

# %%
comp_lit_mod = annotation.agreement_matrix(
    adata.obs["celltype_literature"], mod["lineage"], normalize="index")
(comp_lit_mod * 100).round(1)

# %%
comp_orig = annotation.agreement_matrix(
    adata.obs["Celltypes"], mod["function"], normalize="index")
(comp_orig * 100).round(1).iloc[:, :8]

# %% [markdown]
# ## 7. Sensibilidade a doublets
#
# Células marcadas em 02A podem produzir coexpressão artificial de programas —
# que é exatamente o padrão que o módulo multirrótulo detecta. Este é o teste
# mais importante desta etapa.

# %%
dbl = adata.obs["doublet_flag_by_rate"].values
sens = pd.DataFrame({
    "todas as células": mod["function_n_programas"].value_counts(normalize=True),
    "sem doublets marcados": mod.loc[~dbl, "function_n_programas"].value_counts(normalize=True),
}).fillna(0).sort_index()
(sens * 100).round(2)

# %%
frac_multi_todas = float((mod["function_n_programas"] >= 2).mean())
frac_multi_sem = float((mod.loc[~dbl, "function_n_programas"] >= 2).mean())
print(f"células com ≥2 programas, todas          : {frac_multi_todas:.2%}")
print(f"células com ≥2 programas, sem doublets   : {frac_multi_sem:.2%}")
print(f"diferença                                : "
      f"{(frac_multi_todas - frac_multi_sem)*100:+.2f} pontos percentuais")

enriquecimento = (mod.loc[dbl, "function_n_programas"] >= 2).mean() / max(frac_multi_sem, 1e-9)
print(f"\nenriquecimento de multiprograma entre os doublets marcados: "
      f"{enriquecimento:.2f}×")

if enriquecimento > 1.5:
    log.add(Issue(
        problem=f"células marcadas como doublet têm {enriquecimento:.1f}× mais "
                f"chance de exibir múltiplos programas funcionais",
        location="R05 módulo funcional multirrótulo",
        severity="MAJOR",
        impact="parte da coexpressão de programas — o achado central que o "
               "esquema modular permite ver — pode ser artefato de doublet, não "
               "biologia. Afeta diretamente a interpretação de estados mistos.",
        correction="reportar a fração multiprograma sempre nas duas versões "
                   "(com e sem doublets marcados) e basear conclusões na versão "
                   "sem.",
        validation="comparação da distribuição de n_programas com e sem as "
                   "células marcadas.",
    ))
else:
    print("\n✓ a coexpressão de programas não é explicada pelos doublets marcados")

# %% [markdown]
# ## 8. Visualizações

# %%
fig = plt.figure(figsize=(16.5, 11))
gs = fig.add_gridspec(3, 3, hspace=0.5, wspace=0.32)
U = np.asarray(adata.obsm["X_umap_fix"])

def umap_cat(ax, serie, titulo, legenda=True, omitir=("indeterminado",)):
    vals = serie.astype(str)
    cats = [c for c in sorted(vals.unique())]
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(cats):
        m = (vals == c).values
        cor = plotting.INK["grid"] if c in omitir else cmap(i % 20)
        ax.scatter(U[m, 0], U[m, 1], s=1.0, color=cor, linewidths=0,
                   rasterized=True, label=f"{c} ({m.sum():,})")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(titulo, loc="left", fontsize=11)
    if legenda:
        ax.legend(fontsize=6.5, markerscale=6, loc="upper right", ncol=1)

umap_cat(fig.add_subplot(gs[0, 0]), mod["lineage"], "(a) Módulo: linhagem")
umap_cat(fig.add_subplot(gs[0, 1]), mod["differentiation"],
         "(b) Módulo: diferenciação (N/A/M/X/G)")
umap_cat(fig.add_subplot(gs[0, 2]), mod["migration"], "(c) Módulo: migração (S/D)")

# (d) número de programas funcionais
ax = fig.add_subplot(gs[1, 0])
sc_ = ax.scatter(U[:, 0], U[:, 1], c=mod["function_n_programas"], s=1.0,
                 cmap=plotting.SEQUENTIAL, linewidths=0, rasterized=True,
                 vmin=0, vmax=3)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("(d) Programas funcionais simultâneos", loc="left", fontsize=11)
plt.colorbar(sc_, ax=ax, fraction=0.04, label="nº de programas")

# (e) distribuição de multiprograma
ax = fig.add_subplot(gs[1, 1])
xi = np.arange(len(sens))
w = 0.38
ax.bar(xi - w/2, sens["todas as células"] * 100, w,
       color=plotting.INK["muted"], label="todas")
ax.bar(xi + w/2, sens["sem doublets marcados"] * 100, w,
       color=plotting.CATEGORICAL[2], label="sem doublets marcados")
ax.set_xticks(xi); ax.set_xticklabels(sens.index)
ax.set_xlabel("nº de programas funcionais"); ax.set_ylabel("% das células")
ax.set_title("(e) Coexpressão é artefato de doublet?", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (f) confiança por módulo
ax = fig.add_subplot(gs[1, 2])
rc = resumo_conf.set_index("modulo")
ordem_conf = [c for c in ["alta", "média", "múltiplo", "baixa", "nenhuma"]
              if c in rc.columns]
bottom = np.zeros(len(rc))
cores_c = {"alta": plotting.SEVERITY_COLORS["INFO"],
           "média": plotting.SEVERITY_COLORS["MINOR"],
           "múltiplo": plotting.CATEGORICAL[0],
           "baixa": plotting.SEVERITY_COLORS["CRITICAL"],
           "nenhuma": plotting.INK["muted"]}
for c in ordem_conf:
    ax.bar(range(len(rc)), rc[c] * 100, bottom=bottom, color=cores_c[c],
           label=c, width=0.68, edgecolor=plotting.INK["surface"], linewidth=0.8)
    bottom += rc[c].to_numpy() * 100
ax.set_xticks(range(len(rc)))
ax.set_xticklabels([i.replace("_", "\n") for i in rc.index], fontsize=8)
ax.set_ylabel("% das células")
ax.set_title("(f) Confiança por módulo", loc="left", fontsize=11)
ax.legend(fontsize=7.5, ncol=2)

# (g) rótulos modulares mais frequentes
ax = fig.add_subplot(gs[2, :2])
top12 = mod["modular_label"].value_counts().head(12).iloc[::-1]
ax.barh(range(len(top12)), top12.values, color=plotting.CATEGORICAL[0], height=0.7)
for i, v in enumerate(top12.values):
    ax.text(v + adata.n_obs * 0.004, i, f"{v:,} ({v/adata.n_obs:.1%})",
            va="center", fontsize=8, color=plotting.INK["secondary"])
ax.set_yticks(range(len(top12))); ax.set_yticklabels(top12.index, fontsize=8)
ax.set_xlabel("Células")
ax.set_xlim(0, top12.max() * 1.35)
ax.set_title("(g) Rótulos modulares mais frequentes", loc="left", fontsize=11)
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (h) síntese
ax = fig.add_subplot(gs[2, 2]); ax.axis("off")
txt = f"""SINTESE

MODULOS AVALIADOS      {len(signatures.MODULES)}
 linhagem, diferenciacao,
 migracao, funcao

rotulos modulares      {mod['modular_label'].nunique()}
celulas c/ >=2 programas
  todas                {frac_multi_todas:.1%}
  sem doublets         {frac_multi_sem:.1%}
  enriquecimento       {enriquecimento:.2f}x

NAO DETERMINAVEL
 contexto antigenico (+/0)
 residencia tecidual (R)
 ontogenia tTreg/pTreg
 posicao em centro germinativo
 clonalidade (sem TCR-seq)

CAMADAS PRESERVADAS
 Celltypes            original
 celltype_literature  R04
 mod_*                R05
nenhuma sobrescreve outra"""
ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("R05 — Anotação modular por propriedades independentes",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "R05_anotacao_modular",
                 description="Anotação modular: módulos de linhagem, diferenciação, "
                             "migração e função no UMAP, coexpressão de programas, "
                             "confiança por módulo e rótulos compostos.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 9. Interpretação
#
# A diferença prática entre os dois esquemas está no painel (d) e (e). O
# esquema convencional atribui **um** programa por cluster; o modular mostra
# quantas células exibem mais de um ao mesmo tempo — e essa é uma informação
# que o rótulo único destrói.
#
# O teste de sensibilidade a doublets é o que decide se essa coexpressão é
# biologia ou artefato, e por isso ele está aqui e não numa seção de
# limitações. Uma célula que parece coexpressar FOXP3 e GZMB pode ser uma Treg
# citotóxica — ou uma Treg colada a uma CTL.
#
# Sobre o que **não** foi anotado: cinco propriedades do esquema do consenso
# ficam declaradas como não determináveis. Isso não é uma falha da análise —
# é a diferença entre um esquema modular usado corretamente e um usado como
# rótulo decorativo. A anotação original atribuía `CD4_MZ_TFH`, `CD4_tTREG` e
# `CD4_pTREG` a 8.605 células, afirmando posição anatômica e ontogenia que
# PBMC + scRNA-seq não carregam.
#
# ## 10. Limitações
#
# * O artigo do consenso não pôde ser lido diretamente. A estrutura de módulos
#   e os códigos N/A/M/X/G e D/D_R foram verificados por fontes secundárias; os
#   marcadores e limiares são implementação deste pipeline e são contestáveis.
# * Os limiares (`min_z=0.5`, `min_margin=0.25`, `multilabel_z=0.5`) são
#   escolhas. A fração de células multiprograma depende deles e não deve ser
#   lida como quantidade absoluta.
# * O módulo de exaustão (X) usa marcadores (PDCD1, LAG3, TIGIT, TOX) que também
#   são induzidos por **ativação aguda**. Em amostra estimulada in vitro, a
#   distinção exaustão vs ativação recente é frágil, e os níveis A e X do módulo
#   de diferenciação competem por células que podem ser as mesmas.
# * O mesmo vale, com força maior, para o nível **G (anérgica)**: EGR2, EGR3 e
#   NR4A2 são induzidos por sinalização de TCR em qualquer célula recém-ativada.
#   Um rótulo `G` neste dataset deve ser lido como "assinatura de sinalização
#   TCR sem programa efetor dominante", não como anergia demonstrada — que
#   exigiria ensaio funcional de não responsividade.
# * O rótulo modular composto tem ~1.900 níveis e serve apenas para leitura
#   humana. Análises usam os módulos separadamente.
# * A atribuição é por célula, sobre scores derivados de poucos genes. Ela é
#   mais ruidosa que a anotação por cluster de R04 — por construção, não por
#   defeito.
#
# ## 11. Conclusão
#
# As três camadas de anotação convivem no objeto: `Celltypes` (original),
# `celltype_literature` (R04) e `mod_*` + `modular_label` (R05). As análises
# seguintes declaram qual camada usam.

# %% [markdown]
# ## Versionamento da etapa

# %%
mod_cols = [c for c in adata.obs.columns
            if c.startswith("mod_") and not c.startswith("mod_lineage_T")]
mod_cols = [c for c in mod_cols if not c.startswith(("mod_function_TH",
                                                     "mod_differentiation_",
                                                     "mod_migration_",
                                                     "mod_lineage_"))]
salvar = [c for c in ["mod_lineage", "mod_differentiation", "mod_migration",
                      "mod_function", "mod_lineage_confianca",
                      "mod_differentiation_confianca", "mod_migration_confianca",
                      "mod_function_confianca", "mod_function_n_programas",
                      "mod_modular_label"] if c in adata.obs.columns]

versioning.save_obs(
    adata, STAGE, "modular_annotation",
    columns=salvar,
    description="Anotação modular por propriedades independentes: linhagem, "
                "diferenciação (N/A/M/X/G), migração (S/D) e função "
                "(multirrótulo), cada uma com confiança. Camada independente da "
                "anotação convencional de R04 e da original.",
    source=SOURCE, inputs=[str(BASE)],
    params={"min_z": 0.5, "min_margin": 0.25, "multilabel_z": 0.5,
            "modulos": list(signatures.MODULES),
            "nao_determinaveis": list(signatures.MODULES_NOT_DETERMINABLE)})

versioning.save_table(nao_det, STAGE, "not_determinable_modules",
                      description="Propriedades do esquema modular declaradas como "
                                  "não determináveis, com a razão.",
                      source=SOURCE)
versioning.save_table(resumo_conf, STAGE, "module_confidence",
                      description="Distribuição de confiança por módulo.",
                      source=SOURCE)
versioning.save_table(camadas, STAGE, "annotation_layers",
                      description="Camadas de anotação presentes no objeto e sua origem.",
                      source=SOURCE)
versioning.save_table(
    mod["modular_label"].value_counts().reset_index(), STAGE, "modular_label_counts",
    description="Frequência de cada rótulo modular composto.", source=SOURCE)
versioning.save_table((sens * 100).round(3).reset_index(), STAGE,
                      "multiprogram_doublet_sensitivity",
                      description="Distribuição de programas funcionais simultâneos "
                                  "com e sem as células marcadas como doublet.",
                      source=SOURCE)
versioning.save_table(log.to_frame().drop(columns="evidence"), STAGE, "issues",
                      description="Problemas identificados na anotação modular.",
                      source=SOURCE)

print(log.summary().to_string())
