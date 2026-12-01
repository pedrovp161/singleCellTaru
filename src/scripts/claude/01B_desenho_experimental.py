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
# # 01B — Desenho experimental: o que este dado permite concluir
#
# ## Objetivo
#
# Construir a tabela de desenho exigida pela seção 23 e determinar, **antes de
# qualquer teste**, quais contrastes têm réplica biológica suficiente para
# inferência e quais são necessariamente exploratórios.
#
# O briefing é explícito (seções 21, 24, 25, 36, 41): a unidade estatística é o
# paciente/amostra, não a célula. Este notebook estabelece quantas unidades
# existem de fato.
#
# ## Pergunta biológica
#
# As comparações de interesse são controle × paucibacilar × multibacilar ×
# neural pura, e dentro delas estimulado × não estimulado. A pergunta prévia,
# que decide o destino de todas as outras, é: **quantos pacientes independentes
# sustentam cada uma dessas células do desenho?**
#
# ## Dados utilizados
#
# `data/adata_harmony_subset_T_no8_.h5ad` (somente `obs`; as matrizes não são
# necessárias aqui). Classificação clínica derivada do paciente conforme
# `functions/config.PATIENT_CLASSIFICATION`, corrigindo o rótulo de HNP44
# identificado em 01A.
#
# ## Metodologia
#
# 1. Derivar `patient`, `classification` e `stimulation` a partir de `library_id`.
# 2. Tabela por amostra (seção 23) e cruzamentos `classification × stimulation`
#    e `patient × classification × stimulation`.
# 3. Verificar pareamento do estímulo, fixidez da classificação por paciente e
#    confundimento batch/grupo.
# 4. Enumerar contrastes e classificá-los como inferenciais ou exploratórios.
# 5. Avaliar viabilidade de pseudobulk na granularidade amostra × tipo celular.
#
# ## Decisões importantes
#
# * A coluna original `classificacao` é **preservada**. As análises novas usam
#   `classification`.
# * O critério mínimo para chamar um contraste de inferencial é ≥ 2 pacientes
#   por braço — o mínimo aritmético para estimar variância dentro de grupo. Isso
#   é o mínimo para o modelo não ser singular, **não** um selo de potência
#   adequada.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functions import config, design, plotting, validation, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

STAGE = "01_experimental_design"
SOURCE = "01B_desenho_experimental.ipynb"
log = IssueLog()

adata = ad.read_h5ad(config.ADATA_MAIN, backed="r")
print(f"{adata.n_obs:,} células × {adata.n_vars:,} genes")

# %% [markdown]
# ## 1. Derivação das colunas de desenho
#
# `library_id` tem a forma `<PACIENTE>_<ML|NS>`. O paciente é o prefixo; o
# sufixo é a condição de estímulo. A classificação vem de um mapa explícito —
# sem regra `else`, que foi exatamente o que produziu o erro de HNP44.

# %%
adata = design.derive_design(adata, inplace=True)

comparison = pd.crosstab(adata.obs["classificacao"], adata.obs["classification"])
print("Original (linhas) × corrigida (colunas), em células:")
comparison

# %%
moved = adata.obs.loc[
    adata.obs["classificacao"].astype(str) != adata.obs["classification"].astype(str)
]
print(f"células reclassificadas: {len(moved):,} ({len(moved)/adata.n_obs:.1%})")
print(moved["library_id"].value_counts().to_string())

# %% [markdown]
# 1.915 células (5,5%) saem de `MB` e passam a constituir o grupo `NP`. Do ponto
# de vista do grupo multibacilar, isso é grande: MB perde 40% das suas células e
# — o que importa mais — perde **metade dos seus "pacientes"**.

# %% [markdown]
# ## 2. Tabela de desenho (seção 23)

# %%
design_tbl = design.design_table(adata, celltype_col="Celltypes")
design_tbl

# %% [markdown]
# ## 3. Os cruzamentos que decidem tudo

# %%
summary = design.design_summary(adata)

print("### Pacientes por classificação")
print(summary["patients_per_classification"].to_string())
print("\n### Amostras (bibliotecas) por classificação")
print(summary["samples_per_classification"].to_string())
print("\n### classification × stimulation — em AMOSTRAS")
print(summary["classification_x_stimulation_samples"].to_string())
print("\n### classification × stimulation — em CÉLULAS")
print(summary["classification_x_stimulation_cells"].to_string())

# %% [markdown]
# **Este é o achado central do projeto.**
#
# | grupo | pacientes | amostras |
# |---|---|---|
# | controle | 3 | 6 |
# | PB | 2 | 4 |
# | MB | **1** | 2 |
# | NP | **1** | 2 |
#
# Multibacilar e neural pura têm **um único paciente cada**. As duas bibliotecas
# de um mesmo paciente (estimulada e não estimulada) não são réplicas
# biológicas: são a mesma pessoa medida em duas condições.
#
# Consequência direta, e não negociável: **não existe estimativa de variância
# entre pacientes dentro de MB nem dentro de NP.** Qualquer p-valor para um
# contraste que envolva esses grupos só pode vir de tratar células como
# réplicas — que é precisamente a pseudorreplicação que o briefing proíbe
# (seções 21, 24, 25, 41).

# %%
log.add(Issue(
    problem="grupos MB e NP têm 1 paciente cada (2 bibliotecas do mesmo indivíduo)",
    location="desenho experimental — obs['classification'] × ['patient']",
    severity="CRITICAL",
    impact="não há variância entre pacientes estimável em MB nem em NP. Nenhum "
           "contraste que envolva esses grupos admite inferência frequentista "
           "no nível de paciente. Tratar células como réplicas produziria "
           "p-valores arbitrariamente pequenos e biologicamente vazios.",
    correction="restringir a inferência ao contraste PB vs controle (2 vs 3 "
               "pacientes) e ao efeito de estímulo pareado dentro de paciente "
               "(7 pares). MB e NP entram como descrição, com n declarado em "
               "toda figura e tabela.",
    validation="contagem de pacientes por grupo; enumeração de contrastes viáveis.",
))

log.extend(validation.validate_groups(
    adata, group_col="classification", sample_col="patient",
    min_samples_per_group=3))

# %% [markdown]
# ## 4. O estímulo é pareado?

# %%
pairing = design.check_pairing(adata)
pairing

# %%
print(f"classificação é fixa por paciente: "
      f"{design.classification_is_fixed_per_patient(adata)}")
print(f"pacientes com ambas as condições : {int(pairing['paired'].sum())} de {len(pairing)}")

# %% [markdown]
# Todos os 7 pacientes têm as duas condições. **O estímulo é perfeitamente
# pareado dentro de paciente** — e é, de longe, o contraste mais bem sustentado
# deste dataset: 7 pares, com cada paciente servindo de seu próprio controle.
#
# Há uma ressalva grave em um dos pares: `HNP44_NS` tem **76 células** contra
# 1.839 de `HNP44_ML`. Esse par é 24× desbalanceado e a condição não estimulada
# do único paciente NP é essencialmente não amostrada.

# %%
log.add(Issue(
    problem="HNP44_NS tem 76 células contra 1.839 de HNP44_ML (desbalanço 24×)",
    location="obs['library_id'] == 'HNP44_NS'",
    severity="MAJOR",
    impact="o único paciente do grupo NP tem a condição não estimulada "
           "praticamente não amostrada. Proporções de tipo celular nessa "
           "biblioteca têm erro-padrão enorme e pseudobulk fica dominado por "
           "ruído de amostragem.",
    correction="excluir HNP44_NS de análises de composição e pseudobulk por "
               "limiar de células mínimas, declarando a exclusão; ou reportar "
               "com intervalo de confiança explícito e sem teste.",
    validation="contagem de células por biblioteca e por unidade de pseudobulk.",
))

# %% [markdown]
# ## 5. Confundimento entre batch e grupo

# %%
log.extend(validation.validate_confounding(
    adata, group_col="classification", batch_col="library_id",
    sample_col="library_id"))

batch_group = pd.crosstab(adata.obs["library_id"], adata.obs["classification"])
n_groups_per_batch = (batch_group > 0).sum(axis=1)
print(f"bibliotecas que aparecem em mais de um grupo: "
      f"{int((n_groups_per_batch > 1).sum())} de {len(n_groups_per_batch)}")

# %% [markdown]
# `library_id` é a única variável de batch disponível e está **completamente
# aninhada** no grupo clínico: cada biblioteca pertence a exatamente um
# paciente, logo a exatamente um grupo. Não existe informação para separar
# efeito de lote de efeito de grupo.
#
# Isso tem uma consequência prática que atravessa o projeto: `library_id` foi
# usado como `batch_key` no Harmony e na seleção de HVGs. Corrigir batch com uma
# variável aninhada no grupo **pode remover sinal biológico real**. Não é um
# erro do pipeline — é uma limitação estrutural do desenho —, mas precisa
# aparecer nas limitações e é verificável no benchmark de integração (06A).
#
# Não há metadados de data de processamento, lote de reagente ou corrida de
# sequenciamento que permitiriam distinguir os dois efeitos.

# %% [markdown]
# ## 6. Contrastes viáveis

# %%
contrasts = design.feasible_contrasts(adata, min_patients=2)
contrasts

# %% [markdown]
# Apenas **PB vs controle** atinge o mínimo aritmético (2 vs 3 pacientes). E
# mesmo esse contraste é frágil: com 2 e 3 pacientes, os graus de liberdade são
# poucos e o resultado é sensível a qualquer paciente individual — sobretudo
# porque PB21 sozinho contribui com 14.209 das 15.568 células do grupo PB (91%).

# %%
pb = adata.obs[adata.obs["classification"] == "PB"]
print("Composição do grupo PB por paciente:")
print((pb["patient"].value_counts() / len(pb)).to_string())

log.add(Issue(
    problem="dentro do grupo PB, o paciente PB21 contribui com 91% das células",
    location="obs['classification'] == 'PB'",
    severity="MAJOR",
    impact="qualquer análise em nível de célula no grupo PB descreve essencialmente "
           "um paciente. Mesmo em nível de amostra, com n=2 pacientes, o "
           "contraste PB vs controle é dominado por PB21.",
    correction="conduzir a estatística sobre proporções/pseudobulk por amostra "
               "(que dá peso igual a PB20 e PB21) e reportar o efeito por "
               "paciente individualmente, nunca só o agregado.",
    validation="proporção de células por paciente dentro de cada grupo.",
))

# %% [markdown]
# ## 7. Viabilidade de pseudobulk

# %%
log.extend(validation.validate_pseudobulk(
    adata, sample_col="library_id", group_col="classification",
    celltype_col="Celltypes", min_cells_per_unit=20))

pb_units = (adata.obs.groupby(["library_id", "Celltypes"], observed=True)
            .size().rename("n_cells").reset_index())
pivot = pb_units.pivot(index="library_id", columns="Celltypes", values="n_cells").fillna(0).astype(int)
print(f"unidades amostra × tipo celular: {len(pb_units)} "
      f"(de {adata.obs['library_id'].nunique() * adata.obs['Celltypes'].nunique()} possíveis)")
print(f"unidades com < 20 células: {int((pb_units['n_cells'] < 20).sum())}")
pivot

# %% [markdown]
# ## 8. Visualizações

# %%
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.45, wspace=0.3)

# (a) pacientes por grupo — o número que decide a inferência
ax = fig.add_subplot(gs[0, 0])
npat = summary["patients_per_classification"]["n_patients"]
cols = [plotting.CLASSIFICATION_COLORS[k] for k in npat.index]
bars = ax.bar(range(len(npat)), npat.values, color=cols, width=0.7)
ax.axhline(2, color=plotting.SEVERITY_COLORS["CRITICAL"], ls="--", lw=1.5)
ax.text(len(npat) - 0.5, 2.08, "mínimo p/ variância intragrupo", fontsize=8,
        color=plotting.SEVERITY_COLORS["CRITICAL"], ha="right")
for i, v in enumerate(npat.values):
    ax.text(i, v + 0.06, str(v), ha="center", fontweight="bold", fontsize=11)
ax.set_xticks(range(len(npat)))
ax.set_xticklabels(npat.index)
ax.set_ylabel("Pacientes independentes")
ax.set_ylim(0, 3.6)
ax.set_title("(a) Réplicas biológicas por grupo", loc="left")

# (b) células por grupo — o número que ilude
ax = fig.add_subplot(gs[0, 1])
ncell = adata.obs["classification"].value_counts().reindex(config.CLASSIFICATION_ORDER)
ax.bar(range(len(ncell)), ncell.values,
       color=[plotting.CLASSIFICATION_COLORS[k] for k in ncell.index], width=0.7)
for i, v in enumerate(ncell.values):
    ax.text(i, v + 200, f"{v:,}", ha="center", fontweight="bold", fontsize=9)
ax.set_xticks(range(len(ncell)))
ax.set_xticklabels(ncell.index)
ax.set_ylabel("Células")
ax.set_ylim(0, ncell.max() * 1.18)
ax.set_title("(b) Células por grupo — NÃO são réplicas", loc="left")

# (c) pareamento do estímulo
ax = fig.add_subplot(gs[0, 2])
pat_order = list(pairing.index)
x = np.arange(len(pat_order))
w = 0.38
ax.bar(x - w/2, pairing["n_cells_nao_estimulado"], width=w,
       color=plotting.STIMULATION_COLORS["nao_estimulado"], label="não estimulado")
ax.bar(x + w/2, pairing["n_cells_estimulado"], width=w,
       color=plotting.STIMULATION_COLORS["estimulado"], label="estimulado")
ax.set_xticks(x)
ax.set_xticklabels(pat_order, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Células")
ax.set_yscale("log")
ax.set_title("(c) Estímulo pareado dentro de paciente", loc="left")
ax.legend(fontsize=8)
ax.annotate("76 células", xy=(pat_order.index("HNP44") - w/2, 76),
            xytext=(pat_order.index("HNP44") - 1.6, 320), fontsize=8,
            color=plotting.SEVERITY_COLORS["CRITICAL"],
            arrowprops=dict(arrowstyle="->", color=plotting.SEVERITY_COLORS["CRITICAL"]))

# (d) mapa do desenho: paciente × estímulo, tamanho = células
ax = fig.add_subplot(gs[1, :2])
obs = adata.obs
grid = pd.crosstab(obs["patient"], obs["stimulation"])
for j, stim in enumerate(config.STIMULATION_ORDER):
    for i, pat in enumerate(grid.index):
        n = grid.loc[pat, stim]
        klass = config.PATIENT_CLASSIFICATION[pat]
        ax.scatter(i, j, s=np.sqrt(n) * 9, color=plotting.CLASSIFICATION_COLORS[klass],
                   edgecolor=plotting.INK["surface"], linewidth=2, zorder=3)
        ax.text(i, j - 0.28, f"{n:,}", ha="center", va="top", fontsize=8,
                color=plotting.INK["secondary"])
ax.set_xticks(range(len(grid.index)))
ax.set_xticklabels([f"{p}\n({config.PATIENT_CLASSIFICATION[p]})" for p in grid.index],
                   fontsize=9)
ax.set_yticks(range(len(config.STIMULATION_ORDER)))
ax.set_yticklabels(["não estimulado", "estimulado"])
ax.set_ylim(-0.6, 1.5)
ax.set_xlim(-0.6, len(grid.index) - 0.4)
ax.set_title("(d) Desenho completo: paciente × estímulo (área ∝ nº de células)",
             loc="left")
ax.grid(axis="both", color=plotting.INK["grid"], lw=0.7)

# (e) contrastes
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")
lines = ["CONTRASTES", ""]
for _, r in contrasts.iterrows():
    mark = "✓" if r["feasible_inferential"] else "✗"
    lines.append(f"{mark}  {r['contrast']}")
    lines.append(f"     n = {r['n_patients_b']} vs {r['n_patients_a']} pacientes → {r['status']}")
lines += ["", "✓  estimulado vs não estimulado",
          "     n = 7 pares (pareado por paciente) → inferencial"]
ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=9,
        family="monospace", transform=ax.transAxes, color=plotting.INK["primary"])
ax.set_title("(e) O que este dado permite testar", loc="left")

fig.suptitle("Desenho experimental — 7 pacientes, 14 bibliotecas, 4 grupos clínicos",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "01B_desenho_experimental",
                 description="Desenho experimental completo: réplicas biológicas por "
                             "grupo, pareamento do estímulo e contrastes viáveis.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 9. Interpretação
#
# O dataset tem **7 pacientes**, não 14 amostras independentes e muito menos
# 34.660 observações. A distribuição desses 7 pacientes pelos 4 grupos clínicos
# é o fator limitante de todo o projeto:
#
# * **Efeito de estímulo (7 pares, pareado):** o contraste bem sustentado. Cada
#   paciente é seu próprio controle, o que elimina variação entre indivíduos.
#   É aqui que a análise tem chance real de produzir resultado publicável.
# * **PB vs controle (2 vs 3):** no limite do viável. Reportável com intervalos
#   de confiança largos, sensível a paciente individual, e com PB21 dominando o
#   braço PB.
# * **MB e NP (1 paciente cada):** descritivo apenas. Nenhum teste.
# * **Interação classification × stimulation:** exige variância entre pacientes
#   *dentro* de cada grupo, que MB e NP não têm. Só é estimável no subconjunto
#   controle+PB, e ainda assim com 5 pacientes no total.
#
# ## 10. Limitações
#
# * Nenhuma variável de batch técnica independente do grupo existe. Correção de
#   batch e efeito biológico são inseparáveis por construção.
# * `HNP44_NS`, com 76 células, torna o par do paciente NP inutilizável para
#   composição e pseudobulk.
# * Não há informação de idade, sexo, carga bacilar ou tempo de doença que
#   pudesse entrar como covariável.
# * O critério de 2 pacientes por braço é aritmético, não uma garantia de
#   potência. Com 2 vs 3, apenas efeitos muito grandes seriam detectáveis, e a
#   taxa de falsos negativos é alta.
#
# ## 11. Conclusão
#
# As análises subsequentes seguem esta regra, fixada aqui e aplicada sem exceção:
#
# 1. **Inferencial:** efeito de estímulo (pareado, 7 pacientes) e PB vs controle
#    (com ressalvas declaradas).
# 2. **Exploratório e explicitamente rotulado como tal:** tudo que envolva MB
#    ou NP como grupo.
# 3. Toda figura e tabela declara `n_samples` e `n_patients`, não apenas
#    `n_cells`.

# %% [markdown]
# ## Versionamento da etapa

# %%
versioning.save_obs(
    adata, STAGE, "design_columns",
    columns=["patient", "classification", "stimulation"],
    description="Colunas de desenho derivadas de library_id: paciente, "
                "classificação clínica corrigida (HNP44→NP) e estímulo. "
                "As colunas originais não são alteradas.",
    source=SOURCE, inputs=[str(config.ADATA_MAIN)],
    params={"patient_classification": config.PATIENT_CLASSIFICATION,
            "stimulation_suffix": config.STIMULATION_SUFFIX})

versioning.save_table(
    design_tbl, STAGE, "design_table",
    description="Tabela de desenho da seção 23: uma linha por amostra com "
                "paciente, classificação, estímulo, batch e nº de células.",
    source=SOURCE)

versioning.save_table(
    contrasts, STAGE, "feasible_contrasts",
    description="Contrastes entre classificações, com nº de pacientes por braço "
                "e veredito inferencial vs exploratório.",
    source=SOURCE)

versioning.save_table(
    pairing.reset_index(), STAGE, "pairing_check",
    description="Verificação de pareamento do estímulo dentro de paciente.",
    source=SOURCE)

versioning.save_table(
    pivot.reset_index(), STAGE, "pseudobulk_units",
    description="Células por unidade de pseudobulk (amostra × tipo celular), "
                "base para o filtro de células mínimas.",
    source=SOURCE)

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas de desenho experimental classificados por severidade.",
    source=SOURCE)

print(log.summary().to_string())
log.show()
