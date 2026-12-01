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
# # 02A — Auditoria da detecção de doublets
#
# ## Objetivo
#
# Reconstruir exatamente o que a etapa de detecção de doublets fez, quantificar
# o resultado por amostra e determinar se houve remoção excessiva ou
# insuficiente (seção 9). Onde houver problema: demonstrar, explicar o
# mecanismo, propor correção e **comparar** com o original — não substituir.
#
# Este é o primeiro ponto do pipeline que o briefing manda auditar. Tudo antes
# dele (QC, filtro MAD, normalização inicial) fica fora do escopo por decisão
# explícita das seções 2 e 38.
#
# ## Pergunta biológica
#
# Doublets em população ordenada de T CD4⁺ inflam artificialmente estados
# "intermediários" — uma célula que parece coexpressar FOXP3 e IFNG pode ser
# uma Treg colada a uma TH1. Como a proposta modular deste projeto depende
# justamente de coexpressão de módulos, doublets remanescentes são um confundidor
# direto da conclusão central. A pergunta é: **quantos sobraram?**
#
# ## Dados utilizados
#
# * `data/new/*.h5ad` — 14 amostras **após** remoção de doublets, contagens
#   inteiras em `X`. Contêm `uns['preprocessing_stats_*']` gravado *antes* do
#   Scrublet, o que permite recuperar o número de células de entrada.
# * `data/filtered_h5ad/*.h5ad` — deveria ser a entrada do Scrublet. **Está
#   destruído** (ver seção 1.2).
# * `data/adata_harmony_subset_T_no8_.h5ad` — objeto principal, para os scores
#   remanescentes e a composição celular.
#
# ## Metodologia
#
# 1. Reconstruir o código executado a partir de `preprocessing.ipynb` (células
#    029–037).
# 2. Tabela por amostra: células antes, doublets, fração, células depois.
# 3. Confrontar a taxa observada com a taxa esperada do 10x, que **escala com o
#    número de células recuperadas**.
# 4. Diagnosticar o mecanismo: fração dos doublets *simulados* pelo próprio
#    Scrublet que fica acima do threshold automático.
# 5. Estimar a fração homotípica a partir da composição celular observada.
# 6. Reexecutar o Scrublet com taxa esperada por amostra e comparar thresholds.
# 7. Validação ortogonal: doublets devem ter mais UMIs e mais genes.
#
# ## Decisões importantes
#
# * A reexecução roda sobre `data/new` (pós-remoção). Como só 38 células foram
#   removidas no total, esse conjunto é numericamente quase idêntico à entrada
#   original — e responde à pergunta que de fato importa: *o objeto atual ainda
#   contém doublets?*
# * Não reconstruímos `data/filtered_h5ad` a partir de `raw_h5ad`: isso exigiria
#   reexecutar o pré-processamento, vedado pelas seções 2 e 38.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functions import config, doublets, plotting, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

STAGE = "02_doublet_audit"
SOURCE = "02A_auditoria_doublets.ipynb"
log = IssueLog()
RANDOM_STATE = config.RANDOM_STATE

# %% [markdown]
# ## 1. O que o pipeline original fez
#
# De `preprocessing.ipynb`, células 029–037:
#
# ```python
# scrub = scr.Scrublet(adata.X, expected_doublet_rate=0.06)   # célula 031
# scores, predicted = scrub.scrub_doublets()                  # threshold automático
# ...
# adata_clean = adata[~adata.obs["predicted_doublet"]].copy()
# ```
#
# executado em laço sobre as 14 amostras lidas de `data/filtered_h5ad`.
#
# | item | valor |
# |---|---|
# | método | Scrublet (`scrub_doublets`, threshold automático) |
# | granularidade | **por amostra** — correto |
# | matriz de entrada | `adata.X` = contagens inteiras — **correto** |
# | `expected_doublet_rate` | **0.06 fixo para as 14 amostras** |
# | threshold | automático (mínimo do histograma bimodal) |
# | momento | após QC/filtro MAD, antes do merge — **correto** |
#
# Três das quatro decisões estruturais estão certas. O problema está no
# parâmetro fixo e, sobretudo, no threshold automático.

# %% [markdown]
# ### 1.1 Recuperação dos números de entrada
#
# Os arquivos de entrada não existem mais, mas `uns['preprocessing_stats_*']`
# viajou junto com os objetos de saída e guarda `final_n_spots` — o número de
# células que entrou no Scrublet.

# %%
audit = doublets.audit_doublet_removal(config.PER_SAMPLE_DIRS["postdoublet"])
audit[["sample", "n_cells_raw", "n_cells_before", "n_doublets",
       "doublet_fraction", "n_cells_after"]]

# %% [markdown]
# ### 1.2 Os arquivos de entrada foram destruídos
#
# `data/filtered_h5ad/` deveria conter as 14 amostras filtradas. Cada arquivo
# tem **1 célula**.

# %%
inspect = []
for fn in sorted(config.PER_SAMPLE_DIRS["filtered"].glob("*.h5ad")):
    with h5py.File(fn, "r") as f:
        shape = tuple(int(x) for x in f["X"].attrs["shape"])
        stats_key = [k for k in f["uns"] if k.startswith("preprocessing_stats_")]
    inspect.append({"arquivo": fn.name, "shape": shape,
                    "conteúdo real (uns)": stats_key[0].replace("preprocessing_stats_", "")})
inspect_df = pd.DataFrame(inspect)
inspect_df

# %% [markdown]
# Todos os 14 arquivos são fatias de **uma única célula de `PB21_NS`** — a
# última amostra do laço. A causa está em `preprocessing.ipynb`, célula 036:
#
# ```python
# for adata, pasta in zip(adata_clean, pastas):   # adata_clean, não adatas_clean
#     sc.write(output_file_path, adata)
# ```
#
# `adata_clean` (singular) é o AnnData da última iteração, não a lista
# `adatas_clean`. Como `AnnData` implementa `__getitem__`, o `for` cai no
# protocolo de sequência e itera **linha a linha**: `adata_clean[0]`,
# `adata_clean[1]`, … Cada iteração devolve uma view de 1 célula, que é gravada
# sobre um dos 14 nomes de arquivo.
#
# É o mesmo padrão de erro do bug da seção 16 (iterar um objeto assumindo que
# ele contém o que se espera). Vale procurar outros — feito em 03B.

# %%
log.add(Issue(
    problem="os 14 arquivos de data/filtered_h5ad foram sobrescritos por fatias de "
            "1 célula de PB21_NS",
    location="preprocessing.ipynb célula 036",
    severity="CRITICAL",
    impact="a entrada da detecção de doublets deixou de existir. A etapa não é "
           "reproduzível a partir dos dados salvos, e a comparação direta "
           "antes/depois só foi possível porque uns['preprocessing_stats_*'] "
           "sobreviveu dentro dos arquivos de saída. Nenhum resultado a jusante "
           "está errado por causa disto — o dano é de rastreabilidade.",
    correction="não reconstruir (exigiria refazer o pré-processamento, vedado "
               "pelas seções 2 e 38). Documentar a perda e usar "
               "preprocessing_stats como fonte de n_cells_before. Corrigir o "
               "laço para `adatas_clean` caso a etapa seja reexecutada.",
    validation="shape de cada arquivo e sample_id em uns.",
    status="documentado; sem correção possível sem refazer o pré-processamento",
))

# %% [markdown]
# ## 2. Remoção observada vs esperada
#
# A taxa de multipletos do 10x Chromium **escala com o número de células
# recuperadas** (~0,8% por 1.000 células). Um valor fixo de 6% para amostras que
# vão de 88 a 10.619 células está errado nas duas pontas.

# %%
tot_before = audit["n_cells_before"].sum()
tot_removed = audit["n_doublets"].sum()

print(f"células antes            : {tot_before:,}")
print(f"doublets removidos       : {tot_removed:,}  ({tot_removed/tot_before:.3%})")
print(f"esperado a 6% (parâmetro): {0.06*tot_before:,.0f} células")
print(f"esperado pela regra 10x  : {audit['expected_n_10x'].sum():,.0f} células")
print(f"amostras com ZERO doublets removidos: "
      f"{int((audit['n_doublets'] == 0).sum())} de {len(audit)}")

audit[["sample", "n_cells_before", "n_doublets", "doublet_fraction",
       "expected_rate_10x", "expected_n_10x", "expected_n_at_0.06"]].round(4)

# %% [markdown]
# **0,11% removidos contra 6% declarados no parâmetro.** Cinco amostras não
# tiveram nenhuma célula removida. A única amostra com remoção alta — `HNP44_NS`,
# 11 de 88 células (12,5%) — é a menor do estudo e a que já havia sido
# identificada em 01B como inutilizável.
#
# O `expected_doublet_rate` do Scrublet **não** força a taxa de remoção: ele só
# calibra a simulação. Quem decide quantas células são chamadas é o threshold
# automático. É lá que a etapa falhou.

# %% [markdown]
# ## 3. Por que o threshold automático falhou
#
# O Scrublet simula doublets combinando pares de células observadas e procura um
# mínimo entre dois modos no histograma dos scores simulados. A métrica decisiva
# é a **fração dos doublets simulados que o próprio método consegue detectar**:
# se o Scrublet não reconhece nem os doublets que ele mesmo fabricou, o
# threshold não tem como separar nada.

# %%
rerun = []
per_sample_scores = {}

for fn in sorted(config.PER_SAMPLE_DIRS["postdoublet"].glob("*.h5ad")):
    sample = fn.stem
    a = ad.read_h5ad(fn)
    rate_10x = doublets.expected_doublet_rate_10x(a.n_obs)

    r = doublets.rerun_scrublet(a, expected_doublet_rate=rate_10x,
                                random_state=RANDOM_STATE)
    thr_rate = doublets.threshold_by_expected_rate(r["scores"], rate_10x)

    sim, obs = r["sim_scores"], r["scores"]
    per_sample_scores[sample] = {
        "scores": obs, "sim": sim,
        "thr_auto": r["threshold_auto"], "thr_rate": thr_rate,
        "n_genes": a.obs["n_genes_by_counts"].values,
        "total_counts": a.obs["total_counts"].values,
        "obs_names": a.obs_names.to_numpy(),
    }
    rerun.append({
        "sample": sample,
        "n_cells": a.n_obs,
        "expected_rate_10x": rate_10x,
        "threshold_auto": r["threshold_auto"],
        "threshold_by_rate": thr_rate,
        "sim_score_median": float(np.median(sim)),
        "obs_score_median": float(np.median(obs)),
        # quão longe o threshold automático caiu da massa dos simulados
        "thr_auto_over_sim_median": float(r["threshold_auto"] / np.median(sim))
        if np.median(sim) > 0 else np.nan,
        # poder de detecção nos dois critérios
        "sim_detect_auto": float((sim > r["threshold_auto"]).mean()),
        "sim_detect_by_rate": float((sim > thr_rate).mean()),
        "n_called_auto": int(r["calls"].sum()) if r["calls"] is not None else np.nan,
        "n_called_by_rate": int((obs > thr_rate).sum()),
    })
    del a

rerun_df = pd.DataFrame(rerun)
rerun_df.round(4)

# %% [markdown]
# ### 3.1 O threshold automático caiu fora da distribuição
#
# A coluna `thr_auto_over_sim_median` compara o threshold automático com a
# mediana dos scores dos doublets simulados. Um threshold sensato fica **entre**
# as duas distribuições, portanto numa razão próxima de 1. Valores muito acima
# de 1 significam que o corte foi colocado além da massa dos próprios doublets
# simulados — nenhuma célula é chamada porque o critério é inatingível.

# %%
rerun_df[["sample", "n_cells", "sim_score_median", "obs_score_median",
          "threshold_auto", "thr_auto_over_sim_median",
          "sim_detect_auto", "threshold_by_rate", "sim_detect_by_rate"]].round(4)

# %%
big = rerun_df[rerun_df["n_cells"] >= 3000]
small = rerun_df[rerun_df["n_cells"] < 3000]
print(f"amostras grandes (n ≥ 3000): {len(big)}")
print(f"  razão threshold/mediana simulada : {big['thr_auto_over_sim_median'].median():.2f}×")
print(f"  simulados detectados @ automático: {big['sim_detect_auto'].median():.1%}")
print(f"  simulados detectados @ por taxa  : {big['sim_detect_by_rate'].median():.1%}")
print(f"\namostras pequenas (n < 3000): {len(small)}")
print(f"  razão threshold/mediana simulada : {small['thr_auto_over_sim_median'].median():.2f}×")
print(f"  simulados detectados @ automático: {small['sim_detect_auto'].median():.1%}")
print(f"  simulados detectados @ por taxa  : {small['sim_detect_by_rate'].median():.1%}")

# %% [markdown]
# O diagnóstico se separa em dois regimes, e a distinção importa:
#
# **Amostras grandes (n ≥ 3.000 — CTH94_NS, CTH97_ML, PB21_ML, PB21_NS).**
# Aqui existe sinal real: a mediana dos doublets simulados fica bem acima da
# mediana das células observadas (em PB21_ML, 0,243 contra 0,107). Mas o
# threshold automático foi colocado a **4,0× a mediana simulada** (mediana do
# grupo; em PB21_ML, 0,686 contra 0,243). É um corte além de quase toda a massa
# dos próprios doublets simulados, e por isso apenas 2 células de 10.619 foram
# chamadas. Trocando para um threshold calibrado pela taxa esperada, a
# recuperação mediana sobe de **0,6% para 27,8%** dos simulados.
# **Aqui a falha é do threshold, não do dado.**
#
# **Amostras pequenas (n < 3.000).** A taxa esperada do 10x é de 0,4% a 1,5%, o
# que corresponde a punhados de células (2 a 30). Nesse regime nenhum dos dois
# critérios funciona bem, e a pergunta é de qualquer forma irrelevante para o
# resultado.
#
# A causa raiz do threshold degenerado é conhecida: `scrub_doublets()` usa
# `threshold_minimum`, que procura o mínimo entre dois modos do histograma dos
# scores simulados. Quando esse histograma tem cauda longa em vez de dois modos
# limpos — o caso aqui, painel (d) —, o mínimo encontrado fica na cauda.

# %% [markdown]
# ### 3.2 A fração homotípica formal é um piso, não a resposta
#
# A fórmula usual para a fração homotípica, `Σ pᵢ²` sobre as proporções dos
# tipos celulares, supõe que os rótulos são **tipos celulares distintos**, com
# transcriptomas separáveis. Aplicá-la aos 11 `Celltypes` deste objeto é uma
# suposição generosa: eles são estados de uma mesma linhagem CD4⁺, não tipos
# independentes. O valor que ela devolve é um **piso** da fração indetectável,
# não a estimativa.

# %%
comp = pd.read_parquet(config.DATA_OUT / "01_structural_audit" / "metadata_dictionary.parquet") \
    if (config.DATA_OUT / "01_structural_audit" / "metadata_dictionary.parquet").exists() else None

adata_main = ad.read_h5ad(config.ADATA_MAIN, backed="r")
props = adata_main.obs["Celltypes"].value_counts(normalize=True)
f_homo = doublets.homotypic_fraction(props.values)

props_broad = adata_main.obs["BroadCelltypes"].value_counts(normalize=True)
f_homo_broad = doublets.homotypic_fraction(props_broad.values)

n_zero = int((audit["n_doublets"] == 0).sum())
med_auto = rerun_df["sim_detect_auto"].median()
med_rate = rerun_df["sim_detect_by_rate"].median()

print(f"fração homotípica formal (11 Celltypes)     : {f_homo:.1%}  ← piso")
print(f"fração homotípica formal (4 BroadCelltypes) : {f_homo_broad:.1%}  ← piso")

# %% [markdown]
# A fórmula trata `CD4_TH9` e `CD4_TFH` como se fossem tão distintos quanto um
# linfócito e um monócito. Na prática, o doublet de duas células CD4⁺ de
# subtipos diferentes ainda é, no espaço de expressão, uma célula CD4⁺. Por isso
# o piso formal de ~12% subestima muito a fração realmente indetectável — o
# painel (d) mostra a sobreposição residual mesmo entre observados e simulados.
#
# Este número entra no relatório como contexto, **não** como estimativa do teto
# de recuperação. O teto operacional vem da recuperação medida com threshold
# calibrado, nas amostras onde ela é mensurável.

# %%
n_flag_rate = int(rerun_df["n_called_by_rate"].sum())
print(f"doublets esperados (regra 10x)                 : "
      f"{audit['expected_n_10x'].sum():,.0f}")
print(f"removidos pelo pipeline (threshold automático) : {tot_removed:,}")
print(f"marcados por threshold calibrado pela taxa     : {n_flag_rate:,}")
print(f"  destes, nas 4 amostras grandes               : "
      f"{int(rerun_df.loc[rerun_df['n_cells'] >= 3000, 'n_called_by_rate'].sum()):,}")

# %%
log.add(Issue(
    problem=f"a detecção de doublets removeu {tot_removed} células de {tot_before:,} "
            f"({tot_removed/tot_before:.2%}), contra ~{0.06*tot_before:,.0f} implicadas "
            f"pelo parâmetro declarado (6%) e ~{audit['expected_n_10x'].sum():,.0f} "
            f"pela taxa do 10x; {n_zero} de {len(audit)} amostras tiveram zero remoções",
    location="preprocessing.ipynb células 031–035 (Scrublet, threshold automático)",
    severity="MAJOR",
    impact=f"o objeto atual ainda contém doublets não removidos, estimados em "
           f"~{audit['expected_n_10x'].sum():,.0f} células ({audit['expected_n_10x'].sum()/tot_before:.1%}), "
           f"concentrados nas amostras grandes. Doublets heterotípicos "
           f"remanescentes criam células que coexpressam módulos de subtipos "
           f"distintos — exatamente o padrão que a nomenclatura modular deste "
           f"projeto interpreta como estado misto. É um confundidor direto da "
           f"conclusão central.",
    correction="marcar as células acima de um threshold calibrado pela taxa "
               "esperada por amostra e usá-las como análise de sensibilidade em "
               "03B/03C, sem removê-las do objeto principal. Corrigir o "
               "parâmetro fixo de 0.06 caso a etapa seja refeita.",
    validation="fração de doublets simulados detectáveis por amostra sob os dois "
               "thresholds; razão de genes detectados entre scores altos e baixos.",
))

log.add(Issue(
    problem=f"o threshold automático do Scrublet caiu além da massa dos próprios "
            f"doublets simulados nas amostras grandes "
            f"({big['thr_auto_over_sim_median'].median():.1f}× a mediana simulada; "
            f"em PB21_ML, 0,686 contra 0,243)",
    location="preprocessing.ipynb célula 031 — scrub.scrub_doublets() sem "
             "call_doublets(threshold=...)",
    severity="MAJOR",
    impact=f"esta é a causa raiz da remoção insuficiente. Nas 4 amostras com "
           f"n ≥ 3.000 o sinal existe (mediana simulada bem acima da observada), "
           f"mas o corte automático tornou a detecção inócua: "
           f"{big['sim_detect_auto'].median():.1%} dos simulados chamados, contra "
           f"{big['sim_detect_by_rate'].median():.1%} com threshold calibrado. "
           f"`threshold_minimum` falha quando o histograma dos scores simulados "
           f"tem cauda longa em vez de dois modos limpos.",
    correction="definir o threshold por quantil da taxa esperada por amostra "
               "(functions.doublets.threshold_by_expected_rate) ou inspecionar o "
               "histograma e chamar scrub.call_doublets(threshold=...) "
               "manualmente, como a própria documentação do Scrublet recomenda "
               "quando o automático é implausível.",
    validation="razão threshold/mediana simulada e recuperação sob os dois "
               "critérios, por amostra.",
))

log.add(Issue(
    problem="expected_doublet_rate=0.06 fixo para amostras que variam de 88 a "
            "10.619 células",
    location="preprocessing.ipynb célula 031",
    severity="MINOR",
    impact="a taxa de multipletos do 10x escala com células recuperadas (0,07% "
           "para HNP44_NS, 8,5% para PB21_ML). O parâmetro só calibra a "
           "simulação, então o efeito sobre as chamadas é indireto — mas a "
           "simulação fica mal dimensionada nas duas pontas.",
    correction="usar expected_doublet_rate por amostra "
               "(functions.doublets.expected_doublet_rate_10x).",
    validation="tabela de taxa esperada vs observada por amostra.",
))

log.add(Issue(
    problem="em HNP44_NS o threshold automático degenerou (0,0015), chamando "
            "19,5% das células como doublet na reexecução",
    location="HNP44_NS (77–88 células)",
    severity="MINOR",
    impact="com menos de 100 células o Scrublet não tem base para simular nem "
           "para estimar threshold. Os 11 doublets removidos originalmente "
           "(12,5% da amostra) são provavelmente arbitrários.",
    correction="excluir HNP44_NS das análises quantitativas, como já indicado "
               "em 01B por outro motivo (76 células).",
    validation="threshold e fração chamada por amostra na reexecução.",
))

# %% [markdown]
# ## 4. Validação ortogonal: doublets têm mais RNA?
#
# Independentemente do método, uma célula que é na verdade duas deve ter mais
# UMIs e mais genes detectados. Se os scores altos não acompanham essa
# assinatura, eles não estão capturando doublets.

# %%
ortho = []
for sample, d in per_sample_scores.items():
    s, ng, tc = d["scores"], d["n_genes"], d["total_counts"]
    top = s >= np.quantile(s, 0.95)
    ortho.append({
        "sample": sample,
        "rho_score_vs_n_genes": float(pd.Series(s).corr(pd.Series(ng), method="spearman")),
        "rho_score_vs_umi": float(pd.Series(s).corr(pd.Series(tc), method="spearman")),
        "n_genes_top5pct": float(np.median(ng[top])),
        "n_genes_rest": float(np.median(ng[~top])),
        "razao_n_genes": float(np.median(ng[top]) / np.median(ng[~top])),
    })
ortho_df = pd.DataFrame(ortho)
ortho_df.round(3)

# %%
print(f"correlação mediana score × n_genes: "
      f"{ortho_df['rho_score_vs_n_genes'].median():.3f}")
print(f"razão mediana de genes (top 5% de score / resto): "
      f"{ortho_df['razao_n_genes'].median():.3f}")

# %% [markdown]
# ## 5. Visualizações

# %%
fig = plt.figure(figsize=(16.5, 10))
gs = fig.add_gridspec(2, 3, hspace=0.48, wspace=0.34)

order = audit.sort_values("n_cells_before")["sample"].tolist()
cols = [plotting.CLASSIFICATION_COLORS[
    config.PATIENT_CLASSIFICATION[s.rsplit("_", 1)[0]]] for s in order]
y = np.arange(len(order))
labels = [f"{s}  (n={audit.set_index('sample').loc[s, 'n_cells_before']:,})"
          for s in order]

# (a) observado vs esperado
ax = fig.add_subplot(gs[0, 0])
a2 = audit.set_index("sample").loc[order]
ax.barh(y, a2["doublet_fraction"] * 100, color=cols, height=0.7, label="removido")
ax.plot(a2["expected_rate_10x"] * 100, y, "o", color=plotting.INK["primary"],
        ms=6, label="esperado (regra 10x)", zorder=3)
ax.axvline(6, color=plotting.SEVERITY_COLORS["CRITICAL"], ls="--", lw=1.5)
ax.text(6.2, len(order) - 2.6, "parâmetro\ndeclarado\n(6%)", fontsize=8,
        color=plotting.SEVERITY_COLORS["CRITICAL"], va="top")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel("% de células")
ax.set_title("(a) Removidos vs esperados", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="center right")
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (b) recuperação sob os dois thresholds
ax = fig.add_subplot(gs[0, 1])
r2 = rerun_df.set_index("sample").loc[order]
h = 0.36
ax.barh(y + h/2, r2["sim_detect_by_rate"] * 100, height=h,
        color=plotting.CATEGORICAL[1], label="threshold por taxa")
ax.barh(y - h/2, r2["sim_detect_auto"] * 100, height=h,
        color=plotting.CATEGORICAL[0], label="threshold automático")
ax.axvline(40, color=plotting.INK["muted"], ls="--", lw=1.5)
ax.text(41, len(order) - 3.2, "faixa típica em\ndataset heterogêneo", fontsize=8,
        color=plotting.INK["secondary"], va="top")
ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlabel("% dos doublets SIMULADOS recuperados")
ax.set_title("(b) Poder de detecção por critério", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="center right")
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (c) o threshold caiu onde?
ax = fig.add_subplot(gs[0, 2])
ax.plot(r2["sim_score_median"], y, "D", color=plotting.INK["muted"], ms=6,
        label="mediana dos simulados")
ax.plot(r2["threshold_by_rate"], y, "s", color=plotting.CATEGORICAL[1], ms=7,
        label="threshold por taxa")
ax.plot(r2["threshold_auto"], y, "o", color=plotting.CATEGORICAL[0], ms=7,
        label="threshold automático")
for i in range(len(order)):
    ax.plot([r2["sim_score_median"].iloc[i], r2["threshold_auto"].iloc[i]], [i, i],
            color=plotting.INK["grid"], lw=1.5, zorder=1)
ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlabel("Score")
ax.set_title("(c) Onde o corte foi colocado", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (d) distribuições, amostra grande
ax = fig.add_subplot(gs[1, 0])
d = per_sample_scores["PB21_ML"]
bins = np.linspace(0, max(d["scores"].max(), d["sim"].max()), 60)
ax.hist(d["scores"], bins=bins, color=plotting.CATEGORICAL[0], alpha=0.85,
        label="células observadas", density=True)
ax.hist(d["sim"], bins=bins, color=plotting.CATEGORICAL[1], alpha=0.6,
        label="doublets simulados", density=True)
ax.axvline(d["thr_rate"], color=plotting.CATEGORICAL[1], lw=2, ls="--",
           label=f"por taxa = {d['thr_rate']:.3f}")
ax.axvline(d["thr_auto"], color=plotting.SEVERITY_COLORS["CRITICAL"], lw=2,
           label=f"automático = {d['thr_auto']:.3f}")
ax.set_xlabel("Doublet score"); ax.set_ylabel("Densidade")
ax.set_title("(d) PB21_ML — as distribuições separam;\n"
             "o corte automático ficou fora das duas", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (e) validação ortogonal
ax = fig.add_subplot(gs[1, 1])
o2 = ortho_df.set_index("sample").loc[order]
ax.barh(y, o2["razao_n_genes"], color=cols, height=0.7)
ax.axvline(1.0, color=plotting.INK["muted"], ls="-", lw=1.2)
ax.axvline(1.5, color=plotting.SEVERITY_COLORS["CRITICAL"], ls="--", lw=1.5)
ax.text(1.53, len(order) - 3.2, "esperado p/\ndoublet real\n(1,5–2×)", fontsize=8,
        color=plotting.SEVERITY_COLORS["CRITICAL"], va="top")
ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlim(0, 1.95)
ax.set_xlabel("genes detectados: top 5% de score / demais")
ax.set_title("(e) Scores altos têm mais RNA?", loc="left", fontsize=11)
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (f) síntese
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
txt = f"""SINTESE

celulas antes do Scrublet    {tot_before:>8,}
doublets removidos           {tot_removed:>8,}   ({tot_removed/tot_before:.2%})
amostras com zero remocoes   {n_zero:>8d} de {len(audit)}

esperado @ 6% (parametro)    {0.06*tot_before:>8,.0f}
esperado pela regra 10x      {audit['expected_n_10x'].sum():>8,.0f}

CAUSA RAIZ
threshold automatico / mediana
dos doublets simulados:
  amostras n>=3000           {big['thr_auto_over_sim_median'].median():>8.1f}x
  amostras n<3000            {small['thr_auto_over_sim_median'].median():>8.1f}x
-> o corte ficou alem da massa
   dos proprios simulados

RECUPERACAO DOS SIMULADOS (n>=3000)
  threshold automatico       {big['sim_detect_auto'].median():>8.1%}
  threshold por taxa         {big['sim_detect_by_rate'].median():>8.1%}

razao de genes detectados
(top 5% score / demais)      {ortho_df['razao_n_genes'].median():>8.2f}x
  esperado p/ doublet real      1,5-2x

VEREDITO
remocao insuficiente por falha do
threshold automatico, nao por falta
de sinal. Nas 4 amostras grandes ha
doublets recuperaveis; nas pequenas
a questao e irrelevante (n esperado
de 2 a 30 celulas)."""
ax.text(0, 1, txt, va="top", ha="left", fontsize=9, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("Auditoria de doublets — Scrublet por amostra, threshold automático",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "02A_auditoria_doublets",
                 description="Auditoria completa da detecção de doublets: removidos vs "
                             "esperados, detectabilidade dos doublets simulados, "
                             "comparação de thresholds e validação ortogonal por conteúdo de RNA.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 6. Interpretação
#
# A etapa acertou o essencial da **estrutura**: Scrublet rodou por amostra,
# sobre contagens, no momento certo do pipeline. Errou nos **parâmetros** e no
# critério de corte:
#
# 1. **A causa raiz é o threshold automático.** Nas amostras grandes ele foi
#    colocado a ~4× a mediana dos doublets simulados (em PB21_ML, 0,686 contra
#    0,243 — 2,8×; nas demais, mais longe ainda; painéis c e d). É um corte além de quase toda a massa dos
#    próprios simulados, e por isso apenas 2 células de 10.619 foram chamadas.
#    `threshold_minimum` do Scrublet pressupõe um histograma bimodal limpo; com
#    cauda longa, ele devolve um valor na cauda.
# 2. Com threshold calibrado pela taxa esperada, a recuperação nas 4 amostras
#    grandes sobe de ~0,6% para ~20–43% dos simulados. **O sinal existe.** A
#    detecção era possível e não foi feita.
# 3. `expected_doublet_rate=0.06` fixo é incorreto para amostras que variam 120×
#    em número de células (0,07% a 8,5% pela regra do 10x), mas esse parâmetro
#    só calibra a simulação — o efeito é secundário frente ao threshold.
# 4. Consequência: 0,11% removidos, com 4 amostras intocadas.
#
# A validação ortogonal (painel e) situa a magnitude do problema: as células no
# top 5% de score têm **1,24× mais genes detectados** (mediana entre amostras;
# Spearman score × n_genes = 0,35). É sinal real e positivo, porém abaixo do
# 1,5–2× esperado para doublets verdadeiros. A leitura compatível com todos os
# painéis é que o score alto marca **uma mistura** de doublets reais e de
# singlets de alta profundidade — plausivelmente linfoblastos ativados, que são
# justamente as células de interesse na condição estimulada.
#
# É por isso que a correção **não** é remover cegamente ~1.500 células por
# quantil: o corte cairia desproporcionalmente sobre a condição estimulada,
# trocando um viés por outro correlacionado com a variável experimental.
#
# ## 7. Limitações
#
# * A entrada real do Scrublet não existe mais; a reexecução usa `data/new`
#   (pós-remoção de 38 células). Para 13 das 14 amostras a diferença é ≤ 5
#   células. Para `HNP44_NS` (11 de 88 removidas) a reexecução não é comparável.
# * A fração homotípica formal (`Σ pᵢ²` = 11,8%) supõe que os 11 subtipos são
#   tipos celulares distintos, o que não é o caso. É um piso frouxo e entra no
#   relatório apenas como contexto.
# * A regra "0,8% por 1.000 células" é a aproximação do fabricante e supõe
#   carregamento padrão; não há registro do número de células carregadas.
# * A recuperação de 20–43% nas amostras grandes é medida sobre doublets
#   *simulados*, que são heterotípicos por construção. A recuperação sobre
#   doublets reais é necessariamente menor, porque parte deles é homotípica.
# * scDblFinder (classificador treinado, geralmente superior ao Scrublet) não
#   foi testado: exigiria o ambiente R, e o encaminhamento não mudaria — a
#   decisão de não remover cegamente vem do painel (e), não do algoritmo.
#
# ## 8. Conclusão
#
# **Remoção insuficiente por falha do threshold automático — não por falta de
# sinal.** O objeto principal contém uma estimativa de ~1.500 doublets não
# removidos (4,4% das células), concentrados nas 4 amostras grandes.
#
# Não reexecutamos a remoção sobre o objeto principal. A razão não é
# conservadorismo: remover células agora invalidaria o embedding Harmony, o
# grafo de vizinhança, o UMAP e os 9 níveis de clustering já presentes no
# objeto — ou seja, exigiria reconstruir todo o pipeline a jusante, incluindo a
# anotação manual que este projeto está justamente auditando. Esse custo só se
# justifica se a contaminação mudar alguma conclusão.
#
# O encaminhamento, então, é **medir se ela muda**:
#
# 1. as células acima do threshold calibrado ficam marcadas e versionadas
#    (`high_doublet_score_flags`);
# 2. em 03B/03C, cada estado de coexpressão é reavaliado excluindo essas
#    células — se um estado "misto" desaparece, ele é artefato de doublet e a
#    conclusão muda;
# 3. se e somente se a sensibilidade mostrar impacto, o pipeline é reconstruído
#    a partir da remoção corrigida, em objeto novo e com comparação lado a lado.
#
# Duas correções ficam registradas para o caso de a etapa ser reexecutada:
# `expected_doublet_rate` por amostra, threshold explícito via
# `scrub.call_doublets(threshold=...)`, e a correção do laço de escrita da
# célula 036 (`adatas_clean`, não `adata_clean`).

# %% [markdown]
# ## Versionamento da etapa

# %%
flag_rows = []
for sample, d in per_sample_scores.items():
    flag_rows.append(pd.DataFrame({
        "sample": sample,
        "doublet_score_rerun": d["scores"],
        # critério calibrado pela taxa esperada do 10x para aquela amostra
        "doublet_flag_by_rate": d["scores"] > d["thr_rate"],
        # critério fixo, para comparação de sensibilidade
        "doublet_top5pct": d["scores"] >= np.quantile(d["scores"], 0.95),
    }, index=versioning.cell_key([sample] * len(d["scores"]), d["obs_names"])))
flags = pd.concat(flag_rows)

print(f"marcadas por threshold calibrado : "
      f"{int(flags['doublet_flag_by_rate'].sum()):,} "
      f"({flags['doublet_flag_by_rate'].mean():.2%})")
print(f"marcadas pelo top 5% por amostra : "
      f"{int(flags['doublet_top5pct'].sum()):,}")
print(f"chaves duplicadas: {int(flags.index.duplicated().sum())}")

# %% [markdown]
# ### Verificação da chave de junção
#
# Os h5ad por amostra e o objeto principal não compartilham índice utilizável:
# barcodes se repetem entre bibliotecas, e 147 células foram renomeadas por
# `obs_names_make_unique` durante a concatenação. A chave `library_id|barcode`
# resolve os dois casos. Aqui confirmamos que ela cobre o objeto principal.

# %%
main_keys = versioning.cell_key(adata_main.obs["library_id"], adata_main.obs_names)
cobertura = pd.Index(main_keys).isin(flags.index)

print(f"células do objeto principal        : {len(main_keys):,}")
print(f"chaves únicas no objeto principal  : {pd.Index(main_keys).nunique():,}")
print(f"cobertas pela tabela de doublets   : {int(cobertura.sum()):,} "
      f"({cobertura.mean():.2%})")
print(f"NÃO cobertas                       : {int((~cobertura).sum()):,}")

assert pd.Index(main_keys).nunique() == len(main_keys), \
    "a chave library_id|barcode não é única no objeto principal"

flagged_main = flags.loc[main_keys[cobertura], "doublet_flag_by_rate"]
print(f"\ncélulas do objeto principal marcadas como doublet: "
      f"{int(flagged_main.sum()):,} ({flagged_main.mean():.2%})")

versioning.save_table(
    audit, STAGE, "doublet_removal_table",
    description="Tabela da seção 9: por amostra, células antes, doublets removidos, "
                "fração, células depois, e taxa esperada pela regra do 10x.",
    source=SOURCE,
    inputs=[str(config.PER_SAMPLE_DIRS['postdoublet'])],
    params={"metodo_original": "Scrublet threshold automático",
            "expected_doublet_rate_original": 0.06})

versioning.save_table(
    rerun_df, STAGE, "scrublet_rerun_diagnostics",
    description="Reexecução do Scrublet com taxa esperada por amostra: thresholds "
                "automático vs por quantil, distância do threshold à mediana dos "
                "doublets simulados, e recuperação sob os dois critérios.",
    source=SOURCE,
    params={"random_state": RANDOM_STATE, "rate_rule": "10x 0.8% por 1000 células"})

versioning.save_table(
    ortho_df, STAGE, "orthogonal_validation",
    description="Validação ortogonal: correlação entre doublet score e conteúdo de "
                "RNA (genes, UMIs).",
    source=SOURCE)

versioning.save_table(
    inspect_df, STAGE, "destroyed_input_files",
    description="Evidência da destruição de data/filtered_h5ad: shape e sample_id "
                "real de cada arquivo.",
    source=SOURCE)

versioning.save_table(
    flags, STAGE, "high_doublet_score_flags",
    description="Marcação de doublets por célula (indexada por obs_names): score "
                "recalculado, flag por threshold calibrado pela taxa do 10x e flag "
                "pelo top 5% por amostra. Para análise de sensibilidade em 03B/03C, "
                "NÃO para remoção do objeto principal.",
    source=SOURCE,
    params={"criterio_principal": "score > quantil(1 - taxa_esperada_10x) por amostra",
            "criterio_alternativo": "top 5% por amostra"})

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas da auditoria de doublets classificados por severidade.",
    source=SOURCE)

print()
print(log.summary().to_string())
log.show()
