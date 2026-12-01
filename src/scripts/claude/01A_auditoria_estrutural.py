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
# # 01A — Auditoria estrutural do objeto AnnData
#
# ## Objetivo
#
# Determinar **exatamente o que existe** dentro do objeto principal antes de
# qualquer análise: quais matrizes, qual delas é contagem e qual é expressão
# normalizada, quais representações integradas existem, e o que cada coluna de
# `obs` significa. Nenhum nome de coluna é suposto — todos são descobertos.
#
# Esta é a etapa que a seção 8 do briefing exige. Ela **não** audita o
# pré-processamento inicial (seções 2 e 38): apenas inventaria o resultado.
#
# ## Pergunta biológica
#
# Nenhuma, diretamente. Esta é a pergunta que vem antes de qualquer pergunta
# biológica: *o dado que tenho em mãos suporta as análises que pretendo fazer?*
# Concretamente — existe matriz de contagem para pseudobulk? A representação
# integrada está sendo confundida com expressão gênica? A anotação existente é
# íntegra?
#
# ## Dados utilizados
#
# `data/adata_harmony_subset_T_no8_.h5ad` — objeto principal declarado na seção 1
# do briefing. Aberto em modo `backed` (somente leitura). **Nunca é sobrescrito.**
#
# ## Metodologia
#
# 1. Inventário de `X`, `layers`, `obsm`, `varm`, `obsp`, `uns`, `raw`.
# 2. Caracterização numérica de cada matriz (esparsidade, faixa, integralidade)
#    lendo blocos direto do HDF5 — sem carregar 2 GB na RAM.
# 3. Dicionário de metadados de `obs` (tipo, significado, níveis, ausentes,
#    exemplos).
# 4. Bateria de validadores estruturais (`functions.validation`).
#
# ## Decisões importantes
#
# * O objeto é aberto **backed**: leitura sem cópia. Toda escrita vai para
#   `data/claude/` (NVMe), nunca para `data/`.
# * A distinção entre *representação integrada* e *matriz de expressão*
#   (seção 33) é decidida aqui e vale para todos os notebooks seguintes.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import h5py
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt

from functions import config, plotting, validation, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 90)

STAGE = "01_structural_audit"
SOURCE = "01A_auditoria_estrutural.ipynb"
log = IssueLog()

print("Objeto principal:", config.ADATA_MAIN)
print("Tamanho em disco: %.2f GB" % (config.ADATA_MAIN.stat().st_size / 1e9))
print("Saída versionada :", config.DATA_OUT / STAGE)

# %% [markdown]
# ## 1. Inventário do objeto
#
# Aberto em modo `backed="r"`: `obs`, `var`, `obsm` e `uns` vêm para a memória;
# as matrizes ficam em disco.

# %%
adata = ad.read_h5ad(config.ADATA_MAIN, backed="r")

print(f"células (n_obs) : {adata.n_obs:,}")
print(f"genes  (n_vars) : {adata.n_vars:,}")
print(f"layers          : {list(adata.layers.keys())}")
print(f"obsm            : {list(adata.obsm.keys())}")
print(f"varm            : {list(adata.varm.keys())}")
print(f"obsp            : {list(adata.obsp.keys())}")
print(f"raw             : {adata.raw}")
print(f"obs columns     : {adata.obs.shape[1]}")
print(f"var columns     : {adata.var.shape[1]}")

# %% [markdown]
# ### 1.1 Caracterização das matrizes
#
# A pergunta que importa: **qual matriz é contagem e qual é expressão
# normalizada?** Ler os valores decide isso; o nome da layer não é prova.

# %%
def characterize_matrix(h5path, key, n_sample=5_000_000):
    """Lê um bloco de `data` do HDF5 e caracteriza a matriz sem carregá-la."""
    with h5py.File(h5path, "r") as f:
        grp = f[key]
        data = grp["data"]
        shape = tuple(grp.attrs["shape"]) if "shape" in grp.attrs else None
        chunk = data[: min(n_sample, data.shape[0])]
        return {
            "matriz": key,
            "shape": shape,
            "nnz": int(data.shape[0]),
            "densidade": data.shape[0] / (shape[0] * shape[1]) if shape else np.nan,
            "min": float(chunk.min()),
            "max": float(chunk.max()),
            "media": float(chunk.mean()),
            "n_negativos": int((chunk < 0).sum()),
            "inteiros": bool(np.allclose(chunk, np.round(chunk))),
            "dtype": str(data.dtype),
        }

mat_info = pd.DataFrame([
    characterize_matrix(config.ADATA_MAIN, k)
    for k in ["X", "layers/counts", "layers/log"]
])
mat_info

# %% [markdown]
# ### 1.2 `X` e `layers['log']` são a mesma matriz?
#
# As estatísticas acima são idênticas. Comparação byte a byte dos blocos de
# dados resolve se é duplicação real.

# %%
with h5py.File(config.ADATA_MAIN, "r") as f:
    x_data = f["X/data"][:2_000_000]
    log_data = f["layers/log/data"][:2_000_000]
    x_idx = f["X/indices"][:2_000_000]
    log_idx = f["layers/log/indices"][:2_000_000]

identical = bool(np.array_equal(x_data, log_data) and np.array_equal(x_idx, log_idx))
print(f"X == layers['log'] (primeiros 2M valores não-zero): {identical}")

if identical:
    log.add(Issue(
        problem="X e layers['log'] são cópias idênticas da mesma matriz lognorm",
        location="adata.X / adata.layers['log']",
        severity="INFO",
        impact="~660 MB duplicados em disco. Não afeta resultado, mas cria "
               "ambiguidade: código que usa X e código que usa layer='log' "
               "produzem o mesmo número, o que mascara erros de seleção de matriz.",
        correction="documentar a equivalência; usar sempre layer='log' de forma "
                   "explícita nas análises novas.",
        validation="comparação byte a byte de data/indices.",
    ))

# %% [markdown]
# ### 1.3 Veredito sobre as representações (seção 33)
#
# A regra obrigatória do briefing: **representação integrada não é matriz de
# expressão**. Fixamos aqui o uso legítimo de cada objeto, e todos os notebooks
# seguintes respeitam esta tabela.

# %%
rep_rows = []
for k, (conteudo, uso) in config.REPRESENTATIONS.items():
    rep_rows.append({"representação": k, "conteúdo": conteudo, "uso legítimo": uso})
representations = pd.DataFrame(rep_rows)

# dimensionalidade real das representações
for k in adata.obsm:
    representations.loc[
        representations["representação"] == f"obsm['{k}']", "shape"
    ] = str(adata.obsm[k].shape)

representations

# %% [markdown]
# ## 2. Dicionário de metadados (`obs`)
#
# A tabela pedida na seção 8: `field`, `type`, `meaning`, `number_of_levels`,
# `missing_values`, `example_values`.

# %%
MEANINGS = {
    "library_id": "biblioteca 10x (paciente + condição de estímulo) — 14 níveis",
    "classificacao": "classificação clínica ORIGINAL (ver alerta abaixo)",
    "controles": "binário controle vs estudo",
    "estimulo": "estimulado (ML) vs não estimulado (NS)",
    "leiden": "clustering leiden de uma execução anterior, resolução não registrada",
    "leiden_final": "clustering leiden 'final' de origem não rastreada nos notebooks",
    "Celltypes": "anotação manual por cluster (mapeada de leiden_0_7)",
    "BroadCelltypes": "agrupamento amplo de Celltypes",
    "cell_type_lvl1": "CellTypist Immune_All_High + majority voting",
    "cell_type_lvl2": "CellTypist Immune_All_Low + majority voting",
    "heart": "CellTypist Healthy_Adult_Heart — modelo inadequado para PBMC",
    "modular_state": "estado modular dominante por cluster (Masopust 2025)",
    "doublet_score": "score Scrublet, calculado por amostra antes do merge",
    "predicted_doublet": "chamada de doublet do Scrublet (threshold automático)",
    "mt_outlier": "flag pct_counts_mt > 8 (criada no preprocessing)",
}

rows = []
for col in adata.obs.columns:
    s = adata.obs[col]
    if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
        levels, examples = s.nunique(), list(pd.Series(s.unique()).astype(str)[:4])
    elif s.dtype == bool:
        levels, examples = 2, [str(bool(v)) for v in s.unique()[:2]]
    else:
        levels = np.nan
        q = s.quantile([0, 0.5, 1]).round(3).tolist()
        examples = [f"min={q[0]}", f"med={q[1]}", f"max={q[2]}"]

    if col.startswith("score_"):
        meaning = "score de assinatura (etapa anterior); origem auditada em 03B"
    elif col.startswith("leiden_0_"):
        meaning = f"clustering leiden, resolução {col.replace('leiden_0_', '0.')}"
    else:
        meaning = MEANINGS.get(col, "métrica de QC calculada por scanpy")

    rows.append({
        "field": col,
        "type": str(s.dtype),
        "meaning": meaning,
        "number_of_levels": levels,
        "missing_values": int(s.isna().sum()),
        "example_values": ", ".join(examples),
    })

metadata_dict = pd.DataFrame(rows)
print(f"{len(metadata_dict)} colunas em obs "
      f"({(metadata_dict['field'].str.startswith('score_')).sum()} são scores de assinatura)")
metadata_dict[~metadata_dict["field"].str.startswith("score_")]

# %% [markdown]
# ## 3. Colunas de desenho experimental
#
# Aqui aparece o primeiro problema sério.

# %%
for col in ["library_id", "classificacao", "controles", "estimulo"]:
    print(f"\n### {col}")
    print(adata.obs[col].value_counts().to_string())

# %%
design_orig = pd.crosstab(adata.obs["library_id"], adata.obs["classificacao"])
design_orig[design_orig.sum(axis=1) > 0]

# %% [markdown]
# **HNP44 está rotulado como `MB`.**
#
# `HNP` = hanseníase neural pura, que a seção 24 do briefing lista como um
# **quarto grupo clínico**, distinto de multibacilar. A regra que gerou a coluna
# está em `processing.ipynb`, célula 037:
#
# ```python
# adata.obs["classificacao"] = [
#     "PB" if i.startswith("PB")
#     else "controle" if i.startswith("CTH")
#     else "MB"          # <- qualquer prefixo desconhecido cai aqui
#     for i in adata.obs["library_id"]
# ]
# ```
#
# O `else` final absorve HNP44. Isso não é um caso de rótulo trocado sem
# consequência: ele **funde o grupo neural puro dentro do multibacilar**, e é
# justamente entre esses grupos que a comparação clínica interessa.

# %%
log.add(Issue(
    problem="HNP44 (hanseníase neural pura) rotulado como 'MB' em obs['classificacao']",
    location="processing.ipynb célula 037 → obs['classificacao']",
    severity="CRITICAL",
    impact="funde o grupo neural puro (NP) dentro do multibacilar. Toda comparação "
           "que use 'classificacao' compara MB+NP contra os demais, e o grupo NP "
           "desaparece da análise. Afeta composição, DE, vias e qualquer figura "
           "estratificada por grupo clínico.",
    correction="derivar obs['classification'] a partir do paciente, com mapa "
               "explícito paciente→classe (functions/config.PATIENT_CLASSIFICATION), "
               "sem regra 'else'. A coluna original é preservada.",
    validation="crosstab library_id × classification antes/depois.",
))

# %% [markdown]
# ## 4. Anotação existente

# %%
for col in ["Celltypes", "BroadCelltypes", "cell_type_lvl1", "cell_type_lvl2",
            "modular_state", "heart"]:
    vc = adata.obs[col].value_counts()
    print(f"\n### {col}  ({vc.shape[0]} níveis)")
    print(vc.to_string())

# %% [markdown]
# Dois problemas visíveis de imediato:
#
# 1. **`modular_state` tem um único nível (`TSM`) para as 34.660 células.** A
#    anotação modular — o produto central do notebook `classificaModular` — está
#    degenerada. Não classifica nada.
# 2. **29 células rotuladas `Naive B cells`** por CellTypist e `B` pelo modelo
#    cardíaco, dentro de um objeto que deveria conter apenas T CD4⁺ ordenadas.

# %%
log.extend(validation.validate_annotation(
    adata, annotation_col="modular_state", cluster_col="leiden_0_7"))

b_cells = adata.obs["cell_type_lvl2"].astype(str).str.contains("B cells")
print(f"células B remanescentes: {int(b_cells.sum())}")
print(pd.crosstab(adata.obs.loc[b_cells, "leiden_0_7"],
                  adata.obs.loc[b_cells, "cell_type_lvl2"]))

log.add(Issue(
    problem=f"{int(b_cells.sum())} células anotadas como B (CellTypist) permanecem "
            f"no objeto de células T",
    location="adata.obs['cell_type_lvl2'] / cluster leiden_0_7='16'",
    severity="MINOR",
    impact="formam um cluster próprio em leiden_0_7 (29 células) que recebeu o "
           "rótulo 'TFR' no mapa de anotação. Um cluster de células B anotado "
           "como T regulatória folicular é um erro de rótulo, ainda que sobre "
           "0,08% das células.",
    correction="marcar como contaminação e excluir das análises de subtipo T; "
               "não remover do objeto sem registrar.",
    validation="cruzamento cell_type_lvl2 × leiden_0_7 × Celltypes.",
))

# %% [markdown]
# ## 5. Genes: tradução símbolo ↔ Ensembl incompleta

# %%
var = adata.var
is_ensg = pd.Index(adata.var_names).str.startswith("ENSG")
symbol_equals_index = (var["gene_symbol"].astype(str).values == np.asarray(adata.var_names)).mean()

print(f"var_names ainda em Ensembl ID : {int(is_ensg.sum()):,} de {adata.n_vars:,} "
      f"({is_ensg.mean():.1%})")
print(f"gene_symbol idêntico ao índice: {symbol_equals_index:.1%}")
print(f"genes MT- restantes  : {int(var['mt'].sum())}")
print(f"genes RPS restantes  : {int(var['rps'].sum())}")
print(f"genes RPL restantes  : {int(var['rpl'].sum())}")
print(f"highly_variable      : {int(var['highly_variable'].sum())}")

log.add(Issue(
    problem=f"{int(is_ensg.sum())} genes ({is_ensg.mean():.1%}) permanecem como "
            f"Ensembl ID em var_names; a coluna gene_symbol é idêntica ao índice",
    location="adata.var_names / adata.var['gene_symbol']",
    severity="MAJOR",
    impact="assinaturas e conjuntos de vias são definidos por símbolo. Qualquer "
           "gene cujo símbolo não foi traduzido é invisível para score de "
           "assinatura e para ORA — some silenciosamente, sem erro. Também "
           "contamina o universo da ORA se ele for definido pelos var_names.",
    correction="mapear ENSG→símbolo com uma referência versionada e reportar a "
               "taxa de recuperação; definir o universo da ORA apenas sobre "
               "genes com símbolo válido e detectados.",
    validation="contagem de genes de assinatura recuperados antes/depois.",
))

# %% [markdown]
# Remoção de MT/RPS/RPL já aplicada (0 restantes) — decisão tomada em
# `classificaModular_updated.ipynb` célula 014, **antes** da normalização da
# layer `log` (célula 017). Isso é defensável (retira a dominância ribossomal do
# tamanho de biblioteca), mas precisa ser declarado: os valores de `log` não são
# comparáveis com um objeto normalizado antes da remoção.

# %%
log.add(Issue(
    problem="normalize_total foi aplicado depois da remoção de genes MT/RPS/RPL",
    location="classificaModular_updated.ipynb células 014 → 017",
    severity="INFO",
    impact="o tamanho de biblioteca usado na normalização exclui ribossomais e "
           "mitocondriais. É uma escolha defensável, mas torna os valores de "
           "layers['log'] não comparáveis com objetos normalizados antes da "
           "remoção.",
    correction="nenhuma; documentar a ordem das operações.",
    validation="leitura do notebook original.",
))

# %% [markdown]
# ## 6. Vestígios de execução em `uns`

# %%
tmp_keys = sorted(k for k in adata.uns if k.startswith("_tmp_"))
print(f"chaves _tmp_ em uns: {len(tmp_keys)}")
print(tmp_keys[:12], "...")

seeds = sorted({k.split("_")[-1] for k in tmp_keys})
res = sorted({k.split("_")[-2] for k in tmp_keys})
print(f"\nresoluções: {res}")
print(f"sementes  : {seeds}")

# %% [markdown]
# Essas chaves indicam que **uma análise de estabilidade de clustering com
# múltiplas sementes por resolução já foi executada** — mas ela não aparece em
# nenhum dos notebooks versionados (`processing`, `classificaModular*`,
# `clustertree`, `benchmark`). Os rótulos resultantes não foram preservados,
# apenas os `params`.

# %%
log.add(Issue(
    problem=f"{len(tmp_keys)} entradas '_tmp_<res>_<seed>' em uns evidenciam uma "
            f"análise de estabilidade de clustering (resoluções {res}, sementes "
            f"{seeds}) que não existe em nenhum notebook do projeto",
    location="adata.uns",
    severity="MAJOR",
    impact="uma etapa que influenciou a escolha da resolução não é reproduzível "
           "nem auditável a partir do código versionado. Os rótulos por semente "
           "foram descartados; só sobraram os parâmetros.",
    correction="reexecutar a análise de estabilidade de forma versionada "
               "(notebook 03A) e comparar com a escolha atual.",
    validation="inspeção de uns; busca por 'seed'/'random_state' nos notebooks.",
))

# %% [markdown]
# ## 7. Bateria de validadores

# %%
log.extend(validation.validate_adata(
    adata, roles={"sample": "library_id", "stimulation": "estimulo",
                  "cluster": "leiden_0_7", "annotation": "Celltypes"},
    counts_layer="counts", lognorm_layer="log"))

log.extend(validation.validate_sample_balance(adata, sample_col="library_id",
                                              min_cells=200))
log.extend(validation.validate_doublets(adata, sample_col="library_id"))

log.summary()

# %% [markdown]
# ## 8. Visualizações

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# (a) células por biblioteca, colorido por classificação CORRIGIDA
counts = adata.obs["library_id"].value_counts().sort_values()
patient = pd.Series(counts.index).str.rsplit("_", n=1).str[0]
klass = patient.map(config.PATIENT_CLASSIFICATION).values
colors = [plotting.CLASSIFICATION_COLORS[k] for k in klass]

axes[0].barh(range(len(counts)), counts.values, color=colors, height=0.75)
axes[0].set_yticks(range(len(counts)))
axes[0].set_yticklabels(counts.index, fontsize=8)
axes[0].set_xlabel("Células")
axes[0].set_title("(a) Células por biblioteca", loc="left")
axes[0].grid(axis="x", color=plotting.INK["grid"], lw=0.7)
axes[0].grid(axis="y", visible=False)
handles = [plt.Line2D([0], [0], marker="s", ls="", markersize=8,
                      color=plotting.CLASSIFICATION_COLORS[k], label=k)
           for k in config.CLASSIFICATION_ORDER]
axes[0].legend(handles=handles, title="Classificação corrigida",
               fontsize=8, title_fontsize=8, loc="lower right")

# (b) tamanho dos clusters por resolução
res_cols = [f"leiden_0_{i}" for i in range(1, 10)]
n_clusters = [adata.obs[c].nunique() for c in res_cols]
axes[1].plot([float(c.replace("leiden_0_", "0.")) for c in res_cols], n_clusters,
             marker="o", color=plotting.CATEGORICAL[0])
axes[1].axvline(0.7, color=plotting.SEVERITY_COLORS["CRITICAL"], ls="--", lw=1.5)
axes[1].text(0.705, min(n_clusters) + 1, " resolução usada\n na anotação",
             fontsize=8, color=plotting.SEVERITY_COLORS["CRITICAL"])
axes[1].set_xlabel("Resolução Leiden")
axes[1].set_ylabel("Nº de clusters")
axes[1].set_title("(b) Clusters por resolução", loc="left")

# (c) score de doublet por biblioteca
order = adata.obs.groupby("library_id", observed=True)["doublet_score"].median().sort_values().index
data = [adata.obs.loc[adata.obs["library_id"] == s, "doublet_score"].values for s in order]
bp = axes[2].boxplot(data, vert=False, showfliers=False, patch_artist=True,
                     widths=0.65)
for patch, s in zip(bp["boxes"], order):
    p = str(s).rsplit("_", 1)[0]
    patch.set_facecolor(plotting.CLASSIFICATION_COLORS[config.PATIENT_CLASSIFICATION[p]])
    patch.set_edgecolor(plotting.INK["surface"])
for med in bp["medians"]:
    med.set_color(plotting.INK["primary"])
axes[2].set_yticklabels(order, fontsize=8)
axes[2].set_xlabel("Scrublet doublet score (residual)")
axes[2].set_title("(c) Score de doublet por biblioteca", loc="left")
axes[2].grid(axis="x", color=plotting.INK["grid"], lw=0.7)
axes[2].grid(axis="y", visible=False)

fig.suptitle("Auditoria estrutural — objeto adata_harmony_subset_T_no8_.h5ad",
             fontsize=13, fontweight="bold", x=0.01, ha="left")
fig.tight_layout()
plotting.savefig(fig, STAGE, "01A_panorama_objeto",
                 description="Panorama do objeto: células por biblioteca, "
                             "clusters por resolução, scores de doublet residuais.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 9. Interpretação
#
# O objeto está **estruturalmente saudável para expressão**: existe matriz de
# contagens inteiras (`layers['counts']`), existe expressão lognorm
# (`X` = `layers['log']`), e a representação integrada (`X_emb_harmony`) está
# separada delas. A regra da seção 33 pode ser cumprida — não há risco de usar
# embedding como expressão por falta de alternativa.
#
# Os problemas estão nos **metadados e na anotação**, não nas matrizes:
#
# * O grupo neural puro não existe como categoria (CRITICAL). Isso precisa ser
#   corrigido antes de qualquer análise por grupo.
# * A anotação modular está degenerada — um único estado para todas as células
#   (CRITICAL).
# * A tradução de símbolos de genes está 13% incompleta (MAJOR), o que corrói
#   silenciosamente scores de assinatura e ORA.
# * Uma análise de estabilidade de clustering influenciou o pipeline mas não é
#   reproduzível (MAJOR).
#
# ## 10. Limitações desta etapa
#
# * A inspeção é estrutural. Que `layers['counts']` contenha inteiros não prova
#   que sejam as contagens **corretas** para estas células — isso depende da
#   cadeia a montante, auditada em 02A/02B.
# * O pré-processamento inicial não foi auditado, por decisão do briefing
#   (seções 2 e 38). A flag `mt_outlier` sugere um filtro que merece verificação
#   pontual em 02B, mas não uma reexecução.
# * A caracterização das matrizes usa os primeiros 5 milhões de valores
#   não-zero, não a matriz inteira.
#
# ## 11. Conclusão
#
# O objeto serve como ponto de partida. Duas correções são pré-requisito para
# tudo que vem depois: **(i)** derivar a classificação clínica correta a partir
# do paciente e **(ii)** tratar a anotação modular como não existente e
# reconstruí-la. Ambas são feitas sem tocar no arquivo original.

# %% [markdown]
# ## Versionamento da etapa

# %%
versioning.save_table(
    metadata_dict, STAGE, "metadata_dictionary",
    description="Dicionário de metadados de obs (seção 8): field, type, meaning, "
                "number_of_levels, missing_values, example_values.",
    source=SOURCE, inputs=[str(config.ADATA_MAIN)])

versioning.save_table(
    mat_info, STAGE, "matrix_characterization",
    description="Caracterização numérica de X e das layers: esparsidade, faixa, "
                "integralidade — base do veredito da seção 33.",
    source=SOURCE, inputs=[str(config.ADATA_MAIN)])

versioning.save_table(
    representations, STAGE, "representations_usage",
    description="Uso legítimo de cada representação (seção 33): counts, lognorm, "
                "PCA, embedding Harmony, UMAP, grafo.",
    source=SOURCE)

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas encontrados na auditoria estrutural, classificados por "
                "severidade (seção 37).",
    source=SOURCE)

print(log.summary().to_string())
print()
log.show()

# %%
versioning.describe_stage(STAGE)[["name", "kind", "shape", "bytes", "description"]]
