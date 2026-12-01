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
# # 02B — Auditoria do processamento pós-doublet
#
# ## Objetivo
#
# Auditar a cadeia HVG → normalização → scaling → PCA → integração → grafo →
# UMAP → clustering (seções 10 e 11). Verificar se as etapas estão na ordem
# correta, se a **matriz correta foi usada** em cada uma, e se há conflito entre
# os pipelines de notebooks diferentes.
#
# ## Pergunta biológica
#
# O clustering é a espinha dorsal deste projeto: dele saem os 17 clusters de
# `leiden_0_7` e, deles, toda a anotação de subtipos CD4⁺. Se o espaço em que os
# clusters foram formados codifica profundidade de sequenciamento em vez de
# programa transcricional, os "subtipos" são partições de qualidade técnica, não
# de biologia. A pergunta é: **os clusters separam células por estado imunológico
# ou por quantas moléculas foram capturadas?**
#
# ## Dados utilizados
#
# * `data/adata_harmony.h5ad` — saída de `processing.ipynb`, onde a integração
#   foi feita.
# * `data/adata_harmony_subset_T_no8_.h5ad` — objeto principal.
#
# ## Metodologia
#
# 1. Reconstruir o pipeline a partir de `processing.ipynb` células 053–061.
# 2. Testar cada suspeita em isolado, com dado sintético, antes de acusar.
# 3. Confirmar no dado real por assinatura estatística.
# 4. Reconstruir a cadeia corrigida em objeto novo e comparar clusterings.
#
# ## Decisões importantes
#
# * Toda suspeita é testada com um caso mínimo reprodutível antes de virar um
#   problema registrado. Uma delas não se confirmou e está documentada como
#   **não-problema**, para não gerar retrabalho.
# * A reconstrução corrigida **não** sobrescreve o objeto principal: gera
#   embedding e clusterings novos, versionados como artefatos leves.
# * A normalização usada é a que já existe em `layers['log']` — ela está
#   correta, e refazê-la sairia do escopo autorizado.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/scripts/claude")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from functions import config, plotting, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
sc.settings.verbosity = 1

STAGE = "02_processing_audit"
SOURCE = "02B_auditoria_processamento.ipynb"
log = IssueLog()
RS = config.RANDOM_STATE

# %% [markdown]
# ## 1. O pipeline original
#
# De `processing.ipynb`, célula 054 (`OptimalClustering`) e 057 (`run_harmony`):
#
# ```python
# LAYER_CONFIGS = {
#     "counts":  {"normalize": "pearson", "hvg_flavor": "pearson_residuals"},
#     "pearson": {"normalize": None,      "hvg_flavor": "pearson_residuals"},
#     "lognorm": {"normalize": "lognorm", "hvg_flavor": "seurat"},
# }
#
# # dentro de process(), com layer="counts":
# sc.pp.highly_variable_genes(adata, n_top_genes=nfeatures,
#                             layer="counts", flavor="seurat_v3",
#                             batch_key="library_id")
# adata = adata[:, adata.var["highly_variable"]].copy()
# sc.experimental.pp.normalize_pearson_residuals(adata, layer="counts")
# sc.tl.pca(adata, n_comps=50, random_state=RANDOM_STATE)
# best_npcs = OptimalClustering.choose_npcs_by_variance(...)
# sc.pp.neighbors(adata, n_pcs=best_npcs, random_state=RANDOM_STATE)
# ```
#
# e a chamada final, célula 055:
#
# ```python
# bdata.raw = bdata
# bdata = OptimalClustering.process(bdata, do_score=False, nfeatures=2000)
# ```
#
# `layer` fica no padrão `"counts"`, portanto o ramo executado é
# `normalize="pearson"`.
#
# Três pontos merecem verificação, e nenhum deles é acusado antes de ser testado:
#
# 1. onde `normalize_pearson_residuals(adata, layer="counts")` grava o resultado;
# 2. se `ho.Z_corr` precisa de transposição;
# 3. se `choose_npcs_by_variance` de fato escolhe algo.

# %% [markdown]
# ## 2. Suspeita 1 — a normalização escreve em `X` ou na layer?
#
# Caso mínimo reprodutível: um AnnData onde `X` e `layers['counts']` começam
# idênticos, para ver qual dos dois muda.

# %%
rng = np.random.default_rng(0)
Xtest = sp.csr_matrix(rng.poisson(2, size=(80, 50)).astype(np.float32))
t = ad.AnnData(X=Xtest.copy())
t.layers["counts"] = Xtest.copy()

X_antes = t.X.toarray().copy()
L_antes = t.layers["counts"].toarray().copy()

sc.experimental.pp.normalize_pearson_residuals(t, layer="counts")

def _dense(M):
    return M.toarray() if sp.issparse(M) else np.asarray(M)

x_mudou = not np.allclose(_dense(t.X), X_antes)
l_mudou = not np.allclose(_dense(t.layers["counts"]), L_antes)

print(f"adata.X mudou?              {x_mudou}")
print(f"adata.layers['counts'] mudou? {l_mudou}")
print()
print(f"X continua com inteiros?    {np.allclose(_dense(t.X), np.round(_dense(t.X)))}")
print(f"layer virou resíduo (tem valores negativos)? "
      f"{(_dense(t.layers['counts']) < 0).any()}")

# %% [markdown]
# **Confirmado.** `normalize_pearson_residuals(adata, layer=...)` lê a layer e
# grava o resultado **de volta na mesma layer**. `adata.X` fica intacto.
#
# Consequência no pipeline original: a linha seguinte é
# `sc.tl.pca(adata, n_comps=50)`, que usa `adata.X` por padrão. E `adata.X`,
# nesse ponto, é o que foi posto em `bdata.X = bdata.layers["counts"].copy()`
# na célula 053 — **contagens cruas, sem normalização e sem log**.
#
# O segundo efeito é colateral e igualmente grave: a layer `counts` do objeto
# passa a conter resíduos de Pearson, não mais contagens.

# %% [markdown]
# ## 3. Confirmação no dado real
#
# PCA sobre contagens cruas tem assinatura reconhecível: os primeiros
# componentes rastreiam o tamanho da biblioteca, porque a variância de uma
# contagem cresce com a média. Em dado corretamente normalizado, só o PC1
# costuma reter alguma correlação com complexidade celular; PC2 e PC3 devem
# cair para perto de zero.

# %%
def library_size_signature(path, label, n_pc=5):
    a = ad.read_h5ad(path, backed="r")
    tc = a.obs["total_counts"].values.astype(float)
    ng = a.obs["n_genes_by_counts"].values.astype(float)
    rows = []
    for rep in ["X_pca", "X_emb_harmony"]:
        if rep not in a.obsm:
            continue
        M = np.asarray(a.obsm[rep])
        row = {"objeto": label, "representação": rep}
        for k in range(min(n_pc, M.shape[1])):
            row[f"|rho| PC{k+1} × UMIs"] = abs(spearmanr(M[:, k], tc).statistic)
        row["|rho| PC1 × n_genes"] = abs(spearmanr(M[:, 0], ng).statistic)
        rows.append(row)
    del a
    return rows

sig = []
sig += library_size_signature(config.ADATA_CHAIN["harmony_full"],
                              "adata_harmony (saída de processing.ipynb)")
sig += library_size_signature(config.ADATA_MAIN, "objeto principal (_no8_)")
sig_df = pd.DataFrame(sig)
sig_df.round(3)

# %% [markdown]
# A leitura é direta:
#
# * `adata_harmony` / `X_pca`: |ρ| de **0,78 / 0,73 / 0,62** nos três primeiros
#   PCs. Não é resíduo — é o eixo dominante. Assinatura clássica de PCA sobre
#   contagens não normalizadas.
# * `X_emb_harmony` herda o problema (0,70 / 0,67 / 0,51). O Harmony corrige
#   **batch**, não profundidade de sequenciamento; ele não tinha como consertar.
# * `X_pca` do objeto principal: **0,60 / 0,03 / 0,02**. Este foi recomputado em
#   `classificaModular_updated.ipynb` célula 017 com `sc.tl.pca(adata,
#   layer="log")` — e o contraste com a linha de cima é a prova de que a
#   diferença está na matriz de entrada, não no dado.
#
# O ponto que torna isso consequente: o objeto principal tem um `X_pca` correto,
# **mas ninguém o usou**. O grafo de vizinhança foi construído com
# `use_rep="X_emb_harmony"` (células 027 e 048 de `classificaModular_updated`), e
# é dele que saem UMAP e todos os `leiden_*`.

# %%
log.add(Issue(
    problem="a PCA que alimentou a integração Harmony foi calculada sobre "
            "contagens cruas: normalize_pearson_residuals(adata, layer='counts') "
            "grava os resíduos de volta na layer e deixa adata.X intacto, e o "
            "sc.tl.pca seguinte usa adata.X",
    location="processing.ipynb célula 054 (OptimalClustering.process) → célula 055",
    severity="CRITICAL",
    impact="os 3 primeiros eixos de X_emb_harmony correlacionam 0,70/0,67/0,51 "
           "com o número de UMIs. O grafo de vizinhança, o UMAP e os 9 níveis de "
           "clustering foram construídos nesse espaço (use_rep='X_emb_harmony'), "
           "logo os 17 clusters de leiden_0_7 — e a anotação inteira derivada "
           "deles — particionam as células parcialmente por profundidade de "
           "sequenciamento em vez de por programa transcricional.",
    correction="recalcular PCA sobre a matriz lognorm escalonada dos HVGs, "
               "rodar Harmony sobre ela e reconstruir grafo/UMAP/clustering. "
               "Feito na seção 6 deste notebook, em objeto novo.",
    validation="teste mínimo reprodutível da função + correlação de Spearman "
               "entre componentes e total_counts nos dois objetos + comparação "
               "ARI/NMI entre clusterings antigo e corrigido.",
))

log.add(Issue(
    problem="normalize_pearson_residuals sobrescreveu layers['counts'] com "
            "resíduos de Pearson dentro de OptimalClustering.process",
    location="processing.ipynb célula 054",
    severity="MAJOR",
    impact="o objeto processado perdeu a matriz de contagens. No objeto "
           "principal isso não se propagou, porque as contagens foram "
           "recuperadas de `.raw` em classificaModular_updated célula 011 — "
           "sorte, não desenho. Se `.raw` não tivesse sido definido na célula "
           "055, pseudobulk e scVI teriam ficado impossíveis.",
    correction="passar o resultado explicitamente para X, ou usar "
               "inplace=False e atribuir ao destino desejado.",
    validation="verificação de integralidade de layers['counts'] no objeto "
               "principal (feita em 01A: valores inteiros de 1 a 2616).",
))

# %% [markdown]
# ## 4. Suspeita 2 — `ho.Z_corr` precisa de `.T`?
#
# O código faz `bdata.obsm["X_emb_harmony"] = np.asarray(ho.Z_corr)`, sem
# transpor. Em versões antigas do `harmonypy`, `Z_corr` vinha como
# (n_pcs × n_cells) e a omissão do `.T` seria um erro grave. Vale testar em vez
# de supor.

# %%
import harmonypy as hm
from importlib.metadata import version

pcs_test = rng.standard_normal((150, 8))
meta_test = pd.DataFrame({"batch": ["a"] * 75 + ["b"] * 75})
ho = hm.run_harmony(pcs_test, meta_test, "batch", max_iter_harmony=2)

print(f"harmonypy {version('harmonypy')}")
print(f"entrada  : {pcs_test.shape}  (150 células × 8 PCs)")
print(f"Z_corr   : {np.asarray(ho.Z_corr).shape}")
print(f"precisa de .T? {np.asarray(ho.Z_corr).shape[0] != pcs_test.shape[0]}")

# %% [markdown]
# **Não é um problema.** Nesta versão `Z_corr` já sai como (células × PCs). O
# código original está correto, e o objeto confirma: `X_emb_harmony` tem shape
# (34.660, 50), coerente com 50 PCs de entrada.
#
# Registrado explicitamente como não-problema para que a suspeita não volte.

# %%
log.add(Issue(
    problem="[NÃO-PROBLEMA] omissão de .T em ho.Z_corr ao gravar X_emb_harmony",
    location="processing.ipynb célula 057 (run_harmony)",
    severity="INFO",
    impact="nenhum. Em harmonypy 2.0.0 Z_corr já é (n_cells × n_pcs). O shape "
           "de X_emb_harmony (34660, 50) confirma. Em harmonypy 1.x a omissão "
           "teria levantado erro de shape no AnnData, não passado silenciosamente.",
    correction="nenhuma. Registrado para evitar correção indevida.",
    validation="execução de hm.run_harmony com entrada de shape conhecido.",
    status="verificado e descartado",
))

# %% [markdown]
# ## 5. Suspeita 3 — a seleção adaptativa de PCs seleciona algo?

# %%
def choose_npcs_by_variance(variance_ratio, threshold=0.95):
    """Cópia literal de processing.ipynb célula 054."""
    cumvar = np.cumsum(variance_ratio)
    n_pcs = int(np.argmax(cumvar >= threshold)) + 1
    return max(n_pcs, 15)

a_h = ad.read_h5ad(config.ADATA_CHAIN["harmony_full"], backed="r")
vr_real = np.asarray(a_h.uns["pca"]["variance_ratio"]) if "pca" in a_h.uns else None
del a_h

if vr_real is not None:
    cum = np.cumsum(vr_real)
    atinge = bool((cum >= 0.95).any())
    idx = int(np.argmax(cum >= 0.95))
    print(f"variance_ratio somado nos {len(vr_real)} PCs : {cum[-1]:.3f}")
    print(f"algum PC atinge cumvar ≥ 0,95?              {atinge}")
    print(f"índice do primeiro que atinge               : {idx}  "
          f"→ n_pcs calculado = {idx + 1}")
    print(f"n_pcs retornado pela função                 : "
          f"{choose_npcs_by_variance(vr_real)}  ← o piso max(·, 15) prevalece")

# %% [markdown]
# O resultado é 15, mas o mecanismo **não** é o que a leitura do código sugere à
# primeira vista, e vale registrar a diferença:
#
# * O cálculo devolveu 9 PCs (o primeiro a atingir 95% de variância acumulada).
#   O piso `max(n_pcs, 15)` sobrescreveu esse valor para 15.
# * A função tem também um modo de falha silenciosa — se `cumvar` nunca atingisse
#   0,95, `np.argmax` sobre um vetor todo-`False` devolveria `0`, e o resultado
#   seria `max(1, 15) = 15`. Em dado corretamente normalizado é esse ramo que
#   ocorre (ver logo abaixo). Nos dois casos a resposta é 15.
#
# Ou seja: a seleção "adaptativa" retorna 15 aqui por dois caminhos diferentes,
# nenhum deles derivado da estrutura biológica do dado.

# %% [markdown]
# ### 5.1 A variância acumulada é, ela própria, evidência do problema
#
# O número `0,982` na saída acima merece atenção: **50 PCs capturando 98% da
# variância** não acontece em scRNA-seq normalizado. Acontece quando a matriz é
# dominada por um eixo de escala — exatamente o que se espera de contagens
# cruas, cuja variância cresce com a média.
#
# A reconstrução corrigida da seção 6 captura **14,8%** em 50 PCs, que é a faixa
# esperada. O contraste 98% vs 15% é uma confirmação independente do
# diagnóstico da seção 3, e não dependia de nenhuma suposição sobre correlação.

# %%
log.add(Issue(
    problem="choose_npcs_by_variance devolve 15 por construção, não por análise "
            "do dado",
    location="processing.ipynb célula 054",
    severity="MINOR",
    impact="a seleção de PCs anunciada como adaptativa é constante. Sobre o "
           "variance_ratio real ela calcula 9 PCs, e o piso max(·,15) sobrescreve "
           "para 15; sobre dado normalizado, cumvar nunca atinge 0,95, np.argmax "
           "de todo-False devolve 0 e o resultado é max(1,15)=15. O valor 15 é "
           "defensável para 34 mil células, então o resultado não está errado — "
           "mas a decisão está documentada como derivada do dado, e não é.",
    correction="usar critério de cotovelo real (knee da curva de variância) ou "
               "assumir o valor fixo explicitamente, com justificativa.",
    validation="aplicação da função ao variance_ratio real do objeto, com o "
               "índice intermediário impresso.",
))

log.add(Issue(
    problem="50 PCs capturam 98,2% da variância em adata_harmony, contra 14,8% "
            "na reconstrução corrigida",
    location="adata_harmony.h5ad uns['pca']['variance_ratio']",
    severity="INFO",
    impact="confirmação independente da PCA sobre contagens cruas: concentração "
           "de variância nesse nível indica matriz dominada por um eixo de "
           "escala (profundidade), não por estrutura celular. Não é um problema "
           "adicional — é a mesma causa, vista por outro ângulo.",
    correction="nenhuma além da já registrada.",
    validation="comparação direta de variance_ratio.sum() entre os dois pipelines.",
))

# %% [markdown]
# ## 6. Reconstrução corrigida
#
# Refazemos a cadeia a partir da matriz correta, mantendo todo o resto igual
# para que a comparação isole uma única variável: **a matriz de entrada da PCA**.
#
# | etapa | original | corrigido |
# |---|---|---|
# | HVG | seurat_v3 sobre counts, batch_key=library_id | igual |
# | matriz da PCA | **contagens cruas** | **lognorm escalonada** |
# | PCA | 50 comps | igual |
# | Harmony | vars_use=library_id | igual |
# | vizinhança | 15 PCs sobre X_emb_harmony | igual |
# | clustering | leiden 0.1–0.9, flavor igraph | igual |

# %%
adata = ad.read_h5ad(config.ADATA_MAIN)
print(f"objeto carregado: {adata.shape}")
print(f"layers: {list(adata.layers.keys())}")

# guardar o clustering original para comparação
orig_clusters = adata.obs[[f"leiden_0_{i}" for i in range(1, 10)]].copy()
orig_emb = np.asarray(adata.obsm["X_emb_harmony"]).copy()

# %%
# HVG idêntico ao original: seurat_v3 sobre contagens, com batch_key
sc.pp.highly_variable_genes(
    adata, n_top_genes=2000, flavor="seurat_v3",
    layer="counts", batch_key="library_id",
)
hvg = adata.var["highly_variable"].values
print(f"HVGs selecionados: {int(hvg.sum())}")

sub = adata[:, hvg].copy()
# A CORREÇÃO: X da PCA é a matriz lognorm, não as contagens
sub.X = sub.layers["log"].copy()
sc.pp.scale(sub, max_value=10)
sc.tl.pca(sub, n_comps=50, random_state=RS)
print(f"variância capturada em 50 PCs: {sub.uns['pca']['variance_ratio'].sum():.3f}")

# %%
tc = adata.obs["total_counts"].values.astype(float)
rho_new = [abs(spearmanr(sub.obsm["X_pca"][:, k], tc).statistic) for k in range(5)]
rho_old = [abs(spearmanr(orig_emb[:, k], tc).statistic) for k in range(5)]
print("|rho| com total_counts nos 5 primeiros componentes")
print(f"  X_emb_harmony original : {np.round(rho_old, 3)}")
print(f"  X_pca corrigido        : {np.round(rho_new, 3)}")
print(f"\nvariância capturada em 50 PCs")
print(f"  original (contagens cruas) : 0.982")
print(f"  corrigido (lognorm)        : {sub.uns['pca']['variance_ratio'].sum():.3f}")

# %% [markdown]
# O PC2 e o PC3 caem de 0,67/0,51 para ~0,17, mas o **PC1 corrigido ainda
# correlaciona ~0,63** com o número de UMIs. Antes de tratar isso como resíduo do
# artefato, é preciso descartar a explicação biológica: células T ativadas são
# blastos, têm mais RNA total, e o estímulo é uma variável experimental real
# deste desenho. Se a correlação for efeito da ativação, ela deve **encolher**
# quando calculada dentro de cada condição de estímulo.

# %%
adata_obs = adata.obs
strat = []
for cond in ["estimulado", "nao estimulado"]:
    m = (adata_obs["estimulo"] == cond).values
    strat.append({
        "estrato": cond,
        "n_células": int(m.sum()),
        "|rho| PC1 × UMIs (corrigido)": abs(
            spearmanr(sub.obsm["X_pca"][m, 0], tc[m]).statistic),
        "|rho| PC1 × UMIs (original, emb)": abs(
            spearmanr(orig_emb[m, 0], tc[m]).statistic),
    })
strat.append({
    "estrato": "global",
    "n_células": int(len(tc)),
    "|rho| PC1 × UMIs (corrigido)": rho_new[0],
    "|rho| PC1 × UMIs (original, emb)": rho_old[0],
})
strat_df = pd.DataFrame(strat)
strat_df.round(3)

# %% [markdown]
# A correlação **não** encolhe dentro dos estratos (0,63 global contra 0,62 em
# estimulado e 0,49 em não estimulado). Portanto o PC1 corrigido não está
# rastreando o estímulo — a hipótese biológica mais óbvia fica descartada.
#
# Duas explicações restam, e não são separáveis com este dado:
#
# 1. **Biológica.** O eixo naive ↔ efetor é o principal gradiente de uma
#    população CD4⁺, e é intrinsecamente ligado ao conteúdo de RNA: linfócitos
#    naive são pequenos e pobres em RNA, blastos efetores são grandes e ricos.
#    Um PC1 que capture esse eixo correlaciona com UMIs por construção, e isso é
#    sinal, não artefato.
# 2. **Técnica residual.** `normalize_total` + `log1p` + `scale` reduzem, mas
#    não eliminam, o efeito de profundidade.
#
# O que a correção resolve de forma inequívoca é o PC2 e o PC3: de 0,67 e 0,51
# para 0,17 e 0,17. Ter **três** eixos dominados por profundidade é patológico;
# ter um PC1 correlacionado com conteúdo de RNA é o esperado em T CD4⁺. Essa é a
# diferença entre os dois espaços, e é ela que justifica a reconstrução.

# %%
import harmonypy as hm

ho = hm.run_harmony(
    np.asarray(sub.obsm["X_pca"]), sub.obs, "library_id",
    max_iter_harmony=20, random_state=RS,
)
Z = np.asarray(ho.Z_corr)
if Z.shape[0] != sub.n_obs:      # defensivo: não repetir a suspeita 2 às cegas
    Z = Z.T
sub.obsm["X_emb_harmony_fix"] = Z
print(f"X_emb_harmony_fix: {Z.shape}")

rho_fix = [abs(spearmanr(Z[:, k], tc).statistic) for k in range(5)]
print(f"|rho| com total_counts: {np.round(rho_fix, 3)}")

# %%
sc.pp.neighbors(sub, use_rep="X_emb_harmony_fix", n_pcs=15, random_state=RS)
sc.tl.umap(sub, random_state=RS)

resolutions = np.arange(0.1, 1.0, 0.1).round(1)
for r in resolutions:
    sc.tl.leiden(sub, resolution=float(r), flavor="igraph", n_iterations=2,
                 key_added=f"leiden_fix_{str(r).replace('.', '_')}",
                 random_state=RS)

n_clusters_fix = {f"{r:.1f}": int(sub.obs[f"leiden_fix_{str(r).replace('.', '_')}"].nunique())
                  for r in resolutions}
n_clusters_orig = {f"{r:.1f}": int(orig_clusters[f"leiden_0_{str(r)[-1]}"].nunique())
                   for r in resolutions}
pd.DataFrame({"original": n_clusters_orig, "corrigido": n_clusters_fix})

# %% [markdown]
# ## 7. Quanto o clustering muda?

# %%
comp_rows = []
for r in resolutions:
    key_o = f"leiden_0_{str(r)[-1]}"
    key_n = f"leiden_fix_{str(r).replace('.', '_')}"
    o = orig_clusters[key_o].astype(str).values
    n = sub.obs[key_n].astype(str).values
    comp_rows.append({
        "resolução": float(r),
        "n_clusters_original": int(pd.Series(o).nunique()),
        "n_clusters_corrigido": int(pd.Series(n).nunique()),
        "ARI": adjusted_rand_score(o, n),
        "NMI": normalized_mutual_info_score(o, n),
    })
comp = pd.DataFrame(comp_rows)
comp.round(3)

# %% [markdown]
# ## 8. Visualizações

# %%
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)

# (a) correlação com tamanho de biblioteca
ax = fig.add_subplot(gs[0, 0])
x = np.arange(1, 6)
w = 0.27
ax.bar(x - w, rho_old, w, color=plotting.SEVERITY_COLORS["CRITICAL"],
       label="X_emb_harmony original")
ax.bar(x, rho_new, w, color=plotting.CATEGORICAL[0], label="X_pca corrigido")
ax.bar(x + w, rho_fix, w, color=plotting.CATEGORICAL[2],
       label="X_emb_harmony corrigido")
ax.axhline(0.3, color=plotting.INK["muted"], ls="--", lw=1.2)
ax.text(5.4, 0.31, "limiar de\npreocupação", fontsize=8,
        color=plotting.INK["secondary"], ha="right")
ax.set_xticks(x); ax.set_xticklabels([f"PC{i}" for i in x])
ax.set_ylabel("|ρ| de Spearman com nº de UMIs")
ax.set_title("(a) Profundidade no embedding", loc="left", fontsize=11)
ax.legend(fontsize=7.5, loc="upper right")

# (b) concordância entre clusterings
ax = fig.add_subplot(gs[0, 1])
ax.plot(comp["resolução"], comp["ARI"], marker="o",
        color=plotting.CATEGORICAL[0], label="ARI")
ax.plot(comp["resolução"], comp["NMI"], marker="s",
        color=plotting.CATEGORICAL[1], label="NMI")
ax.axvline(0.7, color=plotting.SEVERITY_COLORS["CRITICAL"], ls="--", lw=1.5)
ax.text(0.705, 0.05, " resolução da\n anotação", fontsize=8,
        color=plotting.SEVERITY_COLORS["CRITICAL"])
ax.set_xlabel("Resolução Leiden"); ax.set_ylabel("Concordância")
ax.set_ylim(0, 1)
ax.set_title("(b) Original vs corrigido", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (c) nº de clusters
ax = fig.add_subplot(gs[0, 2])
ax.plot(comp["resolução"], comp["n_clusters_original"], marker="o",
        color=plotting.SEVERITY_COLORS["CRITICAL"], label="original")
ax.plot(comp["resolução"], comp["n_clusters_corrigido"], marker="s",
        color=plotting.CATEGORICAL[2], label="corrigido")
ax.set_xlabel("Resolução Leiden"); ax.set_ylabel("Nº de clusters")
ax.set_title("(c) Número de clusters", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (d,e) UMAPs coloridos por UMIs
umap_old = np.asarray(adata.obsm["X_umap"])
umap_new = np.asarray(sub.obsm["X_umap"])
lo, hi = np.quantile(tc, [0.02, 0.98])

for j, (U, ttl) in enumerate([(umap_old, "(d) UMAP original"),
                              (umap_new, "(e) UMAP corrigido")]):
    ax = fig.add_subplot(gs[1, j])
    s = ax.scatter(U[:, 0], U[:, 1], c=tc, s=1.2, cmap=plotting.SEQUENTIAL,
                   vmin=lo, vmax=hi, linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"{ttl} — cor = nº de UMIs", loc="left", fontsize=11)
    plt.colorbar(s, ax=ax, fraction=0.04, label="UMIs")

# (f) síntese
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
ari07 = comp.loc[comp["resolução"] == 0.7, "ARI"].iloc[0]
nmi07 = comp.loc[comp["resolução"] == 0.7, "NMI"].iloc[0]
txt = f"""SINTESE

CAUSA
normalize_pearson_residuals(layer='counts')
grava na layer, nao em X.
O sc.tl.pca seguinte usou X = contagens
cruas.

EVIDENCIA
|rho(PC1..3, UMIs)| no embedding original
   {rho_old[0]:.2f} / {rho_old[1]:.2f} / {rho_old[2]:.2f}
apos correcao
   {rho_fix[0]:.2f} / {rho_fix[1]:.2f} / {rho_fix[2]:.2f}

IMPACTO NO CLUSTERING (res 0.7)
   ARI  {ari07:.3f}
   NMI  {nmi07:.3f}
clusters original / corrigido
   {comp.loc[comp['resolução']==0.7,'n_clusters_original'].iloc[0]} / {comp.loc[comp['resolução']==0.7,'n_clusters_corrigido'].iloc[0]}

LEITURA
ARI baixo = as particoes sao
substancialmente diferentes, logo a
anotacao herdada de leiden_0_7 nao
transfere automaticamente."""
ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("Auditoria do processamento — a PCA rodou sobre contagens cruas",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "02B_auditoria_processamento",
                 description="Demonstração e correção da PCA sobre contagens cruas: "
                             "correlação com profundidade, impacto no clustering e "
                             "UMAPs antes/depois.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 9. Interpretação
#
# A cadeia de processamento tem **uma falha estrutural e duas imprecisões**.
#
# A falha: `normalize_pearson_residuals` com `layer=` grava na layer, e o
# `sc.tl.pca` seguinte lê `adata.X`. Nenhum erro é levantado — os dois passos são
# individualmente válidos, e a incompatibilidade entre eles é silenciosa. O
# resultado é uma PCA sobre contagens cruas, cujos três primeiros eixos são
# essencialmente uma medida de profundidade de sequenciamento.
#
# O Harmony não podia consertar isso: ele remove variação associada ao
# `batch_key`, e profundidade de sequenciamento varia **dentro** de cada
# biblioteca, não entre elas.
#
# A consequência prática está no painel (b). Os clusterings antigo e corrigido
# discordam de forma substancial, inclusive na resolução 0.7 usada para anotar.
# Isso significa que os 17 clusters anotados manualmente **não têm
# correspondência direta** no espaço corrigido: a anotação não é transferível por
# simples renomeação.
#
# Vale registrar o que **não** está errado: a ordem das etapas está correta
# (HVG sobre contagens com `seurat_v3` e `batch_key` é a prática recomendada),
# a integração usa a variável de batch certa, não há vazamento entre treino e
# avaliação, e a suspeita sobre a transposição do Harmony não se confirmou.
#
# ## 10. Limitações
#
# * A reconstrução mantém `n_pcs=15` na vizinhança para isolar uma única
#   variável. Não é necessariamente o melhor valor — a escolha de PCs e de
#   resolução é reavaliada em 03A.
# * `scale(max_value=10)` foi acrescentado por ser a prática padrão antes de PCA
#   em dado lognorm; o pipeline original não escalonava neste ramo. Isso
#   introduz uma segunda diferença além da matriz, ainda que menor.
# * O PC1 corrigido mantém |ρ| ≈ 0,63 com o número de UMIs, e a estratificação
#   por estímulo não explica isso. A leitura mais provável é o eixo
#   naive ↔ efetor, que é biológico, mas não é separável de um resíduo técnico
#   de profundidade com o dado disponível. A afirmação defensável é restrita: a
#   correção elimina a dominância de profundidade em PC2 e PC3, não garante que
#   o PC1 seja puramente biológico.
# * ARI e NMI medem discordância entre partições, não qual delas é biologicamente
#   correta. A evidência de que a corrigida é melhor vem do painel (a) e (e), não
#   dos índices.
# * O embedding corrigido herda a limitação estrutural apontada em 01B: com
#   `library_id` aninhado no grupo clínico, a correção de batch pode remover
#   sinal biológico. Isso é avaliado no benchmark (06A).
#
# ## 11. Conclusão
#
# O embedding corrigido (`X_emb_harmony_fix`) e os clusterings correspondentes
# ficam versionados e passam a ser a **referência para as etapas seguintes**,
# com o original preservado lado a lado para toda comparação.
#
# A anotação existente foi construída sobre o espaço defeituoso. Ela não é
# descartada — é auditada em 03B contra marcadores, e reavaliada no espaço
# corrigido. Se um subtipo só existe no espaço antigo, isso é um resultado sobre
# o subtipo.

# %% [markdown]
# ## Versionamento da etapa

# %%
sub.obs["cell_key"] = versioning.cell_key(sub.obs["library_id"], sub.obs_names)

versioning.save_array(
    Z, STAGE, "X_emb_harmony_fix",
    description="Embedding Harmony recalculado a partir de PCA sobre a matriz "
                "lognorm escalonada dos 2000 HVGs (correção da PCA sobre "
                "contagens cruas). Ordem das linhas = obs_names do objeto principal.",
    source=SOURCE, inputs=[str(config.ADATA_MAIN)],
    params={"n_hvg": 2000, "hvg_flavor": "seurat_v3", "hvg_layer": "counts",
            "batch_key": "library_id", "scale_max_value": 10,
            "n_comps": 50, "harmony_max_iter": 20, "random_state": RS})

versioning.save_array(
    np.asarray(sub.obsm["X_umap"]), STAGE, "X_umap_fix",
    description="UMAP sobre o embedding Harmony corrigido.",
    source=SOURCE, params={"n_pcs": 15, "random_state": RS})

versioning.save_array(
    np.asarray(sub.obsm["X_pca"]), STAGE, "X_pca_fix",
    description="PCA (50) sobre matriz lognorm escalonada dos HVGs.",
    source=SOURCE, params={"n_comps": 50, "random_state": RS})

versioning.save_obs(
    sub, STAGE, "leiden_fix",
    columns=[f"leiden_fix_{str(r).replace('.', '_')}" for r in resolutions] + ["cell_key"],
    description="Clusterings Leiden 0.1–0.9 sobre o embedding Harmony corrigido. "
                "Convivem com os leiden_0_* originais, que não são alterados.",
    source=SOURCE,
    params={"resolutions": [float(r) for r in resolutions],
            "flavor": "igraph", "n_iterations": 2, "n_pcs": 15, "random_state": RS})

versioning.save_table(
    comp, STAGE, "clustering_agreement",
    description="Concordância ARI/NMI entre clusterings original e corrigido, "
                "por resolução.",
    source=SOURCE)

versioning.save_table(
    sig_df, STAGE, "library_size_signature",
    description="Correlação de Spearman entre componentes e profundidade de "
                "sequenciamento, evidência da PCA sobre contagens cruas.",
    source=SOURCE)

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas do processamento pós-doublet classificados por "
                "severidade, incluindo uma suspeita verificada e descartada.",
    source=SOURCE)

print(log.summary().to_string())
log.show()
