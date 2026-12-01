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
# # R03 — Auditoria e correção das assinaturas
#
# ## Objetivo
#
# Auditar as assinaturas de CD4⁺ usadas na anotação original (seções 14, 15 e
# 16), corrigir os defeitos encontrados e produzir os scores que alimentam as
# **duas** anotações da reanálise: a convencional da literatura (R04) e a
# modular (R05).
#
# ## Pergunta biológica
#
# Cada rótulo atribuído — `CD4_TH9`, `CD4_MZ_TFH`, `CD4_tTREG` — está sustentado
# por marcadores de consenso presentes e detectáveis, ou por marcadores
# adicionados, proxies frágeis e genes ausentes? E, mais fundo: **quais desses
# rótulos são sequer inferíveis a partir de scRNA-seq de PBMC?**
#
# ## Dados utilizados
#
# `data/claude/R01_base/adata_reanalise_base.h5ad` — base corrigida, já com as
# 10 citocinas recuperadas.
#
# ## Metodologia
#
# 1. Demonstrar o bug do `broad_signatures` (seção 16) com execução lado a lado.
# 2. Procurar bugs do mesmo padrão nas demais definições.
# 3. Tabela de auditoria por rótulo (seção 14), com proveniência por marcador.
# 4. Calcular os scores das duas famílias de assinatura, sem pular nada em
#    silêncio.
# 5. Usar as citocinas recuperadas como evidência **por cluster**.
#
# ## Decisões importantes
#
# * O artigo do consenso está atrás de paywall. Verifiquei de forma independente
#   os módulos e os códigos N/A/M/X/G e D/D_R; o restante vem da transcrição do
#   usuário. A classificação de cada marcador como consenso/proxy/problemático é
#   **avaliação deste pipeline**, declarada como tal, não citação do artigo.
# * Rótulos que dependem de posição anatômica (GC-TFH, MZ-TFH) ou de ontogenia
#   (tTreg vs pTreg) são marcados como **não inferíveis** em vez de recebidos
#   como categorias válidas.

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

from functions import config, plotting, signatures, versioning
from functions.validation import Issue, IssueLog

plotting.apply_style()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 60)
sc.settings.verbosity = 1

STAGE = "R03_assinaturas"
SOURCE = "reanalise/R03_assinaturas.ipynb"
RS = config.RANDOM_STATE
log = IssueLog()

BASE = config.DATA_OUT / "R01_base" / "adata_reanalise_base.h5ad"
adata = ad.read_h5ad(BASE)

CLUSTER = versioning.load_table("R02_resolucao", "chosen_resolution").columns[0]
print(f"base: {adata.n_obs:,} × {adata.n_vars:,}")
print(f"clustering de referência (R02): {CLUSTER} "
      f"({adata.obs[CLUSTER].nunique()} clusters)")

# %% [markdown]
# ## 1. O bug do `broad_signatures` (seção 16)
#
# O código original, em `classificaModular_updated.ipynb` células 073 e 101:
#
# ```python
# broad_signatures = {
#     "TH": list(dict.fromkeys(
#         j
#         for i in cd4_signatures
#         if i.startswith("TH")
#         for j in cd4_signatures[i]      # <-- aqui
#         if j in adata.var_names
#     )),
#     ...
# }
# ```
#
# `cd4_signatures[i]` é um **dicionário** `{"high": [...], "low": [...]}`.
# Iterar um dicionário produz suas chaves. Então `j` assume os valores
# `"high"` e `"low"`, e o filtro `if j in adata.var_names` descarta os dois.
#
# Reproduzindo literalmente:

# %%
cd4_signatures_original = {
    "TH1": {"high": ["TBX21", "IFNG", "CXCR3", "TNF"], "low": ["CCR4", "CCR6", "CXCR5"]},
    "TH2": {"high": ["GATA3", "PTGDR2", "CCR4", "IL4", "IL5", "IL13"],
            "low": ["CXCR3", "CCR6", "CXCR5", "IFNG"]},
    "TH9": {"high": ["SPI1", "IRF4", "BATF", "IL9", "CCR8", "CCR4", "PPARG"],
            "low": ["CXCR3", "CCR6", "CXCR5"]},
    "TH17": {"high": ["RORC", "IL17A", "IL17F", "CCR6", "IL23R"],
             "low": ["CXCR3", "CXCR5", "CCR3"]},
    "CD4_CTL": {"high": ["GZMB", "GNLY", "NKG7", "PRF1", "CX3CR1", "EOMES"],
                "low": ["CCR7", "CD27"]},
    "TFH": {"high": ["BCL6", "CXCR5", "ICOS", "PDCD1", "IL21", "TOX2"], "low": []},
    "GC_TFH": {"high": ["BCL6", "CXCR5", "PDCD1", "ICOS"], "low": ["SELPLG"]},
    "MZ_TFH": {"high": ["SELPLG", "CXCR4"], "low": ["BCL6", "CXCR5", "PDCD1"]},
    "TFHM": {"high": ["TCF7", "CXCR4", "P2RX7"], "low": ["FOXP3"]},
    "Treg": {"high": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18"]},
    "tTreg": {"high": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18", "IKZF2", "NRP1"]},
    "pTreg": {"high": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18"], "low": ["IKZF2", "NRP1"]},
    "eTreg": {"high": ["FOXP3", "IL2RA", "CCR8", "ICOS", "IRF4", "IL10", "TGFB1", "IKZF2"]},
    "TFR": {"high": ["CXCR5", "FOXP3", "TNFRSF18", "IL10", "BCL6", "PDCD1"]},
}

# --- código ORIGINAL, reproduzido sem alteração ---
broad_original = {
    "TH": list(dict.fromkeys(
        j for i in cd4_signatures_original if i.startswith("TH")
        for j in cd4_signatures_original[i] if j in adata.var_names)),
    "Treg": list(dict.fromkeys(
        j for i in cd4_signatures_original if i.endswith("Treg")
        for j in cd4_signatures_original[i] if j in adata.var_names)),
    "TFH": list(dict.fromkeys(
        j for i in ["TFH", "GC_TFH", "MZ_TFH", "TFHM"]
        for j in cd4_signatures_original[i] if j in adata.var_names)),
    "TFR": list(dict.fromkeys(
        j for j in cd4_signatures_original["TFR"] if j in adata.var_names)),
    "CD4_CTL": list(dict.fromkeys(
        j for j in cd4_signatures_original["CD4_CTL"] if j in adata.var_names)),
}

print("broad_signatures ORIGINAL:")
for k, v in broad_original.items():
    print(f"  {k:9s} → {len(v):2d} genes  {v}")

# o que a variável de laço realmente assume
print("\nvalores que 'j' assume ao iterar cd4_signatures['TH1']:")
print(f"  {[j for j in cd4_signatures_original['TH1']]}")

# %%
broad_corrigido = signatures.build_broad_signatures(
    cd4_signatures_original, adata.var_names)

print("broad_signatures CORRIGIDO:")
for k, v in broad_corrigido.items():
    print(f"  {k:9s} → {len(v):2d} genes  {v}")

comparacao_bug = pd.DataFrame({
    "grupo": list(broad_original),
    "n_genes_original": [len(v) for v in broad_original.values()],
    "n_genes_corrigido": [len(broad_corrigido[k]) for k in broad_original],
})
comparacao_bug

# %% [markdown]
# **Bug confirmado.** As cinco listas saíam vazias.
#
# O efeito a jusante é o que torna isso perigoso: em `panelSignatures`, a
# função `compute_signature_score` faz
#
# ```python
# if not high:
#     print(f"[{name}] sem genes 'high' presentes — pulando.")
#     continue
# ```
#
# ou seja, **pula em silêncio** e segue. Nenhuma exceção, nenhum resultado
# errado — apenas um painel que nunca foi gerado, num notebook em que os outros
# painéis apareceram normalmente. Um erro que produz ausência é mais difícil de
# notar do que um que produz número errado.

# %%
log.add(Issue(
    problem="broad_signatures iterava as chaves 'high'/'low' em vez dos genes, "
            "produzindo cinco listas vazias",
    location="classificaModular_updated.ipynb células 073 e 101",
    severity="CRITICAL",
    impact="os scores de módulo amplo (TH, Treg, TFH, TFR, CD4_CTL) nunca foram "
           "calculados. compute_signature_score pula assinatura vazia com um "
           "print e continua, então o painel simplesmente não apareceu — sem "
           "erro, sem resultado errado, sem sinal de que faltava algo.",
    correction="iteração corrigida em functions.signatures.build_broad_signatures; "
               "os cinco grupos passam a ter 9 a 20 genes.",
    validation="execução lado a lado do código original e do corrigido sobre o "
               "mesmo objeto.",
    status="corrigido",
))

# %% [markdown]
# ## 2. Bugs do mesmo padrão
#
# O erro é de uma família: **assumir que uma estrutura contém o que se espera,
# sem verificar**. Vale procurar os outros.

# %% [markdown]
# ### 2.1 `memory_subsets_consensus` usa nomes de proteína, não de gene
#
# Célula 092 do mesmo notebook define os subsets de memória com `CD45RA`,
# `CD62L`, `CD127`, `CD95`, `CD103`, `CD49a`, `CD57`, `TCF1` — que são nomes de
# **proteína/CD**, não símbolos HGNC. O mesmo filtro `if g in adata.var_names`
# os descarta.

# %%
memory_original = {
    "Naive": {"high": ["CCR7", "CD45RA", "CD27", "CD28", "CD127"],
              "low": ["CD45RO", "CD95"]},
    "TCM": {"high": ["CD62L", "CCR7", "CD27", "CD45RO"], "low": ["CX3CR1", "CD45RA"]},
    "TEM": {"high": ["CD45RO"], "low": ["CCR7", "CD45RA", "CD62L"]},
    "TEMRA": {"high": ["CCR7", "CD45RA", "CX3CR1", "CD57"], "low": ["CD27"]},
    "TRM": {"high": ["CD69", "CD103", "CD49a", "CD101", "CXCR6"],
            "low": ["KLF2", "CD62L", "CCR7", "TCF1"]},
    "TSCM": {"high": ["CD95", "CCR7", "CD27", "CD28", "CD45RA"], "low": ["EOMES"]},
}

V = set(adata.var_names)
linhas = []
for nome, d in memory_original.items():
    hi = d.get("high", [])
    presentes = [g for g in hi if g in V]
    ausentes = [g for g in hi if g not in V]
    traduziveis = [g for g in ausentes if g in signatures.PROTEIN_TO_GENE]
    irrecuperaveis = [g for g in ausentes if g in signatures.NON_RESOLVABLE]
    linhas.append({
        "subset": nome,
        "high_definidos": len(hi),
        "high_presentes": len(presentes),
        "seria_pulado": len(presentes) == 0,
        "recuperáveis por tradução": ", ".join(traduziveis),
        "não resolvíveis": ", ".join(irrecuperaveis),
    })
memoria_bug = pd.DataFrame(linhas)
memoria_bug

# %% [markdown]
# **`TEM` tinha `high=["CD45RO"]`** — um único marcador, que não existe como
# gene. A lista ficava vazia e a assinatura era pulada por completo. As demais
# perdiam de 1 a 4 marcadores cada.
#
# E há um limite que **nenhuma tradução resolve**: `CD45RA` e `CD45RO` são
# isoformas de splicing de *PTPRC*. Um ensaio 3' do 10x sequencia a extremidade
# 3′ do transcrito e não distingue as isoformas — mesmo com *PTPRC* presente e
# bem expresso no objeto. O eixo naive↔memória clássico da citometria **não é
# mensurável neste dado**, e precisa ser reconstruído com CCR7/SELL/LEF1/TCF7.

# %%
log.add(Issue(
    problem="memory_subsets_consensus define 10 de 18 marcadores por nome de "
            "proteína/CD em vez de símbolo de gene; TEM ficava com lista 'high' "
            "vazia e era pulada inteiramente",
    location="classificaModular_updated.ipynb célula 092",
    severity="CRITICAL",
    impact="os subsets de memória nunca puderam ser avaliados. TEM não gerava "
           "score algum; Naive, TCM, TEMRA, TRM e TSCM perdiam de 1 a 4 "
           "marcadores cada, sem aviso.",
    correction="tabela de tradução proteína→gene em functions.signatures "
               "(CD62L→SELL, CD127→IL7R, CD95→FAS, CD103→ITGAE, CD49a→ITGA1, "
               "CD57→B3GAT1, TCF1→TCF7) e eixo de memória redefinido sobre "
               "genes mensuráveis.",
    validation="contagem de marcadores presentes antes e depois da tradução.",
    status="corrigido",
))

log.add(Issue(
    problem="CD45RA e CD45RO são isoformas de PTPRC e não são distinguíveis em "
            "scRNA-seq 3'",
    location="definição dos subsets de memória",
    severity="MAJOR",
    impact="o eixo naive↔memória clássico da citometria de fluxo não é "
           "mensurável nesta tecnologia. Qualquer classificação Naive/TCM/TEM/"
           "TEMRA baseada nesses marcadores seria inventada.",
    correction="reconstruir o eixo com CCR7, SELL, LEF1, TCF7 (acesso a órgão "
               "linfoide) e marcadores de efetor — e declarar que o rótulo não é "
               "equivalente ao da citometria.",
    validation="verificação de que PTPRC está presente mas suas isoformas não.",
    status="documentado como limitação estrutural",
))

# %% [markdown]
# ### 2.2 Rótulos que não são inferíveis a partir deste dado
#
# Três rótulos da anotação original dependem de informação que PBMC + scRNA-seq
# não carregam. Não é questão de marcador faltando — é questão de compartimento
# e de ontogenia.

# %%
nao_inferiveis = pd.DataFrame([
    {"rótulo": k, "por que não é inferível": v}
    for k, v in signatures.MODULES_NOT_DETERMINABLE.items()
])
nao_inferiveis

# %%
usados = adata.obs["Celltypes"].value_counts()
afetados = {
    "CD4_MZ_TFH": "zona marginal é posição anatômica em tecido linfoide; a "
                  "amostra é PBMC",
    "CD4_tTREG": "origem tímica não é determinável por transcriptoma",
    "CD4_pTREG": "origem periférica não é determinável por transcriptoma",
}
print("Rótulos da anotação original que dependem de informação ausente:\n")
for rot, motivo in afetados.items():
    n = int(usados.get(rot, 0))
    print(f"  {rot:12s} {n:>6,} células ({n/adata.n_obs:5.1%})  — {motivo}")
print(f"\ntotal de células com rótulo não inferível: "
      f"{sum(int(usados.get(r, 0)) for r in afetados):,} "
      f"({sum(int(usados.get(r, 0)) for r in afetados)/adata.n_obs:.1%})")

# %%
log.add(Issue(
    problem="os rótulos CD4_MZ_TFH, CD4_tTREG e CD4_pTREG atribuem propriedades "
            "não inferíveis a partir de scRNA-seq de PBMC",
    location="classificaModular_updated.ipynb célula 075 (celltype_map)",
    severity="MAJOR",
    impact=f"{sum(int(usados.get(r, 0)) for r in afetados):,} células "
           f"({sum(int(usados.get(r, 0)) for r in afetados)/adata.n_obs:.0%}) "
           f"recebem um rótulo que afirma posição anatômica (zona marginal) ou "
           f"ontogenia (tímica vs periférica). Ambas exigem informação que a "
           f"amostra não contém: MZ-TFH requer tecido linfoide, e a distinção "
           f"tTreg/pTreg não tem marcador transcricional confiável em humano.",
    correction="colapsar para rótulos sustentáveis (cTFH e Treg) e registrar a "
               "propriedade não determinada como tal na anotação modular, em vez "
               "de omiti-la.",
    validation="contagem de células por rótulo afetado; ver módulo "
               "MODULES_NOT_DETERMINABLE.",
))

# %% [markdown]
# ## 3. Auditoria por rótulo (seção 14)
#
# Para cada assinatura: quantos marcadores estão presentes, quantos são de
# consenso, quantos foram adicionados, quantos são proxies frágeis e quantos
# são problemáticos por baixa detecção.

# %%
cobertura_original = signatures.signature_coverage(
    cd4_signatures_original, adata.var_names)
cobertura_original[["assinatura", "n_high", "n_high_presentes", "n_consenso",
                    "n_adicionado", "n_proxy", "n_problematico",
                    "frac_consenso", "high_ausentes"]].round(2)

# %% [markdown]
# Note que a coluna `high_ausentes` está agora quase vazia: as citocinas foram
# recuperadas em R01. Antes desta reanálise, TH2 perdia PTGDR2/IL4/IL13, TH9
# perdia IL9/CCR8, TH17 perdia IL17A/IL17F, TFH perdia IL21 e eTreg/TFR perdiam
# IL10 — ou seja, **cada subtipo era anotado sem a citocina que o define**.
#
# A tabela completa da seção 14, com recomendação por rótulo:

# %%
def recomendar(row):
    nome = row["assinatura"]
    if nome in ("GC_TFH", "MZ_TFH"):
        return "NÃO USAR — posição anatômica não inferível de PBMC"
    if nome in ("tTreg", "pTreg"):
        return "NÃO USAR como ontogenia — colapsar em Treg"
    if row["n_high_presentes"] < 3:
        return "confiança baixa — poucos marcadores presentes"
    if row["frac_consenso"] < 0.5:
        return "revisar — maioria dos marcadores não é de consenso"
    if row["n_problematico"] >= 2:
        return "usar como evidência de cluster, não score por célula"
    return "usar"

auditoria = cobertura_original.copy()
auditoria["confianca"] = np.where(
    auditoria["assinatura"].isin(["GC_TFH", "MZ_TFH", "tTreg", "pTreg"]), "nenhuma",
    np.where(auditoria["frac_consenso"] >= 0.7, "alta",
             np.where(auditoria["frac_consenso"] >= 0.5, "média", "baixa")))
auditoria["recomendacao"] = auditoria.apply(recomendar, axis=1)
auditoria[["assinatura", "n_high_presentes", "frac_consenso", "n_adicionado",
           "n_proxy", "n_problematico", "confianca", "recomendacao"]].round(2)

# %% [markdown]
# ## 4. Scores das duas famílias de assinatura
#
# ### 4.1 Esquema convencional da literatura (alimenta R04)

# %%
print("── memória / diferenciação ──")
rel_mem = signatures.score_signatures(
    adata, signatures.LITERATURE_MEMORY, layer="log",
    key_prefix="lit_mem_", random_state=RS)

print("\n── polarização funcional ──")
rel_pol = signatures.score_signatures(
    adata, signatures.LITERATURE_POLARIZATION, layer="log",
    key_prefix="lit_pol_", random_state=RS)

print("\n── estados transversais ──")
rel_est = signatures.score_signatures(
    adata, signatures.LITERATURE_STATES, layer="log",
    key_prefix="lit_st_", random_state=RS)

relatorio_lit = pd.concat([
    rel_mem.assign(familia="memória"),
    rel_pol.assign(familia="polarização"),
    rel_est.assign(familia="estado"),
], ignore_index=True)
relatorio_lit

# %% [markdown]
# ### 4.2 Esquema modular (alimenta R05)

# %%
relatorios_mod = []
for modulo, spec in signatures.MODULES.items():
    print(f"── módulo: {modulo} — {spec['descricao']} ──")
    rel = signatures.score_signatures(
        adata, spec["niveis"], layer="log",
        key_prefix=f"mod_{modulo}_", random_state=RS)
    relatorios_mod.append(rel.assign(modulo=modulo))
    print()

relatorio_mod = pd.concat(relatorios_mod, ignore_index=True)
relatorio_mod

# %% [markdown]
# ### 4.3 Scores amplos, agora que o bug foi corrigido

# %%
rel_broad = signatures.score_signatures(
    adata, {k: {"high": v} for k, v in broad_corrigido.items()},
    layer="log", key_prefix="broad_", random_state=RS)
rel_broad

# %% [markdown]
# ## 5. Citocinas recuperadas como evidência por cluster
#
# Com 31 a 228 células positivas em 34.660, um score por célula seria ruído.
# A fração de positivos **por cluster** é o uso legítimo.

# %%
citocinas = [g for g in adata.var_names[adata.var["recovered_from_raw"]]]
positividade = signatures.cluster_positivity(
    adata, citocinas, cluster_key=CLUSTER, layer="counts")
(positividade.drop(columns="n_celulas") * 100).round(2).join(
    positividade["n_celulas"])

# %% [markdown]
# ## 6. Visualizações

# %%
fig = plt.figure(figsize=(16.5, 11))
gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.32,
                      height_ratios=[1, 1, 1.15])

# (a) o bug: antes e depois
ax = fig.add_subplot(gs[0, 0])
xi = np.arange(len(comparacao_bug))
w = 0.36
ax.bar(xi - w/2, comparacao_bug["n_genes_original"], w,
       color=plotting.SEVERITY_COLORS["CRITICAL"], label="código original")
ax.bar(xi + w/2, comparacao_bug["n_genes_corrigido"], w,
       color=plotting.CATEGORICAL[2], label="corrigido")
for i, v in enumerate(comparacao_bug["n_genes_corrigido"]):
    ax.text(i + w/2, v + 0.3, str(v), ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(xi); ax.set_xticklabels(comparacao_bug["grupo"], fontsize=8,
                                      rotation=20, ha="right")
ax.set_ylabel("Genes na assinatura")
ax.set_title("(a) broad_signatures — bug da seção 16", loc="left", fontsize=11)
ax.legend(fontsize=8)

# (b) memory: marcadores perdidos
ax = fig.add_subplot(gs[0, 1])
xi = np.arange(len(memoria_bug))
ax.bar(xi - w/2, memoria_bug["high_definidos"], w,
       color=plotting.INK["muted"], label="definidos")
ax.bar(xi + w/2, memoria_bug["high_presentes"], w,
       color=plotting.SEVERITY_COLORS["CRITICAL"], label="realmente presentes")
ax.set_xticks(xi); ax.set_xticklabels(memoria_bug["subset"], fontsize=8,
                                      rotation=20, ha="right")
ax.set_ylabel("Marcadores 'high'")
ax.set_title("(b) memory_subsets — nomes de proteína", loc="left", fontsize=11)
ax.legend(fontsize=8)
ax.annotate("TEM: lista vazia\n→ pulada", xy=(2 + w/2, 0), xytext=(2.4, 2.2),
            fontsize=8, color=plotting.SEVERITY_COLORS["CRITICAL"],
            arrowprops=dict(arrowstyle="->", color=plotting.SEVERITY_COLORS["CRITICAL"]))

# (c) proveniência dos marcadores por assinatura
ax = fig.add_subplot(gs[0, 2])
prov = auditoria.set_index("assinatura")[
    ["n_consenso", "n_proxy", "n_adicionado", "n_problematico"]]
prov = prov.loc[prov.sum(axis=1).sort_values().index]
bottom = np.zeros(len(prov))
cores = [plotting.CATEGORICAL[2], plotting.CATEGORICAL[3],
         plotting.SEVERITY_COLORS["MINOR"], plotting.SEVERITY_COLORS["CRITICAL"]]
rotulos = ["consenso", "proxy", "adicionado", "problemático"]
for col, cor, rot in zip(prov.columns, cores, rotulos):
    ax.barh(range(len(prov)), prov[col], left=bottom, color=cor, label=rot,
            height=0.72, edgecolor=plotting.INK["surface"], linewidth=0.8)
    bottom += prov[col].to_numpy()
ax.set_yticks(range(len(prov))); ax.set_yticklabels(prov.index, fontsize=8)
ax.set_xlabel("Marcadores 'high' presentes")
ax.set_title("(c) Proveniência dos marcadores", loc="left", fontsize=11)
ax.legend(fontsize=7.5, ncol=2)
ax.grid(axis="x", color=plotting.INK["grid"], lw=0.7); ax.grid(axis="y", visible=False)

# (d) heatmap dos scores de polarização por cluster
ax = fig.add_subplot(gs[1, :2])
pol_cols = [c for c in adata.obs.columns if c.startswith("lit_pol_")]
mat = adata.obs.groupby(CLUSTER, observed=True)[pol_cols].mean()
matz = (mat - mat.mean()) / (mat.std() + 1e-9)
im = ax.imshow(matz.T.values, cmap=plotting.DIVERGING, aspect="auto",
               vmin=-2, vmax=2)
ax.set_xticks(range(len(matz.index)))
ax.set_xticklabels(matz.index, fontsize=8)
ax.set_yticks(range(len(pol_cols)))
ax.set_yticklabels([c.replace("lit_pol_", "") for c in pol_cols], fontsize=9)
ax.set_xlabel(f"cluster ({CLUSTER})")
ax.set_title("(d) Polarização funcional por cluster (z-score entre clusters)",
             loc="left", fontsize=11)
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.025, label="z-score")

# (e) citocinas recuperadas por cluster
ax = fig.add_subplot(gs[1, 2])
pos = positividade.drop(columns="n_celulas") * 100
im = ax.imshow(pos.T.values, cmap=plotting.SEQUENTIAL, aspect="auto")
ax.set_xticks(range(len(pos.index))); ax.set_xticklabels(pos.index, fontsize=8)
ax.set_yticks(range(pos.shape[1])); ax.set_yticklabels(pos.columns, fontsize=8)
ax.set_title("(e) Citocinas recuperadas\n(% de células positivas)", loc="left",
             fontsize=11)
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.04, label="% positivas")

# (f) scores de memória por cluster
ax = fig.add_subplot(gs[2, :2])
mem_cols = [c for c in adata.obs.columns if c.startswith("lit_mem_")]
matm = adata.obs.groupby(CLUSTER, observed=True)[mem_cols].mean()
matmz = (matm - matm.mean()) / (matm.std() + 1e-9)
im = ax.imshow(matmz.T.values, cmap=plotting.DIVERGING, aspect="auto",
               vmin=-2, vmax=2)
ax.set_xticks(range(len(matmz.index))); ax.set_xticklabels(matmz.index, fontsize=8)
ax.set_yticks(range(len(mem_cols)))
ax.set_yticklabels([c.replace("lit_mem_", "") for c in mem_cols], fontsize=9)
ax.set_xlabel(f"cluster ({CLUSTER})")
ax.set_title("(f) Eixo de diferenciação por cluster — reconstruído sem CD45RA/RO",
             loc="left", fontsize=11)
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.025, label="z-score")

# (g) síntese
ax = fig.add_subplot(gs[2, 2]); ax.axis("off")
n_nao_inf = sum(int(usados.get(r, 0)) for r in afetados)
txt = f"""SINTESE

BUGS DA MESMA FAMILIA
 broad_signatures    5 listas vazias
 memory_subsets     10/18 marcadores
                    nomes de proteina
 TEM                 pulada por completo

NAO MENSURAVEL NESTA TECNOLOGIA
 CD45RA / CD45RO    isoformas de PTPRC

NAO INFERIVEL DE PBMC
 GC-TFH, MZ-TFH     posicao anatomica
 tTreg vs pTreg     ontogenia
 -> {n_nao_inf:,} celulas ({n_nao_inf/adata.n_obs:.0%})

SCORES CALCULADOS
 literatura         {len(relatorio_lit[relatorio_lit['status']=='ok'])} de {len(relatorio_lit)}
 modular            {len(relatorio_mod[relatorio_mod['status']=='ok'])} de {len(relatorio_mod)}
 amplos (corrigido) {len(rel_broad[rel_broad['status']=='ok'])} de {len(rel_broad)}

nenhuma assinatura foi pulada
em silencio"""
ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, family="monospace",
        transform=ax.transAxes, color=plotting.INK["primary"])

fig.suptitle("R03 — Auditoria e correção das assinaturas de CD4⁺",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
plotting.savefig(fig, STAGE, "R03_auditoria_assinaturas",
                 description="Auditoria das assinaturas: bug do broad_signatures, "
                             "nomes de proteína em memory_subsets, proveniência dos "
                             "marcadores e scores por cluster nas duas famílias.",
                 source=SOURCE)
plt.show()

# %% [markdown]
# ## 7. Interpretação
#
# As três falhas encontradas são da mesma família — **assumir que uma estrutura
# contém o que se espera** — e todas falham em silêncio:
#
# 1. `broad_signatures` iterava chaves de dicionário; cinco listas vazias.
# 2. `memory_subsets_consensus` usava nomes de proteína; `TEM` inteiramente
#    perdida, as demais mutiladas.
# 3. As citocinas definidoras estavam ausentes do objeto (corrigido em R01).
#
# Nenhuma levantou exceção. Duas produziram *ausência* de resultado, que é mais
# difícil de notar do que resultado errado — num notebook longo, um painel que
# não aparece passa despercebido.
#
# Além dos bugs, a auditoria expõe dois limites que **não são erros de código**
# e não têm correção possível:
#
# * **CD45RA/CD45RO não são mensuráveis** em scRNA-seq 3'. O eixo naive↔memória
#   da citometria precisa ser reconstruído com outros genes, e o rótulo
#   resultante não é equivalente ao da citometria. Isso vale para qualquer
#   estudo com esta tecnologia, não é uma falha deste pipeline.
# * **Posição anatômica e ontogenia não estão no transcriptoma.** GC-TFH e
#   MZ-TFH exigem tecido linfoide; a amostra é PBMC. tTreg vs pTreg exige
#   marcadores que não funcionam em humano. Juntos, esses rótulos cobrem 8.605
#   células da anotação original.
#
# A proveniência dos marcadores (painel c) mostra onde a anotação original era
# frágil: TH9 tem 4 marcadores adicionados (SPI1, IRF4, BATF, CCR4) contra
# poucos de consenso — e SPI1 é fator mieloide dominante, com risco real de
# marcar contaminação em vez de TH9.
#
# ## 8. Limitações
#
# * O artigo do consenso não pôde ser lido. Módulos e códigos N/A/M/X/G, D/D_R
#   foram verificados por fontes secundárias; o resto vem da transcrição do
#   usuário. A classificação consenso/proxy/adicionado é avaliação deste
#   pipeline e é contestável marcador a marcador — por isso está numa tabela
#   versionada, não embutida no código.
# * `score_genes` compara com um conjunto controle de expressão semelhante, o
#   que é robusto, mas continua sensível ao tamanho da assinatura. Assinaturas
#   com 2–3 genes têm variância alta.
# * As citocinas recuperadas têm detecção de 0,1–0,7%. A fração de positivos
#   por cluster é informativa, mas com poucos positivos o intervalo de confiança
#   é largo; em R04/R05 isso entra como evidência de apoio, nunca como critério
#   único.
#
# ## 9. Conclusão
#
# Os scores das duas famílias estão calculados e versionados, com relatório
# explícito do que foi avaliado e do que não pôde ser. R04 usa o esquema
# convencional; R05, o modular. Nenhuma assinatura foi pulada em silêncio.

# %% [markdown]
# ## Versionamento da etapa

# %%
score_cols = [c for c in adata.obs.columns
              if c.startswith(("lit_mem_", "lit_pol_", "lit_st_", "mod_", "broad_"))]
print(f"colunas de score criadas: {len(score_cols)}")

versioning.save_obs(
    adata, STAGE, "signature_scores",
    columns=score_cols,
    description="Scores de assinatura das duas famílias (convencional da "
                "literatura e modular do consenso) mais os scores amplos com o "
                "bug do broad_signatures corrigido.",
    source=SOURCE, inputs=[str(BASE)],
    params={"layer": "log", "method": "sc.tl.score_genes", "ctrl_size": 50,
            "random_state": RS})

versioning.save_table(
    auditoria, STAGE, "signature_audit",
    description="Tabela da seção 14: por rótulo, marcadores presentes/ausentes, "
                "proveniência (consenso/proxy/adicionado/problemático), confiança "
                "e recomendação.",
    source=SOURCE)

versioning.save_table(
    comparacao_bug, STAGE, "broad_signatures_bug",
    description="Demonstração do bug da seção 16: nº de genes por grupo antes e "
                "depois da correção.",
    source=SOURCE)

versioning.save_table(
    memoria_bug, STAGE, "memory_signature_bug",
    description="Marcadores de memória perdidos por uso de nome de proteína em "
                "vez de símbolo de gene.",
    source=SOURCE)

versioning.save_table(
    nao_inferiveis, STAGE, "not_determinable",
    description="Propriedades que o consenso define mas que scRNA-seq de PBMC "
                "não pode informar, com a razão de cada uma.",
    source=SOURCE)

versioning.save_table(
    pd.concat([relatorio_lit, relatorio_mod.assign(familia="modular"),
               rel_broad.assign(familia="broad")], ignore_index=True),
    STAGE, "scoring_report",
    description="Relatório de cálculo de score por assinatura: quantos genes "
                "entraram e o que foi ou não avaliável.",
    source=SOURCE)

versioning.save_table(
    positividade.reset_index(), STAGE, "cytokine_positivity_by_cluster",
    description="Fração de células positivas por cluster para as 10 citocinas "
                "recuperadas em R01.",
    source=SOURCE)

versioning.save_table(
    log.to_frame().drop(columns="evidence"), STAGE, "issues",
    description="Problemas encontrados na auditoria das assinaturas.",
    source=SOURCE)

print()
print(log.summary().to_string())
log.show()
