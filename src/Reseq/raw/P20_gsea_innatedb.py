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
# # P20 — GSEA com o InnateDB (e as bases de vias que ele integra)
#
# **Pergunta.** As bases voltadas para imunidade e sinalização de citocinas separam melhor o que já
# vimos? (1) **ML × NS**: o estímulo induz IFN-γ/STAT1 e IL-2/STAT5 (P14a); (2) **Treg × Teff
# ampla**: Treg ↑ interferon e MHC-II, Teff ↑ tradução (P17).
#
# **O que é o InnateDB aqui.** O InnateDB (v5.4) não distribui um arquivo de vias: só interações e a
# **lista curada de genes da imunidade inata** (1.040 genes humanos, `innatedb_curated_genes.xls`).
# As vias que ele mostra no site são cópias de KEGG, Reactome, PID, NetPath, INOH e BioCarta de
# 7/12/2014. Por isso:
#
# * **InnateDB curated genes**: um conjunto só (o GSEA diz se a imunidade inata, como um todo, está
#   deslocada para um lado do ranking);
# * **PID, BioCarta e WikiPathways** (MSigDB 2026.1, via `msigdbr`): as fontes que o InnateDB integra e
#   que o P17 não testou, em versão atual. O WikiPathways traz as vias do NetPath (IL-2, IL-7, IFN tipo
#   I/II …). KEGG e Reactome já estão no P17 e não são repetidos (para Treg × Teff); o INOH não está
#   no MSigDB.
#
# **Método:** o do P17, sem mudança: `FindAllMarkers` (Wilcoxon, ranking completo), score
# `avg_log2FC × −log10(p bruto)`, GSEA pré-ranqueado, BH, Jaccard 5 % (não no InnateDB, que é um
# conjunto só), 5 vias marcadoras por cluster. O R é [functions/gsea_bases_extra.R](../functions/gsea_bases_extra.R),
# que carrega as funções do `gsea_vias.R`.
#
# **Execuções.**
#
# | execução | células | contraste | FindAllMarkers |
# | --- | --- | --- | --- |
# | `ml_vs_ns` | 30.933 | ML × NS (todas as CD4) | novo (o `gsea_vias.R` roda também Reactome/KEGG/Hallmark) |
# | `treg_teff_ampla` | Treg + Teff ampla | Treg × Teff | o do P17 |
#
# **Limite.** Células como unidade (NS e ML de 7 pacientes); o GSEA ordena vias, não testa pacientes.
# Para ML × NS, a evidência por paciente está no P14a (consistência 7/7).

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import shutil
import time
import anndata as ad
import numpy as np
import pandas as pd
from IPython.display import Image, display

from functions import atlas, config, io, issues
from functions.droplets import run_r

NB = "P20_gsea_innatedb"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
FIG = config.FIGURES / NB
TAB = config.TABLES / NB
WORK = config.HEAVY_OUT / NB
REF = WORK / "referencias"
P17_TAB = config.TABLES / "P17_gsea_vias"
log = issues.IssueLog(NB)
pd.set_option("display.width", 220)
N_WORKERS = 8
BASES_EXTRA = ["innatedb", "pid", "biocarta", "wikipathways"]

# %% [markdown]
# ## 1. Lista do InnateDB
#
# Baixada de `https://www.innatedb.com/download/innatedb_curated_genes.xls` e convertida para CSV
# (`REF/FONTE.txt` tem a data e o md5). Ler `.xls` precisa do `xlrd`, que não está no ambiente; se o
# CSV faltar, o script baixa e tenta converter.

# %%
csv_idb = REF / "innatedb_curated_genes.csv"
if not csv_idb.exists():
    import urllib.request
    REF.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://www.innatedb.com/download/innatedb_curated_genes.xls",
                               REF / "innatedb_curated_genes.xls")
    pd.read_excel(REF / "innatedb_curated_genes.xls").rename(columns={
        "InnateDB Gene ID": "innatedb_id", "Gene Symbol": "gene_symbol", "Species": "species",
        "PubMED ID": "pubmed", "Annotation": "annotation"}).to_csv(csv_idb, index=False)   # precisa do xlrd
idb = pd.read_csv(csv_idb)
print((REF / "FONTE.txt").read_text() if (REF / "FONTE.txt").exists() else "")

a = ad.read_h5ad(OBJ)
sym = set(a.var["gene_symbol"].astype(str))
g_idb = set(idb.loc[idb["species"] == 9606, "gene_symbol"].str.upper())
print(f"InnateDB: {len(g_idb)} genes humanos, {len(g_idb & sym)} no objeto")

# %% [markdown]
# ## 2. Contrastes e GSEA

# %%
lab = a.obs["anotacaoFinal_v2"].astype(str)
lab = lab.where(~lab.str.startswith("contami"), "Temra (Th1)")
cond = np.where(a.obs["estimulo"].astype(str) == "estimulado", "ML", "NS")
print(pd.Series(cond).value_counts().to_dict())

# ML × NS: FindAllMarkers novo, pelo gsea_vias.R (que também roda Reactome, KEGG e Hallmark)
nome = "ml_vs_ns"
if not (TAB / nome / "FindAllMarkers_results.csv").exists():
    w = WORK / nome
    w.mkdir(parents=True, exist_ok=True)
    nomes = [f"c{i}" for i in range(a.n_obs)]
    atlas.write_10x_h5(a.layers["counts"], nomes, a.var_names.astype(str),
                       a.var["gene_symbol"].astype(str), w / "counts.h5")
    pd.DataFrame({"cell": nomes, "condicao": cond,
                  "library_id": a.obs["library_id"].astype(str).to_numpy()}).to_csv(w / "obs.csv", index=False)
    (w / "cluster_levels.txt").write_text("ML\tNS\n")
    t0 = time.time()
    r = run_r("gsea_vias.R", [w, FIG / nome, TAB / nome, "condicao", "ML,NS", N_WORKERS, "ref"], timeout=10 * 3600)
    (w / "log_R_vias.txt").write_text(r.stdout + "\n" + r.stderr)
    (w / "counts.h5").unlink(missing_ok=True)
    print(f"== {nome} (Reactome/KEGG/Hallmark): {(time.time() - t0) / 60:.1f} min")
del a

# Treg × Teff ampla: o FindAllMarkers do P17
(TAB / "treg_teff_ampla").mkdir(parents=True, exist_ok=True)
if not (TAB / "treg_teff_ampla" / "FindAllMarkers_results.csv").exists():
    shutil.copy(P17_TAB / "treg_teff_ampla" / "FindAllMarkers_results.csv", TAB / "treg_teff_ampla")

EXEC = {"ml_vs_ns": ["ML", "NS"], "treg_teff_ampla": ["Treg", "Teff"]}
for nome, niveis in EXEC.items():
    if all((TAB / nome / f"gsea_{b}_completo.csv").exists() for b in BASES_EXTRA):
        print(f"== {nome}: bases extras já calculadas, reaproveitadas")
        continue
    t0 = time.time()
    r = run_r("gsea_bases_extra.R", [TAB / nome / "FindAllMarkers_results.csv", FIG / nome, TAB / nome,
                                     csv_idb, ",".join(niveis), ",".join(niveis), "ref"], timeout=4 * 3600)
    (WORK / nome).mkdir(parents=True, exist_ok=True)
    (WORK / nome / "log_R_extra.txt").write_text(r.stdout + "\n" + r.stderr)
    print(f"== {nome} (bases extras): {(time.time() - t0) / 60:.1f} min")
    print("\n".join(l for l in r.stdout.splitlines() if "significativas" in l or l.startswith("==")))
for nome in EXEC:
    for p in sorted((FIG / nome).glob("*.png")):
        io.register(stage=NB, name=f"{nome}/{p.stem}", kind="figure", path=p, description=f"GSEA ({nome})")
    for p in sorted((TAB / nome).glob("*.csv")):
        io.register(stage=NB, name=f"{nome}/{p.stem}", kind="table", path=p, description=f"GSEA ({nome})")

# %% [markdown]
# ## 3. Resumo
#
# Lado de referência: **ML** em `ml_vs_ns` e **Treg** em `treg_teff_ampla` (NES > 0 = mais alto em ML /
# na Treg). Com dois grupos, o outro lado é o mesmo teste com o sinal trocado.

# %%
TODAS = {"Reactome": "reactome", "KEGG": "kegg", "Hallmark": "hallmark", "InnateDB": "innatedb",
         "PID": "pid", "BioCarta": "biocarta", "WikiPathways": "wikipathways"}
LADO = {"ml_vs_ns": "ML", "treg_teff_ampla": "Treg"}


def carrega(nome, base):
    arq = (TAB if (TAB / nome / f"gsea_{base}_completo.csv").exists() else P17_TAB) / nome / f"gsea_{base}_completo.csv"
    if not arq.exists():
        return None
    d = pd.read_csv(arq)
    if "cluster" not in d:        # GSEA sem nenhum resultado (ver seção 3b)
        return pd.DataFrame(columns=["ID", "Description", "setSize", "NES", "pvalue", "p.adjust", "cluster"])
    return d[d["cluster"].astype(str) == LADO[nome]]


cont = {}
for nome in EXEC:
    linhas = {}
    for rot, b in TODAS.items():
        d = carrega(nome, b)
        if d is None:
            continue
        s = d[d["p.adjust"] <= 0.05]
        linhas[rot] = {"testadas": len(d), "sig.": len(s), f"↑ {LADO[nome]}": int((s.NES > 0).sum()),
                       f"↓ {LADO[nome]}": int((s.NES < 0).sum())}
    cont[nome] = pd.DataFrame(linhas).T
    print(f"\n== {nome}"); display(cont[nome])

print("\nInnateDB pelo GSEA (conjunto único de 850 genes):")
display(pd.concat({n: carrega(n, "innatedb")[["setSize", "NES", "pvalue", "p.adjust"]] for n in EXEC}).round(4))

# %% [markdown]
# ### 3b. InnateDB por teste de posto
#
# No ML × NS o GSEA do InnateDB não tem p: o ranking é desequilibrado (≈ 200 genes ↑ ML contra ≈ 3.000
# ↓), e conjuntos aleatórios de 850 genes quase nunca têm ES positivo. A nula do GSEA, separada por
# sinal, fica vazia (o fgsea devolve NA; o ES observado é +0,39). Para um conjunto único e grande, o
# teste adequado é de posto: **Mann-Whitney** do score de ranking (o mesmo do GSEA) dos genes do
# InnateDB contra os demais genes, e **Fisher** da fração de genes do InnateDB entre os que sobem e entre
# os que caem (p_val_adj < 0,05 e |log2FC| > 0,25, o padrão do Seurat). Mesmas limitações do GSEA:
# células como unidade.

# %%
from scipy.stats import fisher_exact, mannwhitneyu

lin, top_idb = [], {}
for nome in EXEC:
    mk = pd.read_csv(TAB / nome / "FindAllMarkers_results.csv")
    mk = mk[mk["cluster"].astype(str) == LADO[nome]].copy()
    p_min = mk.loc[mk["p_val"] > 0, "p_val"].min()
    mk["score"] = mk["avg_log2FC"] * -np.log10(mk["p_val"].clip(lower=p_min))
    mk["innatedb"] = mk["gene"].str.upper().isin(g_idb)
    dentro, fora = mk.loc[mk["innatedb"], "score"], mk.loc[~mk["innatedb"], "score"]
    sobe = (mk["p_val_adj"] < 0.05) & (mk["avg_log2FC"] > 0.25)
    desce = (mk["p_val_adj"] < 0.05) & (mk["avg_log2FC"] < -0.25)
    linha = {"contraste": nome, "genes InnateDB": int(mk["innatedb"].sum()),
             "mediana score InnateDB": dentro.median(), "mediana score demais": fora.median(),
             "Mann-Whitney p": mannwhitneyu(dentro, fora).pvalue}
    for rot, m in [(f"↑ {LADO[nome]}", sobe), (f"↓ {LADO[nome]}", desce)]:
        tab2 = pd.crosstab(m, mk["innatedb"]).reindex(index=[True, False], columns=[True, False], fill_value=0)
        orr, p = fisher_exact(tab2.to_numpy())
        linha[f"{rot}: % InnateDB"] = 100 * tab2.loc[True, True] / max(tab2.loc[True].sum(), 1)
        linha[f"{rot}: OR"], linha[f"{rot}: Fisher p"] = orr, p
    linha["% InnateDB no fundo"] = 100 * mk["innatedb"].mean()
    lin.append(linha)
    x = mk[mk["innatedb"]]
    top_idb[nome] = pd.DataFrame({f"↑ {LADO[nome]}": x.nlargest(20, "score")["gene"].to_numpy(),
                                  f"↓ {LADO[nome]}": x.nsmallest(20, "score")["gene"].to_numpy()})
teste_idb = pd.DataFrame(lin).set_index("contraste").T
io.save_table(teste_idb.reset_index(), NB, "innatedb_teste_posto", index=False,
              description="InnateDB curated genes: Mann-Whitney do score e Fisher entre genes que sobem/caem")
display(teste_idb)
for nome, t in top_idb.items():
    print(f"\n== {nome}: genes do InnateDB nos extremos do ranking"); display(t.T)


def top(nome, base, n=12):
    d = carrega(nome, base)
    d = d[d["p.adjust"] <= 0.05]
    return (pd.concat([d.nlargest(n, "NES"), d.nsmallest(n, "NES")]).drop_duplicates("ID")
            .sort_values("NES", ascending=False)[["Description", "setSize", "NES", "p.adjust"]])


for nome in EXEC:
    for rot in ["WikiPathways", "PID", "BioCarta"]:
        t = top(nome, TODAS[rot])
        io.save_table(t, NB, f"top_{TODAS[rot]}_{nome}", index=False, description=f"Top {rot} ({nome}, lado {LADO[nome]})")
        print(f"\n== {nome} · {rot} (NES > 0 = ↑ {LADO[nome]})")
        with pd.option_context("display.max_colwidth", 70):
            display(t.round(4))

# %% [markdown]
# ## 4. Vias de citocinas que separam IL-2/STAT5 de IFN-γ
#
# As vias do WikiPathways/NetPath e do PID com nome de citocina ou interferon, nos dois contrastes.

# %%
padrao = r"\bIL2\b|IL 2\b|IL7|IL 7|IL12|IL 12|IL15|IL 15|IL21|IL 21|IL27|IL 27|INTERFERON|IFN|STAT5|STAT1|TNF|TCR|CD28|CTLA4|IL2 STAT5|IL2 1PATHWAY|IL2 PI3K"
lin = []
for nome in EXEC:
    for rot in ["WikiPathways", "PID", "BioCarta"]:
        d = carrega(nome, TODAS[rot])
        x = d[d["Description"].str.contains(padrao, case=False, regex=True)]
        lin.append(x[["Description", "setSize", "NES", "p.adjust"]].assign(base=rot, contraste=nome))
cit = pd.concat(lin)
tab_cit = cit.pivot_table(index=["base", "Description"], columns="contraste", values=["NES", "p.adjust"])
tab_cit = tab_cit[(tab_cit["p.adjust"] <= 0.05).any(axis=1)].sort_values(("NES", "ml_vs_ns"), ascending=False)
io.save_table(tab_cit.reset_index(), NB, "vias_citocinas", index=False,
              description="Vias de citocinas/interferon/TCR (WikiPathways, PID, BioCarta) nos dois contrastes")
with pd.option_context("display.max_colwidth", 70, "display.max_rows", 200):
    display(tab_cit.round(4))

# %% [markdown]
# ## 5. Figuras

# %%
for nome in EXEC:
    for b in ["wikipathways", "pid", "biocarta", "hallmark", "reactome"]:
        for p in sorted((FIG / nome).glob(f"gsea_{b}_comparacao_*.png")):
            display(Image(filename=str(p), width=850))

# %% [markdown]
# ## Problemas encontrados

# %%
log.add("INFO", "seção 1", "InnateDB não distribui vias",
        evidence="download só de interações e da lista curada; vias = cópias de 2014 de KEGG/Reactome/PID/NetPath/INOH/BioCarta",
        impact="o 'InnateDB' entra como um conjunto único; as vias vêm do MSigDB 2026.1 (PID, BioCarta, WikiPathways)",
        recommendation="citar como 'InnateDB curated innate immunity genes' + MSigDB C2:CP")
log.add("INFO", "geral", "células como unidade, NS e ML juntos",
        evidence="FindAllMarkers por célula", impact="p-valores inflados pela pseudorreplicação",
        recommendation="efeito do estímulo por paciente: P14a (consistência 7/7) ou pseudobulk pareado")
issues.show(log.save())
