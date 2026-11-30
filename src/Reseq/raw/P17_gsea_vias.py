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
# # P17 — Vias por população (GSEA: Reactome, KEGG e Hallmark) com a `anotacaoFinal_v2`
#
# **Perguntas.** (1) Que vias caracterizam cada população CD4⁺ da `anotacaoFinal_v2`, e cada
# família, comparada com as demais? (2) Que vias separam as Treg das T efetoras?
#
# **Método:** o mesmo pipeline da 1ª rodada (`analises_previas/P16_gsea_vias.py`), sem mudança de
# cálculo: o R é [functions/gsea_vias.R](../functions/gsea_vias.R), a cópia dos chunks do
# `GSEA.rmd` do espacial com as adaptações `[P16]` já documentadas no script arquivado:
#
# * `FindAllMarkers` (Wilcoxon/presto) no assay RNA (contagens SoupX, LogNormalize 1e4), **ranking
#   completo**: `logfc.threshold = 0`, `min.pct = 0`, `return.thresh = Inf`;
# * score `avg_log2FC × −log10(p_val)` (p bruto; p = 0 → menor p não nulo); BH do GSEA;
# * GSEA pré-ranqueado por cluster: `gsePathway` (Reactome), `gseKEGG`, `GSEA` com o Hallmark do
#   MSigDB; corte p.adj ≤ 0,05; filtro de redundância (Jaccard < 5 % no core enrichment, não no
#   Hallmark); 5 vias marcadoras por cluster sem repetir; painel, plot combinado e comparação direta.
#
# **Objeto:** `HEAVY_OUT/P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad` (30.933 CD4), com o
# "contaminante (γδ T / NK)" → Temra (Th1), como no P15 e no P16.
#
# **Execuções** (mesma estrutura da 1ª rodada; só os rótulos mudam):
#
# | execução | células | clusters | comparação direta |
# | --- | --- | --- | --- |
# | `familia` | 30.933 | 7 famílias (Tnaive, transição, Tcm, Tem, Temra, Tact, Treg) | Treg × Tact |
# | `anotacaoFinal_v2` | 30.933 | as 20 populações | eTreg (Eff) × Treg (Naive) |
# | `treg_teff_ampla` | Treg + Teff ampla | Treg × Teff (transição + Tcm + Tem + Temra + Tact) | Treg × Teff |
# | `treg_teff_estrita` | Treg + Teff estrita | Treg × Teff (Tact + Temra + Tem) | Treg × Teff |
# | `treg_teff_ampla_sinal_log10p`, `_log2fc` | = ampla | sensibilidade do score (mesmos marcadores) | Treg × Teff |
#
# A Teff ampla repete a da 1ª rodada (`grupo` memória + ativada + citotóxica, e a transição
# naive/Tcm estava em "memória"); a estrita repete a `anotacao` ativada + ativada (Th17) + citotóxica
# + Tem GZMK⁺. Com dois grupos, o "cluster contra o resto" é o contraste Treg × Teff, e a coluna Teff
# é o mesmo teste com o sinal trocado.
#
# **Limite.** É um GSEA de marcadores no nível da célula, com NS e ML juntos e as células como
# unidade: descreve o que distingue as populações, não o efeito do estímulo nem dos grupos clínicos.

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

NB = "P17_gsea_vias"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
FIG = config.FIGURES / NB
TAB = config.TABLES / NB
WORK = config.HEAVY_OUT / NB
ROT = "anotacaoFinal_v2"
log = issues.IssueLog(NB)
pd.set_option("display.width", 220)
N_WORKERS = 8

FAMILIAS = ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tem", "Temra", "Tact", "Treg"]
TEFF_AMPLA = ["transição Tnaive/Tcm", "Tcm", "Tem", "Temra", "Tact"]      # famílias
TEFF_ESTRITA = ["Tact", "Temra", "Tem"]                                   # famílias
COMPARAR_FINA = ["eTreg (Eff)", "Treg (Naive)"]


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Células

# %%
a = ad.read_h5ad(OBJ)
lab = a.obs[ROT].astype(str)
n_cont = int(lab.str.startswith("contami").sum())
lab = lab.where(~lab.str.startswith("contami"), "Temra (Th1)")
fam = lab.map(familia)
n_t = lab.value_counts()
ORD = sorted(n_t.index, key=lambda r: (FAMILIAS.index(familia(r)), -n_t[r]))
assert set(COMPARAR_FINA) <= set(ORD)
print(f"{a.n_obs:,} células · {n_cont} contaminantes → Temra (Th1)".replace(",", "."))

base = np.ones(a.n_obs, bool)
ampla = np.where(fam == "Treg", "Treg", np.where(fam.isin(TEFF_AMPLA), "Teff", ""))
estrita = np.where(fam == "Treg", "Treg", np.where(fam.isin(TEFF_ESTRITA), "Teff", ""))
EXECUCOES = {
    "familia": dict(mask=base, col="familia", valores=fam.to_numpy(), niveis=FAMILIAS, comparar=["Treg", "Tact"]),
    "anotacaoFinal_v2": dict(mask=base, col="anotacao", valores=lab.to_numpy(), niveis=ORD, comparar=COMPARAR_FINA),
    "treg_teff_ampla": dict(mask=ampla != "", col="treg_teff", valores=ampla,
                            niveis=["Treg", "Teff"], comparar=["Treg", "Teff"]),
    "treg_teff_estrita": dict(mask=estrita != "", col="treg_teff", valores=estrita,
                              niveis=["Treg", "Teff"], comparar=["Treg", "Teff"]),
}
for modo in ["sinal_log10p", "log2fc"]:
    EXECUCOES[f"treg_teff_ampla_{modo}"] = dict(EXECUCOES["treg_teff_ampla"], modo=modo,
                                                marcadores_de="treg_teff_ampla")
tam = {k: pd.Series(e["valores"][e["mask"]]).value_counts() for k, e in EXECUCOES.items()
       if k in ("familia", "treg_teff_ampla", "treg_teff_estrita")}
display(pd.DataFrame(tam).reindex(FAMILIAS + ["Teff"]).fillna(0).astype(int))
display(n_t.reindex(ORD).to_frame("células"))

# %% [markdown]
# ## 2. FindAllMarkers e GSEA, no R
#
# O KEGG é baixado da API do KEGG na hora (precisa de internet); o Reactome vem do `reactome.db` e o
# Hallmark do `msigdbr`. A tabela do FindAllMarkers é reaproveitada se o script rodar de novo.

# %%
for nome, e in EXECUCOES.items():
    if all((TAB / nome / f"gsea_{b}_completo.csv").exists() for b in ("reactome", "kegg", "hallmark")):
        print(f"== {nome}: já calculado, reaproveitado")
        continue
    if "marcadores_de" in e:
        (TAB / nome).mkdir(parents=True, exist_ok=True)
        shutil.copy(TAB / e["marcadores_de"] / "FindAllMarkers_results.csv", TAB / nome / "FindAllMarkers_results.csv")
    w = WORK / nome
    w.mkdir(parents=True, exist_ok=True)
    sub = a[e["mask"]]
    nomes = [f"c{i}" for i in range(sub.n_obs)]
    atlas.write_10x_h5(sub.layers["counts"], nomes, sub.var_names.astype(str),
                       sub.var["gene_symbol"].astype(str), w / "counts.h5")
    pd.DataFrame({"cell": nomes, e["col"]: e["valores"][e["mask"]],
                  "library_id": sub.obs["library_id"].astype(str).to_numpy()}).to_csv(w / "obs.csv", index=False)
    (w / "cluster_levels.txt").write_text("\t".join(e["niveis"]) + "\n")
    t0 = time.time()
    r = run_r("gsea_vias.R", [w, FIG / nome, TAB / nome, e["col"], ",".join(e["comparar"]), N_WORKERS,
                              e.get("modo", "ref")], timeout=10 * 3600)
    (w / "log_R.txt").write_text(r.stdout + "\n" + r.stderr)
    (w / "counts.h5").unlink(missing_ok=True)
    print(f"== {nome}: {sub.n_obs} células, {(time.time() - t0) / 60:.1f} min")
    print("\n".join(l for l in r.stdout.splitlines()
                    if l.startswith(("FindAllMarkers", "Wilcoxon", "Reactome", "KEGG", "Hallmark")) or "clusters (" in l))
    for p in sorted((FIG / nome).glob("*.png")):
        io.register(stage=NB, name=f"{nome}/{p.stem}", kind="figure", path=p, description=f"gsea_vias.R ({nome})")
    for p in sorted((TAB / nome).glob("*.csv")):
        io.register(stage=NB, name=f"{nome}/{p.stem}", kind="table", path=p, description=f"gsea_vias.R ({nome})")
del a

# %% [markdown]
# ## 3. Marcadores e vias significativas

# %%
BASES = [("Reactome", "gsea_reactome_completo.csv"), ("KEGG", "gsea_kegg_completo.csv"),
         ("Hallmark", "gsea_hallmark_completo.csv")]


def resumo(nome):
    niveis = EXECUCOES[nome]["niveis"]
    mk = pd.read_csv(TAB / nome / "FindAllMarkers_results.csv")
    out = mk.groupby("cluster").agg(genes=("gene", "size"))
    top = (mk[mk.avg_log2FC > 0].sort_values("p_val").groupby("cluster")["gene"]
             .apply(lambda s: ", ".join(s[~s.str.match(r"^(RP[LS]\d|MT-|ENSG)")].head(5))))
    for b, arq in BASES:
        d = pd.read_csv(TAB / nome / arq)
        s = d[d["p.adjust"] <= 0.05]
        out[f"{b} sig."] = s.groupby("cluster").size()
        out[f"{b} NES>0"] = s[s["NES"] > 0].groupby("cluster").size()
    out = out.reindex(niveis).fillna(0)
    out.iloc[:, :] = out.iloc[:, :].astype(int)
    out["top 5 marcadores (↑)"] = top.reindex(niveis)
    return out


for nome in ["familia", "anotacaoFinal_v2"]:
    r_ = resumo(nome)
    io.save_table(r_, NB, f"resumo_vias_{nome}", description=f"Genes ranqueados, vias significativas e marcadores ({nome})")
    with pd.option_context("display.max_colwidth", 70):
        display(r_)


def top_vias(nome, base, n=4):
    """As n vias de maior |NES| para cima e para baixo em cada cluster (p.adj ≤ 0,05)."""
    d = pd.read_csv(TAB / nome / f"gsea_{base}_completo.csv")
    d = d[d["p.adjust"] <= 0.05]
    linhas = []
    for cl in EXECUCOES[nome]["niveis"]:
        x = d[d.cluster == cl]
        up = x[x.NES > 0].nlargest(n, "NES")["Description"].tolist()
        dn = x[x.NES < 0].nsmallest(n, "NES")["Description"].tolist()
        linhas.append({"cluster": cl, "↑": " | ".join(up), "↓": " | ".join(dn)})
    return pd.DataFrame(linhas).set_index("cluster")


for nome in ["familia", "anotacaoFinal_v2"]:
    t = top_vias(nome, "hallmark")
    io.save_table(t, NB, f"top_hallmark_{nome}", description=f"Top Hallmark ↑/↓ por cluster ({nome})")
    with pd.option_context("display.max_colwidth", 120):
        display(t)

# %% [markdown]
# ## 4. Figuras por família e por população

# %%
for nome in ["familia", "anotacaoFinal_v2"]:
    for b in ["reactome", "kegg", "hallmark"]:
        p = FIG / nome / f"gsea_{b}_marcadoras_combinado.png"
        if p.exists():
            display(Image(filename=str(p), width=1100))

# %% [markdown]
# ## 5. Treg × T efetora
#
# Na coluna "Treg", NES > 0 = via mais alta na Treg do que na Teff.

# %%
def contraste(nome):
    linhas = []
    for b, arq in BASES:
        d = pd.read_csv(TAB / nome / arq)
        linhas.append(d[d["cluster"] == "Treg"][["ID", "Description", "setSize", "NES", "p.adjust"]].assign(base=b))
    return pd.concat(linhas, ignore_index=True)


lado = contraste("treg_teff_ampla").rename(columns={"NES": "NES ampla", "p.adjust": "p.adjust ampla"})
for run, suf in [("treg_teff_estrita", "estrita"), ("treg_teff_ampla_sinal_log10p", "sinal×log10p"),
                 ("treg_teff_ampla_log2fc", "log2FC")]:
    lado = lado.merge(contraste(run)[["base", "ID", "NES", "p.adjust"]].rename(
        columns={"NES": f"NES {suf}", "p.adjust": f"p.adjust {suf}"}), on=["base", "ID"], how="outer")
io.save_table(lado, NB, "treg_vs_teff_sensibilidade", index=False,
              description="Lado Treg do contraste Treg × Teff: Teff ampla (score do espacial), estrita e dois scores alternativos")
pcols = [c for c in lado.columns if c.startswith("p.adjust")]
ncols_ = [c for c in lado.columns if c.startswith("NES")]
n_sig = pd.DataFrame({c.replace("p.adjust ", ""): lado.groupby("base")[c].apply(lambda s: int((s <= 0.05).sum()))
                      for c in pcols})
print("vias com p.adj ≤ 0,05 no lado Treg, por ranking:"); display(n_sig)
sig_e = lado[(lado[pcols] <= 0.05).any(axis=1)]
for b in ["Hallmark", "KEGG", "Reactome"]:
    t = sig_e[sig_e["base"] == b].sort_values("NES ampla")
    conc = (np.sign(t[ncols_]).nunique(axis=1) == 1).sum()
    print(f"\n== {b}: {len(t)} vias com p.adj ≤ 0,05 em algum ranking; mesmo sinal nos quatro: {conc}")
    with pd.option_context("display.max_colwidth", 60, "display.width", 250):
        display(pd.concat([t.head(12), t.tail(12)]).drop_duplicates()[["Description", "setSize"] + ncols_ + pcols].round(3))

# %%
for run in ["treg_teff_ampla", "treg_teff_ampla_sinal_log10p"]:
    for b in ["hallmark", "kegg", "reactome"]:
        p = FIG / run / f"gsea_{b}_comparacao_Treg_vs_Teff.png"
        if p.exists():
            display(Image(filename=str(p), width=850))
for nome, comp in [("familia", "Treg_vs_Tact"), ("anotacaoFinal_v2", "_vs_".join(COMPARAR_FINA))]:
    for b in ["hallmark", "kegg", "reactome"]:
        p = FIG / nome / f"gsea_{b}_comparacao_{comp}.png"
        if p.exists():
            display(Image(filename=str(p), width=850))

# %% [markdown]
# ## Problemas encontrados

# %%
pequenos = n_t[n_t < 120]
log.add("MINOR", "seção 1", "populações com poucas células no GSEA",
        evidence="; ".join(f"{k}: {v} células" for k, v in pequenos.items()),
        impact="ranking ruidoso; as vias desses clusters são frágeis",
        recommendation="não interpretar vias de populações com < 120 células sem confirmação")
log.add("INFO", "geral", "células como unidade, NS e ML juntos",
        evidence="FindAllMarkers por célula", impact="p-valores inflados pela pseudorreplicação; o GSEA ordena, não testa pacientes",
        recommendation="efeito do estímulo/grupo clínico por pseudobulk, se for a pergunta")
issues.show(log.save())
