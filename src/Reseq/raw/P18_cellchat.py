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
# # P18 — Comunicação célula-célula (CellChat), foco Treg × T efetora
#
# **Pergunta.** Que sinais (ligante → receptor) as Treg mandam para as T efetoras e recebem delas, e
# como isso muda com o estímulo por *M. leprae*?
#
# **Método.** CellChat v2 (Jin et al. 2021 *Nat Commun* 12:1088; Jin et al. 2025 *Nat Protoc*), o
# fluxo padrão do tutorial, em [functions/cellchat.R](../functions/cellchat.R): banco CellChatDB humano
# sem "Non-protein Signaling"; probabilidade de comunicação pela média truncada (triMean) com 100
# permutações; `population.size = FALSE` (o tamanho do grupo não pesa: as proporções aqui dependem do
# paciente); interações com ≥ 10 células por grupo.
#
# **Grupos (9).** As famílias da `anotacaoFinal_v2` com a Treg dividida nos três estados do P10:
#
# | grupo | populações |
# | --- | --- |
# | Tnaive | Tnaive, Tnaive (IFN⁺), Tnaive (SOX4⁺) |
# | transição | shift Tnaive/Tcm |
# | Tcm | todas as Tcm |
# | Tem | Tem (GZMK⁺) |
# | Temra | Temra (Th1), com as 102 "γδ T / NK" (decisão do P14a) |
# | Tact | Tact, Tact (IFNG⁺), Tact (Th17), Tact (HLA-DR⁺) |
# | Treg naive, Treg ativada, eTreg | Treg (Naive), Treg (Act), eTreg (Eff) |
#
# **T efetora** = Tcm, Tem, Temra e Tact. Tnaive e transição entram na rede como contexto.
#
# **Três objetos:** todas as células; só NS; só ML. A comparação NS × ML usa o `mergeCellChat`.
#
# **Limites.**
# * Só há células T CD4: não há células apresentadoras. Sinais que dependem de APC (MHC-II de
#   monócito/B, CD80/CD86, ICOSL, CD40) aparecem só entre T, e a maior parte da comunicação real da
#   Treg não está aqui.
# * O CellChat junta as células dos 7 pacientes; o PB21 dá 41 % das células e o CTH97 a maioria das
#   Tact. As diferenças NS × ML são **descritivas** (sem repetição por paciente); os p-valores do
#   CellChat são de permutação de rótulos entre células, não entre pacientes.
# * A expressão de um par ligante-receptor é condição necessária, não prova de comunicação.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import time
import anndata as ad
import numpy as np
import pandas as pd
from IPython.display import Image, display

from functions import atlas, config, io, issues
from functions.droplets import run_r

NB = "P18_cellchat"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
FIG = config.FIGURES / NB
TAB = config.TABLES / NB
WORK = config.HEAVY_OUT / NB
ROT = "anotacaoFinal_v2"
log = issues.IssueLog(NB)
pd.set_option("display.width", 220)
N_WORKERS = 1      # sequencial: cada worker multisession custa ~2,5 GB (OOM com 6 e com 4)

GRUPOS = ["Tnaive", "transição", "Tcm", "Tem", "Temra", "Tact", "Treg naive", "Treg ativada", "eTreg"]
TREG = ["Treg naive", "Treg ativada", "eTreg"]
TEFF = ["Tcm", "Tem", "Temra", "Tact"]
ESP = {"Treg (Naive)": "Treg naive", "Treg (Act)": "Treg ativada", "eTreg (Eff)": "eTreg"}


def grupo(r: str) -> str:
    if r in ESP:
        return ESP[r]
    if r.startswith("contami"):
        return "Temra"
    if r.startswith("shift"):
        return "transição"
    return r.split(" (")[0].strip()


# %% [markdown]
# ## 1. Células e grupos

# %%
a = ad.read_h5ad(OBJ, backed="r")     # só obs/var na memória; as contagens são lidas na seção 2
o = a.obs
g = o[ROT].astype(str).map(grupo)
assert set(g) == set(GRUPOS), set(g) ^ set(GRUPOS)
tab_g = pd.crosstab(g, o["estimulo"].astype(str)).reindex(GRUPOS)
tab_g["total"] = tab_g.sum(axis=1)
io.save_table(tab_g, NB, "celulas_por_grupo", description="Células por grupo do CellChat e estímulo")
display(tab_g)
display(pd.crosstab(o[ROT].astype(str), g).loc[:, GRUPOS].replace(0, ""))

# %% [markdown]
# ## 2. CellChat (R)
#
# Os objetos ficam em `HEAVY_OUT/P18_cellchat/objetos/` e são reaproveitados se o script rodar de novo.

# %%
ent = WORK / "entrada"
if not (TAB / "comp_fluxo_por_via.csv").exists():
    ent.mkdir(parents=True, exist_ok=True)
    # Entrada mínima: X (lognorm 1e4 do SoupX, a normalização do CellChat) só nos genes do CellChatDB.
    # A matriz inteira no R estourou a memória (OOM). A lista de genes vem do próprio CellChat:
    # Rscript -e 'writeLines(sort(unique(extractGene(subsetDB(CellChatDB.human)))), "genes_cellchatdb.txt")'
    db_genes = set((ent / "genes_cellchatdb.txt").read_text().split())
    sym = pd.Index(ad.utils.make_index_unique(pd.Index(a.var["gene_symbol"].astype(str))))
    cols = np.where(sym.isin(db_genes))[0]
    X = a.X[:]
    Xs = X[:, cols].tocsr(); Xs.sort_indices()
    del X
    (ent / "dims.txt").write_text(f"{Xs.shape[1]} {Xs.shape[0]} {Xs.nnz}\n")
    (ent / "genes.txt").write_text("\n".join(sym[cols]) + "\n")
    (ent / "cells.txt").write_text("\n".join(a.obs_names.astype(str)) + "\n")
    Xs.indptr.astype("<i4").tofile(ent / "indptr.bin")
    Xs.indices.astype("<i4").tofile(ent / "indices.bin")
    Xs.data.astype("<f4").tofile(ent / "data.bin")
    print(f"entrada: {Xs.shape[1]} genes do CellChatDB (de {len(db_genes)}) × {Xs.shape[0]} células")
    del Xs
    pd.DataFrame({"cell": a.obs_names.astype(str), "grupo": g.to_numpy(),
                  "estimulo": o["estimulo"].astype(str).to_numpy(),
                  "library_id": o["library_id"].astype(str).to_numpy()}).to_csv(ent / "obs.csv", index=False)
    (ent / "grupos.txt").write_text("\t".join(GRUPOS) + "\n")
    (ent / "treg.txt").write_text("\t".join(TREG) + "\n")
    (ent / "teff.txt").write_text("\t".join(TEFF) + "\n")
    import gc; gc.collect()
    t0 = time.time()
    r = run_r("cellchat.R", [ent, FIG, TAB, WORK / "objetos", N_WORKERS], timeout=8 * 3600)
    (WORK / "log_R.txt").write_text(r.stdout + "\n" + r.stderr)
    print(f"CellChat: {(time.time() - t0) / 60:.1f} min")
    print("\n".join(l for l in r.stdout.splitlines() if l.startswith(">>>")))
    erros = [l for l in r.stderr.splitlines() if l.startswith("!!!")]
    if erros:
        print("figuras que falharam:\n" + "\n".join(erros))
    for p in sorted(FIG.glob("*.png")):
        io.register(stage=NB, name=p.stem, kind="figure", path=p, description="cellchat.R")
    for p in sorted(TAB.glob("*.csv")):
        io.register(stage=NB, name=p.stem, kind="table", path=p, description="cellchat.R")
a.file.close()
del a

# %% [markdown]
# ## 3. A rede: quem fala com quem

# %%
for nome in ["todas", "NS", "ML"]:
    n_ = pd.read_csv(TAB / f"{nome}_numero.csv", index_col=0).reindex(index=GRUPOS, columns=GRUPOS)
    w_ = pd.read_csv(TAB / f"{nome}_forca.csv", index_col=0).reindex(index=GRUPOS, columns=GRUPOS)
    resumo = pd.DataFrame({"emite (n)": n_.sum(axis=1), "recebe (n)": n_.sum(axis=0),
                           "emite (força)": w_.sum(axis=1), "recebe (força)": w_.sum(axis=0)})
    print(f"== {nome}")
    display(resumo.round(3))
display(Image(filename=str(FIG / "todas_01_rede_agregada.png"), width=1000))

# %% [markdown]
# ## 4. Treg → T efetora e T efetora → Treg (pares ligante-receptor)

# %%
df = pd.read_csv(TAB / "todas_interacoes_LR.csv")


def lado(src, tgt):
    x = df[df.source.isin(src) & df.target.isin(tgt)]
    return (x.groupby(["pathway_name", "interaction_name_2"])
              .agg(prob_max=("prob", "max"), pares_de_grupos=("prob", "size"),
                   emissores=("source", lambda s: ", ".join(sorted(set(s)))),
                   receptores=("target", lambda s: ", ".join(sorted(set(s)))))
              .sort_values("prob_max", ascending=False).reset_index())


for nome, (s, t) in {"Treg_para_Teff": (TREG, TEFF), "Teff_para_Treg": (TEFF, TREG)}.items():
    x = lado(s, t)
    io.save_table(x, NB, f"pares_{nome}", index=False, description=f"Pares L-R significativos {nome} (todas as células)")
    print(f"== {nome}: {len(x)} pares L-R")
    with pd.option_context("display.max_colwidth", 60):
        display(x.head(25).round(4))
    display(Image(filename=str(FIG / f"todas_0{4 if nome.startswith('Treg') else 5}_bolhas_{nome}.png"), width=1000))

# %% [markdown]
# ## 5. Vias: papel de cada grupo

# %%
fl = pd.read_csv(TAB / "todas_fluxo_vias.csv")
display(fl.head(25).round(3))
vias = pd.read_csv(TAB / "todas_interacoes_vias.csv")
treg_vias = (vias[vias.source.isin(TREG) | vias.target.isin(TREG)]
             .assign(direcao=lambda d: np.where(d.source.isin(TREG), "Treg emite", "Treg recebe"))
             .groupby(["pathway_name", "direcao"])["prob"].sum().unstack(fill_value=0)
             .sort_values("Treg emite", ascending=False))
io.save_table(treg_vias, NB, "vias_treg", description="Soma da probabilidade por via, Treg emitindo e recebendo")
display(treg_vias.head(20).round(3))
for f in ["todas_06_papel_emissor_receptor.png", "todas_07_papel_por_via.png"]:
    display(Image(filename=str(FIG / f), width=1000))

# %% [markdown]
# ## 6. Estímulo: NS × ML
#
# Descritivo: CellChat por condição, células dos 7 pacientes juntas.

# %%
comp = pd.read_csv(TAB / "comp_fluxo_por_via.csv")
display(comp.head(40))
for f in ["comp_01_total_interacoes.png", "comp_02_diferenca_rede.png", "comp_04_fluxo_por_via.png",
          "comp_05_bolhas_Treg_para_Teff.png"]:
    if (FIG / f).exists():
        display(Image(filename=str(FIG / f), width=1000))

# %% [markdown]
# ## Problemas encontrados

# %%
log.add("MAJOR", "geral", "sem células apresentadoras de antígeno",
        evidence="objeto só com CD4 (P09 removeu B, monócito e outras linhagens)",
        impact="a comunicação APC → T e T → APC (MHC-II, CD80/CD86, ICOSL, CD40) não é estimada",
        recommendation="se a pergunta for Treg × APC, usar o objeto do P05 com os contaminantes")
log.add("MAJOR", "seção 6", "NS × ML sem repetição por paciente",
        evidence="CellChat por condição junta as células; PB21 = 41 % das células, CTH97 = maioria das Tact",
        impact="as diferenças são descritivas e podem refletir um paciente",
        recommendation="confirmar vias de interesse por paciente (expressão dos pares por biblioteca)")
issues.show(log.save())
