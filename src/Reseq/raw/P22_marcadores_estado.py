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
# # P22 — Tabela de marcadores por estado celular (`anotacaoFinal_v2`)
#
# **Pergunta.** Que genes distinguem cada uma das 20 populações CD4⁺ da `anotacaoFinal_v2`, para cima
# (**high**: o gene é mais expresso nesse estado do que no resto) e para baixo (**low**: o gene é
# expresso nos outros estados e cai neste)? Ex.: Treg = CTLA4 high, IKZF2 high, CD40LG low.
#
# **Objeto:** `reseq_cd4_final_v2.h5ad` (`X` = lognorm das contagens SoupX). As 102 células
# "contaminante (γδ T / NK)" ficam **fora** (nem como grupo nem como referência).
#
# **Método.** Wilcoxon de cada estado contra todas as outras células (`rank_genes_groups`),
# sobre os genes detectados em ≥ 1 % das células, sem ribossomais, mitocondriais, ENSG sem símbolo, LNCRNA,
# LINC e antisenso. Um gene entra como marcador quando:
#
# | | high | low |
# | --- | --- | --- |
# | p ajustado (BH) | < 0,05 | < 0,05 |
# | log2FC | ≥ 0,5 | ≤ −0,5 |
# | detecção | ≥ 20 % no estado | ≥ 20 % no resto |
# | diferença de detecção | estado − resto ≥ 10 p.p. | resto − estado ≥ 10 p.p. |
#
# Entre os que passam, ficam os 5 com a **maior diferença de detecção** (high: estado − resto;
# low: resto − estado), o que privilegia o gene específico do estado ao gene apenas abundante. Quando
# menos de 5 passam, fica o que passou.
#
# **Concordância entre pacientes.** O teste usa a célula como unidade e PB21 dá 41 % das células.
# Para cada marcador, conta-se em quantos pacientes (com ≥ 10 células no estado) a diferença
# estado − resto, calculada dentro do paciente, tem o mesmo sinal. É descritivo: mostra se o
# marcador é de um paciente ou da população.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from IPython.display import display

from functions import config, io, plotting
from functions import fmt as F

plotting.apply_style()
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)

NB = "P22_marcadores_estado"
OBJ = "/home/pedrovp/singleCellTaru_claude/reseq_raw/P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad"
ROT = "anotacaoFinal_v2"
INK = plotting.INK
N_TOP = 5
PADJ, LFC, PCT_MIN, PCT_DIF = 0.05, 0.5, 0.20, 0.10
MIN_CEL_PAC = 10
EXCLUI = r"^(RP[LS]\d|MT-|ENSG|LINC|LNCRNA|.*-AS\d)"

ORDEM = ["Tnaive (SOX4⁺)", "Tnaive", "Tnaive (IFN⁺)", "shift Tnaive/Tcm",
         "Tcm", "Tcm (Th0)", "Tcm (Th1)", "Tcm (Th2)", "Tcm (Th17)", "Tcm (Tfh)", "Tcm (GZMK⁺)",
         "Tem (GZMK⁺)", "Temra (Th1)",
         "Tact", "Tact (IFNG⁺)", "Tact (Th17)", "Tact (HLA-DR⁺)",
         "Treg (Naive)", "Treg (Act)", "eTreg (Eff)"]


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Células e genes

# %%
a = ad.read_h5ad(OBJ)
lab = a.obs[ROT].astype(str)
cont = lab.str.startswith("contami")
print(f"contaminante removido: {int(cont.sum())} células")
a = a[~cont.to_numpy()].copy()
a.obs[ROT] = pd.Categorical(a.obs[ROT].astype(str), categories=ORDEM)
assert a.obs[ROT].notna().all(), set(a.obs[ROT].astype(str)) - set(ORDEM)

b = ad.AnnData(X=a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X),
               obs=a.obs[[ROT, "patient", "library_id"]].copy())
b.var_names = a.var["gene_symbol"].astype(str).values
b.var_names_make_unique()
det = np.asarray((b.X > 0).mean(axis=0)).ravel()
manter = (det >= 0.01) & ~b.var_names.str.match(EXCLUI)
b = b[:, manter].copy()
n_cel = b.obs[ROT].value_counts().reindex(ORDEM)
print(f"{F.n(b.n_obs)} células · {F.n(b.n_vars)} genes testados (≥ 1 % de detecção, sem RP/MT/ENSG/LINC/AS)")

# %% [markdown]
# ## 2. Wilcoxon de cada estado contra o resto

# %%
sc.tl.rank_genes_groups(b, ROT, method="wilcoxon", pts=True, key_added="rgg", n_genes=b.n_vars)
res = sc.get.rank_genes_groups_df(b, group=None, key="rgg")
res = res.rename(columns={"group": "estado", "names": "gene", "logfoldchanges": "log2FC",
                          "pvals_adj": "padj", "pct_nz_group": "pct_estado", "pct_nz_reference": "pct_resto"})
res["estado"] = res["estado"].astype(str)


def escolhe(d: pd.DataFrame, direcao: str) -> pd.DataFrame:
    if direcao == "high":
        ok = (d.padj < PADJ) & (d.log2FC >= LFC) & (d.pct_estado >= PCT_MIN) & (d.pct_estado - d.pct_resto >= PCT_DIF)
        d = d[ok].assign(dif=d.pct_estado - d.pct_resto)
    else:
        ok = (d.padj < PADJ) & (d.log2FC <= -LFC) & (d.pct_resto >= PCT_MIN) & (d.pct_resto - d.pct_estado >= PCT_DIF)
        d = d[ok].assign(dif=d.pct_resto - d.pct_estado)
    return d.sort_values(["dif", "scores"], ascending=[False, direcao == "low"]).head(N_TOP)


sel = []
for est in ORDEM:
    d = res[res.estado == est]
    for direcao in ("high", "low"):
        s = escolhe(d, direcao).copy()
        s["direcao"], s["posto"] = direcao, np.arange(1, len(s) + 1)
        sel.append(s)
sel = pd.concat(sel, ignore_index=True)
print(sel.groupby(["estado", "direcao"]).size().unstack().reindex(ORDEM).fillna(0).astype(int).T.to_string())

# %% [markdown]
# ## 3. Concordância entre pacientes

# %%
X = b.X
pac = b.obs["patient"].astype(str).to_numpy()
est_cel = b.obs[ROT].astype(str).to_numpy()
gidx = {g: i for i, g in enumerate(b.var_names)}


def media(mask, cols):
    return np.asarray(X[mask][:, cols].mean(axis=0)).ravel()


conc = []
for est, d in sel.groupby("estado", sort=False):
    cols = [gidx[g] for g in d["gene"]]
    sinal = np.where(d["direcao"] == "high", 1, -1)
    acerto, total = np.zeros(len(cols), int), 0
    for p in config.PATIENTS:
        m_est = (est_cel == est) & (pac == p)
        m_rest = (est_cel != est) & (pac == p)
        if m_est.sum() < MIN_CEL_PAC or m_rest.sum() < MIN_CEL_PAC:
            continue
        total += 1
        acerto += (np.sign(media(m_est, cols) - media(m_rest, cols)) == sinal).astype(int)
    conc.append(pd.DataFrame({"estado": est, "gene": d["gene"].values, "direcao": d["direcao"].values,
                              "pacientes_concordantes": acerto, "pacientes_avaliados": total}))
conc = pd.concat(conc, ignore_index=True)
sel = sel.merge(conc, on=["estado", "gene", "direcao"])
sel["familia"] = sel["estado"].map(familia)
sel["n_celulas"] = sel["estado"].map(n_cel).astype(int)

longa = sel[["familia", "estado", "n_celulas", "direcao", "posto", "gene", "log2FC", "pct_estado", "pct_resto",
             "scores", "padj", "pacientes_concordantes", "pacientes_avaliados"]].copy()
longa["estado"] = pd.Categorical(longa["estado"], categories=ORDEM)
longa = longa.sort_values(["estado", "direcao", "posto"]).reset_index(drop=True)
io.save_table(longa.round(4), NB, "marcadores_longa", index=False,
              description="Até 5 marcadores high e 5 low por estado (anotacaoFinal_v2, sem contaminante), com estatísticas")

# %% [markdown]
# ## 4. Tabela-resumo

# %%
def fmt_lista(d, direcao):
    d = d[d.direcao == direcao].sort_values("posto")
    if d.empty:
        return "—"
    return ", ".join(f"{g} {direcao}" for g in d["gene"])


def fmt_conc(d):
    return ", ".join(f"{g} {k}/{n}" for g, k, n in zip(d.gene, d.pacientes_concordantes, d.pacientes_avaliados))


resumo = pd.DataFrame([{
    "família": familia(est),
    "estado": est,
    "células": int(n_cel[est]),
    "marcadores high": fmt_lista(longa[longa.estado == est], "high"),
    "marcadores low": fmt_lista(longa[longa.estado == est], "low"),
    "n high / low": f"{(longa[longa.estado == est].direcao == 'high').sum()} / "
                    f"{(longa[longa.estado == est].direcao == 'low').sum()}",
    "concordância (pacientes)": fmt_conc(longa[longa.estado == est]),
} for est in ORDEM])
io.save_table(resumo, NB, "marcadores_resumo", index=False,
              description="Resumo: marcadores high e low por estado (anotacaoFinal_v2, sem contaminante)")
display(resumo.drop(columns="concordância (pacientes)"))

# %% [markdown]
# ## 5. Dot plot dos marcadores
#
# Linhas = estados; colunas = genes, na ordem em que aparecem como marcador. Tamanho = fração de
# células do estado que detectam o gene; cor = média da lognorm, escalada de 0 a 1 por gene entre os
# estados. O contorno escuro marca o estado do qual o gene é marcador.

# %%
def colunas(direcao):
    d = longa[longa.direcao == direcao]
    genes, dono = [], {}
    for est in ORDEM:
        for g in d[d.estado == est].sort_values("posto")["gene"]:
            if g not in dono:
                genes.append(g)
            dono.setdefault(g, set()).add(est)
    return genes, dono


grp = b.obs[ROT].astype(str).to_numpy()


def matriz(genes):
    cols = [gidx[g] for g in genes]
    sub = X[:, cols]
    m = pd.DataFrame({e: np.asarray(sub[grp == e].mean(axis=0)).ravel() for e in ORDEM}, index=genes).T
    f = pd.DataFrame({e: np.asarray((sub[grp == e] > 0).mean(axis=0)).ravel() for e in ORDEM}, index=genes).T
    esc = (m - m.min()) / (m.max() - m.min()).replace(0, 1)
    return m, f, esc


def dotplot(ax, genes, dono, titulo):
    m, f, esc = matriz(genes)
    yy, xx = np.meshgrid(np.arange(len(ORDEM)), np.arange(len(genes)), indexing="ij")
    tam = (f.to_numpy() * 11) ** 2 * 0.9
    ax.scatter(xx.ravel(), yy.ravel(), s=tam.ravel(), c=esc.to_numpy().ravel(), cmap=plotting.SEQUENTIAL,
               vmin=0, vmax=1, edgecolors="none", zorder=2)
    for j, g in enumerate(genes):
        for est in dono[g]:
            i = ORDEM.index(est)
            ax.scatter(j, i, s=max(tam[i, j], 18), facecolors="none", edgecolors=INK["primary"], lw=1.1, zorder=3)
    # faixas alternadas por família
    fam = [familia(e) for e in ORDEM]
    ini = 0
    for k in range(1, len(ORDEM) + 1):
        if k == len(ORDEM) or fam[k] != fam[ini]:
            if len({familia(e) for e in ORDEM[:ini]}) % 2 == 1:
                ax.axhspan(ini - 0.5, k - 0.5, color="#f0efec", lw=0, zorder=0)
            ini = k
    ax.set_xticks(range(len(genes)), genes, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(ORDEM)), [f"{e}  ({F.n(n_cel[e])})" for e in ORDEM], fontsize=8.5)
    ax.set_xlim(-0.7, len(genes) - 0.3)
    ax.set_ylim(len(ORDEM) - 0.5, -0.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo, loc="left", fontsize=10.5, color=INK["primary"])
    return m, f, esc


g_hi, d_hi = colunas("high")
g_lo, d_lo = colunas("low")
larg = [len(g_hi), len(g_lo)]
fig, axes = plt.subplots(2, 1, figsize=(max(12, 0.2 * max(larg) + 4), 14.5),
                         gridspec_kw={"height_ratios": [1, 1], "hspace": 0.32})
m_hi, f_hi, _ = dotplot(axes[0], g_hi, d_hi, f"Marcadores high ({len(g_hi)} genes): mais expressos no estado que no resto")
m_lo, f_lo, _ = dotplot(axes[1], g_lo, d_lo, f"Marcadores low ({len(g_lo)} genes): expressos no resto e baixos no estado")
if len(g_lo) < len(g_hi):
    axes[1].set_xlim(-0.7, len(g_hi) - 0.3)

# legendas: cor e tamanho
cax = fig.add_axes([0.80, 0.94, 0.12, 0.009])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=plotting.SEQUENTIAL), cax=cax,
                  orientation="horizontal")
cb.set_ticks([0, 1], labels=["mín.", "máx."])
cb.ax.tick_params(labelsize=7.5, length=0)
cb.outline.set_visible(False)
cax.set_title("expressão média (escala por gene)", fontsize=8, color=INK["secondary"])
hand = [mpl.lines.Line2D([], [], marker="o", ls="", ms=np.sqrt((p * 11) ** 2 * 0.9), mfc=INK["muted"], mec="none",
                         label=f"{int(p * 100)} %") for p in (0.1, 0.25, 0.5, 0.75)]
hand.append(mpl.lines.Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec=INK["primary"], mew=1.1,
                             label="estado do marcador"))
fig.legend(handles=hand, loc="upper left", bbox_to_anchor=(0.13, 0.965), ncol=5, fontsize=8, frameon=False,
           title="células que detectam o gene", title_fontsize=8, alignment="left")
fig.suptitle("")
plotting.note(fig, "Wilcoxon de cada estado contra o resto (célula como unidade; PB21 = 41 % das células). Critérios: "
                   "BH < 0,05, |log2FC| ≥ 0,5, detecção ≥ 20 % e diferença ≥ 10 p.p.; até 5 por direção, pela maior diferença de detecção. "
                   "Sem as 102 células 'contaminante (γδ T / NK)'. Faixas cinza separam as famílias.", y=0.012)
fig.subplots_adjust(top=0.91, bottom=0.075, left=0.14, right=0.98)
tab_fig = pd.concat([m_hi.stack().rename("media").to_frame().join(f_hi.stack().rename("fracao")).assign(painel="high"),
                     m_lo.stack().rename("media").to_frame().join(f_lo.stack().rename("fracao")).assign(painel="low")])
tab_fig.index.names = ["estado", "gene"]
plotting.savefig(fig, NB, "dotplot_marcadores", description="Dot plot dos marcadores high e low por estado",
                 data=tab_fig.reset_index().round(4), data_index=False)
plt.show()

# %% [markdown]
# ## 6. Marcadores que dependem de um paciente
#
# Marcadores com concordância abaixo de 2/3 dos pacientes avaliados.

# %%
fraco = longa[longa.pacientes_concordantes < np.ceil(longa.pacientes_avaliados * 2 / 3)]
io.save_table(fraco, NB, "marcadores_pouco_concordantes", index=False,
              description="Marcadores com concordância entre pacientes abaixo de 2/3")
display(fraco[["estado", "direcao", "gene", "log2FC", "pacientes_concordantes", "pacientes_avaliados"]])

# %% [markdown]
# ## Conclusão
#
# * **19 de 20 estados têm 5 marcadores high**; a "shift Tnaive/Tcm" tem só 1 (CRIP1), o que reforça
#   que ela é definida pela ausência de marcas (tradução e ribossomo, P17), não por um programa próprio.
#   O Tcm (Tfh) tem 4 low.
# * **Os marcadores canônicos aparecem sem terem sido pedidos:** FOXP3, IKZF2 (Helios), RTKN2, TIGIT,
#   IL2RA nas Treg, com IL7R/ANK3/NELL2 low; CCR4 no Th2; CCR6 no Th17; GNLY, NKG7, GZMH, ZEB2 na Temra,
#   com CCR7, SELL, LTB low; IL2RA, TNFRSF4 (OX40), MIR155HG na Tact; HLA-DR/DP na Tact (HLA-DR⁺);
#   RSAD2/IFIT na Tnaive (IFN⁺); TOX e PDE7B na Tnaive (SOX4⁺).
# * **Subtipos irmãos se separam pior.** Tcm, Tcm (Th1) e Tcm (Th17) dividem NIBAN1, TGFBR3, ITGB1
#   (marcadores de memória contra o resto, que é 1/3 naive). Os marcadores do Tcm (GZMK⁺) (GZMK, MYB,
#   AFF3) misturam memória citotóxica e naive, como já apontado no README.
# * **Concordância:** 194 de 195 marcadores têm o mesmo sinal em todos os pacientes avaliados
#   (exceção: RGS1 no Tcm (Th0), 4/7). Mas Tact (IFNG⁺) e Tact (HLA-DR⁺) só são avaliáveis em 2 e 1
#   pacientes: seus marcadores são, na prática, do CTH97.
