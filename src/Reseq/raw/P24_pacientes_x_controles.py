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
# # P24 — Composição: pacientes (PB + MB + NP) × controles, estado por estado
#
# **Pergunta.** A fração de cada estado CD4⁺ (`anotacaoFinal_v2`) e de cada família difere entre os 4
# pacientes com hanseníase (PB20, PB21, MB34, HNP44) e os 3 controles (CTH92, CTH94, CTH97)?
#
# **Diferença para o P15 §4.** O P15 fez o mesmo contraste, mas com o filtro de prevalência "≥ 1 % em
# todos os pacientes de cada grupo", que deixou de fora 11 dos 22 estados (todas as Treg Naive/Act,
# os Tact e os raros). Aqui:
#
# * **filtro mais leve:** o estado é testado se tem ≥ 1 % em ≥ 3 dos 7 pacientes, naquele desenho;
# * **três desenhos**, lado a lado: média de NS e ML por paciente (o do P15), só NS, só ML. As Tact,
#   por exemplo, só existem em ML e só são testáveis nele;
# * BH entre os estados testáveis de cada desenho.
#
# **Método** (`composicao_sc.run_contrast_paciente`, o mesmo do P15): proporção por biblioteca → CLR
# com pseudocontagem → média do CLR por paciente → `OLS(CLR ~ grupo)` → BH. Efeito > 0 = mais
# frequente nos pacientes. Contaminante (γδ T / NK) reatribuído a Temra (Th1), como no P15.
#
# **Limite de desenho.** São 4 × 3 pacientes (5 graus de liberdade). O teste t do OLS supõe
# normalidade; o teste não paramétrico equivalente (Mann-Whitney exato) **não pode dar p < 0,05** com
# 4 × 3 (o mínimo é 2/35 = 0,057, quando os grupos se separam por completo). Por isso a tabela traz
# também se os grupos se **separam por completo** (todo paciente acima ou abaixo de todo controle).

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
from IPython.display import display
from scipy.stats import mannwhitneyu

from functions import config, fmt as F, io, plotting
from functions import composicao as CP
from functions import composicao_sc as CS
from functions import forest_composicao as FR

plotting.apply_style()
pd.set_option("display.width", 230)
NB = "P24_pacientes_x_controles"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
FINA, LARGA = "anotacaoFinal_v2", "familia"
GRANS = [FINA, LARGA]
INK = plotting.INK
ORDEM = ["hanseniase", "controle"]                 # efeito > 0 = maior nos pacientes
MIN_FRAC, MIN_PAC = 0.01, 3
DESENHOS = {"media": (None, "média NS + ML"), "NS": ("nao estimulado", "só NS"), "ML": ("estimulado", "só ML")}
COR_CLI = {"controle": plotting.CLASSIFICATION_COLORS["controle"], "hanseniase": plotting.CLASSIFICATION_COLORS["PB"]}
ROT_CLI = {"controle": "controles", "hanseniase": "pacientes"}
PISO_LOG = 0.03                                    # % mostrado no eixo log quando a média é 0
ORDEM_FAM = ["Tnaive", "transição Tnaive/Tcm", "Tcm", "Tem", "Temra", "Tact", "Treg"]


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Células e composição por biblioteca

# %%
o = ad.read_h5ad(OBJ, backed="r").obs[["library_id", "patient", "estimulo", FINA]].copy()
o = o.astype(str)
o[FINA] = o[FINA].where(~o[FINA].str.startswith("contami"), "Temra (Th1)")
o[LARGA] = o[FINA].map(familia)
o["classificacao"] = o["patient"].map(config.PATIENT_CLASSIFICATION)
o["doenca"] = np.where(o["classificacao"] == "controle", "controle", "hanseniase")
print(f"{F.n(len(o))} células · {o.library_id.nunique()} bibliotecas · "
      f"{o.drop_duplicates('patient').doenca.value_counts().to_dict()}")

ordem_estado = {}
for gran in GRANS:
    cats = sorted(o[gran].unique(), key=lambda s: (ORDEM_FAM.index(familia(s)), s))
    ordem_estado[gran] = cats

comps = {gran: CP.build_composition(o, gran, sample_col="library_id", group_col="estimulo",
                                    covars=["patient", "classificacao", "doenca"], min_cells=30) for gran in GRANS}
for gran in GRANS:
    comps[gran]["meta"]["doenca"] = comps[gran]["meta"]["doenca"].astype(str)

# %% [markdown]
# ## 2. Contraste pacientes × controles nos três desenhos

# %%
res_all, cps = {}, {}
for gran in GRANS:
    comp = comps[gran]
    for d, (estim, _) in DESENHOS.items():
        cp = CS.comp_paciente(comp, "patient", "doenca", ORDEM, estimulo=estim)
        prop = cp["proportion"][comp["cell_cols"]]
        n_pres = (prop >= MIN_FRAC).sum()
        testaveis = [c for c in ordem_estado[gran] if c in prop.columns and n_pres[c] >= MIN_PAC]
        r = CS.run_contrast_paciente(comp, cp, testaveis, ORDEM).set_index("cell_population")
        g = cp["meta"]["doenca"]
        pac, ctl = prop.loc[g == "hanseniase"], prop.loc[g == "controle"]
        linhas = []
        for c in ordem_estado[gran]:
            row = {"granularidade": gran, "desenho": d, "estado": c, "familia": familia(c),
                   "n_pacientes_>=1%": int(n_pres.get(c, 0)), "testado": c in testaveis,
                   "% media pacientes": 100 * pac[c].mean() if c in prop else np.nan,
                   "% media controles": 100 * ctl[c].mean() if c in prop else np.nan,
                   "% min pacientes": 100 * pac[c].min() if c in prop else np.nan,
                   "% max pacientes": 100 * pac[c].max() if c in prop else np.nan,
                   "% min controles": 100 * ctl[c].min() if c in prop else np.nan,
                   "% max controles": 100 * ctl[c].max() if c in prop else np.nan}
            if c in testaveis:
                row.update(r.loc[c, ["estimate", "conf_low", "conf_high", "p_value", "FDR"]].to_dict())
                row["separacao_completa"] = (pac[c].min() > ctl[c].max()) or (pac[c].max() < ctl[c].min())
                row["p_mann_whitney"] = mannwhitneyu(pac[c], ctl[c], method="exact").pvalue
            linhas.append(row)
        res_all[(gran, d)] = pd.DataFrame(linhas)
        cps[(gran, d)] = (cp, r.reset_index())

tab = pd.concat(res_all.values(), ignore_index=True)
io.save_table(tab.round(4), NB, "pacientes_x_controles", index=False,
              description="Pacientes (PB+MB+NP) − controles por estado, granularidade e desenho (média, só NS, só ML)")
for gran in GRANS:
    w = tab[(tab.granularidade == gran) & tab.testado].pivot(index="estado", columns="desenho", values=["estimate", "p_value", "FDR"])
    w = w.reindex([c for c in ordem_estado[gran] if c in w.index])
    print(f"\n=== {gran}")
    display(w.round(3))

# %% [markdown]
# ## 3. Figura: os três desenhos lado a lado

# %%
COR_SIG, COR_P, COR_NS = plotting.CLASSIFICATION_COLORS["PB"], plotting.CLASSIFICATION_COLORS["PB"], INK["muted"]


def grade_forest(gran: str):
    estados = ordem_estado[gran]
    n = len(estados)
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.42 * n + 2.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.75]})
    y = np.arange(n)[::-1]
    pos = dict(zip(estados, y))
    lim = np.nanmax(np.abs(tab.loc[(tab.granularidade == gran) & tab.testado, ["conf_low", "conf_high"]].to_numpy()))
    lim = min(np.ceil(lim * 2) / 2 + 0.25, 4.5)
    for ax, (d, (_, nome)) in zip(axes, DESENHOS.items()):
        df = res_all[(gran, d)].set_index("estado")
        for i, c in enumerate(estados):
            if i % 2 == 0:
                ax.axhspan(pos[c] - 0.5, pos[c] + 0.5, color="#f4f3f0", lw=0, zorder=0)
            r = df.loc[c]
            if not r["testado"]:
                ax.text(0, pos[c], "não testado (raro)", ha="center", va="center", fontsize=7.2, color=INK["muted"])
                continue
            sig = r["FDR"] < 0.05
            cor = COR_SIG if r["p_value"] < 0.05 else COR_NS
            ax.plot([r["conf_low"], r["conf_high"]], [pos[c]] * 2, color=cor, lw=1.6, alpha=0.8, zorder=2,
                    solid_capstyle="round")
            ax.plot(r["estimate"], pos[c], "o", ms=8, zorder=3, mew=1.6,
                    mfc=cor if sig else INK["surface"], mec=cor)
            txt = f"p {F.f(r['p_value'], 3)}" + (f" · FDR {F.f(r['FDR'], 3)}" if r["p_value"] < 0.05 else "")
            ax.annotate(txt, (lim, pos[c]), xytext=(-2, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=6.8, color=INK["primary"] if r["p_value"] < 0.05 else INK["muted"])
        ax.axvline(0, color=INK["axis"], lw=1, zorder=1)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{nome}\n{int(df.testado.sum())} estados testados", fontsize=10, loc="left")
        ax.set_xlabel("efeito CLR (pacientes − controles)", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    # coluna de % médias (desenho média)
    ax = axes[3]
    df = res_all[(gran, "media")].set_index("estado")
    for i, c in enumerate(estados):
        if i % 2 == 0:
            ax.axhspan(pos[c] - 0.5, pos[c] + 0.5, color="#f4f3f0", lw=0, zorder=0)
        vc, vp = (max(df.loc[c, k], PISO_LOG) for k in ("% media controles", "% media pacientes"))
        ax.plot([vc, vp], [pos[c]] * 2, color=plotting.CONTEXT, lw=1.4, zorder=2)
        ax.plot(vc, pos[c], "o", ms=7, mfc=COR_CLI["controle"], mec=INK["surface"], zorder=3)
        ax.plot(vp, pos[c], "o", ms=7, mfc=COR_CLI["hanseniase"], mec=INK["surface"], zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(PISO_LOG * 0.7, 80)
    ax.axvline(PISO_LOG, color=INK["grid"], lw=1, ls=":", zorder=1)
    ax.set_xticks([0.1, 1, 10, 50], ["0,1%", "1%", "10%", "50%"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_title(f"% média da CD4\n(média NS + ML; 0 % → {F.f(PISO_LOG, 2)} %)", fontsize=10, loc="left")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, estados, fontsize=8.8)
    axes[0].set_ylim(-0.6, n - 0.4)
    h = [mpl.lines.Line2D([], [], marker="o", ls="", ms=8, mfc=COR_SIG, mec=COR_SIG, label="FDR < 0,05"),
         mpl.lines.Line2D([], [], marker="o", ls="", ms=8, mfc=INK["surface"], mec=COR_SIG, mew=1.6, label="p < 0,05 (FDR ≥ 0,05)"),
         mpl.lines.Line2D([], [], marker="o", ls="", ms=8, mfc=INK["surface"], mec=COR_NS, mew=1.6, label="p ≥ 0,05"),
         mpl.lines.Line2D([], [], marker="o", ls="", ms=7, mfc=COR_CLI["controle"], mec=INK["surface"], label=ROT_CLI["controle"]),
         mpl.lines.Line2D([], [], marker="o", ls="", ms=7, mfc=COR_CLI["hanseniase"], mec=INK["surface"], label=ROT_CLI["hanseniase"])]
    fig.tight_layout(rect=(0, 0.035, 1, 0.9))
    fig.legend(handles=h, loc="upper left", ncol=5, bbox_to_anchor=(0.005, 0.945), fontsize=8.5, frameon=False)
    fig.suptitle(f"Composição CD4 ({gran}) · pacientes com hanseníase × controles, por desenho",
                 x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold")
    plotting.note(fig, "Média do CLR por paciente ~ grupo (OLS, 5 g.l.) · BH entre os estados testados de cada desenho · "
                       f"testado = ≥ {MIN_FRAC:.0%} em ≥ {MIN_PAC} de 7 pacientes · efeito > 0 = mais frequente nos pacientes. "
                       "Com 4 × 3 pacientes, Mann-Whitney exato não chega a p < 0,05 (mínimo 0,057).".replace("1%", "1 %"),
                  y=0.005)
    return fig


for gran in GRANS:
    fig = grade_forest(gran)
    plotting.savefig(fig, NB, f"grade_forest_{gran}", data=tab[tab.granularidade == gran], data_index=False,
                     description=f"Pacientes × controles nos três desenhos ({gran})")
    plt.show()

# %% [markdown]
# ## 4. Forest no estilo do P15 (desenho média), agora com todos os estados testáveis

# %%
for gran in GRANS:
    cp, r = cps[(gran, "media")]
    sub = (f"média do CLR por paciente (NS e ML) ~ doença · BH entre {len(r)} estados (≥ 1 % em ≥ {MIN_PAC} de 7 "
           f"pacientes) · pacientes 4 · controles 3 · 1 ponto = 1 paciente · {gran}")
    fig, _ = FR.forest(r, cp, cores_grupo=COR_CLI, rotulos=ROT_CLI, subtitulo=sub,
                       titulo=f"Composição celular ({gran}) · pacientes (PB + MB + NP) vs controles")
    plotting.savefig(fig, NB, f"forest_media_{gran}", data=r, data_index=False,
                     description=f"Forest pacientes − controles, média NS + ML ({gran})")
    plt.show()

# %% [markdown]
# ## 5. Frações por paciente, para os estados com p < 0,05 em algum desenho

# %%
dest = tab[(tab.granularidade == FINA) & (tab.p_value < 0.05)].estado.unique().tolist()
dest += [c for c in tab[(tab.granularidade == LARGA) & (tab.p_value < 0.05)].estado.unique() if c not in dest]
if dest:
    fig, axes = plt.subplots(1, len(dest), figsize=(3.3 * len(dest) + 0.6, 4.2), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes[0], dest):
        gran = FINA if c in ordem_estado[FINA] else LARGA
        prop = comps[gran]["proportion"].join(comps[gran]["meta"][["patient", "estimulo", "doenca", "classificacao"]])
        for j, (e, g) in enumerate([(e, g) for e in ["nao estimulado", "estimulado"] for g in ["controle", "hanseniase"]]):
            s = prop[(prop.estimulo == e) & (prop.doenca == g)]
            xs = j + rng.uniform(-0.12, 0.12, len(s))
            cores = [plotting.CLASSIFICATION_COLORS[k] for k in s.classificacao]
            ax.scatter(xs, 100 * s[c], s=46, c=cores, edgecolors=INK["surface"], linewidths=1, zorder=3)
            ax.plot([j - 0.25, j + 0.25], [100 * s[c].mean()] * 2, color=INK["primary"], lw=1.4, zorder=2)
            for xx, (_, rr) in zip(xs, s.iterrows()):
                ax.annotate(rr.patient, (xx, 100 * rr[c]), xytext=(4, 0), textcoords="offset points", fontsize=6,
                            color=INK["secondary"], va="center")
        ax.axvline(1.5, color=INK["grid"], lw=1)
        ax.set_xticks(range(4), ["ctrl\nNS", "pac\nNS", "ctrl\nML", "pac\nML"], fontsize=8)
        ax.set_xlim(-0.5, 3.6)
        ax.set_ylim(bottom=0)
        dec = 0 if ax.get_ylim()[1] >= 8 else 1
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _, d=dec: F.f(v, d) + " %"))
        rr = tab[(tab.granularidade == gran) & (tab.estado == c)].set_index("desenho")
        ps = " · ".join(f"{k} p {F.f(rr.loc[k, 'p_value'], 3)}" for k in DESENHOS if rr.loc[k, "testado"])
        ax.set_title(f"{c}\n{ps}", fontsize=8.5, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("% da CD4 da biblioteca")
    h = [mpl.lines.Line2D([], [], marker="o", ls="", ms=7, mfc=v, mec=INK["surface"], label=k)
         for k, v in plotting.CLASSIFICATION_COLORS.items()]
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.legend(handles=h, loc="upper left", ncol=4, bbox_to_anchor=(0.005, 0.93), fontsize=8.5, frameon=False)
    fig.suptitle("Estados com p < 0,05 em algum desenho: frações por biblioteca", x=0.01, y=0.995, ha="left",
                 fontsize=11.5, fontweight="bold")
    plotting.note(fig, "Cada ponto = uma biblioteca; traço = média do grupo. Desenhos: média = NS + ML por paciente.", y=0.0)
    plotting.savefig(fig, NB, "fracoes_estados_destaque", description="Frações por biblioteca dos estados com p < 0,05")
    plt.show()
