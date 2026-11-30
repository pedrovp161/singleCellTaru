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
# # P21 — Razão Treg / T efetora com a `anotacaoFinal_v2` (2ª rodada, só CD4)
#
# **Pergunta.** A razão entre Treg e T CD4⁺ efetora (Teff) muda com o estímulo por *M. leprae*
# (ML × NS) e difere entre os grupos clínicos?
#
# **Objeto:** `reseq_cd4_final_v2.h5ad` (30.933 CD4). O "contaminante (γδ T / NK)" (102 células)
# conta como Temra (Th1), como no P15; uma variante o exclui.
#
# **Definições** (a principal em negrito; as outras são sensibilidade, lado a lado):
#
# | definição | Treg | Teff |
# | --- | --- | --- |
# | **anotação · Teff ampla** | Treg (Naive), Treg (Act), eTreg (Eff) | transição + Tcm (todas) + Tem + Temra + Tact (todas) |
# | anotação · Teff estrita | idem | Tact (todas) + Tem + Temra |
# | anotação · toda CD4 convencional | idem | todo o resto, com as Tnaive |
# | anotação · eTreg / Teff ampla | só eTreg (Eff) | Teff ampla |
# | anotação · sem contaminante | Treg | Teff ampla, sem as 102 γδ/NK |
# | atlas L2 · Teff ampla | TregNaive, TregAct, TregEff | atlas não naive e não Treg |
# | atlas L2 · Teff estrita | idem | Tem\*, Temra, TcmTh0Act |
#
# A Teff ampla é a mesma do P17 (GSEA Treg × Teff), para manter as duas análises comparáveis.
#
# **Estatística** (a mesma do P14 da 1ª rodada). A unidade é a biblioteca.
#
# * **NS × ML pareado:** quasi-binomial `Treg de (Treg + Teff) ~ paciente + estímulo`; exp(β) é
#   quantas vezes a razão muda com ML, com a superdispersão (φ ≥ 1) estimada e IC pela t. Ao lado,
#   Wilcoxon exato pareado nos log2 das razões e quantos pacientes sobem. Bibliotecas com < 10 Treg
#   ficam fora do teste (o par inteiro sai). BH entre as definições.
# * **Grupos clínicos:** descritivo. PB × controle (2 × 3) por permutação exata (mínimo p = 0,2);
#   MB e NP têm um paciente cada.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import itertools

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from IPython.display import display
from scipy import stats

from functions import config, fmt as F, io, plotting

plotting.apply_style()
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 250)

NB = "P21_razao_treg_teff"
OBJ = "/home/pedrovp/singleCellTaru_claude/reseq_raw/P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad"
ROT = "anotacaoFinal_v2"
INK = plotting.INK
LIBS, PATS = config.LIBRARIES, config.PATIENTS
CLS = config.PATIENT_CLASSIFICATION
MIN_TREG = 10

o = ad.read_h5ad(OBJ, backed="r").obs[["library_id", ROT, "atlas_L2"]].copy()
o["library_id"] = o["library_id"].astype(str)
lab = o[ROT].astype(str)
contam = lab.str.startswith("contami")
lab = lab.where(~contam, "Temra (Th1)")
at = o["atlas_L2"].astype(str)
print(f"{F.n(len(o))} células CD4 · {int(contam.sum())} contaminantes → Temra (Th1) · {plotting.N_DESIGN}")


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


fam = lab.map(familia)
print(fam.value_counts().to_string())

# %% [markdown]
# ## 1. Contagens por biblioteca em cada definição

# %%
TREG = fam == "Treg"
AMPLA = fam.isin(["transição", "Tcm", "Tem", "Temra", "Tact"])
ESTRITA = fam.isin(["Tem", "Temra", "Tact"])
ATL_TREG = {"TregNaive", "TregAct", "TregEff"}
ATL_NAIVE = {"Tnaive", "TnaiveMX1", "TnaiveAct", "TnaiveSOX4"}
ATL_ESTR = {"TemTh1", "TemTh1pre", "TemTh117", "TemTph", "TemraTh1", "TcmTh0Act"}
at_ok = ~at.isin(["nan", "None", ""])

DEF = {
    "anotação · Teff ampla": (TREG, AMPLA),
    "anotação · Teff estrita": (TREG, ESTRITA),
    "anotação · toda CD4 convencional": (TREG, ~TREG),
    "anotação · eTreg / Teff ampla": (lab == "eTreg (Eff)", AMPLA),
    "anotação · sem contaminante": (TREG, AMPLA & ~contam),
    "atlas L2 · Teff ampla": (at.isin(ATL_TREG), at_ok & ~at.isin(ATL_TREG | ATL_NAIVE)),
    "atlas L2 · Teff estrita": (at.isin(ATL_TREG), at.isin(ATL_ESTR)),
}
PRINCIPAL = "anotação · Teff ampla"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


lib = o["library_id"]
lin = []
for nome, (mt, me) in DEF.items():
    assert not (mt & me).any(), nome
    nt, ne = mt.groupby(lib).sum().reindex(LIBS), me.groupby(lib).sum().reindex(LIBS)
    for L in LIBS:
        lin.append({"definicao": nome, "library_id": L, "paciente": config.patient_of(L),
                    "classificacao": CLS[config.patient_of(L)], "estimulo": L[-2:],
                    "CD4": int((lib == L).sum()), "Treg": int(nt[L]), "Teff": int(ne[L])})
cont = pd.DataFrame(lin)
lo, hi = wilson(cont["Treg"], cont["Treg"] + cont["Teff"])
cont["razao"] = cont["Treg"] / cont["Teff"]
cont["razao_ic_inf"], cont["razao_ic_sup"] = lo / (1 - lo), hi / (1 - hi)
cont["treg_pct_cd4"] = cont["Treg"] / cont["CD4"]
# fora do teste: o par do paciente sai se qualquer biblioteca dele tiver < MIN_TREG na definição
fora = cont.groupby(["definicao", "paciente"])["Treg"].transform("min") < MIN_TREG
cont["no_teste"] = ~fora
io.save_table(cont, NB, "contagens", index=False,
              description="Treg e Teff por biblioteca em cada definição, razão com IC 95% (Wilson)")
principal = cont[cont.definicao == PRINCIPAL].set_index("library_id")
display(principal[["CD4", "Treg", "Teff", "razao", "razao_ic_inf", "razao_ic_sup", "no_teste"]].round(3))
print("fora do teste:", cont[~cont.no_teste].groupby("definicao")["paciente"].unique().to_dict())

# %% [markdown]
# ## 2. Estímulo: a razão Treg/Teff muda com ML?

# %%
def efeito_estimulo(d):
    d = d[d["no_teste"]].copy()
    X = pd.get_dummies(d["paciente"], drop_first=True, dtype=float)
    X["ML"] = (d["estimulo"] == "ML").astype(float).to_numpy()
    X = sm.add_constant(X)
    y = np.column_stack([d["Treg"], d["Teff"]])
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    phi = max(1.0, float(fit.pearson_chi2 / fit.df_resid))
    b, se = float(fit.params["ML"]), float(fit.bse["ML"]) * np.sqrt(phi)
    tq = stats.t.ppf(0.975, fit.df_resid)
    w = d.pivot(index="paciente", columns="estimulo", values="razao")
    l2 = np.log2(w["ML"] / w["NS"])
    return pd.Series({"ML/NS (modelo)": np.exp(b), "IC inf": np.exp(b - tq * se), "IC sup": np.exp(b + tq * se),
                      "p (quasi-binomial)": 2 * stats.t.sf(abs(b / se), fit.df_resid), "phi": phi,
                      "p (Wilcoxon exato)": float(stats.wilcoxon(l2, method="exact").pvalue),
                      "pacientes com ML > NS": int((l2 > 0).sum()), "pares": len(l2),
                      **{f"log2 ML/NS {p}": float(l2.get(p, np.nan)) for p in PATS}})


ef = cont.groupby("definicao", sort=False).apply(efeito_estimulo)
pv = ef["p (quasi-binomial)"].sort_values()
ef["p (BH)"] = (pv * len(pv) / np.arange(1, len(pv) + 1))[::-1].cummin()[::-1].clip(upper=1).reindex(ef.index)
io.save_table(ef.reset_index(), NB, "efeito_estimulo", index=False,
              description="Mudança da razão Treg/Teff com o estímulo (ML/NS) em cada definição")
display(ef[["ML/NS (modelo)", "IC inf", "IC sup", "p (quasi-binomial)", "p (BH)", "p (Wilcoxon exato)",
            "pacientes com ML > NS", "pares"]].round(3))

# %%
OFF = {"NS": -0.16, "ML": 0.16}
TICKS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1]


def eixo_log(ax):
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in TICKS if lo <= t <= hi])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.f(v, 2)))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(lo, hi)


def painel_razao(ax, d, titulo):
    d = d.set_index("library_id")
    xs = {p: i for i, p in enumerate(PATS)}
    for L, r in d.iterrows():
        ax.vlines(xs[r["paciente"]] + OFF[r["estimulo"]], r["razao_ic_inf"], r["razao_ic_sup"],
                  color=INK["axis"], lw=1, zorder=0)
    plotting.paired_dots(ax, d["razao"], log=True)
    for L, r in d[~d["no_teste"]].iterrows():
        ax.plot(xs[r["paciente"]] + OFF[r["estimulo"]], r["razao"], "o", ms=8, mfc=INK["surface"],
                mec=plotting.stim_color(L), mew=1.5, zorder=4)
    ax.set_title(titulo, fontsize=9.5, loc="left")
    ax.tick_params(axis="x", labelsize=7.5)


def titulo_ef(nome):
    e = ef.loc[nome]
    return (f"{nome}\nML/NS ×{F.f(e['ML/NS (modelo)'], 2)} (IC 95% {F.f(e['IC inf'], 2)}–{F.f(e['IC sup'], 2)})"
            f" · p = {F.f(e['p (quasi-binomial)'], 2)}\nML > NS em {int(e['pacientes com ML > NS'])} de "
            f"{int(e['pares'])} pacientes")


PAINEIS = ["anotação · Teff ampla", "anotação · toda CD4 convencional"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
for ax, nome in zip(axes, PAINEIS):
    painel_razao(ax, cont[cont.definicao == nome], titulo_ef(nome))
axes[0].set_ylabel("Treg / Teff (escala log)")
eixo_log(axes[0])
plotting.stim_legend(axes[0], loc="lower left")
fig.suptitle(f"Razão Treg / T efetora por biblioteca (anotacaoFinal_v2) · {plotting.N_DESIGN}",
             x=0.01, ha="left", fontsize=11.5, color=INK["primary"])
plotting.note(fig, f"Barras: IC 95% (Wilson). Ponto vazio: par fora do teste (< {MIN_TREG} Treg numa biblioteca). "
                   "Quasi-binomial Treg de (Treg + Teff) ~ paciente + estímulo; exp(β) = quantas vezes a razão muda "
                   "com ML.", y=0.0)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
plotting.savefig(fig, NB, "razao_estimulo", description="Razão Treg/Teff por biblioteca, NS × ML: Teff ampla e toda CD4 convencional",
                 data=cont[cont.definicao.isin(PAINEIS)], data_index=False)
plt.show()

# %% [markdown]
# ### Sensibilidade: todas as definições

# %%
ordem = list(ef.index)[::-1]
fig, ax = plt.subplots(figsize=(9.5, 4.8))
for i, k in enumerate(ordem):
    e = ef.loc[k]
    pts = [2 ** e[f"log2 ML/NS {p}"] for p in PATS if pd.notna(e[f"log2 ML/NS {p}"])]
    ax.scatter(pts, np.full(len(pts), i) + np.linspace(-0.12, 0.12, len(pts)), s=22, color=plotting.CONTEXT,
               edgecolor=INK["surface"], lw=0.8, zorder=2)
    ax.hlines(i, e["IC inf"], e["IC sup"], color=plotting.ACCENT, lw=2, zorder=3)
    ax.plot(e["ML/NS (modelo)"], i, "D", ms=7, color=plotting.ACCENT, mec=INK["surface"], mew=1, zorder=4)
    ax.text(1.04, i, f"×{F.f(e['ML/NS (modelo)'], 2)} · p {F.f(e['p (quasi-binomial)'], 3)} "
                     f"(BH {F.f(e['p (BH)'], 3)}) · {int(e['pacientes com ML > NS'])}/{int(e['pares'])} sobem",
            va="center", fontsize=8, color=INK["secondary"], transform=ax.get_yaxis_transform())
ax.axvline(1, color=INK["muted"], lw=1, ls="--", zorder=1)
ax.set_xscale("log", base=2)
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: F.f(v, 2 if v < 1 else 0)))
ax.set_yticks(range(len(ordem)), ordem, fontsize=8.5)
ax.set_xlabel("mudança da razão Treg/Teff com o estímulo (ML/NS, escala log)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[mpl.lines.Line2D([], [], marker="D", color=plotting.ACCENT, lw=2, label="modelo (IC 95%)"),
                   mpl.lines.Line2D([], [], marker="o", ls="", color=plotting.CONTEXT, label="cada paciente")],
          loc="lower left", fontsize=8)
ax.set_title(f"ML/NS da razão Treg/Teff em cada definição · {plotting.N_DESIGN}", fontsize=10.5, loc="left")
fig.subplots_adjust(left=0.27, right=0.68)
plotting.savefig(fig, NB, "sensibilidade_definicoes", description="ML/NS da razão Treg/Teff em todas as definições",
                 data=ef.reset_index(), data_index=False)
plt.show()

# %% [markdown]
# ## 3. Grupos clínicos (descritivo)

# %%
def grupo_desc(d):
    lin = []
    for est in ("NS", "ML"):
        s = d[(d["estimulo"] == est)].set_index("paciente")["razao"]
        l2 = np.log2(s)
        ctrl = [p for p in s.index if CLS[p] == "controle"]
        pb = [p for p in s.index if CLS[p] == "PB"]
        obs = l2[pb].mean() - l2[ctrl].mean()
        perm = [l2[list(c)].mean() - l2[[p for p in ctrl + pb if p not in c]].mean()
                for c in itertools.combinations(ctrl + pb, len(pb))]
        row = {"estimulo": est, "controle (média geom.)": 2 ** l2[ctrl].mean(), "controle mín": s[ctrl].min(),
               "controle máx": s[ctrl].max(), "PB (média geom.)": 2 ** l2[pb].mean(), "PB/controle": 2 ** obs,
               "p permutação (mín 0,2)": float(np.mean(np.abs(perm) >= abs(obs) - 1e-12))}
        for p in ("MB34", "HNP44"):
            row[p] = s.get(p, np.nan)
            row[f"{p}/controle"] = s.get(p, np.nan) / 2 ** l2[ctrl].mean()
        lin.append(row)
    return pd.DataFrame(lin)


gd = cont.groupby("definicao", sort=False).apply(grupo_desc).reset_index(level=1, drop=True).reset_index()
io.save_table(gd, NB, "grupos_clinicos", index=False, description="Razão Treg/Teff por grupo clínico, NS e ML (descritivo)")
display(gd[gd.definicao.isin(PAINEIS)].round(3))

# %%
XG = {"controle": 0.0, "PB": 1.6, "MB": 2.7, "NP": 3.6}
SPREAD = {"controle": 0.5, "PB": 0.3}
GLAB = {"controle": "controle\n(3)", "PB": "PB\n(2)", "MB": "MB\n(1)", "NP": "NP\n(1)"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
d = cont[cont.definicao == PRINCIPAL]
for ax, est in zip(axes, ("NS", "ML")):
    dd = d[d["estimulo"] == est]
    cor = plotting.STIMULATION_COLORS["nao_estimulado" if est == "NS" else "estimulado"]
    for c in config.CLASSIFICATION_ORDER:
        s = dd[dd["classificacao"] == c].sort_values("paciente")
        xs = XG[c] + np.linspace(-SPREAD.get(c, 0), SPREAD.get(c, 0), len(s)) if len(s) > 1 else np.full(len(s), XG[c])
        for x, (_, r) in zip(xs, s.iterrows()):
            ax.vlines(x, r["razao_ic_inf"], r["razao_ic_sup"], color=INK["axis"], lw=1, zorder=0)
            vazio = not r["no_teste"]
            ax.plot(x, r["razao"], "o", ms=8, mfc=INK["surface"] if vazio else cor,
                    mec=cor if vazio else INK["surface"], mew=1.5, zorder=3)
            ax.annotate(r["paciente"], (x, r["razao"]), xytext=(6, 0), textcoords="offset points", fontsize=7,
                        color=INK["secondary"], va="center",
                        bbox={"facecolor": INK["surface"], "edgecolor": "none", "pad": 0.3, "alpha": 0.8})
    ref = gd[(gd.definicao == PRINCIPAL) & (gd["estimulo"] == est)].iloc[0]
    ax.axhspan(ref["controle mín"], ref["controle máx"], color="#f0efec", lw=0, zorder=-1)
    ax.set_xticks([XG[c] for c in config.CLASSIFICATION_ORDER], [GLAB[c] for c in config.CLASSIFICATION_ORDER])
    ax.set_xlim(-0.8, 4.15)
    ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{'não estimulado (NS)' if est == 'NS' else 'estimulado (ML)'}\n"
                 f"PB/controle ×{F.f(ref['PB/controle'], 2)} · MB34/controle ×{F.f(ref['MB34/controle'], 2)} · "
                 f"HNP44/controle ×{F.f(ref['HNP44/controle'], 2)}", fontsize=9, loc="left")
axes[0].set_ylabel("Treg / Teff ampla (log)")
eixo_log(axes[0])
fig.suptitle(f"Razão Treg / T efetora por grupo clínico (anotacaoFinal_v2) · {plotting.N_DESIGN}", x=0.01,
             ha="left", fontsize=11.5, color=INK["primary"])
plotting.note(fig, "Descritivo: MB e NP com 1 paciente; PB × controle (2 × 3) não chega a p < 0,2 por construção. "
                   "Faixa cinza: mínimo–máximo dos controles. Barras: IC 95% (Wilson). Ponto vazio: < "
                   f"{MIN_TREG} Treg na biblioteca.", y=0.0)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
plotting.savefig(fig, NB, "grupos_clinicos", description="Razão Treg/Teff ampla por grupo clínico, NS e ML",
                 data=d, data_index=False)
plt.show()

# %% [markdown]
# ## 4. Composição da Treg: fração efetora (eTreg + Treg ativada) dentro da Treg

# %%
ET = []
for L in LIBS:
    m = (lib == L) & TREG
    n_, ke, ka = int(m.sum()), int((m & (lab == "eTreg (Eff)")).sum()), int((m & (lab == "Treg (Act)")).sum())
    ET.append({"library_id": L, "paciente": config.patient_of(L), "estimulo": L[-2:], "Treg": n_,
               "eTreg": ke, "Treg_Act": ka, "Treg_Naive": n_ - ke - ka})
et = pd.DataFrame(ET)
et["frac_eTreg"] = et["eTreg"] / et["Treg"]
et["frac_efetora"] = (et["eTreg"] + et["Treg_Act"]) / et["Treg"]
et["no_teste"] = et.groupby("paciente")["Treg"].transform("min") >= MIN_TREG
io.save_table(et, NB, "fracao_efetora_treg", index=False, description="Estados da Treg por biblioteca")


def ef_frac(col_k):
    d = et[et.no_teste]
    X = sm.add_constant(pd.get_dummies(d["paciente"], drop_first=True, dtype=float).assign(
        ML=(d["estimulo"] == "ML").astype(float).to_numpy()))
    y = np.column_stack([col_k(d), d["Treg"] - col_k(d)])
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    phi = max(1.0, float(fit.pearson_chi2 / fit.df_resid))
    b, se = float(fit.params["ML"]), float(fit.bse["ML"]) * np.sqrt(phi)
    tq = stats.t.ppf(0.975, fit.df_resid)
    return {"OR ML/NS": np.exp(b), "IC inf": np.exp(b - tq * se), "IC sup": np.exp(b + tq * se),
            "p": 2 * stats.t.sf(abs(b / se), fit.df_resid)}


ef_et = pd.DataFrame({"eTreg / Treg": ef_frac(lambda d: d["eTreg"]),
                      "(eTreg + Treg Act) / Treg": ef_frac(lambda d: d["eTreg"] + d["Treg_Act"])}).T
w = et.pivot(index="paciente", columns="estimulo", values="frac_eTreg")
ef_et.loc["eTreg / Treg", "pacientes com ML > NS"] = int((w["ML"] > w["NS"])[et[et.no_teste].paciente.unique()].sum())
w2 = et.pivot(index="paciente", columns="estimulo", values="frac_efetora")
ef_et.loc["(eTreg + Treg Act) / Treg", "pacientes com ML > NS"] = int(
    (w2["ML"] > w2["NS"])[et[et.no_teste].paciente.unique()].sum())
io.save_table(ef_et.reset_index(names="medida"), NB, "efeito_estimulo_fracao_efetora", index=False,
              description="Odds ratio ML/NS da fração efetora dentro da Treg (quasi-binomial pareado)")
display(et.round(3))
display(ef_et.round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, col, nome in zip(axes, ["frac_eTreg", "frac_efetora"], ["eTreg / Treg", "(eTreg + Treg Act) / Treg"]):
    s = et.set_index("library_id")[col]
    plotting.paired_dots(ax, s)
    for L, r in et.set_index("library_id")[~et.set_index("library_id")["no_teste"]].iterrows():
        ax.plot(PATS.index(r["paciente"]) + OFF[r["estimulo"]], r[col], "o", ms=8, mfc=INK["surface"],
                mec=plotting.stim_color(L), mew=1.5, zorder=4)
    e = ef_et.loc[nome]
    ax.set_title(f"{nome}\nOR ML/NS {F.f(e['OR ML/NS'], 2)} (IC 95% {F.f(e['IC inf'], 2)}–{F.f(e['IC sup'], 2)}) · "
                 f"p = {F.f(e['p'], 2)} · ML > NS em {int(e['pacientes com ML > NS'])} de {et[et.no_teste].paciente.nunique()}", fontsize=9.5, loc="left")
    plotting.percent(ax, "y")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=7.5)
axes[0].set_ylabel("fração das Treg")
plotting.stim_legend(axes[0], loc="upper left")
fig.suptitle(f"Estado da Treg com o estímulo · {plotting.N_DESIGN}", x=0.01, ha="left", fontsize=11.5,
             color=INK["primary"])
plotting.note(fig, f"Ponto vazio: par fora do teste (< {MIN_TREG} Treg). Quasi-binomial pareado por paciente.", y=0.0)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
plotting.savefig(fig, NB, "fracao_efetora_treg", description="Fração eTreg e efetora dentro da Treg, NS × ML",
                 data=et, data_index=False)
plt.show()

# %% [markdown]
# ## Conclusão
#
# * **O estímulo não muda a razão Treg/Teff ampla:** ×1,09 (IC 95% 0,75–1,58; p = 0,58), sobe em
#   4 de 6 pacientes. É o mesmo valor da 1ª rodada (×1,09). Tirar as 102 γδ/NK da Temra não muda nada
#   (×1,09); contra toda a CD4 convencional, ×1,06.
# * **A direção depende do denominador.** Com a Teff estrita (Tact + Tem + Temra), a razão cai
#   (×0,48; p = 0,14; 2 de 6 sobem), porque o estímulo multiplica a Tact. A maior queda é a do
#   CTH97 (1,1 → 0,06), o controle que mais ativa. O atlas L2 dá ×1,27–1,30, provavelmente porque
#   conta como Treg células ativadas com FOXP3 transitório (P14 da 1ª rodada; P10). Nada passa BH.
# * **Dentro da Treg**, a fração eTreg tende a subir (OR 1,23; p = 0,29; 4 de 6), como no P15, mas
#   a fração efetora total (eTreg + ativada) fica igual (OR 1,00).
# * **Grupos clínicos (descritivo):** em NS, PB21 e MB34 ficam acima da faixa dos controles (×1,56
#   no MB34) e PB20 abaixo; PB/controle ×1,05. Em ML, os quatro doentes ficam no topo ou acima da faixa
#   dos controles (PB/controle ×2,21, MB34 ×2,21, HNP44 ×1,88), mas isso vem em boa parte da queda
#   dos controles CTH97 e CTH92, que ativam mais — o mesmo padrão "controles ativam mais" do P15.
#   Com 3 × 4 pacientes, é hipótese.
