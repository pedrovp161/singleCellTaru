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
# # P23 — Composição dentro da Treg: Naive, Act e eTreg
#
# **Pergunta.** Dentro das Treg, a divisão entre os três estados (Treg Naive, Treg Act, eTreg) muda
# com o estímulo (ML × NS) ou entre os grupos clínicos?
#
# **Diferença para o P15.** No P15 o denominador é toda a CD4; aqui é **só a Treg** da biblioteca.
# A pergunta deixa de ser "quanta Treg há" e passa a ser "em que estado a Treg está".
#
# **Método:** o mesmo do P15 (`composicao.run_contrast`): proporção por biblioteca → CLR com
# pseudocontagem → `lm(CLR ~ estímulo + paciente + %MT)` → BH entre os 3 estados. Grupo clínico: um
# ponto por paciente (média do CLR de NS e ML), descritivo.
#
# * Mínimo de **10 Treg por biblioteca** (o mesmo do P21): sai só a HNP44_NS (5 Treg); a HNP44_ML fica
#   sem par e não contribui para o efeito do estímulo.
# * Com 3 partes, o CLR é **relativo**: se um estado sobe, os outros descem por construção. Por isso a
#   leitura é sempre "o estado X ganha espaço dentro da Treg", e a figura das frações por paciente vai junto.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import binomtest

from functions import config, fmt as F, io, plotting
from functions import composicao as CP
from functions import composicao_sc as CS
from functions import forest_composicao as FR

plotting.apply_style()
pd.set_option("display.width", 230)
NB = "P23_composicao_treg"
OBJ = config.HEAVY_OUT / "P14b_subclusterizacoes_restantes" / "reseq_cd4_final_v2.h5ad"
ROT = "anotacaoFinal_v2"
INK = plotting.INK
MIN_TREG = 10
ESTADOS = ["Treg (Naive)", "Treg (Act)", "eTreg (Eff)"]
COR_ESTADO = dict(zip(ESTADOS, plotting.ORDINAL3))
COR_EST = {"nao estimulado": plotting.STIMULATION_COLORS["nao_estimulado"],
           "estimulado": plotting.STIMULATION_COLORS["estimulado"]}
ROT_EST = {"nao estimulado": "não estimulado (NS)", "estimulado": "estimulado (ML)"}
COR_CLI = {"controle": plotting.CLASSIFICATION_COLORS["controle"], "PB": plotting.CLASSIFICATION_COLORS["PB"],
           "hanseniase": plotting.CLASSIFICATION_COLORS["PB"]}
ROT_CLI = {"controle": "controle", "PB": "paucibacilar (PB)", "hanseniase": "hanseníase (PB + MB + NP)"}
ROTULOS_LINHA = {"Treg (Naive)": "Treg (Naive) · CCR7, SELL, LEF1",
                 "Treg (Act)": "Treg (Act) · intermediária",
                 "eTreg (Eff)": "eTreg (Eff) · HLA-DR, CCR8, ICOS"}

# %% [markdown]
# ## 1. Treg por biblioteca

# %%
a = ad.read_h5ad(OBJ, backed="r")
o = a.obs[["library_id", "patient", "estimulo", "pct_counts_mt", ROT]].copy()
for c in ["library_id", "patient", "estimulo", ROT]:
    o[c] = o[c].astype(str)
t = o[o[ROT].isin(ESTADOS)].copy()
t["classificacao"] = t["patient"].map(config.PATIENT_CLASSIFICATION)
t["doenca"] = np.where(t["classificacao"] == "controle", "controle", "hanseniase")
pct_mt = o.groupby("library_id")["pct_counts_mt"].median()     # %MT da biblioteca inteira, como no P15

cont = pd.crosstab(t["library_id"], t[ROT]).reindex(config.LIBRARIES).fillna(0).astype(int)[ESTADOS]
cont["Treg"] = cont.sum(axis=1)
frac = cont[ESTADOS].div(cont["Treg"], axis=0)
io.save_table(cont.join(frac.add_prefix("frac_")).round(4), NB, "treg_por_biblioteca",
              description="Treg por estado e biblioteca, com a fração de cada estado na Treg")
display(cont.join((100 * frac).round(1).add_prefix("% ")))

comp = CP.build_composition(t, ROT, sample_col="library_id", group_col="estimulo",
                            covars=["patient", "classificacao", "doenca"], min_cells=MIN_TREG)
comp["meta"]["pct_mt"] = pct_mt.reindex(comp["meta"].index).astype(float)
comp["cell_cols"] = [c for c in ESTADOS if c in comp["cell_cols"]]
comp["counts"], comp["proportion"] = comp["counts"][comp["cell_cols"]], comp["proportion"][comp["cell_cols"]]
print(f"{len(comp['counts'])} bibliotecas no teste; estados: {comp['cell_cols']}")

# %% [markdown]
# ## 2. Estímulo: ML × NS, dentro do paciente

# %%
MODELOS = {"paciente_mt": ["patient", "pct_mt"], "paciente": ["patient"]}
est = {}
for nome, covs in MODELOS.items():
    est[nome] = CP.run_contrast(comp, comp["cell_cols"], ordem_grupos=["estimulado", "nao estimulado"],
                                covars=covs, verbose=False)
    io.save_table(est[nome], NB, f"estimulo_{nome}", index=False,
                  description=f"CLR (dentro da Treg) ~ estímulo + {' + '.join(covs)}, contraste ML − NS")
res = est["paciente_mt"]

pm = comp["proportion"].join(comp["meta"][["estimulo", "patient"]])
ns = pm[pm.estimulo == "nao estimulado"].set_index("patient")[comp["cell_cols"]]
ml = pm[pm.estimulo == "estimulado"].set_index("patient")[comp["cell_cols"]]
pares = ns.index.intersection(ml.index)
ns, ml = ns.loc[pares], ml.loc[pares]
s, d = (ml > ns).sum(), (ml < ns).sum()
cons = pd.DataFrame({"ML > NS": s, "ML < NS": d,
                     "p do sinal": [binomtest(int(max(x, y)), int(x + y)).pvalue for x, y in zip(s, d)],
                     "% mediana NS": 100 * ns.median(), "% mediana ML": 100 * ml.median()})
tab = res.set_index("cell_population")[["estimate", "conf_low", "conf_high", "p_value", "FDR"]].join(cons)
tab["FDR (sem %MT)"] = est["paciente"].set_index("cell_population")["FDR"]
io.save_table(tab.reset_index(), NB, "estimulo_resumo", index=False,
              description="ML − NS dentro da Treg: efeito, FDR, pacientes que sobem e mediana das frações")
display(tab.round(3))

sub = (f"CLR dentro da Treg ~ estímulo + paciente + %MT · BH entre 3 estados · {len(comp['counts'])} bibliotecas "
       f"({len(pares)} pares; HNP44_NS fora, < {MIN_TREG} Treg)")
fig, _ = FR.forest(res, comp, cores_grupo=COR_EST, rotulos=ROT_EST, subtitulo=sub, rotulos_linha=ROTULOS_LINHA,
                   titulo="Estados da Treg (fração dentro da Treg) · estimulado (ML) vs não estimulado (NS)")
plotting.savefig(fig, NB, "forest_estimulo", data=res, data_index=False,
                 description="Forest ML − NS da composição dentro da Treg")
plt.show()

# %% [markdown]
# ### As frações por paciente

# %%
OFF = {"nao estimulado": -0.2, "estimulado": 0.2}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
for ax, e in zip(axes, ESTADOS):
    vals = 100 * frac[e]
    plotting.paired_dots(ax, vals)
    for L in config.LIBRARIES:
        if cont.loc[L, "Treg"] < MIN_TREG:
            p = config.patient_of(L)
            ax.plot(config.PATIENTS.index(p) + (-0.16 if L.endswith("NS") else 0.16), vals[L], "o", ms=8,
                    mfc=INK["surface"], mec=plotting.stim_color(L), mew=1.5, zorder=5)
    r = tab.loc[e]
    ax.set_title(f"{e}\nML > NS em {int(r['ML > NS'])} de {len(pares)} · efeito CLR {F.f(r['estimate'], 2)} · "
                 f"FDR {F.f(r['FDR'], 2)}", fontsize=9.5, loc="left")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.tick_params(axis="x", labelsize=7.5)
axes[0].set_ylabel("fração da Treg da biblioteca")
plotting.stim_legend(axes[0], loc="upper left")
fig.suptitle(f"Em que estado está a Treg: NS × ML por paciente · {plotting.N_DESIGN}", x=0.01, ha="left",
             fontsize=11.5, color=INK["primary"])
plotting.note(fig, f"Cada ponto = uma biblioteca; as três frações somam 100 %. Ponto vazio: < {MIN_TREG} Treg "
                   "(HNP44_NS, 5 Treg), fora do teste.", y=0.0)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
plotting.savefig(fig, NB, "fracoes_por_paciente", data=frac.reset_index(), data_index=False,
                 description="Fração de cada estado dentro da Treg, NS × ML por paciente")
plt.show()

# %% [markdown]
# ## 3. Grupo clínico (descritivo): um ponto por paciente

# %%
CONTRASTES = {"hanseniase_x_controle": ("doenca", ["hanseniase", "controle"]),
              "PB_x_controle": ("classificacao", ["PB", "controle"])}
for nome_c, (col, ordem) in CONTRASTES.items():
    cp = CS.comp_paciente(comp, "patient", col, ordem)
    r = CS.run_contrast_paciente(comp, cp, comp["cell_cols"], ordem, covars=[])
    io.save_table(r, NB, f"{nome_c}", index=False, description=f"{nome_c}, composição dentro da Treg: {r.attrs['modelo']}")
    display(r[["cell_population", "estimate", "p_value", "FDR"]].round(3))
    n = cp["meta"][col].value_counts()
    sub = (f"média do CLR por paciente (NS e ML) ~ {col} · BH entre 3 estados · {len(cp['proportion'])} pacientes "
           f"({ordem[0]} {n.get(ordem[0], 0)} · {ordem[1]} {n.get(ordem[1], 0)}) · descritivo")
    fig, _ = FR.forest(r, cp, cores_grupo=COR_CLI, rotulos=ROT_CLI, subtitulo=sub, rotulos_linha=ROTULOS_LINHA,
                       titulo=f"Estados da Treg · {ROT_CLI[ordem[0]]} vs {ROT_CLI[ordem[1]]}")
    plotting.savefig(fig, NB, f"forest_{nome_c}", data=r, data_index=False,
                     description=f"Forest {nome_c} da composição dentro da Treg")
    plt.show()
