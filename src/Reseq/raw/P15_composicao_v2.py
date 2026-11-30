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
# # P15 — Composição celular com a `anotacaoFinal_v2` (2ª rodada, só CD4)
#
# **Pergunta.** A proporção de cada tipo CD4⁺ muda com o estímulo (NS × ML) ou entre os grupos
# clínicos?
#
# **Objeto:** `HEAVY_OUT/.../P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad` (30.933 CD4).
# **Rótulos:** `anotacaoFinal_v2`, com o "contaminante (γδ T / NK)" (102 células) **reatribuído a
# Temra (Th1)**, como decidido no P14a; e uma granularidade larga, a família do rótulo
# (Tnaive, transição, Tcm, Tem, Temra, Tact, Treg).
#
# **Método:** o mesmo do P17 da 1ª rodada (`analises_previas/P17_composicao_forest`), isto é, o
# `forest_composicao` do espacial com a adaptação de `functions/composicao_sc.py`:
#
# * proporção por biblioteca (≥ 30 células) → CLR com pseudocontagem na escala de contagem →
#   filtro de prevalência (≥ 1 % em ≥ 3 amostras de cada grupo) → `lm` por tipo → BH entre os tipos;
# * **estímulo**: `CLR ~ estímulo + paciente + %MT` nas 14 bibliotecas (pareado; figura), com
#   variantes sem %MT, com profundidade e sem paciente;
# * **grupo clínico**: um ponto por paciente (média do CLR de NS e ML); hanseníase (4) × controle (3)
#   e PB (2) × controle (3). MB e NP têm n = 1 e só entram dentro de "hanseníase". Descritivo.

# %%
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")

import warnings
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

from functions import config, io, issues, plotting
from functions import composicao as CP
from functions import composicao_sc as CS
from functions import forest_composicao as FR

NB = "P15_composicao_v2"
OBJ = "/home/pedrovp/singleCellTaru_claude/reseq_raw/P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad"
FINA, LARGA = "anotacaoFinal_v2", "familia"
GRANS = [FINA, LARGA]
log = issues.IssueLog(NB)
pd.set_option("display.width", 230)
plt.rcParams["savefig.bbox"] = "tight"

COR_EST = {"nao estimulado": plotting.STIMULATION_COLORS["nao_estimulado"],
           "estimulado": plotting.STIMULATION_COLORS["estimulado"]}
ROT_EST = {"nao estimulado": "não estimulado (NS)", "estimulado": "estimulado (ML)"}
COR_CLI = {"controle": plotting.CLASSIFICATION_COLORS["controle"], "PB": plotting.CLASSIFICATION_COLORS["PB"],
           "hanseniase": plotting.CLASSIFICATION_COLORS["PB"]}
ROT_CLI = {"controle": "controle", "PB": "paucibacilar (PB)", "hanseniase": "hanseníase (PB + MB + NP)"}


def familia(r: str) -> str:
    if r.startswith("shift"):
        return "transição Tnaive/Tcm"
    f = r.split(" (")[0].strip()
    return "Treg" if f in ("eTreg", "Treg") else f


# %% [markdown]
# ## 1. Células e desenho

# %%
a = ad.read_h5ad(OBJ)
v2 = a.obs[FINA].astype(str)
n_cont = int(v2.str.startswith("contami").sum())
a.obs[FINA] = v2.where(~v2.str.startswith("contami"), "Temra (Th1)")
a.obs[LARGA] = a.obs[FINA].map(familia)
o = a.obs
cel = o[["library_id", "patient", "estimulo", FINA, LARGA]].astype(str).copy()
cel["classificacao"] = cel["patient"].map(config.PATIENT_CLASSIFICATION)
assert cel["classificacao"].notna().all()
cel["doenca"] = np.where(cel["classificacao"] == "controle", "controle", "hanseniase")
print(f"{a.n_obs:,} células · {cel.library_id.nunique()} bibliotecas · {cel.patient.nunique()} pacientes · "
      f"{n_cont} contaminantes → Temra (Th1)".replace(",", "."))
display(pd.crosstab(cel[FINA], cel[LARGA]))

smp = o.groupby("library_id", observed=True).agg(
    patient=("patient", "first"), estimulo=("estimulo", "first"),
    pct_mt=("pct_counts_mt", "median"), umi=("total_counts", "median"), n=("patient", "size"))
smp["patient"] = smp["patient"].astype(str); smp["estimulo"] = smp["estimulo"].astype(str)
smp["classificacao"] = smp["patient"].map(config.PATIENT_CLASSIFICATION)
smp["log_umi"] = np.log10(smp["umi"])
io.save_table(smp.round(3), NB, "desenho_amostras", description="Desenho por biblioteca: paciente, estímulo, %MT e UMI medianos")
display(smp.sort_values(["classificacao", "patient", "estimulo"]).round(2))

# %% [markdown]
# **Covariáveis.** Entram como "de precisão" só se não diferem entre os grupos comparados.

# %%
ns_ = smp[smp.estimulo == "nao estimulado"].set_index("patient")
ml_ = smp[smp.estimulo == "estimulado"].set_index("patient").loc[ns_.index]
cov_check = []
for c in ["pct_mt", "umi"]:
    cov_check.append({"covariável": c, "contraste": "ML × NS (Wilcoxon pareado)",
                      "ML − NS mediano": float((ml_[c] - ns_[c]).median()), "p": wilcoxon(ml_[c], ns_[c]).pvalue})
    pm = smp.groupby("patient")[c].mean(); cl = pd.Series(config.PATIENT_CLASSIFICATION)[pm.index]
    for nome, alvo in [("hanseníase × controle", cl != "controle"), ("PB × controle", cl == "PB")]:
        cov_check.append({"covariável": c, "contraste": f"{nome} (Mann-Whitney, média do paciente)",
                          "ML − NS mediano": np.nan, "p": mannwhitneyu(pm[alvo], pm[cl == "controle"]).pvalue})
cov_check = pd.DataFrame(cov_check)
io.save_table(cov_check, NB, "covariaveis", index=False, description="%MT e UMI contra cada contraste")
display(cov_check.round(3))

# %% [markdown]
# ## 2. Rótulos das linhas: 3 marcadores por tipo (Wilcoxon na lognorm, sem RP/MT/ENSG)

# %%
b = ad.AnnData(X=a.X, obs=a.obs[GRANS].copy())
b.var_names = a.var["gene_symbol"].astype(str).values
b.var_names_make_unique()
rotulos = {}
for gran in GRANS:
    b.obs[gran] = b.obs[gran].astype(str).astype("category")
    sc.tl.rank_genes_groups(b, gran, method="wilcoxon", n_genes=30, key_added=f"rgg_{gran}")
    nomes = pd.DataFrame(b.uns[f"rgg_{gran}"]["names"])
    inf = lambda s: s[~s.str.match(r"^(RP[LS]\d|MT-|ENSG)")].head(3)
    rotulos[gran] = {c: f"{c} · " + ", ".join(inf(nomes[c])) for c in nomes.columns}
del b
io.save_table(pd.DataFrame([(g, k, v) for g, d in rotulos.items() for k, v in d.items()],
                           columns=["granularidade", "tipo", "rotulo"]), NB, "marcadores", index=False,
              description="3 marcadores por tipo, para rotular as linhas dos forests")

# %% [markdown]
# ## 3. Estímulo: ML × NS, dentro do paciente

# %%
MODELOS_EST = {
    "paciente_mt": ["patient", "pct_mt"],        # figura
    "paciente": ["patient"],
    "paciente_mt_umi": ["patient", "pct_mt", "log_umi"],
    "sem_paciente_mt": ["pct_mt"],
}
ORDEM_EST = ["estimulado", "nao estimulado"]     # efeito > 0 = maior em ML

comps, filtros, est = {}, {}, {}
for gran in GRANS:
    comp = CP.build_composition(cel, gran, sample_col="library_id", group_col="estimulo",
                                covars=["patient", "classificacao", "doenca"], min_cells=30)
    for c in ["pct_mt", "log_umi"]:
        comp["meta"][c] = smp[c].reindex(comp["meta"].index).astype(float)
    filt = CP.filtro_prevalencia(comp, min_pac=3, min_frac=0.01)
    comps[gran], filtros[gran] = comp, filt
    io.save_table(filt["tabela"], NB, f"filtro_prevalencia_estimulo_{gran}", description=f"Filtro de prevalência, ML × NS ({gran})")
    print(f"\n=== {gran}: {len(filt['testaveis'])} de {len(comp['cell_cols'])} tipos testáveis; fora: {filt['excluidos']}")
    for nome, covs in MODELOS_EST.items():
        res = CP.run_contrast(comp, filt["testaveis"], ordem_grupos=ORDEM_EST, covars=covs, verbose=False)
        est[(gran, nome)] = res
        io.save_table(res, NB, f"estimulo_{gran}_{nome}", index=False,
                      description=f"CLR ~ estímulo + {' + '.join(covs)} ({gran}), contraste ML − NS")
    cmp = pd.DataFrame({n: est[(gran, n)].set_index("cell_population")["FDR"] for n in MODELOS_EST})
    cmp.insert(0, "efeito (figura)", est[(gran, "paciente_mt")].set_index("cell_population")["estimate"])
    cmp = cmp.sort_values("paciente_mt")
    io.save_table(cmp, NB, f"comparacao_modelos_estimulo_{gran}", description=f"FDR do ML − NS nos quatro modelos ({gran})")
    display(cmp.round(4))

for gran in GRANS:
    res, comp = est[(gran, "paciente_mt")], comps[gran]
    sub = (f"CLR ~ estímulo + paciente + %MT · BH entre {len(res)} tipos · {res.attrs['n_amostras']} bibliotecas "
           f"(NS 7 · ML 7) de 7 pacientes · {gran}")
    fig, _ = FR.forest(res, comp, cores_grupo=COR_EST, rotulos=ROT_EST, subtitulo=sub, rotulos_linha=rotulos[gran],
                       titulo=f"Composição celular ({gran}) · estimulado (ML) vs não estimulado (NS)")
    plotting.savefig(fig, NB, f"forest_estimulo_{gran}", data=res, data_index=False,
                     description=f"Forest do contraste ML − NS, pareado por paciente ({gran})")
    plt.show()

# %% [markdown]
# **Consistência entre pacientes** (teste do sinal; 7/7 → p = 0,016; 6/7 → p = 0,125).

# %%
for gran in GRANS:
    comp = comps[gran]
    pm = comp["proportion"].join(comp["meta"][["estimulo", "patient"]])
    ns = pm[pm.estimulo == "nao estimulado"].set_index("patient")[comp["cell_cols"]]
    ml = pm[pm.estimulo == "estimulado"].set_index("patient")[comp["cell_cols"]].loc[ns.index]
    s, d = (ml > ns).sum(), (ml < ns).sum()
    cons = pd.DataFrame({"ML > NS": s, "ML < NS": d,
                         "p do sinal": [binomtest(int(max(x, y)), int(x + y)).pvalue if x + y else np.nan for x, y in zip(s, d)],
                         "% mediana NS": 100 * ns.median(), "% mediana ML": 100 * ml.median(),
                         "FDR (figura)": est[(gran, "paciente_mt")].set_index("cell_population")["FDR"]}
                        ).sort_values("p do sinal")
    io.save_table(cons, NB, f"consistencia_pacientes_{gran}", description=f"Pacientes em que ML > NS ({gran})")
    display(cons.round(3))

# %% [markdown]
# **Sensibilidade: sem o filtro de prevalência.** As Tact quase não existem em NS (mediana < 1 %),
# então o filtro as exclui justamente por serem induzidas pelo estímulo. Aqui todos os tipos entram
# (a pseudocontagem de contagem lida com os zeros); o BH passa a ser entre todos eles.

# %%
sem_filtro = {}
for gran in GRANS:
    comp = comps[gran]
    res = CP.run_contrast(comp, comp["cell_cols"], ordem_grupos=ORDEM_EST, covars=["patient", "pct_mt"], verbose=False)
    sem_filtro[gran] = res
    io.save_table(res, NB, f"estimulo_{gran}_paciente_mt_sem_filtro", index=False,
                  description=f"CLR ~ estímulo + paciente + %MT ({gran}), sem filtro de prevalência")
    display(res[["cell_population", "estimate", "p_value", "FDR"]].round(4))
    sub = (f"CLR ~ estímulo + paciente + %MT · SEM filtro de prevalência · BH entre {len(res)} tipos · "
           f"14 bibliotecas de 7 pacientes · {gran}")
    fig, _ = FR.forest(res, comp, cores_grupo=COR_EST, rotulos=ROT_EST, subtitulo=sub, rotulos_linha=rotulos[gran],
                       titulo=f"Composição celular ({gran}) · ML vs NS · sensibilidade sem filtro")
    plotting.savefig(fig, NB, f"forest_estimulo_sem_filtro_{gran}", data=res, data_index=False,
                     description=f"Forest ML − NS sem filtro de prevalência ({gran})")
    plt.show()

# %% [markdown]
# ## 4. Grupo clínico: um ponto por paciente

# %%
CONTRASTES = {"hanseniase_x_controle": ("doenca", ["hanseniase", "controle"]),
              "PB_x_controle": ("classificacao", ["PB", "controle"])}
cli = {}
for gran in GRANS:
    comp = comps[gran]
    for nome_c, (col, ordem) in CONTRASTES.items():
        cp_all = CS.comp_paciente(comp, "patient", col, ordem)
        filt = CS.filtro_prevalencia(cp_all, min_pac=3, min_frac=0.01)
        print(f"\n=== {gran} · {nome_c}: {len(cp_all['proportion'])} pacientes "
              f"({cp_all['meta'][col].value_counts().to_dict()}); {len(filt['testaveis'])} de "
              f"{len(comp['cell_cols'])} tipos; fora: {filt['excluidos']}")
        modelos = {"media": (None, []), "media_mt": (None, ["pct_mt"]),
                   "so_NS": ("nao estimulado", []), "so_ML": ("estimulado", [])}
        for nome_m, (estim, covs) in modelos.items():
            cp = CS.comp_paciente(comp, "patient", col, ordem, estimulo=estim)
            res = CS.run_contrast_paciente(comp, cp, filt["testaveis"], ordem, covars=covs)
            cli[(gran, nome_c, nome_m)] = (res, cp)
            io.save_table(res, NB, f"{nome_c}_{gran}_{nome_m}", index=False,
                          description=f"{nome_c}, {gran}, {nome_m}: {res.attrs['modelo']}")
        cmp = pd.DataFrame({n: cli[(gran, nome_c, n)][0].set_index("cell_population")["FDR"] for n in modelos})
        cmp.insert(0, "efeito (figura)", cli[(gran, nome_c, "media")][0].set_index("cell_population")["estimate"])
        cmp.insert(1, "p (figura)", cli[(gran, nome_c, "media")][0].set_index("cell_population")["p_value"])
        cmp = cmp.sort_values("p (figura)")
        io.save_table(cmp, NB, f"comparacao_modelos_{nome_c}_{gran}", description=f"FDR nos quatro modelos ({nome_c}, {gran})")
        display(cmp.round(4))

for gran in GRANS:
    for nome_c, (col, ordem) in CONTRASTES.items():
        res, cp = cli[(gran, nome_c, "media")]
        n = cp["meta"][col].value_counts()
        sub = (f"média do CLR por paciente (NS e ML) ~ {col} · BH entre {len(res)} tipos · {res.attrs['n_amostras']} pacientes "
               f"({ordem[0]} {n.get(ordem[0], 0)} · {ordem[1]} {n.get(ordem[1], 0)}) · 1 ponto = 1 paciente · {gran}")
        fig, _ = FR.forest(res, cp, cores_grupo=COR_CLI, rotulos=ROT_CLI, subtitulo=sub, rotulos_linha=rotulos[gran],
                           titulo=f"Composição celular ({gran}) · {ROT_CLI[ordem[0]]} vs {ROT_CLI[ordem[1]]}")
        plotting.savefig(fig, NB, f"forest_{nome_c}_{gran}", data=res, data_index=False,
                         description=f"Forest do contraste {nome_c} por paciente ({gran})")
        plt.show()

# %% [markdown]
# ## Problemas encontrados

# %%
log.add("INFO", "seção 1", f"{n_cont} células 'contaminante (γδ T / NK)' reatribuídas a Temra (Th1)",
        evidence="decisão do P14a", impact="Temra (Th1) cresce ~9 %", recommendation="nenhuma")
log.add("MAJOR", "seção 4", "grupos clínicos com poucos pacientes",
        evidence="hanseníase × controle = 4 × 3 pacientes; PB × controle = 2 × 3; MB e NP n = 1",
        impact="pouco poder; ausência de efeito não é evidência de ausência",
        recommendation="ler como exploratório")
issues.show(log.save())
