"""
Atribuição de rótulos a partir de scores, com confiança explícita.

Duas rotas, correspondentes às duas anotações do projeto:

* ``assign_by_cluster`` — atribui **um** rótulo por cluster. É a forma da
  anotação convencional da literatura: cada cluster recebe o subtipo cujo score
  se destaca.
* ``assign_modules_per_cell`` — atribui **um valor por módulo, por célula**, e
  permite que uma célula seja positiva para vários programas funcionais ao mesmo
  tempo. É a forma da anotação modular (seção 17 do briefing: não forçar
  categoria única quando o modelo biológico é modular).

Em ambas, a confiança vem da **margem** entre o primeiro e o segundo colocado.
Margem pequena significa que a célula (ou o cluster) está entre dois estados, e
o rótulo é frágil — informação que um `idxmax` sozinho descarta silenciosamente.
Foi exatamente assim que a anotação modular original colapsou para um único
nível: `score_matrix.idxmax(axis=1)` sem verificar se havia máximo real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_profile(adata, *, cluster_key: str, score_cols, zscore: bool = True,
                    strip_prefix: str = "") -> pd.DataFrame:
    """Média de cada score por cluster, padronizada **entre clusters**.

    A padronização é por coluna (score), não por linha: a pergunta é "este
    cluster tem mais deste programa que os outros clusters?", que é a
    comparação relevante para anotar.
    """
    prof = adata.obs.groupby(cluster_key, observed=True)[list(score_cols)].mean()
    if strip_prefix:
        prof.columns = [c.replace(strip_prefix, "") for c in prof.columns]
    if zscore:
        prof = (prof - prof.mean()) / (prof.std(ddof=0) + 1e-9)
    return prof


def assign_by_cluster(profile: pd.DataFrame, *, min_z: float = 0.5,
                      min_margin: float = 0.3,
                      fallback: str = "não classificado") -> pd.DataFrame:
    """Rótulo por cluster com confiança baseada na margem para o segundo lugar.

    * ``min_z``      — o vencedor precisa se destacar dos demais clusters.
    * ``min_margin`` — precisa se destacar do segundo programa **no mesmo
      cluster**; sem isso, o cluster é ambíguo entre dois estados.

    Clusters que não atendem aos dois critérios ficam com ``fallback`` em vez de
    receber um rótulo que os dados não sustentam.
    """
    linhas = []
    for cl, row in profile.iterrows():
        ordenado = row.sort_values(ascending=False)
        top, z1 = ordenado.index[0], float(ordenado.iloc[0])
        segundo = ordenado.index[1] if len(ordenado) > 1 else None
        z2 = float(ordenado.iloc[1]) if len(ordenado) > 1 else -np.inf
        margem = z1 - z2

        ok = (z1 >= min_z) and (margem >= min_margin)
        if ok:
            confianca = "alta" if (z1 >= 1.0 and margem >= 0.7) else "média"
        else:
            confianca = "baixa"

        linhas.append({
            "cluster": str(cl),
            "label": top if ok else fallback,
            "melhor_candidato": top,
            "z_top": z1,
            "segundo_candidato": segundo,
            "z_segundo": z2,
            "margem": margem,
            "confianca": confianca,
        })
    return pd.DataFrame(linhas).set_index("cluster")


def assign_modules_per_cell(adata, modules_spec: dict, *, prefix="mod_",
                            min_z: float = 0.5, min_margin: float = 0.25,
                            multilabel_modules=("function",),
                            multilabel_z: float = 0.5) -> pd.DataFrame:
    """Atribui um valor por módulo, por célula.

    Módulos em ``multilabel_modules`` admitem **vários rótulos simultâneos** —
    uma célula pode ser TH1-like e citotóxica ao mesmo tempo, e forçá-la a
    escolher seria justamente o erro que a nomenclatura modular quer evitar.
    Os demais módulos são mutuamente exclusivos (uma célula não é naive e
    exausta ao mesmo tempo).

    Devolve um DataFrame indexado por ``obs_names`` com, para cada módulo, a
    atribuição e a confiança.
    """
    out = pd.DataFrame(index=adata.obs_names)

    for modulo, spec in modules_spec.items():
        niveis = list(spec["niveis"])
        cols = [f"{prefix}{modulo}_{n}" for n in niveis]
        cols = [c for c in cols if c in adata.obs.columns]
        if not cols:
            out[f"{modulo}"] = "não avaliável"
            out[f"{modulo}_confianca"] = "nenhuma"
            continue

        M = adata.obs[cols].to_numpy(dtype=float)
        # padroniza cada nível entre células, para os níveis serem comparáveis
        Z = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-9)
        nomes = [c.replace(f"{prefix}{modulo}_", "") for c in cols]

        if modulo in multilabel_modules:
            positivos = Z >= multilabel_z
            rotulos = [
                "+".join([n for n, p in zip(nomes, linha) if p]) or "nenhum"
                for linha in positivos
            ]
            n_pos = positivos.sum(axis=1)
            out[modulo] = rotulos
            out[f"{modulo}_n_programas"] = n_pos
            out[f"{modulo}_confianca"] = np.where(
                n_pos == 0, "nenhuma", np.where(n_pos == 1, "alta", "múltiplo"))
        else:
            ordem = np.argsort(-Z, axis=1)
            z1 = Z[np.arange(len(Z)), ordem[:, 0]]
            z2 = (Z[np.arange(len(Z)), ordem[:, 1]] if Z.shape[1] > 1
                  else np.full(len(Z), -np.inf))
            margem = z1 - z2
            vencedor = np.array(nomes)[ordem[:, 0]]

            ok = (z1 >= min_z) & (margem >= min_margin)
            out[modulo] = np.where(ok, vencedor, "indeterminado")
            out[f"{modulo}_confianca"] = np.where(
                ~ok, "baixa",
                np.where((z1 >= 1.0) & (margem >= 0.6), "alta", "média"))
            out[f"{modulo}_margem"] = margem

    return out


def compose_modular_label(modules_df: pd.DataFrame, *, ordem=("lineage",
                          "function", "differentiation", "migration"),
                          sep=" / ", omitir=("indeterminado", "nenhum",
                                             "não avaliável")) -> pd.Series:
    """Monta o rótulo modular legível a partir das atribuições por módulo.

    Módulos indeterminados são **omitidos**, não preenchidos com um palpite —
    é a diferença entre "não medimos isso" e "isto é negativo".
    """
    partes = []
    for _, row in modules_df.iterrows():
        p = ["CD4"]
        for m in ordem:
            v = row.get(m)
            if v is not None and str(v) not in omitir:
                p.append(str(v))
        partes.append(sep.join(p))
    return pd.Series(partes, index=modules_df.index, name="modular_label")


def agreement_matrix(a: pd.Series, b: pd.Series, *, normalize="index") -> pd.DataFrame:
    """Matriz de correspondência entre duas anotações."""
    return pd.crosstab(a.astype(str), b.astype(str), normalize=normalize)


def annotation_confidence_summary(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Distribuição de confiança por módulo, para o relatório."""
    linhas = []
    for c in cols:
        vc = df[c].value_counts(normalize=True)
        linhas.append({"modulo": c.replace("_confianca", ""),
                       **{k: round(float(v), 3) for k, v in vc.items()}})
    return pd.DataFrame(linhas).fillna(0.0)
