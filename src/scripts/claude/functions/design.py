"""
Derivação e auditoria do desenho experimental (seções 23 e 24).

O objeto original tem `library_id` (14 bibliotecas) e `classificacao` (3 níveis).
Faltam duas coisas para a estatística ser correta:

1. **paciente** — a unidade experimental. Cada paciente contribui com duas
   bibliotecas (ML = estimulada, NS = não estimulada). Sem essa coluna,
   qualquer modelo trata as duas bibliotecas do mesmo paciente como
   independentes.
2. **classificação correta** — `classificacao` rotula HNP44 (hanseníase neural
   pura) como "MB", porque a regra original era um `else` para tudo que não
   começasse com PB ou CTH.

Nada é sobrescrito: as colunas novas (`patient`, `classification`,
`stimulation`) convivem com as originais.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CLASSIFICATION_ORDER,
    PATIENT_CLASSIFICATION,
    STIMULATION_ORDER,
    STIMULATION_SUFFIX,
)


def derive_design(adata, *, sample_col: str = "library_id", inplace: bool = True):
    """Acrescenta `patient`, `classification` e `stimulation` a partir de library_id.

    Retorna o AnnData (mesmo objeto se inplace) para permitir encadeamento.
    """
    if not inplace:
        adata = adata.copy()

    lib = adata.obs[sample_col].astype(str)

    patient = lib.str.rsplit("_", n=1).str[0]
    suffix = lib.str.rsplit("_", n=1).str[1]

    unknown_p = sorted(set(patient) - set(PATIENT_CLASSIFICATION))
    if unknown_p:
        raise ValueError(
            f"pacientes sem classificação declarada em config.PATIENT_CLASSIFICATION: "
            f"{unknown_p}. Preencha explicitamente — não há regra 'else' segura."
        )
    unknown_s = sorted(set(suffix) - set(STIMULATION_SUFFIX))
    if unknown_s:
        raise ValueError(f"sufixos de estímulo desconhecidos: {unknown_s}")

    adata.obs["patient"] = pd.Categorical(patient, categories=sorted(PATIENT_CLASSIFICATION))
    adata.obs["classification"] = pd.Categorical(
        patient.map(PATIENT_CLASSIFICATION), categories=CLASSIFICATION_ORDER
    )
    adata.obs["stimulation"] = pd.Categorical(
        suffix.map(STIMULATION_SUFFIX), categories=STIMULATION_ORDER
    )
    return adata


def design_table(adata, *, sample_col: str = "library_id",
                 celltype_col: str | None = None) -> pd.DataFrame:
    """Tabela pedida na seção 23: uma linha por amostra."""
    obs = adata.obs
    rows = []
    for sample, sub in obs.groupby(sample_col, observed=True):
        row = {
            "sample": sample,
            "patient": sub["patient"].iloc[0],
            "classification": sub["classification"].iloc[0],
            "classification_original": sub["classificacao"].iloc[0]
            if "classificacao" in obs else None,
            "stimulation": sub["stimulation"].iloc[0],
            "batch": sample,
            "n_cells": len(sub),
        }
        if celltype_col and celltype_col in obs:
            row["n_celltypes_observed"] = sub[celltype_col].nunique()
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["classification", "patient", "stimulation"])
    return df.reset_index(drop=True)


def design_summary(adata) -> dict[str, pd.DataFrame]:
    """Os cruzamentos que a seção 23 exige, antes de qualquer inferência."""
    obs = adata.obs
    per_sample = obs[["patient", "classification", "stimulation"]].copy()
    per_sample["sample"] = obs["library_id"].astype(str)
    uniq = per_sample.drop_duplicates("sample")

    return {
        # quantos PACIENTES por grupo — não quantas células
        "patients_per_classification": (
            uniq.drop_duplicates("patient")
            .groupby("classification", observed=False).size()
            .rename("n_patients").to_frame()
        ),
        "samples_per_classification": (
            uniq.groupby("classification", observed=False).size()
            .rename("n_samples").to_frame()
        ),
        "classification_x_stimulation_samples": pd.crosstab(
            uniq["classification"], uniq["stimulation"], dropna=False
        ),
        "classification_x_stimulation_cells": pd.crosstab(
            obs["classification"], obs["stimulation"], dropna=False
        ),
        "patient_x_stimulation_cells": pd.crosstab(
            obs["patient"], obs["stimulation"], dropna=False
        ),
    }


def check_pairing(adata) -> pd.DataFrame:
    """O estímulo é pareado dentro de paciente? Determina se cabe modelo pareado."""
    obs = adata.obs
    uniq = obs[["patient", "stimulation", "library_id"]].drop_duplicates()
    tab = pd.crosstab(uniq["patient"], uniq["stimulation"])
    tab["paired"] = (tab.get("estimulado", 0) > 0) & (tab.get("nao_estimulado", 0) > 0)
    cells = pd.crosstab(obs["patient"], obs["stimulation"])
    tab["n_cells_estimulado"] = cells.get("estimulado", 0)
    tab["n_cells_nao_estimulado"] = cells.get("nao_estimulado", 0)
    tab["min_n_cells"] = tab[["n_cells_estimulado", "n_cells_nao_estimulado"]].min(axis=1)
    return tab


def classification_is_fixed_per_patient(adata) -> bool:
    """Classificação clínica varia dentro de paciente? (não deveria)"""
    return bool(
        (adata.obs.groupby("patient", observed=True)["classification"].nunique() <= 1).all()
    )


def feasible_contrasts(adata, *, min_patients: int = 2) -> pd.DataFrame:
    """Quais contrastes entre classificações têm réplica biológica suficiente.

    `min_patients=2` é o mínimo aritmético para estimar variância dentro de
    grupo. Não é o mínimo para uma conclusão defensável — apenas o mínimo para
    o modelo não ser singular.
    """
    obs = adata.obs
    n_pat = (obs[["patient", "classification"]].drop_duplicates()
             .groupby("classification", observed=False).size())

    rows = []
    groups = [g for g in CLASSIFICATION_ORDER if g in n_pat.index]
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            na, nb = int(n_pat.get(a, 0)), int(n_pat.get(b, 0))
            feasible = na >= min_patients and nb >= min_patients
            rows.append({
                "contrast": f"{b} vs {a}",
                "n_patients_a": na,
                "n_patients_b": nb,
                "feasible_inferential": feasible,
                "status": "inferencial" if feasible else "exploratório (descritivo apenas)",
            })
    return pd.DataFrame(rows)
