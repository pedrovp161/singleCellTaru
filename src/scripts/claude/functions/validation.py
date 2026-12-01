"""
Funções de validação (seção 34) e registro de problemas (seção 37).

Cada validador devolve uma lista de ``Issue``. Um ``Issue`` sempre carrega
severidade, local, impacto e correção proposta — nunca só "deu erro".

Severidades:
    CRITICAL — invalida um resultado já produzido.
    MAJOR    — enviesa ou fragiliza um resultado; exige correção antes de publicar.
    MINOR    — imprecisão metodológica sem impacto demonstrado nos resultados.
    INFO     — característica do dado que precisa ser documentada, não um erro.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

Severity = Literal["CRITICAL", "MAJOR", "MINOR", "INFO"]

_SEVERITY_ORDER = {"CRITICAL": 0, "MAJOR": 1, "MINOR": 2, "INFO": 3}


@dataclass
class Issue:
    problem: str
    location: str
    severity: Severity
    impact: str
    correction: str
    validation: str = ""
    status: str = "aberto"
    evidence: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.severity}] {self.location}: {self.problem}"


class IssueLog:
    """Acumulador de problemas, exportável para o relatório final (seção 40B)."""

    def __init__(self) -> None:
        self._issues: list[Issue] = []

    def add(self, issue: Issue) -> Issue:
        self._issues.append(issue)
        return issue

    def extend(self, issues: Iterable[Issue]) -> None:
        self._issues.extend(issues)

    def __len__(self) -> int:
        return len(self._issues)

    def __iter__(self):
        return iter(self._issues)

    def to_frame(self) -> pd.DataFrame:
        if not self._issues:
            # mesmas colunas do caso não-vazio, para que `drop(columns="evidence")`
            # e afins funcionem igual quando nada foi registrado
            return pd.DataFrame(
                columns=["severity", "location", "problem", "impact",
                         "correction", "validation", "status", "evidence"]
            )
        df = pd.DataFrame([asdict(i) for i in self._issues])
        df["_ord"] = df["severity"].map(_SEVERITY_ORDER)
        df = df.sort_values(["_ord", "location"]).drop(columns="_ord").reset_index(drop=True)
        return df[["severity", "location", "problem", "impact", "correction",
                   "validation", "status", "evidence"]]

    def summary(self) -> pd.Series:
        return self.to_frame()["severity"].value_counts().reindex(
            ["CRITICAL", "MAJOR", "MINOR", "INFO"], fill_value=0
        )

    def show(self, severity: Severity | None = None) -> pd.DataFrame:
        df = self.to_frame()
        if severity:
            df = df[df["severity"] == severity]
        return df.drop(columns="evidence")


# ─────────────────────────────────────────────────────────────────────────────
# Validadores
# ─────────────────────────────────────────────────────────────────────────────

def _is_integer_matrix(M, n: int = 200_000) -> bool:
    d = M.data[:n] if sp.issparse(M) else np.asarray(M).ravel()[:n]
    if d.size == 0:
        return True
    return bool(np.allclose(d, np.round(d)))


def validate_layers(adata, *, counts_layer: str = "counts",
                    lognorm_layer: str | None = "log") -> list[Issue]:
    """Confere que existe uma matriz de contagens e uma de expressão normalizada,
    e que não estão trocadas (seção 33)."""
    issues: list[Issue] = []

    if counts_layer not in adata.layers:
        issues.append(Issue(
            problem=f"layer '{counts_layer}' ausente",
            location="adata.layers",
            severity="CRITICAL",
            impact="pseudobulk, DE por contagem e scVI ficam impossíveis; "
                   "usar X normalizado no lugar produziria estatística inválida.",
            correction="recuperar contagens do objeto a montante da cadeia.",
        ))
    elif not _is_integer_matrix(adata.layers[counts_layer]):
        issues.append(Issue(
            problem=f"layer '{counts_layer}' não contém inteiros",
            location=f"adata.layers['{counts_layer}']",
            severity="CRITICAL",
            impact="qualquer método baseado em contagem (NB/edgeR/DESeq2, scVI) "
                   "assume UMIs inteiros.",
            correction="identificar a matriz de contagens verdadeira.",
        ))

    if lognorm_layer and lognorm_layer in adata.layers:
        L = adata.layers[lognorm_layer]
        if _is_integer_matrix(L):
            issues.append(Issue(
                problem=f"layer '{lognorm_layer}' parece conter contagens, não lognorm",
                location=f"adata.layers['{lognorm_layer}']",
                severity="CRITICAL",
                impact="scores de assinatura e DE por Wilcoxon rodariam sobre "
                       "contagens brutas, dominadas por profundidade de sequenciamento.",
                correction="normalizar (normalize_total + log1p) e regravar.",
            ))
        d = L.data if sp.issparse(L) else np.asarray(L)
        if d.size and d.max() > 50:
            issues.append(Issue(
                problem=f"layer '{lognorm_layer}' tem valor máximo {d.max():.1f}, "
                        f"alto demais para log1p",
                location=f"adata.layers['{lognorm_layer}']",
                severity="MAJOR",
                impact="sugere que a transformação log não foi aplicada.",
                correction="verificar a origem da matriz.",
            ))

    return issues


def validate_metadata(adata, required: dict[str, str], *,
                      max_na_frac: float = 0.0) -> list[Issue]:
    """``required``: {papel_semantico: nome_da_coluna}."""
    issues: list[Issue] = []
    for role, col in required.items():
        if col not in adata.obs.columns:
            issues.append(Issue(
                problem=f"coluna '{col}' (papel: {role}) não existe em obs",
                location="adata.obs",
                severity="CRITICAL",
                impact=f"nenhuma análise que dependa de '{role}' pode ser executada.",
                correction="derivar a coluna ou apontar para o nome correto.",
            ))
            continue
        na = adata.obs[col].isna().mean()
        if na > max_na_frac:
            issues.append(Issue(
                problem=f"coluna '{col}' tem {na:.1%} de valores ausentes",
                location=f"adata.obs['{col}']",
                severity="MAJOR" if na > 0.05 else "MINOR",
                impact="células sem esse rótulo são silenciosamente descartadas "
                       "por groupby/crosstab.",
                correction="preencher ou excluir explicitamente as células.",
                evidence={"na_fraction": float(na)},
            ))
    return issues


def validate_groups(adata, *, group_col: str, sample_col: str,
                    min_samples_per_group: int = 3) -> list[Issue]:
    """Checa se cada nível do grupo tem réplicas biológicas suficientes."""
    issues: list[Issue] = []
    tab = (adata.obs[[group_col, sample_col]].drop_duplicates()
           .groupby(group_col, observed=True).size())

    for grp, n in tab.items():
        if n < min_samples_per_group:
            issues.append(Issue(
                problem=f"grupo '{grp}' tem apenas {n} amostra(s) independente(s)",
                location=f"adata.obs['{group_col}']",
                severity="CRITICAL" if n < 2 else "MAJOR",
                impact="inferência frequentista sobre esse grupo não é sustentável; "
                       "qualquer p-valor viria de pseudorreplicação de células.",
                correction="tratar como exploratório e reportar apenas descritivo, "
                           "ou agrupar níveis se houver justificativa clínica.",
                evidence={"group": str(grp), "n_samples": int(n)},
            ))
    return issues


def validate_sample_balance(adata, *, sample_col: str, min_cells: int = 200) -> list[Issue]:
    """Amostras com poucas células distorcem proporções e pseudobulk."""
    counts = adata.obs[sample_col].value_counts()
    issues: list[Issue] = []
    small = counts[counts < min_cells]
    for s, n in small.items():
        issues.append(Issue(
            problem=f"amostra '{s}' tem apenas {n} células",
            location=f"adata.obs['{sample_col}']",
            severity="MAJOR" if n < 100 else "MINOR",
            impact="proporções de tipo celular nessa amostra têm erro-padrão enorme; "
                   "pseudobulk fica instável.",
            correction="aplicar filtro de número mínimo de células por amostra e "
                       "reportar a exclusão, ou ponderar o modelo.",
            evidence={"sample": str(s), "n_cells": int(n)},
        ))
    ratio = counts.max() / counts.min()
    if ratio > 20:
        issues.append(Issue(
            problem=f"desbalanceamento extremo entre amostras (razão {ratio:.0f}×: "
                    f"{counts.idxmax()}={counts.max()} vs {counts.idxmin()}={counts.min()})",
            location=f"adata.obs['{sample_col}']",
            severity="MAJOR",
            impact="clustering e HVG global são dominados pelas amostras grandes; "
                   "análises por célula ficam efetivamente ponderadas por amostra.",
            correction="usar batch_key em HVG, verificar composição por amostra e "
                       "conduzir a estatística no nível de amostra.",
            evidence={"ratio": float(ratio)},
        ))
    return issues


def validate_confounding(adata, *, group_col: str, batch_col: str,
                         sample_col: str) -> list[Issue]:
    """Detecta confundimento entre grupo e batch.

    `batch_col` e `sample_col` podem ser a mesma coluna (é o caso quando cada
    biblioteca é seu próprio batch) — por isso a lista é deduplicada antes da
    seleção: `obs[[c, c]]` devolveria um DataFrame de 2 colunas.
    """
    cols = list(dict.fromkeys([group_col, batch_col, sample_col]))
    d = adata.obs[cols].drop_duplicates()
    ct = pd.crosstab(d[batch_col], d[group_col])
    # batch que aparece em um único grupo = confundido
    single = (ct > 0).sum(axis=1)
    confounded = single[single == 1]
    issues: list[Issue] = []
    if len(confounded) == len(ct):
        issues.append(Issue(
            problem=f"'{batch_col}' está completamente aninhado em '{group_col}'",
            location=f"adata.obs['{batch_col}'] × ['{group_col}']",
            severity="MAJOR",
            impact="efeito de batch e efeito de grupo são matematicamente "
                   "inseparáveis; correção de batch pode remover o sinal biológico.",
            correction="não incluir batch como covariável no mesmo modelo; "
                       "documentar como limitação estrutural do desenho.",
            evidence={"n_batches": int(len(ct))},
        ))
    return issues


def validate_pseudobulk(adata, *, sample_col: str, group_col: str,
                        celltype_col: str | None = None,
                        min_cells_per_unit: int = 20) -> list[Issue]:
    """Checa se pseudobulk é viável na granularidade pedida."""
    issues: list[Issue] = []
    keys = [sample_col] + ([celltype_col] if celltype_col else [])
    sizes = adata.obs.groupby(keys, observed=True).size()
    too_small = sizes[sizes < min_cells_per_unit]
    if len(too_small):
        issues.append(Issue(
            problem=f"{len(too_small)} de {len(sizes)} unidades de pseudobulk têm "
                    f"< {min_cells_per_unit} células",
            location=f"pseudobulk por {keys}",
            severity="MAJOR",
            impact="perfis de pseudobulk com poucas células são ruidosos e "
                   "puxam o modelo; unidades ausentes desbalanceiam o contraste.",
            correction=f"excluir unidades com < {min_cells_per_unit} células e "
                       f"reportar quais foram excluídas.",
            evidence={"n_units_dropped": int(len(too_small)),
                      "n_units_total": int(len(sizes))},
        ))
    return issues


def validate_annotation(adata, *, annotation_col: str, cluster_col: str) -> list[Issue]:
    """Checa consistência estrutural de uma anotação por cluster."""
    issues: list[Issue] = []
    obs = adata.obs

    if obs[annotation_col].nunique() == 1:
        issues.append(Issue(
            problem=f"'{annotation_col}' tem um único nível "
                    f"('{obs[annotation_col].iloc[0]}') para todas as células",
            location=f"adata.obs['{annotation_col}']",
            severity="CRITICAL",
            impact="a anotação é degenerada — não carrega informação alguma. "
                   "Qualquer figura ou tabela baseada nela é vazia.",
            correction="recomputar a anotação; investigar a etapa que a produziu.",
        ))

    # anotação deve ser função do cluster (1 label por cluster) se foi mapeada assim
    n_labels_per_cluster = obs.groupby(cluster_col, observed=True)[annotation_col].nunique()
    mixed = n_labels_per_cluster[n_labels_per_cluster > 1]
    if len(mixed):
        issues.append(Issue(
            problem=f"{len(mixed)} clusters recebem mais de um rótulo de "
                    f"'{annotation_col}'",
            location=f"adata.obs['{annotation_col}'] × ['{cluster_col}']",
            severity="INFO",
            impact="a anotação não é um mapa cluster→label; é anotação por célula.",
            correction="nenhuma se for intencional; documentar.",
            evidence={"clusters": [str(c) for c in mixed.index[:10]]},
        ))

    sizes = obs[annotation_col].value_counts()
    tiny = sizes[sizes < 30]
    for lbl, n in tiny.items():
        issues.append(Issue(
            problem=f"rótulo '{lbl}' tem apenas {n} células",
            location=f"adata.obs['{annotation_col}']",
            severity="MINOR",
            impact="população rara; proporções por amostra serão majoritariamente zero "
                   "e o teste de composição terá potência nula.",
            correction="aplicar filtro de prevalência antes do modelo de composição.",
            evidence={"label": str(lbl), "n_cells": int(n)},
        ))
    return issues


def validate_signature(adata, signatures: dict, *, min_genes: int = 2) -> list[Issue]:
    """Checa cobertura de cada assinatura no objeto (seção 14, item 6)."""
    issues: list[Issue] = []
    var = set(adata.var_names)
    for name, value in signatures.items():
        if isinstance(value, dict):
            high = list(value.get("high", []) or [])
            low = list(value.get("low", []) or [])
        else:
            high, low = list(value or []), []

        present_high = [g for g in high if g in var]
        missing_high = [g for g in high if g not in var]
        missing_low = [g for g in low if g not in var]

        if not present_high:
            issues.append(Issue(
                problem=f"assinatura '{name}' não tem NENHUM gene 'high' no objeto",
                location=f"cd4_signatures['{name}']",
                severity="CRITICAL",
                impact="o score dessa assinatura não pode ser calculado; se o código "
                       "silenciosamente pular, a categoria some sem aviso.",
                correction="revisar símbolos (aliases, genes em Ensembl ID) ou "
                           "declarar a assinatura como não avaliável.",
                evidence={"missing": missing_high},
            ))
        elif len(present_high) < min_genes:
            issues.append(Issue(
                problem=f"assinatura '{name}' tem só {len(present_high)} gene(s) "
                        f"'high' presente(s): {present_high}",
                location=f"cd4_signatures['{name}']",
                severity="MAJOR",
                impact="score baseado em 1–2 genes é essencialmente a expressão de um "
                       "gene, sem robustez a dropout.",
                correction="ampliar a assinatura ou marcar confiança como baixa.",
                evidence={"present": present_high, "missing": missing_high},
            ))
        elif missing_high:
            issues.append(Issue(
                problem=f"assinatura '{name}': {len(missing_high)} gene(s) 'high' "
                        f"ausente(s): {missing_high}",
                location=f"cd4_signatures['{name}']",
                severity="INFO",
                impact="o score é calculado sobre um subconjunto da definição original.",
                correction="reportar a cobertura junto do score.",
                evidence={"present": present_high, "missing": missing_high},
            ))
        if missing_low:
            issues.append(Issue(
                problem=f"assinatura '{name}': gene(s) 'low' ausente(s): {missing_low}",
                location=f"cd4_signatures['{name}']",
                severity="INFO",
                impact="a penalização negativa fica incompleta; o score fica "
                       "sistematicamente mais alto do que a definição prevê.",
                correction="reportar a cobertura de 'low' junto do score.",
                evidence={"missing_low": missing_low},
            ))
    return issues


def validate_pathway_input(genes: Iterable[str], universe: Iterable[str], *,
                           min_genes: int = 10) -> list[Issue]:
    """Checa entrada de ORA (seção 27)."""
    genes, universe = list(genes), set(universe)
    issues: list[Issue] = []

    if len(genes) < min_genes:
        issues.append(Issue(
            problem=f"lista de entrada da ORA tem só {len(genes)} genes",
            location="ORA input",
            severity="MAJOR",
            impact="ORA com poucos genes tem potência baixa e resultados instáveis.",
            correction="relaxar o critério de DE ou reportar como não conclusivo.",
        ))
    outside = [g for g in genes if g not in universe]
    if outside:
        issues.append(Issue(
            problem=f"{len(outside)} genes da lista não estão no universo declarado",
            location="ORA input × universe",
            severity="CRITICAL",
            impact="o teste hipergeométrico fica mal-especificado e os p-valores, "
                   "anticonservadores.",
            correction="definir o universo como os genes efetivamente testáveis "
                       "(detectados no objeto), que por construção contém a lista.",
            evidence={"examples": outside[:10]},
        ))
    if len(universe) > 30_000:
        issues.append(Issue(
            problem=f"universo com {len(universe)} genes — parece ser o genoma inteiro",
            location="ORA universe",
            severity="MAJOR",
            impact="inflaciona o enriquecimento: genes nunca detectados no ensaio "
                   "entram como 'não selecionados'.",
            correction="restringir aos genes detectados no dataset.",
        ))
    return issues


def validate_doublets(adata, *, sample_col: str,
                      score_col: str = "doublet_score",
                      call_col: str = "predicted_doublet") -> list[Issue]:
    """Checa a anotação de doublets remanescente no objeto."""
    issues: list[Issue] = []
    obs = adata.obs

    if score_col not in obs:
        issues.append(Issue(
            problem=f"'{score_col}' ausente — impossível auditar a detecção",
            location="adata.obs", severity="MAJOR",
            impact="não dá para verificar se a remoção foi adequada.",
            correction="recuperar os scores dos objetos por amostra.",
        ))
        return issues

    if call_col in obs and obs[call_col].sum() == 0:
        issues.append(Issue(
            problem="nenhuma célula marcada como doublet no objeto final",
            location=f"adata.obs['{call_col}']",
            severity="INFO",
            impact="consistente com remoção já aplicada a montante; o objeto não "
                   "permite, sozinho, avaliar quantas foram removidas.",
            correction="auditar comparando filtered_h5ad (entrada) com new/ (saída).",
        ))

    per_sample = obs.groupby(sample_col, observed=True)[score_col].mean()
    if len(per_sample) > 2:
        med, mad = per_sample.median(), (per_sample - per_sample.median()).abs().median()
        if mad > 0:
            outliers = per_sample[(per_sample - med).abs() > 5 * mad]
            for s, v in outliers.items():
                issues.append(Issue(
                    problem=f"amostra '{s}' tem score médio de doublet atípico "
                            f"({v:.3f} vs mediana {med:.3f})",
                    location=f"adata.obs['{score_col}'] por {sample_col}",
                    severity="MINOR",
                    impact="pode indicar sobrecarga de células ou qualidade distinta "
                           "nessa biblioteca.",
                    correction="inspecionar a amostra individualmente.",
                    evidence={"sample": str(s), "mean_score": float(v)},
                ))
    return issues


def validate_adata(adata, *, roles: dict[str, str], counts_layer: str = "counts",
                   lognorm_layer: str = "log") -> list[Issue]:
    """Bateria geral, para abrir qualquer notebook."""
    issues: list[Issue] = []
    issues += validate_layers(adata, counts_layer=counts_layer, lognorm_layer=lognorm_layer)
    issues += validate_metadata(adata, {k: v for k, v in roles.items()
                                        if v in adata.obs.columns or True})

    if adata.n_obs == 0 or adata.n_vars == 0:
        issues.append(Issue(
            problem="objeto vazio", location="adata", severity="CRITICAL",
            impact="nada pode ser calculado.", correction="verificar o filtro anterior.",
        ))

    dup_obs = adata.obs_names.duplicated().sum()
    if dup_obs:
        issues.append(Issue(
            problem=f"{dup_obs} obs_names duplicados",
            location="adata.obs_names", severity="MAJOR",
            impact="joins por índice (deltas de obs, pseudobulk) ficam ambíguos.",
            correction="obs_names_make_unique() a montante.",
        ))
    dup_var = adata.var_names.duplicated().sum()
    if dup_var:
        issues.append(Issue(
            problem=f"{dup_var} var_names duplicados",
            location="adata.var_names", severity="MAJOR",
            impact="seleção por símbolo de gene retorna múltiplas colunas.",
            correction="var_names_make_unique() a montante.",
        ))
    return issues
