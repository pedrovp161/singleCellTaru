"""
Auditoria e reexecução de detecção de doublets.

O pipeline original rodou Scrublet por amostra, com
``expected_doublet_rate=0.06`` fixo, aceitando o threshold automático. Este
módulo reconstrói o que foi feito e permite comparar com alternativas — sem
substituir silenciosamente o método (seção 9 do briefing: *"Não simplesmente
substitua o método existente: compare."*).
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Taxa esperada de multipletos
# ─────────────────────────────────────────────────────────────────────────────

def expected_doublet_rate_10x(n_cells_recovered: int,
                              rate_per_1000: float = 0.008) -> float:
    """Taxa de multipletos do 10x Chromium, que escala com células recuperadas.

    A tabela do fabricante é aproximadamente linear: ~0,8% de multipletos por
    1.000 células recuperadas. Um valor **fixo** para todas as amostras é
    incorreto quando elas variam de 88 a 10.619 células — é o caso aqui.
    """
    return rate_per_1000 * n_cells_recovered / 1000.0


def homotypic_fraction(cluster_proportions: np.ndarray) -> float:
    """Fração dos doublets que é homotípica (mesmo tipo celular).

    ``sum(p_i^2)`` sob amostragem independente. Doublets homotípicos são
    transcriptomicamente quase idênticos a singlets e **não são detectáveis**
    por Scrublet ou DoubletFinder. Em população ordenada (CD4⁺ puro) essa
    fração se aproxima de 1, o que limita estruturalmente o que qualquer
    método pode encontrar.
    """
    p = np.asarray(cluster_proportions, dtype=float)
    p = p / p.sum()
    return float((p ** 2).sum())


# ─────────────────────────────────────────────────────────────────────────────
# Reconstrução do que o pipeline original fez
# ─────────────────────────────────────────────────────────────────────────────

def read_preprocessing_stats(h5_path: str | Path) -> dict:
    """Lê `uns['preprocessing_stats_<sample>']` de um h5ad sem abrir o objeto."""
    with h5py.File(h5_path, "r") as f:
        keys = [k for k in f.get("uns", {}) if k.startswith("preprocessing_stats_")]
        if not keys:
            raise KeyError(f"{h5_path} não tem preprocessing_stats em uns")
        if len(keys) > 1:
            raise KeyError(f"{h5_path} tem múltiplos preprocessing_stats: {keys}")
        grp = f["uns"][keys[0]]
        out = {}
        for k in grp:
            v = grp[k][()]
            out[k] = v.decode() if isinstance(v, bytes) else (
                int(v) if np.issubdtype(np.asarray(v).dtype, np.integer) else v)
        out["_stats_key"] = keys[0]
        out["_n_obs_actual"] = int(f["obs/_index"].shape[0])
        return out


def audit_doublet_removal(postdoublet_dir: str | Path) -> pd.DataFrame:
    """Tabela da seção 9: sample, n_cells_before, n_doublets, fraction, n_after.

    ``n_cells_before`` vem de ``preprocessing_stats['final_n_spots']``, gravado
    *antes* do Scrublet e preservado dentro dos arquivos pós-doublet. Essa é a
    única fonte que restou: os arquivos de entrada (``data/filtered_h5ad``)
    foram sobrescritos por um bug de escrita.
    """
    rows = []
    for fn in sorted(os.listdir(postdoublet_dir)):
        if not fn.endswith(".h5ad"):
            continue
        path = Path(postdoublet_dir) / fn
        st = read_preprocessing_stats(path)
        before, after = int(st["final_n_spots"]), st["_n_obs_actual"]

        with h5py.File(path, "r") as f:
            score = f["obs/doublet_score"][()]
            flagged = int(f["obs/predicted_doublet"][()].sum())

        rows.append({
            "sample": fn.replace(".h5ad", ""),
            "n_cells_raw": int(st["initial_n_spots"]),
            "n_cells_before": before,
            "n_doublets": before - after,
            "doublet_fraction": (before - after) / before if before else np.nan,
            "n_cells_after": after,
            "expected_rate_10x": expected_doublet_rate_10x(before),
            "expected_n_10x": expected_doublet_rate_10x(before) * before,
            "rate_used_by_pipeline": 0.06,
            "expected_n_at_0.06": 0.06 * before,
            "still_flagged": flagged,
            "score_mean": float(score.mean()),
            "score_median": float(np.median(score)),
            "score_max": float(score.max()),
            "score_p99": float(np.quantile(score, 0.99)),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Reexecução
# ─────────────────────────────────────────────────────────────────────────────

def rerun_scrublet(adata, *, expected_doublet_rate: float,
                   random_state: int = 42, verbose: bool = False) -> dict:
    """Roda Scrublet sobre `adata.X` (que deve ser contagem) e devolve o
    diagnóstico completo, incluindo o threshold automático e a distribuição
    simulada — que é o que permite julgar se o automático é confiável."""
    import scrublet as scr

    scrub = scr.Scrublet(adata.X, expected_doublet_rate=expected_doublet_rate,
                         random_state=random_state)
    with np.errstate(all="ignore"):
        scores, calls = scrub.scrub_doublets(verbose=verbose)

    auto_thr = getattr(scrub, "threshold_", np.nan)
    sim = np.asarray(scrub.doublet_scores_sim_)

    return {
        "scores": np.asarray(scores),
        "calls": np.asarray(calls) if calls is not None else None,
        "threshold_auto": float(auto_thr) if auto_thr is not None else np.nan,
        "sim_scores": sim,
        "detectable_fraction": float((sim > auto_thr).mean())
        if auto_thr is not None and np.isfinite(auto_thr) else np.nan,
        "scrub": scrub,
    }


def threshold_by_expected_rate(scores: np.ndarray, expected_rate: float) -> float:
    """Threshold que marca exatamente `expected_rate` das células.

    Alternativa determinística ao mínimo do histograma bimodal do Scrublet, que
    falha quando a distribuição simulada não é bimodal — situação esperada em
    população ordenada e homogênea.
    """
    return float(np.quantile(scores, 1.0 - expected_rate))
