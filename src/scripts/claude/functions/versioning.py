"""
Versionamento de dados por etapa de análise.

Objetivo: que qualquer resultado possa ser rastreado até (a) o arquivo de
entrada, (b) os parâmetros usados, (c) o notebook que o produziu, (d) a versão
dos pacotes — e que nenhuma etapa sobrescreva a anterior.

Layout::

    data/claude/                     -> /home/pedrovp/singleCellTaru_claude/data
    ├── MANIFEST.jsonl               # uma linha por artefato, append-only
    ├── 01_structural_audit/
    │   ├── obs_roles.parquet
    │   └── metadata_dictionary.csv
    ├── 02_doublet_audit/
    │   └── ...
    └── ...

Duas granularidades de escrita, deliberadamente:

* ``save_h5ad``   — objeto completo. Caro (~2 GB cada). Usar só quando a matriz
  de expressão ou o conjunto de células muda de fato.
* ``save_obs``/``save_table``/``save_array`` — deltas leves (parquet/npy/csv).
  A maioria das etapas de auditoria só acrescenta colunas em ``obs`` ou produz
  tabelas; guardar 2 GB para isso seria desperdício e tornaria a cadeia opaca.

Reanexar um delta ao objeto: ``attach_obs(adata, stage, name)``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import DATA_OUT

MANIFEST = DATA_OUT / "MANIFEST.jsonl"

#: Pacotes cuja versão é registrada em cada artefato.
_TRACKED_PACKAGES = [
    "scanpy", "anndata", "numpy", "scipy", "pandas", "scikit-learn",
    "harmonypy", "scanorama", "scvi-tools", "bbknn", "scib",
    "statsmodels", "leidenalg", "igraph", "scrublet",
]


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    """Hash do arquivo. Em objetos grandes usa amostragem determinística.

    Arquivos > 512 MB: hash de cabeçalho + 16 blocos equiespaçados + tamanho.
    Isso identifica o artefato de forma estável sem custar minutos de I/O.
    O prefixo do hash indica o modo (``full:`` ou ``sampled:``).
    """
    size = path.stat().st_size
    h = hashlib.sha256()
    limit = 512 << 20

    with open(path, "rb") as fh:
        if size <= limit:
            while block := fh.read(chunk):
                h.update(block)
            return "full:" + h.hexdigest()

        h.update(str(size).encode())
        for i in range(16):
            fh.seek(int(i * size / 16))
            h.update(fh.read(chunk))
    return "sampled:" + h.hexdigest()


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for p in _TRACKED_PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "not-installed"
    out["python"] = platform.python_version()
    return out


def _git_commit() -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", "/mnt/SATA/singleCellTaru", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return r.stdout.strip() or None
    except Exception:
        return None


def stage_dir(stage: str) -> Path:
    d = DATA_OUT / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Manifesto
# ─────────────────────────────────────────────────────────────────────────────

def _register(
    *,
    stage: str,
    name: str,
    kind: str,
    path: Path,
    description: str,
    source: str,
    params: dict[str, Any] | None = None,
    inputs: Iterable[str] | None = None,
    shape: tuple | None = None,
    extra: dict[str, Any] | None = None,
) -> dict:
    record = {
        "timestamp": _now(),
        "stage": stage,
        "name": name,
        "kind": kind,
        "path": str(path),
        "bytes": path.stat().st_size if path.exists() else None,
        "sha256": sha256(path) if path.exists() else None,
        "shape": list(shape) if shape is not None else None,
        "description": description,
        "source_notebook": source,
        "params": params or {},
        "inputs": list(inputs) if inputs else [],
        "git_commit": _git_commit(),
        "packages": package_versions(),
        **(extra or {}),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    return record


def manifest(full: bool = False) -> pd.DataFrame:
    """Manifesto como DataFrame. ``full=False`` omite packages/git para leitura."""
    if not MANIFEST.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    if not full:
        df = df.drop(columns=[c for c in ("packages", "git_commit") if c in df], errors="ignore")
    return df


def describe_stage(stage: str) -> pd.DataFrame:
    df = manifest()
    if df.empty:
        return df
    return df[df["stage"] == stage].reset_index(drop=True)


def latest(stage: str | None = None) -> pd.DataFrame:
    """Versão vigente de cada artefato.

    O manifesto é append-only de propósito: reexecutar um notebook acrescenta
    linhas em vez de apagar as anteriores, preservando o histórico de quando
    cada número mudou e sob quais parâmetros. Para saber o que está valendo
    agora, use esta função — ela mantém a última linha de cada (stage, name).
    """
    df = manifest()
    if df.empty:
        return df
    if stage:
        df = df[df["stage"] == stage]
    return (df.sort_values("timestamp")
              .drop_duplicates(subset=["stage", "name"], keep="last")
              .reset_index(drop=True))


# ─────────────────────────────────────────────────────────────────────────────
# Escrita
# ─────────────────────────────────────────────────────────────────────────────

def save_h5ad(
    adata,
    stage: str,
    name: str,
    *,
    description: str,
    source: str,
    params: dict | None = None,
    inputs: Iterable[str] | None = None,
    compression: str | None = "gzip",
) -> Path:
    """Grava o AnnData completo. Recusa sobrescrever um arquivo existente."""
    path = stage_dir(stage) / f"{name}.h5ad"
    if path.exists():
        raise FileExistsError(
            f"{path} já existe. Versões nunca são sobrescritas — use outro `name` "
            f"ou remova explicitamente o arquivo se essa for a intenção."
        )
    adata.write_h5ad(path, compression=compression)
    _register(
        stage=stage, name=name, kind="h5ad", path=path, description=description,
        source=source, params=params, inputs=inputs, shape=adata.shape,
    )
    return path


def save_obs(
    adata,
    stage: str,
    name: str,
    *,
    columns: Iterable[str],
    description: str,
    source: str,
    params: dict | None = None,
    inputs: Iterable[str] | None = None,
) -> Path:
    """Grava apenas colunas de ``obs`` (delta), indexadas por obs_names.

    É a forma preferida de versionar uma etapa que só acrescenta anotação:
    guarda kilobytes em vez de gigabytes e deixa explícito o que mudou.
    """
    columns = list(columns)
    missing = [c for c in columns if c not in adata.obs.columns]
    if missing:
        raise KeyError(f"colunas ausentes em adata.obs: {missing}")

    df = adata.obs[columns].copy()
    df.index.name = "obs_names"
    path = stage_dir(stage) / f"{name}.parquet"
    if path.exists():
        raise FileExistsError(f"{path} já existe.")
    df.to_parquet(path)
    _register(
        stage=stage, name=name, kind="obs_delta", path=path, description=description,
        source=source, params=params, inputs=inputs, shape=df.shape,
        extra={"columns": columns},
    )
    return path


def save_table(
    df: pd.DataFrame,
    stage: str,
    name: str,
    *,
    description: str,
    source: str,
    params: dict | None = None,
    inputs: Iterable[str] | None = None,
    also_csv: bool = True,
) -> Path:
    path = stage_dir(stage) / f"{name}.parquet"
    if path.exists():
        raise FileExistsError(f"{path} já existe.")
    df.to_parquet(path)
    if also_csv:
        df.to_csv(path.with_suffix(".csv"))
    _register(
        stage=stage, name=name, kind="table", path=path, description=description,
        source=source, params=params, inputs=inputs, shape=df.shape,
    )
    return path


def save_array(
    arr: np.ndarray,
    stage: str,
    name: str,
    *,
    description: str,
    source: str,
    params: dict | None = None,
    inputs: Iterable[str] | None = None,
) -> Path:
    """Para embeddings (X_pca, X_emb_harmony, X_scvi, ...)."""
    path = stage_dir(stage) / f"{name}.npy"
    if path.exists():
        raise FileExistsError(f"{path} já existe.")
    np.save(path, arr)
    _register(
        stage=stage, name=name, kind="array", path=path, description=description,
        source=source, params=params, inputs=inputs, shape=arr.shape,
    )
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Leitura
# ─────────────────────────────────────────────────────────────────────────────

def load_table(stage: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(stage_dir(stage) / f"{name}.parquet")


def load_array(stage: str, name: str) -> np.ndarray:
    return np.load(stage_dir(stage) / f"{name}.npy")


def attach_obs(adata, stage: str, name: str, *, prefix: str = "", overwrite: bool = False):
    """Reanexa um delta de ``obs`` a um AnnData, alinhando por obs_names.

    Levanta erro se o índice não bater — é a garantia de que o delta pertence
    mesmo a este objeto.
    """
    df = pd.read_parquet(stage_dir(stage) / f"{name}.parquet")
    if not adata.obs_names.isin(df.index).all():
        n_missing = (~adata.obs_names.isin(df.index)).sum()
        raise ValueError(
            f"delta '{stage}/{name}' não cobre {n_missing} células deste objeto — "
            f"índices incompatíveis."
        )
    df = df.loc[adata.obs_names]
    for c in df.columns:
        target = f"{prefix}{c}"
        if target in adata.obs.columns and not overwrite:
            raise ValueError(f"obs['{target}'] já existe; use overwrite=True ou um prefix.")
        adata.obs[target] = df[c].values
    return adata


def strip_unique_suffix(barcodes) -> pd.Index:
    """Remove o sufixo acrescentado por ``obs_names_make_unique``.

    Ao concatenar 14 bibliotecas 10x, barcodes iguais aparecem em bibliotecas
    diferentes e o AnnData desambigua acrescentando ``-1``, ``-2``… ao nome já
    terminado em ``-1``. ``AAACCC…-1-1`` volta a ser ``AAACCC…-1``.
    """
    s = pd.Index(barcodes).astype(str)
    return pd.Index(["-".join(b.split("-")[:2]) for b in s])


def cell_key(library_id, barcodes) -> pd.Index:
    """Chave estável de célula: ``<library_id>|<barcode>``.

    Nem o barcode sozinho (repete entre bibliotecas) nem o obs_name do objeto
    concatenado (147 células foram renomeadas) servem como chave de junção
    entre os h5ad por amostra e o objeto principal. Esta serve.
    """
    lib = pd.Index(library_id).astype(str)
    bc = strip_unique_suffix(barcodes)
    return pd.Index([f"{l}|{b}" for l, b in zip(lib, bc)], name="cell_key")


def read_main(backed: str | None = None):
    """Lê o objeto principal. SOMENTE LEITURA — nunca grave de volta nele."""
    import anndata as ad
    from .config import ADATA_MAIN
    return ad.read_h5ad(ADATA_MAIN, backed=backed)
