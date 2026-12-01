"""
Configuração central do pipeline de auditoria/reanálise.

Tudo que é caminho, constante ou definição de desenho experimental vive aqui.
Nenhum notebook deve repetir esses valores.

Regra de ouro do projeto: NADA em `data/` (raiz do projeto) é sobrescrito.
Toda escrita acontece sob DATA_OUT, que fica fisicamente no NVMe (/home),
com o symlink `data/claude` apontando para lá a partir do projeto.
"""

from __future__ import annotations

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Caminhos
# ─────────────────────────────────────────────────────────────────────────────

#: Raiz do repositório, deduzida da posição deste arquivo (funciona em qualquer clone).
PROJECT_ROOT = Path(__file__).resolve().parents[4]

#: Dados originais do usuário — SOMENTE LEITURA.
DATA_IN = PROJECT_ROOT / "data"

#: Área de escrita. Fisicamente no NVMe (ext4, ~548 GB livres); `data/claude`
#: no projeto é um symlink para cá. O SATA é NTFS e estava com 8.7 GB livres.
WORK_ROOT = Path(os.environ.get("SCTARU_WORK_ROOT", Path.home() / "singleCellTaru_claude"))
DATA_OUT = WORK_ROOT / "data"
FIGURES = WORK_ROOT / "figures"
TABLES = WORK_ROOT / "tables"
REPORTS = WORK_ROOT / "reports"

#: Código desta reanálise (separado do código original do usuário).
CODE_ROOT = PROJECT_ROOT / "src" / "scripts" / "claude"

#: Objeto principal da análise (seção 1 do prompt). Nunca é sobrescrito.
ADATA_MAIN = DATA_IN / "adata_harmony_subset_T_no8_.h5ad"

#: Objetos anteriores da cadeia, usados apenas para auditoria/comparação.
ADATA_CHAIN = {
    "harmony_full": DATA_IN / "adata_harmony.h5ad",
    "subset_T": DATA_IN / "adata_harmony_subset_T.h5ad",
    "subset_T_no8": DATA_IN / "adata_harmony_subset_T_no8.h5ad",
    "subset_T_no8_": DATA_IN / "adata_harmony_subset_T_no8_.h5ad",
    "scanorama": DATA_IN / "adata_scanorama.h5ad",
}

#: h5ad por amostra, nos três estágios que o pipeline original produziu.
PER_SAMPLE_DIRS = {
    "raw": DATA_IN / "raw_h5ad",          # pós leitura 10x, sem filtro
    "filtered": DATA_IN / "filtered_h5ad",  # pós QC/MAD — ENTRADA do Scrublet
    "postdoublet": DATA_IN / "new",         # pós remoção de doublets
}

for _d in (DATA_OUT, FIGURES, TABLES, REPORTS):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # sem permissão de escrita: importação continua (só leitura)


# ─────────────────────────────────────────────────────────────────────────────
# Desenho experimental
# ─────────────────────────────────────────────────────────────────────────────

#: Paciente por prefixo de library_id. Determinado a partir dos dados, não suposto.
PATIENTS = ["CTH92", "CTH94", "CTH97", "HNP44", "MB34", "PB20", "PB21"]

#: Classificação clínica correta por paciente.
#:
#: ATENÇÃO — a coluna `classificacao` do objeto original rotula HNP44 como "MB".
#: HNP44 é hanseníase neural pura (NP), um grupo clínico distinto. A regra
#: original (`"PB" if startswith("PB") else "controle" if startswith("CTH")
#: else "MB"`, processing.ipynb célula 037) joga qualquer prefixo desconhecido
#: em MB. Ver notebook 01A. Não corrigimos in-place: criamos a coluna
#: `classification` ao lado, preservando `classificacao`.
PATIENT_CLASSIFICATION = {
    "CTH92": "controle",
    "CTH94": "controle",
    "CTH97": "controle",
    "HNP44": "NP",
    "MB34": "MB",
    "PB20": "PB",
    "PB21": "PB",
}

#: Sufixo de library_id → condição de estímulo.
STIMULATION_SUFFIX = {"ML": "estimulado", "NS": "nao_estimulado"}

#: Ordem canônica para eixos e legendas.
CLASSIFICATION_ORDER = ["controle", "PB", "MB", "NP"]
STIMULATION_ORDER = ["nao_estimulado", "estimulado"]

#: Colunas do objeto principal, mapeadas para papel semântico (seção 8).
OBS_ROLES = {
    "sample": "library_id",       # 14 níveis, unidade de biblioteca
    "patient": "patient",         # derivada do prefixo de library_id
    "batch": "library_id",        # usado como batch_key em HVG/Harmony
    "classification": "classification",   # derivada, corrige NP
    "classification_orig": "classificacao",  # original, HNP44 rotulado MB
    "stimulation": "estimulo",
    "cluster": "leiden_0_7",      # resolução usada na anotação original
    "annotation": "Celltypes",
    "annotation_broad": "BroadCelltypes",
}

#: Representações do objeto e o uso adequado de cada uma (seção 33).
#: Chave = onde vive; valor = (conteúdo, uso legítimo).
REPRESENTATIONS = {
    "layers['counts']": ("contagens UMI inteiras", "pseudobulk, DE, HVG seurat_v3, scVI"),
    "X": ("lognorm (normalize_total 1e4 + log1p)", "scores de assinatura, dotplot, DE single-cell"),
    "layers['log']": ("idêntico a X", "idem X"),
    "obsm['X_pca']": ("PCA (50) NÃO corrigido por batch", "diagnóstico de batch"),
    "obsm['X_emb_harmony']": ("embedding Harmony (50)", "vizinhança, UMAP, clustering, métricas"),
    "obsm['X_umap']": ("UMAP 2D", "visualização apenas"),
    "obsp['connectivities']": ("grafo kNN sobre Harmony", "clustering, métricas de grafo"),
}

#: Genes que exigem cuidado: o objeto ainda tem 2314 var_names em Ensembl ID
#: (tradução símbolo↔ENSG incompleta). Assinaturas por símbolo perdem esses.
N_UNTRANSLATED_EXPECTED = 2314

RANDOM_STATE = 42
