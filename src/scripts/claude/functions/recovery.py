"""
Recuperação de genes perdidos pelo filtro de genes.

O objeto principal tem 17.648 genes de 38.606 da referência. O filtro por
amostra seguido de `concat(join="inner")` removeu justamente as citocinas de
baixa expressão que **definem** os subtipos CD4⁺: IL4, IL9, IL10, IL13, IL17A,
IL17F, IL21, além de CCR8, NRP1 e PTGDR2.

Isso não é falha de tradução de símbolo — todos existem na referência 10x do
próprio dataset. São genes expressos por 0,1–0,6% das células, abaixo do
limiar de detecção mínima aplicado.

Este módulo os traz de volta a partir de `data/raw_h5ad`, para exatamente as
mesmas células do objeto principal, normalizados com o **mesmo fator de
tamanho** — condição para que os valores sejam comparáveis aos dos genes que já
estavam lá.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

#: Genes de assinatura ausentes do objeto principal e presentes na referência.
MISSING_SIGNATURE_GENES = [
    "IL4", "IL9", "IL10", "IL13", "IL17A", "IL17F", "IL21",
    "CCR8", "NRP1", "PTGDR2",
]


def size_factors(adata, counts_layer: str = "counts") -> np.ndarray:
    """Fator de tamanho que o objeto usou na normalização.

    Verificado por reprodução exata: ``layers['log']`` é
    ``log1p(counts / soma_por_célula * 1e4)`` sobre os genes retidos
    (erro máximo 3,4e-07). Genes recuperados usam este mesmo denominador — não
    um recalculado — para que fiquem na mesma escala dos demais.
    """
    return np.asarray(adata.layers[counts_layer].sum(axis=1)).ravel()


def recover_genes(adata, raw_dir, genes=None, *, sample_col="library_id",
                  target_sum=1e4, size_factor=None, verbose=True):
    """Extrai `genes` de `raw_dir` para as células de `adata`.

    Devolve ``(counts_df, lognorm_df, report)`` — DataFrames células × genes
    alinhados a ``adata.obs_names``, e um relatório de cobertura por gene.

    Células do objeto que não forem encontradas no arquivo bruto correspondente
    ficam com contagem 0 e são reportadas: silenciar isso transformaria uma
    falha de junção em "gene não expresso".
    """
    import anndata as ad
    from pathlib import Path

    genes = list(genes if genes is not None else MISSING_SIGNATURE_GENES)
    raw_dir = Path(raw_dir)

    counts = pd.DataFrame(0.0, index=adata.obs_names, columns=genes)
    found_mask = pd.Series(False, index=adata.obs_names)
    per_gene_found = {g: False for g in genes}

    for sample in adata.obs[sample_col].astype(str).unique():
        path = raw_dir / f"{sample}.h5ad"
        if not path.exists():
            if verbose:
                print(f"  [aviso] {path.name} não encontrado — amostra ignorada")
            continue

        raw = ad.read_h5ad(path, backed="r")
        present = [g for g in genes if g in raw.var_names]
        for g in present:
            per_gene_found[g] = True

        cell_sel = (adata.obs[sample_col].astype(str) == sample).to_numpy()
        obs_names_sel = pd.Index(adata.obs_names[cell_sel])

        # O objeto principal renomeou 147 barcodes duplicados entre bibliotecas
        # (`AAACCC…-1` → `AAACCC…-1-1`). Casar pelo obs_name cru deixaria essas
        # células com contagem zero, o que seria lido como "gene não expresso".
        from .versioning import strip_unique_suffix
        bc_sel = strip_unique_suffix(obs_names_sel)
        raw_bc = pd.Index(raw.obs_names)

        hit = bc_sel.isin(raw_bc)
        if hit.any() and present:
            block = raw[bc_sel[hit], present].to_memory().X
            block = block.toarray() if sp.issparse(block) else np.asarray(block)
            counts.loc[obs_names_sel[hit], present] = block

        found_mask.loc[obs_names_sel[hit]] = True
        if verbose:
            print(f"  {sample:10s} {int(hit.sum()):>6,}/{int(cell_sel.sum()):>6,} "
                  f"células casadas | {len(present)}/{len(genes)} genes no arquivo")
        del raw

    # O fator de tamanho é o do objeto ANTES de anexar os genes recuperados —
    # é ele que define a escala dos genes já presentes. Recalculá-lo depois
    # incluiria os genes novos no denominador e quebraria a comparabilidade.
    sf = size_factors(adata) if size_factor is None else np.asarray(size_factor)
    lognorm = np.log1p(counts.to_numpy(dtype=np.float64)
                       / sf[:, None] * target_sum)
    lognorm = pd.DataFrame(lognorm, index=counts.index, columns=counts.columns)

    report = pd.DataFrame({
        "gene": genes,
        "encontrado_no_raw": [per_gene_found[g] for g in genes],
        "n_celulas_detectadas": [(counts[g] > 0).sum() for g in genes],
        "pct_celulas": [(counts[g] > 0).mean() * 100 for g in genes],
        "media_contagem_nos_positivos": [
            counts.loc[counts[g] > 0, g].mean() if (counts[g] > 0).any() else 0.0
            for g in genes],
    })
    report["uso_recomendado"] = np.where(
        report["n_celulas_detectadas"] >= 200, "score por célula e por cluster",
        np.where(report["n_celulas_detectadas"] >= 50,
                 "somente evidência por cluster (fração de positivos)",
                 "insuficiente — reportar como não avaliável"))

    if verbose:
        n_unmatched = int((~found_mask).sum())
        print(f"\ncélulas não casadas com o bruto: {n_unmatched:,} de {adata.n_obs:,}")

    report.attrs["n_cells_unmatched"] = int((~found_mask).sum())
    return counts, lognorm, report


def append_genes(adata, counts_df: pd.DataFrame, lognorm_df: pd.DataFrame, *,
                 counts_layer="counts", log_layer="log", flag_col="recovered_from_raw"):
    """Anexa os genes recuperados ao AnnData, marcando-os em ``var``.

    Concatena no eixo de variáveis preservando as layers existentes. Os genes
    novos ficam identificáveis por ``var[flag_col]`` — nenhuma análise deve
    usá-los sem saber que vieram por esta rota.
    """
    import anndata as ad

    new_genes = [g for g in counts_df.columns if g not in adata.var_names]
    if not new_genes:
        return adata

    C = sp.csr_matrix(counts_df[new_genes].to_numpy(dtype=np.float32))
    L = sp.csr_matrix(lognorm_df[new_genes].to_numpy(dtype=np.float32))

    extra = ad.AnnData(
        X=L.copy(),
        obs=pd.DataFrame(index=adata.obs_names),
        var=pd.DataFrame(index=pd.Index(new_genes, name=adata.var.index.name)),
    )
    extra.layers[counts_layer] = C
    extra.layers[log_layer] = L.copy()

    out = ad.concat([adata, extra], axis=1, merge="first", label=None)

    # `concat` no eixo de variáveis mantém apenas as colunas de `var` comuns aos
    # dois objetos — e `extra` não tem nenhuma, o que apagaria highly_variable,
    # gene_ids, mt/rps/rpl e todo o resto. Reanexamos por reindexação: os genes
    # novos ficam com NA nessas colunas, que é a descrição correta deles.
    var_restaurado = adata.var.reindex(out.var_names)
    for col in adata.var.columns:
        if col not in out.var.columns:
            out.var[col] = var_restaurado[col].values

    # colunas booleanas não devem virar object com NA
    for col in adata.var.columns:
        if pd.api.types.is_bool_dtype(adata.var[col]):
            out.var[col] = out.var[col].fillna(False).astype(bool)

    out.obs = adata.obs.copy()
    out.obsm = adata.obsm.copy()
    out.obsp = adata.obsp.copy()
    out.uns = dict(adata.uns)

    out.var[flag_col] = out.var_names.isin(new_genes)

    lost = set(adata.var.columns) - set(out.var.columns)
    if lost:
        raise RuntimeError(f"colunas de var perdidas na concatenação: {sorted(lost)}")
    return out
