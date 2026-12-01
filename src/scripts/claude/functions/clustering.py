"""
Seleção de resolução de clustering por múltiplos critérios (seção 12).

O pipeline original escolheu a resolução por silhouette dentro de uma região de
"platô" da curva de número de clusters. Dois problemas com isso neste dataset:

1. **Não existe platô.** O número de clusters cresce de forma quase linear com a
   resolução (4 → 21 entre 0.1 e 0.9), então o detector de platô cai no
   fallback e a escolha vira "maior silhouette", sem o critério estrutural.
2. **Silhouette sozinha premia poucos clusters grandes.** Ela mede compacidade
   geométrica no embedding, que não é o mesmo que separação biológica.

Este módulo avalia cada resolução por critérios independentes e deixa a
escolha explícita, com o custo de cada alternativa visível.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)


def stability_across_seeds(adata, *, resolution: float, use_rep: str,
                           neighbors_key: str | None = None,
                           seeds=(0, 1, 2, 3, 4), subsample: int | None = None,
                           random_state: int = 42) -> dict:
    """Reroda Leiden com sementes diferentes e mede concordância entre partições.

    Uma resolução estável devolve essencialmente o mesmo particionamento
    independentemente da semente. Instabilidade indica que os clusters estão
    sendo cortados de um contínuo, não separados de fato.
    """
    labels = []
    for s in seeds:
        key = f"__stab_{resolution}_{s}"
        sc.tl.leiden(adata, resolution=float(resolution), key_added=key,
                     flavor="igraph", n_iterations=2, random_state=int(s),
                     neighbors_key=neighbors_key)
        labels.append(adata.obs[key].astype(str).values)
        del adata.obs[key]

    aris, nmis = [], []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            aris.append(adjusted_rand_score(labels[i], labels[j]))
            nmis.append(normalized_mutual_info_score(labels[i], labels[j]))

    return {
        "resolution": float(resolution),
        "stability_ari_mean": float(np.mean(aris)),
        "stability_ari_min": float(np.min(aris)),
        "stability_nmi_mean": float(np.mean(nmis)),
        "n_clusters_mean": float(np.mean([len(set(l)) for l in labels])),
    }


def marker_quality(adata, *, cluster_key: str, layer: str = "log",
                   n_genes: int = 25, min_cells: int = 20,
                   gene_mask=None) -> dict:
    """Qualidade e especificidade dos marcadores de cada cluster.

    Um particionamento bom produz clusters com marcadores próprios. Se dois
    clusters compartilham quase todos os marcadores do topo, eles não são
    entidades distintas — são um cluster partido em dois.

    ``gene_mask`` restringe o teste a um subconjunto de genes (tipicamente os
    HVGs). Isso é legítimo aqui porque a métrica é **comparativa entre
    resoluções**, com o mesmo conjunto de genes em todas — não uma afirmação
    sobre quais genes são marcadores.
    """
    import anndata as ad

    obs = adata.obs[cluster_key].astype(str)
    sizes = obs.value_counts()
    keep = sizes[sizes >= min_cells].index.tolist()
    if len(keep) < 2:
        return {"n_clusters_testable": len(keep), "marker_jaccard_max": np.nan,
                "marker_jaccard_mean": np.nan, "marker_lfc_median": np.nan,
                "n_clusters_with_markers": np.nan,
                "frac_clusters_with_markers": np.nan}

    cell_sel = obs.isin(keep).to_numpy()
    gene_sel = (np.ones(adata.n_vars, dtype=bool) if gene_mask is None
                else np.asarray(gene_mask, dtype=bool))

    # objeto mínimo: só a matriz necessária, sem layers/obsm/obsp
    X = adata.layers[layer][cell_sel][:, gene_sel]
    sub = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"_c": pd.Categorical(obs[cell_sel])},
                         index=adata.obs_names[cell_sel]),
        var=pd.DataFrame(index=adata.var_names[gene_sel]),
    )
    sc.tl.rank_genes_groups(sub, groupby="_c", method="wilcoxon", use_raw=False)

    top, sig_sets, lfcs = {}, {}, []
    res = sub.uns["rank_genes_groups"]
    for g in res["names"].dtype.names:
        names = np.asarray(res["names"][g][:n_genes])
        lfc = np.asarray(res["logfoldchanges"][g][:n_genes], dtype=float)
        padj = np.asarray(res["pvals_adj"][g][:n_genes], dtype=float)
        top[g] = set(names.tolist())
        # marcadores que realmente sustentam identidade: efeito grande e significativo
        sig_sets[g] = set(names[(padj < 0.05) & (lfc > 1.0)].tolist())
        lfcs.append(np.nanmedian(lfc))

    ks = list(top)

    # Exclusividade: um marcador só conta como identidade se NÃO estiver entre os
    # marcadores fortes de nenhum outro cluster. É isso que separa "cluster com
    # identidade própria" de "metade de um cluster partido em dois" — a versão
    # anterior desta métrica contava apenas presença e saturava em 100% para
    # todas as resoluções, não discriminando nada.
    n_exclusive_ok, exclusive_counts = 0, []
    for g in ks:
        outros = set().union(*[sig_sets[h] for h in ks if h != g]) if len(ks) > 1 else set()
        exclusivos = sig_sets[g] - outros
        exclusive_counts.append(len(exclusivos))
        if len(exclusivos) >= 3:
            n_exclusive_ok += 1

    jac = []
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = top[ks[i]], top[ks[j]]
            jac.append(len(a & b) / len(a | b) if (a | b) else 0.0)

    return {
        "n_clusters_testable": len(keep),
        "marker_jaccard_max": float(np.max(jac)) if jac else np.nan,
        "marker_jaccard_mean": float(np.mean(jac)) if jac else np.nan,
        "marker_lfc_median": float(np.nanmedian(lfcs)),
        "n_exclusive_markers_median": float(np.median(exclusive_counts)),
        "n_exclusive_markers_min": int(np.min(exclusive_counts)),
        "n_clusters_with_markers": int(n_exclusive_ok),
        "frac_clusters_with_markers": n_exclusive_ok / len(keep),
    }


def cross_patient_consistency(adata, *, cluster_key: str,
                              patient_col: str = "patient",
                              min_frac: float = 0.01) -> dict:
    """Um cluster que só existe em um paciente é suspeito.

    Com 7 pacientes e `library_id` aninhado no grupo clínico, clusters
    específicos de indivíduo são o modo de falha mais provável — e o mais
    perigoso, porque viram "subtipo associado ao grupo".
    """
    obs = adata.obs
    ct = pd.crosstab(obs[cluster_key].astype(str), obs[patient_col].astype(str),
                     normalize="index")
    n_patients = (ct > min_frac).sum(axis=1)
    sizes = obs[cluster_key].value_counts()
    dominant = ct.max(axis=1)

    return {
        "n_clusters": int(ct.shape[0]),
        "clusters_single_patient": int((n_patients <= 1).sum()),
        "clusters_dominated_80pct": int((dominant >= 0.8).sum()),
        "min_patients_per_cluster": int(n_patients.min()),
        "median_patients_per_cluster": float(n_patients.median()),
        "smallest_cluster_size": int(sizes.min()),
    }


#: Programas canônicos de CD4⁺, cada um com marcadores de consenso amplamente
#: aceitos. Deliberadamente pequenos e não controversos: servem para perguntar
#: "esta resolução separa programas conhecidos?", não para anotar.
CANONICAL_PROGRAMS = {
    "Treg": ["FOXP3", "IL2RA", "CTLA4", "IKZF2"],
    "TFH": ["CXCR5", "PDCD1", "TOX2", "BCL6"],
    "citotóxico": ["GZMB", "GNLY", "NKG7", "PRF1"],
    "naive/central": ["CCR7", "SELL", "LEF1", "TCF7"],
    "TH1": ["TBX21", "IFNG", "CXCR3"],
    "proliferação": ["MKI67", "TOP2A", "STMN1"],
    "interferon": ["ISG15", "IFI6", "MX1", "IFIT3"],
}


def biological_resolvability(adata, *, cluster_key: str, layer: str = "log",
                             programs: dict | None = None,
                             z_threshold: float = 1.0) -> dict:
    """Quantos programas canônicos ganham um cluster próprio nesta resolução.

    Para cada programa, calcula o escore médio por cluster, padroniza entre
    clusters e verifica se algum cluster se destaca (z ≥ `z_threshold`). Um
    programa está *resolvido* se tem um cluster dominante; dois programas que
    apontam para o **mesmo** cluster indicam sub-clusterização (a resolução não
    os separou).

    Este é o critério de coerência biológica da seção 12 do briefing. Ele não
    anota nada — só mede capacidade de separação.
    """
    programs = programs or CANONICAL_PROGRAMS
    obs = adata.obs[cluster_key].astype(str)

    dominante, resolvidos = {}, 0
    for nome, genes in programs.items():
        presentes = [g for g in genes if g in adata.var_names]
        if len(presentes) < 2:
            continue
        idx = [adata.var_names.get_loc(g) for g in presentes]
        M = adata.layers[layer][:, idx]
        M = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
        escore = M.mean(axis=1)

        por_cluster = pd.Series(escore).groupby(obs.values).mean()
        z = (por_cluster - por_cluster.mean()) / (por_cluster.std() + 1e-9)
        if z.max() >= z_threshold:
            dominante[nome] = z.idxmax()
            resolvidos += 1

    # programas distintos que caem no mesmo cluster = não separados
    colisoes = len(dominante) - len(set(dominante.values())) if dominante else 0
    testaveis = sum(1 for g in programs.values()
                    if len([x for x in g if x in adata.var_names]) >= 2)

    # Formular esta métrica corretamente exigiu três tentativas, e vale
    # registrar por quê:
    #
    #   1. `frac_programas_resolvidos` (algum cluster com z alto por programa)
    #      saturou em 1,0 em todas as resoluções — não discrimina.
    #   2. colisões brutas ficam confundidas com o número de clusters: com P
    #      programas e C clusters, C < P força P−C colisões por casa-dos-pombos.
    #   3. normalizar pelo mínimo estrutural inverte o viés e premia resoluções
    #      grosseiras demais para sequer poderem falhar (4 clusters "separam"
    #      7 programas porque as 3 colisões eram obrigatórias).
    #
    # A exigência real tem duas partes, e ambas são necessárias: é preciso ter
    # clusters suficientes para hospedar os programas (C ≥ P) E não fundi-los.
    # Abaixo de C = P a separação é impossível por construção, e o escore é 0.
    n_clusters_obs = obs.nunique()
    capacidade_suficiente = n_clusters_obs >= testaveis
    if not capacidade_suficiente:
        separacao = 0.0
    else:
        separacao = 1 - colisoes / max(1, testaveis - 1)

    return {
        "programas_testaveis": testaveis,
        "programas_resolvidos": resolvidos,
        "frac_programas_resolvidos": resolvidos / testaveis if testaveis else np.nan,
        "programas_colidindo": colisoes,
        # A métrica que de fato discrimina. `frac_programas_resolvidos` satura em
        # 1,0 para qualquer resolução (com poucos clusters, sempre há um cluster
        # com z ≥ 1 para cada programa). O que separa uma resolução útil de uma
        # grosseira é quantos programas distintos caem no MESMO cluster.
        "clusters_suficientes": bool(capacidade_suficiente),
        "program_separation": float(separacao) if testaveis else np.nan,
        "mapa_programa_cluster": dict(dominante),
    }


def evaluate_resolutions(adata, *, resolutions, use_rep: str,
                         cluster_prefix: str, neighbors_key: str | None = None,
                         layer: str = "log", patient_col: str = "patient",
                         subsample_silhouette: int = 8000,
                         seeds=(0, 1, 2, 3, 4), random_state: int = 42,
                         gene_mask=None, verbose: bool = True) -> pd.DataFrame:
    """Avaliação multicritério. Uma linha por resolução."""
    rng = np.random.default_rng(random_state)
    X = np.asarray(adata.obsm[use_rep])
    rows = []

    for r in resolutions:
        key = f"{cluster_prefix}{str(r).replace('.', '_')}"
        if key not in adata.obs:
            raise KeyError(f"{key} não existe em obs")
        labels = adata.obs[key].astype(str).values
        n_clusters = len(set(labels))
        sizes = pd.Series(labels).value_counts()

        # silhouette em subamostra estratificada (custo quadrático)
        if subsample_silhouette and subsample_silhouette < len(labels):
            idx = rng.choice(len(labels), subsample_silhouette, replace=False)
        else:
            idx = np.arange(len(labels))
        sil = (silhouette_score(X[idx], labels[idx])
               if len(set(labels[idx])) > 1 else np.nan)

        row = {"resolution": float(r), "n_clusters": n_clusters,
               "silhouette": float(sil),
               "smallest_cluster": int(sizes.min()),
               "frac_in_smallest": float(sizes.min() / len(labels)),
               "n_clusters_under_50": int((sizes < 50).sum())}

        row.update(stability_across_seeds(
            adata, resolution=r, use_rep=use_rep, neighbors_key=neighbors_key,
            seeds=seeds, random_state=random_state))
        row.update(marker_quality(adata, cluster_key=key, layer=layer,
                                  gene_mask=gene_mask))
        bio = biological_resolvability(adata, cluster_key=key, layer=layer)
        row.update({k: v for k, v in bio.items() if k != "mapa_programa_cluster"})
        row["mapa_programa_cluster"] = bio["mapa_programa_cluster"]
        row.update(cross_patient_consistency(adata, cluster_key=key,
                                             patient_col=patient_col))
        rows.append(row)
        if verbose:
            print(f"  res {r:.1f} | {n_clusters:2d} clusters | sil {sil:+.3f} "
                  f"| estab {row['stability_ari_mean']:.3f} "
                  f"| marcadores {row['frac_clusters_with_markers']:.0%}")

    return pd.DataFrame(rows)


def rank_resolutions(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Combina os critérios em um escore, com pesos explícitos.

    Nenhum critério sozinho decide. Os pesos são uma declaração de prioridade,
    não uma verdade — e ficam registrados junto do resultado para que a escolha
    seja contestável.
    """
    w = weights or {
        "stability_ari_mean": 0.25,      # a partição se reproduz?
        "frac_clusters_with_markers": 0.25,  # clusters têm identidade própria?
        "program_separation": 0.25,      # separa programas canônicos distintos?
        "marker_separation": 0.15,       # 1 - sobreposição de marcadores
        "silhouette": 0.05,              # compacidade geométrica
        "patient_coverage": 0.05,        # clusters em vários pacientes
    }
    d = df.copy()
    d["marker_separation"] = 1 - d["marker_jaccard_mean"]
    d["patient_coverage"] = d["median_patients_per_cluster"] / d["median_patients_per_cluster"].max()

    def mm(col):
        v = d[col].astype(float)
        rng_ = v.max() - v.min()
        return (v - v.min()) / rng_ if rng_ > 0 else pd.Series(0.5, index=v.index)

    d["score"] = sum(mm(k) * v for k, v in w.items())
    d["rank"] = d["score"].rank(ascending=False).astype(int)
    return d.sort_values("score", ascending=False).reset_index(drop=True)
