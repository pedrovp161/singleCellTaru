"""P13 — objeto único das CD4 limpas (2ª rodada), para baixar e analisar fora do pipeline.

Junta num h5ad: contagens (SoupX em layers["counts"], brutas em layers["counts_raw"]), lognorm em X,
UMAP e embedding do ComBat só nas CD4 (P09), anotacao e anotacaoSubset (P10–P11), atlas e NMF da
1ª rodada, e UMAP/cluster de cada subconjunto (Treg, naive, memória).
Uso: python raw/P13_objeto_cd4.py
"""
import sys
sys.path.insert(0, "/mnt/SATA/singleCellTaru/src/Reseq")
import numpy as np, pandas as pd
from functions import io, pipeline as pl
from functions import subset as SB

a = SB.carregar_cd4()
keys = a.obs["cell_key"].astype(str).to_numpy()
sub = io.load_data("P11_naive_memoria_subset", "anotacao_subset").set_index("cell_key").reindex(keys)
a.obs["anotacaoSubset"] = pd.Categorical(sub["anotacaoSubset"].to_numpy())
u = io.load_data("P09_cd4_limpo", "cd4_limpo", "h5ad")
assert (u.obs["cell_key"].astype(str).to_numpy() == keys).all()
a.obsm["X_umap"] = np.asarray(u.obsm["X_umap"]); a.obsm["X_emb_combat"] = np.asarray(u.obsm["X_emb_combat"])
a.obsp["connectivities"] = u.obsp["connectivities"]; a.obsp["distances"] = u.obsp["distances"]
for nome, stage in [("treg", "P10_treg_subset"), ("naive", "P11_naive_memoria_subset"), ("memoria", "P11_naive_memoria_subset")]:
    d = io.load_data(stage, f"{nome}_subset", "h5ad")
    pos = pd.Index(keys).get_indexer(d.obs["cell_key"].astype(str))
    um = np.full((a.n_obs, 2), np.nan, np.float32); um[pos] = d.obsm["X_umap"]
    a.obsm[f"X_umap_{nome}"] = um
    cl = pd.Series(pd.NA, index=a.obs_names, dtype="object"); cl.iloc[pos] = d.obs["cluster"].astype(str).to_numpy()
    a.obs[f"cluster_{nome}"] = pd.Categorical(cl)
for c in a.obs.columns:
    if a.obs[c].dtype == object:
        a.obs[c] = a.obs[c].astype(str)
a.X = pl.lognorm(a.layers["counts"])
a.var.index.name = None
a.obs.index.name = None
for k in list(a.uns):
    a.uns.pop(k)
a.uns["guia"] = {"celulas": "30.933 CD4 limpas (P09: sem clusters de baixa qualidade e contaminantes do P08)",
                 "X": "lognorm (1e4, log1p) das contagens SoupX", "layers": "counts = SoupX; counts_raw = brutas",
                 "X_umap": "UMAP do ComBat refeito só nas CD4 (P09)", "X_umap_<subset>": "UMAP de cada subset (NaN fora dele)",
                 "anotacaoSubset": "P10 (Treg) + P11 (naive, memória); demais = anotacao",
                 "fonte": "src/Reseq/raw/P13_objeto_cd4.py"}
print(a)
print(io.save_data(a, "P13_objeto_cd4", "reseq_cd4_final", description="Objeto único das CD4 limpas com anotacaoSubset (2ª rodada)"))
