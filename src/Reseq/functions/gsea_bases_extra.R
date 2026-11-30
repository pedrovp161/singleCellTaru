# GSEA com bases extras: a lista curada do InnateDB e as bases de vias que o InnateDB integra e
# que o gsea_vias.R não testa (PID, BioCarta, WikiPathways, esta com as vias do NetPath).
#
# Mesmo método do gsea_vias.R: as funções (filtro de redundância, seleção de vias marcadoras,
# plots, analisar_base) são carregadas do próprio gsea_vias.R sem rodar o resto dele, e o ranking
# repete o Chunk 3 (score avg_log2FC × −log10 p bruto; p = 0 → menor p não nulo). Só a base muda.
# A entrada é a tabela do FindAllMarkers já calculada pelo gsea_vias.R.
#
# Uso: Rscript --vanilla gsea_bases_extra.R <FindAllMarkers.csv> <dir_figuras> <dir_tabelas> \
#        <innatedb_genes.csv> <clusterA,clusterB,...> <comparar A,B> [modo_score]
args <- commandArgs(trailingOnly = TRUE)
marcadores_csv <- args[1]
fig_dir        <- args[2]
tab_dir        <- args[3]
innatedb_csv   <- args[4]
cluster_levels <- strsplit(args[5], ",")[[1]]
clusters_comparar <- strsplit(args[6], ",")[[1]]
modo_score     <- if (length(args) >= 7) args[7] else "ref"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

suppressPackageStartupMessages({
  library(dplyr); library(ggplot2); library(clusterProfiler); library(patchwork)
  library(stringr); library(cowplot); library(msigdbr)
})

# ── funções do gsea_vias.R (só as definições de função, nada é executado) ──────
gv <- parse(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                      "gsea_vias.R"), encoding = "UTF-8")
for (e in gv) {
  if (is.call(e) && as.character(e[[1]]) %in% c("<-", "=") && is.call(e[[3]]) &&
      identical(e[[3]][[1]], as.name("function"))) eval(e, envir = globalenv())
}
clusters_interesse <- cluster_levels

# ── ranking: Chunk 3 do gsea_vias.R ─────────────────────────────────────────
df <- read.csv(marcadores_csv)
df$cluster <- factor(df$cluster, levels = cluster_levels)
df$avg_log2FC <- as.numeric(df$avg_log2FC)
df$p_val_adj  <- as.numeric(df$p_val_adj)
min_p_bruto <- min(df$p_val[df$p_val > 0], na.rm = TRUE)
df <- df %>%
  mutate(p_cap      = pmax(as.numeric(p_val), min_p_bruto),
         rank_score = switch(modo_score,
                             ref          = avg_log2FC * -log10(p_cap),
                             sinal_log10p = sign(avg_log2FC) * -log10(p_cap),
                             log2fc       = avg_log2FC),
         rank_score = ifelse(rank_score == 0, avg_log2FC * 1e-9, rank_score))
rank_lists <- list()
for (cl in sort(unique(df$cluster))) {
  cl_df <- df %>% filter(cluster == cl)
  cl_df <- cl_df[is.finite(cl_df$rank_score) & !is.na(cl_df$rank_score), ]
  rank_lists[[as.character(cl)]] <- sort(setNames(cl_df$rank_score, cl_df$gene), decreasing = TRUE)
}
cat("Genes por cluster:\n"); print(sapply(rank_lists, length))

# ── bases ───────────────────────────────────────────────────────────────────
msig <- function(sub, prefixo) {
  d <- msigdbr(species = "Homo sapiens", collection = "C2", subcollection = sub) %>%
    dplyr::distinct(gs_name, gene_symbol) %>% as.data.frame()
  list(t2g = d, rotulo = function(id) gsub("_", " ", sub(prefixo, "", id)))
}
bases <- list(
  pid          = c(msig("CP:PID", "^PID_"), list(titulo = "PID", jaccard = 0.05, selecao = "marcadoras")),
  biocarta     = c(msig("CP:BIOCARTA", "^BIOCARTA_"), list(titulo = "BioCarta", jaccard = 0.05, selecao = "marcadoras")),
  wikipathways = c(msig("CP:WIKIPATHWAYS", "^WP_"), list(titulo = "WikiPathways", jaccard = 0.05, selecao = "marcadoras"))
)
# InnateDB: a lista curada de genes da imunidade inata (humanos) é um conjunto só. Tem ~850 genes
# no objeto, acima do maxGSSize padrão (500) do clusterProfiler, que o descartaria.
idb <- read.csv(innatedb_csv)
idb_t2g <- data.frame(gs_name = "INNATEDB_CURATED_INNATE_IMMUNITY_GENES",
                      gene_symbol = unique(toupper(idb$gene_symbol[idb$species == 9606])))
bases$innatedb <- list(t2g = idb_t2g, rotulo = function(id) "InnateDB curated innate immunity genes",
                       titulo = "InnateDB", jaccard = NULL, selecao = "todas", maxGSSize = 5000)

versao <- data.frame(base = c("msigdbr (PID, BioCarta, WikiPathways)", "InnateDB curated genes"),
                     versao = c(as.character(packageVersion("msigdbr")),
                                sprintf("%d genes humanos", nrow(idb_t2g))))
utils::write.csv(versao, file.path(tab_dir, "versoes_bases_extra.csv"), row.names = FALSE)

for (nome in names(bases)) {
  b <- bases[[nome]]
  cat(sprintf("\n== %s: %d conjuntos\n", b$titulo, length(unique(b$t2g$gs_name))))
  set.seed(42)
  full <- rodar_gsea_clusters(rank_lists, function(gene_list) {
    GSEA(geneList = gene_list, TERM2GENE = b$t2g, pvalueCutoff = 1, pAdjustMethod = "BH",
         maxGSSize = if (is.null(b$maxGSSize)) 500 else b$maxGSSize, seed = TRUE, verbose = FALSE)
  })
  full <- lapply(full, function(res) { res$Description <- b$rotulo(res$ID); res })
  r <- analisar_base(full, nome = nome, rotulo = b$titulo, jaccard = b$jaccard, selecao = b$selecao)
  cat(sprintf("%s: %d vias significativas\n", b$titulo, nrow(r$sig)))
}
