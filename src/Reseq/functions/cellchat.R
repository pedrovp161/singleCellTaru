# [P18] Comunicação célula-célula com o CellChat v2 (Jin et al. 2021, 2025), foco Treg × T efetora.
#
# Uso: Rscript --vanilla cellchat.R <dir_entrada> <dir_figuras> <dir_tabelas> <dir_objetos> <n_workers>
#   <dir_entrada>: counts.h5 (10x, contagens SoupX), obs.csv (cell, grupo, estimulo, library_id),
#                  grupos.txt (níveis de `grupo`, em ordem, separados por tab), treg.txt e teff.txt
#
# Fluxo padrão do CellChat: lognorm (1e4) → identifyOverExpressedGenes/Interactions →
# computeCommunProb (triMean, 100 permutações, population.size = FALSE) → filterCommunication
# (min.cells = 10) → computeCommunProbPathway → aggregateNet → centralidade. Rodado em três
# objetos: todas as células, só NS e só ML; NS × ML pelo mergeCellChat.
suppressMessages({
  library(CellChat); library(Seurat); library(DropletUtils); library(Matrix)
  library(ggplot2); library(patchwork); library(ComplexHeatmap)
})
options(stringsAsFactors = FALSE, future.globals.maxSize = 8 * 1024^3)
set.seed(42)
a <- commandArgs(trailingOnly = TRUE)
inp <- a[1]; fig <- a[2]; tab <- a[3]; obj <- a[4]; nw <- as.integer(a[5])
for (d in c(fig, tab, obj)) dir.create(d, showWarnings = FALSE, recursive = TRUE)

# ── dados ───────────────────────────────────────────────────────────────────
# Entrada mínima (o P18 grava): o X do objeto (lognorm 1e4 das contagens SoupX, tamanho de biblioteca
# de todos os genes) recortado nos genes do CellChatDB, em CSR binário (células × genes = CSC genes ×
# células). O CellChat só usa esses genes (subsetData), então o resultado é o mesmo da matriz inteira,
# com uma fração da memória.
d <- scan(file.path(inp, "dims.txt"), quiet = TRUE)
ng <- as.integer(d[1]); nc <- as.integer(d[2]); nnz <- d[3]
genes <- readLines(file.path(inp, "genes.txt")); cells <- readLines(file.path(inp, "cells.txt"))
data.input <- new("dgCMatrix",
                  i = readBin(file.path(inp, "indices.bin"), "integer", n = nnz, size = 4),
                  p = readBin(file.path(inp, "indptr.bin"), "integer", n = nc + 1, size = 4),
                  x = as.numeric(readBin(file.path(inp, "data.bin"), "numeric", n = nnz, size = 4)),
                  Dim = c(ng, nc), Dimnames = list(genes, cells))
meta <- read.csv(file.path(inp, "obs.csv"), colClasses = "character", encoding = "UTF-8")
stopifnot(identical(meta$cell, cells))
rownames(meta) <- meta$cell
NIVEIS <- strsplit(readLines(file.path(inp, "grupos.txt"), encoding = "UTF-8"), "\t")[[1]]
TREG <- strsplit(readLines(file.path(inp, "treg.txt"), encoding = "UTF-8"), "\t")[[1]]
TEFF <- strsplit(readLines(file.path(inp, "teff.txt"), encoding = "UTF-8"), "\t")[[1]]
meta$grupo <- factor(meta$grupo, levels = NIVEIS)
DB <- subsetDB(CellChatDB.human)    # padrão do tutorial: tudo menos "Non-protein Signaling"
cat(sprintf(">>> %d genes do CellChatDB × %d células; grupos: %s\n", nrow(data.input), ncol(data.input),
            paste(sprintf("%s (%d)", NIVEIS, as.integer(table(meta$grupo)[NIVEIS])), collapse = ", ")))

CORES <- setNames(c("#0b3d91", "#22b8cf", "#2e8b57", "#9acd32", "#d98c00", "#c0392b",
                    "#c9a3e6", "#8e44ad", "#4a148c")[seq_along(NIVEIS)], NIVEIS)

rodar <- function(cells, nome) {
  rds <- file.path(obj, paste0("cellchat_", nome, ".rds"))
  if (file.exists(rds)) { cat(">>> ", nome, ": objeto existente reaproveitado\n"); return(readRDS(rds)) }
  t0 <- Sys.time()
  mt <- meta[cells, , drop = FALSE]; mt$grupo <- droplevels(mt$grupo)
  cc <- createCellChat(object = data.input[, cells], meta = mt, group.by = "grupo")
  cc@DB <- DB
  cc <- subsetData(cc)
  # cada worker multisession é uma sessão R nova com o CellChat carregado (~2,5 GB cada): com 4
  # estourou a memória. Com ~1.200 genes e 9 grupos, sequencial basta.
  if (nw > 1) future::plan("multisession", workers = nw) else future::plan("sequential")
  cc <- identifyOverExpressedGenes(cc)
  cc <- identifyOverExpressedInteractions(cc)
  cc <- computeCommunProb(cc, type = "triMean", population.size = FALSE)
  cc <- filterCommunication(cc, min.cells = 10)
  cc <- computeCommunProbPathway(cc)
  cc <- aggregateNet(cc)
  future::plan("sequential")
  cc <- netAnalysis_computeCentrality(cc, slot.name = "netP")
  saveRDS(cc, rds)
  cat(sprintf(">>> %s: %d células, %d interações L-R, %d vias, %.1f min\n", nome, length(cells),
              nrow(subsetCommunication(cc)), length(cc@netP$pathways),
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  cc
}

png_ <- function(f, w, h, expr) {
  for (ext in c("png", "pdf")) {
    if (ext == "png") png(file.path(fig, paste0(f, ".png")), width = w, height = h, units = "in", res = 200)
    else pdf(file.path(fig, paste0(f, ".pdf")), width = w, height = h)
    ok <- tryCatch({ force(expr); TRUE }, error = function(e) { message("!!! ", f, ": ", conditionMessage(e)); FALSE })
    dev.off()
    if (!ok) { unlink(file.path(fig, paste0(f, ".", ext))); break }
  }
}
gg_ <- function(f, p, w, h) {
  tryCatch({ ggsave(file.path(fig, paste0(f, ".png")), p, width = w, height = h, dpi = 200, bg = "white")
             ggsave(file.path(fig, paste0(f, ".pdf")), p, width = w, height = h) },
           error = function(e) message("!!! ", f, ": ", conditionMessage(e)))
}
heat_ <- function(f, w, h, ht) png_(f, w, h, ComplexHeatmap::draw(ht))
cores_de <- function(cc) CORES[levels(cc@idents)]

PATH_INTERESSE <- c("MHC-II", "IL2", "TGFb", "IL10", "CD80", "CD86", "ICOS", "CD40", "TNF", "LT", "IFN-II",
                    "CCL", "CXCL", "NECTIN", "CD6", "CD99", "LCK", "GALECTIN", "ADGRE", "CD45", "SEMA4",
                    "BTLA", "PD-L1", "PD-L2", "CD70", "4-1BB", "OX40", "GITR", "LIGHT", "CD96", "CLEC",
                    "ALCAM", "ICAM", "SELPLG", "APP", "MIF", "IL16", "CD226", "TIGIT")

# ── análise padrão de um objeto ─────────────────────────────────────────────
padrao <- function(cc, nome) {
  cor <- cores_de(cc); g <- levels(cc@idents)
  treg <- intersect(TREG, g); teff <- intersect(TEFF, g)
  n <- as.numeric(table(cc@idents))
  # 1. rede agregada: número e força
  png_(paste0(nome, "_01_rede_agregada"), 13, 6.5, {
    par(mfrow = c(1, 2), xpd = TRUE)
    netVisual_circle(cc@net$count, vertex.weight = n, weight.scale = TRUE, label.edge = FALSE,
                     color.use = cor, title.name = "Número de interações")
    netVisual_circle(cc@net$weight, vertex.weight = n, weight.scale = TRUE, label.edge = FALSE,
                     color.use = cor, title.name = "Força das interações")
  })
  # 2. o que sai de cada Treg e de cada Teff (mesma escala)
  w <- cc@net$weight
  png_(paste0(nome, "_02_rede_por_emissor"), 4 * 3.3, ceiling(length(g) / 3) * 3.6, {
    par(mfrow = c(ceiling(length(g) / 3), 3), xpd = TRUE)
    for (i in seq_len(nrow(w))) {
      m2 <- matrix(0, nrow = nrow(w), ncol = ncol(w), dimnames = dimnames(w)); m2[i, ] <- w[i, ]
      netVisual_circle(m2, vertex.weight = n, weight.scale = TRUE, edge.weight.max = max(w),
                       color.use = cor, title.name = rownames(w)[i])
    }
  })
  # 3. heatmaps de número e força
  heat_(paste0(nome, "_03_heatmap_numero_forca"), 12, 5.5,
        netVisual_heatmap(cc, measure = "count", color.use = cor) + netVisual_heatmap(cc, measure = "weight", color.use = cor))
  # 4. bolhas L-R: Treg → Teff e Teff → Treg
  gg_(paste0(nome, "_04_bolhas_Treg_para_Teff"),
      netVisual_bubble(cc, sources.use = treg, targets.use = teff, remove.isolate = TRUE, angle.x = 45) +
        ggtitle("Ligante (Treg) → receptor (T efetora)"), 4 + 0.9 * length(treg) * length(teff) * 0.35, 9)
  gg_(paste0(nome, "_05_bolhas_Teff_para_Treg"),
      netVisual_bubble(cc, sources.use = teff, targets.use = treg, remove.isolate = TRUE, angle.x = 45) +
        ggtitle("Ligante (T efetora) → receptor (Treg)"), 4 + 0.9 * length(treg) * length(teff) * 0.35, 9)
  # 5. papéis na rede
  gg_(paste0(nome, "_06_papel_emissor_receptor"),
      netAnalysis_signalingRole_scatter(cc, color.use = cor) + ggtitle("Força de emissão × recepção por grupo"), 7, 5.5)
  ho <- netAnalysis_signalingRole_heatmap(cc, pattern = "outgoing", color.use = cor, height = 14, width = 6)
  hi <- netAnalysis_signalingRole_heatmap(cc, pattern = "incoming", color.use = cor, height = 14, width = 6)
  heat_(paste0(nome, "_07_papel_por_via"), 12, 10, ho + hi)
  # 6. vias: as de interesse que passaram + as 6 de maior fluxo
  vias <- cc@netP$pathways
  fluxo <- sort(sapply(vias, function(p) sum(cc@netP$prob[, , p])), decreasing = TRUE)
  sel <- unique(c(intersect(PATH_INTERESSE, vias), head(names(fluxo), 6)))
  for (p in sel) {
    png_(paste0(nome, "_via_", gsub("[^A-Za-z0-9]", "_", p)), 14, 6, {
      par(mfrow = c(1, 2), xpd = TRUE)
      netVisual_aggregate(cc, signaling = p, layout = "circle", color.use = cor)
      netVisual_heatmap(cc, signaling = p, color.use = cor) |> ComplexHeatmap::draw()
    })
    gg_(paste0(nome, "_via_", gsub("[^A-Za-z0-9]", "_", p), "_pares"), netAnalysis_contribution(cc, signaling = p), 5, 3.5)
  }
  gg_(paste0(nome, "_08_expressao_vias_interesse"),
      plotGeneExpression(cc, signaling = intersect(c("IL2", "TGFb", "IL10", "CD80", "CD86", "ICOS", "MHC-II"), vias)[1:min(2, length(intersect(c("IL2", "TGFb", "IL10", "CD80", "CD86", "ICOS", "MHC-II"), vias)))],
                         enriched.only = TRUE, type = "violin"), 9, 8)
  # tabelas
  df <- subsetCommunication(cc)
  write.csv(df, file.path(tab, paste0(nome, "_interacoes_LR.csv")), row.names = FALSE)
  write.csv(subsetCommunication(cc, slot.name = "netP"), file.path(tab, paste0(nome, "_interacoes_vias.csv")), row.names = FALSE)
  write.csv(data.frame(via = names(fluxo), fluxo = fluxo), file.path(tab, paste0(nome, "_fluxo_vias.csv")), row.names = FALSE)
  write.csv(as.data.frame.matrix(cc@net$count), file.path(tab, paste0(nome, "_numero.csv")))
  write.csv(as.data.frame.matrix(cc@net$weight), file.path(tab, paste0(nome, "_forca.csv")))
  invisible(cc)
}

cc_all <- rodar(meta$cell, "todas")
padrao(cc_all, "todas")

ns <- meta$cell[meta$estimulo == "nao estimulado"]; ml <- meta$cell[meta$estimulo == "estimulado"]
cc_ns <- rodar(ns, "NS"); cc_ml <- rodar(ml, "ML")
padrao(cc_ns, "NS"); padrao(cc_ml, "ML")

# ── NS × ML ─────────────────────────────────────────────────────────────────
lista <- list(NS = cc_ns, ML = cc_ml)
cc <- mergeCellChat(lista, add.names = names(lista))
cor <- CORES[levels(cc_ns@idents)]
treg <- intersect(TREG, levels(cc_ns@idents)); teff <- intersect(TEFF, levels(cc_ns@idents))
gg_("comp_01_total_interacoes",
    compareInteractions(cc, show.legend = FALSE, group = c(1, 2)) +
      compareInteractions(cc, show.legend = FALSE, group = c(1, 2), measure = "weight"), 6, 4)
png_("comp_02_diferenca_rede", 13, 6.5, {
  par(mfrow = c(1, 2), xpd = TRUE)
  netVisual_diffInteraction(cc, weight.scale = TRUE, color.use = cor, title.name = "Diferença no número (ML − NS)")
  netVisual_diffInteraction(cc, weight.scale = TRUE, measure = "weight", color.use = cor, title.name = "Diferença na força (ML − NS)")
})
heat_("comp_03_diferenca_heatmap", 12, 5.5,
      netVisual_heatmap(cc, color.use = cor) + netVisual_heatmap(cc, measure = "weight", color.use = cor))
gg_("comp_04_fluxo_por_via", rankNet(cc, mode = "comparison", stacked = TRUE, do.stat = FALSE) +
      rankNet(cc, mode = "comparison", stacked = FALSE, do.stat = FALSE), 11, 10)
gg_("comp_05_bolhas_Treg_para_Teff",
    netVisual_bubble(cc, sources.use = treg, targets.use = teff, comparison = c(1, 2), angle.x = 45, remove.isolate = TRUE) +
      ggtitle("Treg → T efetora: NS × ML"), 4 + 0.6 * length(treg) * length(teff), 10)
gg_("comp_06_bolhas_Teff_para_Treg",
    netVisual_bubble(cc, sources.use = teff, targets.use = treg, comparison = c(1, 2), angle.x = 45, remove.isolate = TRUE) +
      ggtitle("T efetora → Treg: NS × ML"), 4 + 0.6 * length(treg) * length(teff), 10)
lim <- range(c(sapply(lista, function(x) range(rowSums(x@net$weight) + colSums(x@net$weight)))))
gg_("comp_07_papel_NS_ML",
    netAnalysis_signalingRole_scatter(cc_ns, color.use = cor, title = "NS") +
      netAnalysis_signalingRole_scatter(cc_ml, color.use = cor, title = "ML"), 12, 5.5)
fl <- rankNet(cc, mode = "comparison", stacked = FALSE, do.stat = FALSE, return.data = TRUE)$signaling.contribution
write.csv(fl, file.path(tab, "comp_fluxo_por_via.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(tab, "sessionInfo.txt"))
cat(">>> pronto\n")
