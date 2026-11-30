# [P16] Mapeamento na referência PBMC do Azimuth (Hao et al. 2021, CITE-seq) e imputação das 228
# proteínas (ADT), reproduzindo o núcleo do Azimuth::RunAzimuth sem o pacote Azimuth:
#   SCTransform com o modelo SCT da referência → FindTransferAnchors no refDR (spca) →
#   TransferData (rótulos l1/l2/l3 + ADT) → MappingScore → projeção no UMAP da referência.
#
# Uso: Rscript azimuth_adt.R <dir_entrada> <dir_referencia> <dir_saida>
#   <dir_entrada>: dims.txt (n_genes n_cells nnz), genes.txt, cells.txt,
#                  indptr.bin / indices.bin (int32) / data.bin (float32): CSR células × genes = CSC genes × células
#   <dir_referencia>: ref.Rds e idx.annoy (Zenodo 4546839)
suppressMessages({library(Seurat); library(Matrix)})
set.seed(0)
args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; refdir <- args[2]; out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
DIMS <- 1:50

# ── consulta ────────────────────────────────────────────────────────────────
d <- scan(file.path(inp, "dims.txt"), quiet = TRUE)
ng <- d[1]; nc <- d[2]; nnz <- d[3]
genes <- readLines(file.path(inp, "genes.txt")); cells <- readLines(file.path(inp, "cells.txt"))
ref <- readRDS(file.path(refdir, "ref.Rds"))
# A referência foi salva no Seurat v4: as cargas do refDR se chamam SPC_*, e o SeuratObject 5 exige a chave (refdr_).
L <- slot(ref@reductions$refDR, "feature.loadings")
colnames(L) <- paste0(Key(ref@reductions$refDR), seq_len(ncol(L)))
slot(ref@reductions$refDR, "feature.loadings") <- L
# A referência usa símbolos antigos (ex.: HIST1H2AC = H2AC6 hoje). renomear.tsv (HGNC: antigo → atual)
# devolve o nome da referência ao gene da consulta, se o nome atual não é ele próprio gene da referência.
ren_file <- file.path(inp, "renomear.tsv")
if (file.exists(ren_file)) {
  ren <- read.delim(ren_file, stringsAsFactors = FALSE)
  falta <- setdiff(rownames(ref), genes)
  ren <- ren[ren$antigo %in% falta & ren$atual %in% genes & !(ren$atual %in% rownames(ref)), ]
  ren <- ren[!duplicated(ren$antigo), ]; ren <- ren[!duplicated(ren$atual), ]
  genes[match(ren$atual, genes)] <- ren$antigo
  write.csv(ren, file.path(out, "genes_renomeados.csv"), row.names = FALSE)
  message(">>> genes renomeados para o símbolo da referência: ", nrow(ren))
}
p <- readBin(file.path(inp, "indptr.bin"), "integer", n = nc + 1, size = 4)
i <- readBin(file.path(inp, "indices.bin"), "integer", n = nnz, size = 4)
x <- readBin(file.path(inp, "data.bin"), "numeric", n = nnz, size = 4)
m <- new("dgCMatrix", i = i, p = p, x = as.numeric(x), Dim = c(as.integer(ng), as.integer(nc)),
         Dimnames = list(genes, cells))
rm(i, x, p); invisible(gc())
q <- CreateSeuratObject(counts = m, assay = "RNA", min.cells = 0, min.features = 0)
rm(m); invisible(gc())
message(">>> consulta: ", ncol(q), " células × ", nrow(q), " genes")

# ── referência ──────────────────────────────────────────────────────────────
ref[["refdr.annoy.neighbors"]] <- LoadAnnoyIndex(object = ref[["refdr.annoy.neighbors"]],
                                                  file = file.path(refdir, "idx.annoy"))
feat_ref <- rownames(ref)
message(">>> genes da referência presentes na consulta: ", sum(feat_ref %in% rownames(q)), " de ", length(feat_ref))

# ── SCTransform com o modelo da referência (como no RunAzimuth) ─────────────
q <- SCTransform(q, assay = "RNA", new.assay.name = "refAssay", residual.features = feat_ref,
                 reference.SCT.model = slot(ref[["refAssay"]], "SCTModel.list")$refmodel,
                 method = "glmGamPoi", ncells = 2000, n_genes = 2000,
                 do.correct.umi = FALSE, do.scale = FALSE, do.center = TRUE, verbose = FALSE)
invisible(gc())

anc <- FindTransferAnchors(reference = ref, query = q, k.filter = NA,
                           reference.neighbors = "refdr.annoy.neighbors",
                           reference.assay = "refAssay", query.assay = "refAssay",
                           reference.reduction = "refDR", normalization.method = "SCT",
                           features = intersect(rownames(Loadings(ref[["refDR"]])), rownames(q[["refAssay"]])),
                           dims = DIMS, n.trees = 20, mapping.score.k = 100, verbose = FALSE)
message(">>> âncoras: ", nrow(slot(anc, "anchors")))

refdata <- list(celltype.l1 = ref$celltype.l1, celltype.l2 = ref$celltype.l2, celltype.l3 = ref$celltype.l3,
                impADT = GetAssayData(ref[["ADT"]], layer = "data"))
q <- TransferData(reference = ref, query = q, query.assay = "refAssay", dims = DIMS, anchorset = anc,
                  refdata = refdata, n.trees = 20, store.weights = TRUE, k.weight = 50, verbose = FALSE)

q <- AddMetaData(q, metadata = MappingScore(anchors = anc, ndim = max(DIMS)), col.name = "mapping.score")

# ── UMAP da referência (opcional; não muda nada acima) ──────────────────────
umap_ok <- tryCatch({
  q <- IntegrateEmbeddings(anchorset = anc, reference = ref, query = q, query.assay = "refAssay",
                           new.reduction.name = "integrated_dr", reductions = "pcaproject",
                           reuse.weights.matrix = TRUE, verbose = FALSE)
  q[["query_ref.nn"]] <- FindNeighbors(Embeddings(ref[["refDR"]])[, DIMS], Embeddings(q[["integrated_dr"]]),
                                       return.neighbor = TRUE, l2.norm = TRUE, n.trees = 20, verbose = FALSE)
  q[["ref.umap"]] <- RunUMAP(q[["query_ref.nn"]], reduction.model = ref[["refUMAP"]],
                             reduction.key = "refUMAP_", verbose = FALSE)
  TRUE
}, error = function(e) { message(">>> UMAP da referência falhou: ", conditionMessage(e)); FALSE })

# ── saídas ──────────────────────────────────────────────────────────────────
md <- q[[]]
keep <- grep("^predicted\\.|^mapping\\.score$", colnames(md), value = TRUE)
md <- md[, keep, drop = FALSE]
if (umap_ok) { u <- Embeddings(q[["ref.umap"]]); md$refUMAP_1 <- u[, 1]; md$refUMAP_2 <- u[, 2] }
md <- cbind(cell = rownames(md), md)
write.csv(md, gzfile(file.path(out, "azimuth_meta.csv.gz")), row.names = FALSE)

adt <- as.matrix(GetAssayData(q[["impADT"]], layer = "data"))
adt <- data.frame(cell = colnames(adt), t(adt), check.names = FALSE)
write.csv(adt, gzfile(file.path(out, "impADT.csv.gz")), row.names = FALSE)

# referência: ADT médio por celltype.l2 (para comparar a escala)
ra <- GetAssayData(ref[["ADT"]], layer = "data")
mref <- sapply(split(seq_len(ncol(ra)), ref$celltype.l2), function(ix) Matrix::rowMeans(ra[, ix, drop = FALSE]))
write.csv(data.frame(proteina = rownames(mref), mref, check.names = FALSE),
          file.path(out, "ref_ADT_medio_l2.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
message(">>> pronto: ", ncol(q), " células")
