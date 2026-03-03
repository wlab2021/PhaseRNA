if (!requireNamespace("BiocManager", quietly = TRUE))
  install.packages("BiocManager")

# Bioconductor
BiocManager::install(c("clusterProfiler", "org.Hs.eg.db", "enrichplot", "DOSE"), update = FALSE)

# CRAN
install.packages(c("ggplot2", "svglite", "patchwork"), dependencies = TRUE)

library(clusterProfiler)
library(org.Hs.eg.db)
library(enrichplot)
library(ggplot2)
library(DOSE)
library(svglite)
library(patchwork)
library(extrafont)
library(svglite)

font_import()
loadfonts()

gene_list <- read.table("selected_SG.txt", header = FALSE, stringsAsFactors = FALSE)$V1

gene.df <- bitr(gene_list, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)
entrez_genes <- gene.df$ENTREZID

perform_go_enrichment <- function(entrez_genes, ont){
  enrichGO(gene          = entrez_genes,
           OrgDb         = org.Hs.eg.db,
           keyType       = "ENTREZID",
           ont           = ont,
           pAdjustMethod = "BH",
           pvalueCutoff  = 0.05,
           qvalueCutoff  = 0.05)
}

ego_BP <- perform_go_enrichment(entrez_genes, "BP")
ego_CC <- perform_go_enrichment(entrez_genes, "CC")
ego_MF <- perform_go_enrichment(entrez_genes, "MF")

options(timeout = 30000)
ekegg <- enrichKEGG(gene         = entrez_genes,
                    organism     = 'hsa',
                    pvalueCutoff = 0.05)

library(scales)

plot_enrichment <- function(ego, title_text, dot_color=c("#66C2A5","#FC8D62"), fill_color=c("#A6CEE3","#1F78B4")){
  
  dot <- dotplot(ego, showCategory=10, font.size=22) +
    scale_color_gradient(low = dot_color[1], high = dot_color[2], labels = scientific_format()) +
    labs(x = "Gene Ratio", y = "") +
    theme_minimal(base_size = 22) +
    theme(
      plot.title = element_text(hjust = 0.5, size = 24),
      axis.text.x = element_text(angle = 45, hjust = 1),
      legend.title = element_text(size = 18),
      legend.text = element_text(size = 18),
      text = element_text(family = "DejaVu Sans")
    )
  
  bar <- barplot(ego, showCategory=10, font.size=22) +
    scale_fill_gradient(low = fill_color[1], high = fill_color[2], labels = scientific_format()) +
    geom_col(
      colour = "black",
      linewidth = 1
    ) + 
    theme_minimal(base_size = 22) +
    theme(
      # plot.title = element_text(hjust = 0.5, face = "bold", size = 24),
      axis.text.x = element_text(angle = 45, hjust = 1),
      text = element_text(family = "DejaVu Sans")
    )
  
  list(dot=dot, bar=bar)
}

plots_BP <- plot_enrichment(ego_BP, "GO BP Enrichment")
plots_CC <- plot_enrichment(ego_CC, "GO CC Enrichment")
plots_MF <- plot_enrichment(ego_MF, "GO MF Enrichment")

plots_KEGG <- plot_enrichment(ekegg, "KEGG Pathway Enrichment", dot_color=c("#377EB8","#E41A1C"), fill_color=c("#B2DF8A","#33A02C"))

print(plots_KEGG$bar)
print(plots_BP$bar)