"""
Registro de decisões da reanálise.

Cada achado da auditoria (notebooks 01A–02B) recebe aqui uma decisão explícita:
o que foi **corrigido**, o que foi **mantido** por estar correto, o que foi
apenas **marcado** para análise de sensibilidade, e o que é **irrecuperável**.

A regra que organiza a tabela: nada muda silenciosamente. Se uma etapa do
pipeline original sobreviveu à auditoria, ela aparece aqui como MANTIDO, com a
razão — porque "não mexemos" também é uma decisão que precisa ser defendida.
"""

from __future__ import annotations

import pandas as pd

#: Decisões possíveis.
#:   CORRIGIDO    — o resultado original estava errado e foi refeito.
#:   MANTIDO      — auditado e considerado correto; segue como está.
#:   MARCADO      — não corrigível sem custo desproporcional; vira covariável
#:                  de sensibilidade em vez de alteração do dado.
#:   IRRECUPERAVEL— o dano é real e não há como desfazer com o que existe.
#:   NAO_PROBLEMA — suspeita levantada e descartada por teste.

_ROWS = [
    # ─── CRITICAL ────────────────────────────────────────────────────────────
    dict(id="C01", severidade="CRITICAL", decisao="CORRIGIDO",
         achado="HNP44 (neural pura) rotulado como MB por uma regra 'else'",
         origem="processing.ipynb célula 037",
         acao="obs['classification'] derivada de mapa explícito paciente→classe; "
              "obs['classificacao'] original preservada intacta",
         onde="R01"),
    dict(id="C02", severidade="CRITICAL", decisao="CORRIGIDO",
         achado="PCA calculada sobre contagens cruas (normalize_pearson_residuals "
                "grava na layer, não em X), contaminando o embedding Harmony",
         origem="processing.ipynb células 054–055",
         acao="PCA refeita sobre matriz lognorm escalonada dos HVGs; Harmony, "
              "grafo, UMAP e clustering reconstruídos. Representações originais "
              "preservadas lado a lado para comparação",
         onde="02B → R01"),
    dict(id="C03", severidade="CRITICAL", decisao="CORRIGIDO",
         achado="obs['modular_state'] degenerado — nível único 'TSM' para as "
                "34.660 células",
         origem="classificaModular_updated.ipynb células 096–098",
         acao="anotação modular reconstruída em camadas independentes, sem "
              "forçar estado dominante único",
         onde="R04"),
    dict(id="C04", severidade="CRITICAL", decisao="CORRIGIDO",
         achado="broad_signatures itera as chaves 'high'/'low' em vez dos genes, "
                "produzindo cinco listas vazias; os scores broad nunca foram "
                "calculados e o código seguiu sem erro",
         origem="classificaModular_updated.ipynb células 073 e 101",
         acao="iteração corrigida; scores broad recalculados e comparados com a "
              "ausência anterior",
         onde="R03"),
    dict(id="C05", severidade="CRITICAL", decisao="IRRECUPERAVEL",
         achado="os 14 arquivos de data/filtered_h5ad foram sobrescritos por "
                "fatias de 1 célula de PB21_NS",
         origem="preprocessing.ipynb célula 036",
         acao="entrada da detecção de doublets perdida. Números recuperados de "
              "uns['preprocessing_stats_*'], que sobreviveu nos arquivos de "
              "saída. Reconstruir exigiria refazer o pré-processamento, vedado "
              "pelo briefing",
         onde="02A"),

    # ─── MAJOR ───────────────────────────────────────────────────────────────
    dict(id="C06", severidade="MAJOR", decisao="MARCADO",
         achado="threshold automático do Scrublet caiu a ~4× a mediana dos "
                "doublets simulados; 38 células removidas contra ~1.544 esperadas",
         origem="preprocessing.ipynb célula 031",
         acao="doublets remarcados com threshold calibrado pela taxa do 10x por "
              "amostra. NÃO removidos: removê-los invalidaria embedding, grafo e "
              "clustering. Entram como covariável de sensibilidade",
         onde="02A → R01, R03, R04"),
    dict(id="C07", severidade="MAJOR", decisao="MANTIDO",
         achado="normalize_pearson_residuals sobrescreveu layers['counts'] com "
                "resíduos dentro de OptimalClustering.process",
         origem="processing.ipynb célula 054",
         acao="não se propagou ao objeto principal — as contagens foram "
              "recuperadas de .raw em classificaModular_updated célula 011. "
              "Integralidade verificada: inteiros de 1 a 2616",
         onde="01A, 02B"),
    dict(id="C08", severidade="MAJOR", decisao="CORRIGIDO",
         achado="citocinas que definem os subtipos (IL4, IL9, IL10, IL13, IL17A, "
                "IL17F, IL21, CCR8, NRP1, PTGDR2) ausentes do objeto — removidas "
                "por filtro de genes, não por falha de tradução",
         origem="filtro de genes por amostra + concat join='inner'",
         acao="genes recuperados de data/raw_h5ad para as mesmas células, "
              "normalizados com o fator de tamanho idêntico ao do objeto. "
              "Detecção de 0,1–0,6% das células: usáveis para evidência por "
              "cluster, não para score por célula",
         onde="R01, R03"),

    # ─── MINOR ───────────────────────────────────────────────────────────────
    dict(id="C09", severidade="MINOR", decisao="MARCADO",
         achado="29 células anotadas como B pelo CellTypist formam o cluster 16 "
                "de leiden_0_7 e receberam o rótulo 'TFR'",
         origem="classificaModular_updated.ipynb célula 075",
         acao="marcadas como contaminação em obs; excluídas das análises de "
              "subtipo T, mas não removidas do objeto",
         onde="R01, R03"),
    dict(id="C10", severidade="MINOR", decisao="CORRIGIDO",
         achado="expected_doublet_rate=0.06 fixo para amostras de 88 a 10.619 "
                "células",
         origem="preprocessing.ipynb célula 031",
         acao="taxa por amostra pela regra do 10x (0,8% por 1.000 células) na "
              "reexecução",
         onde="02A"),
    dict(id="C11", severidade="MINOR", decisao="CORRIGIDO",
         achado="choose_npcs_by_variance devolve 15 por construção (piso), não "
                "por análise do dado",
         origem="processing.ipynb célula 054",
         acao="número de PCs escolhido por critério explícito e justificado",
         onde="R02"),
    dict(id="C12", severidade="MINOR", decisao="MANTIDO",
         achado="2.314 genes permanecem como Ensembl ID em var_names",
         origem="st.tl.translate_anndata_genes",
         acao="verificado contra a referência 10x do próprio dataset: 2.249 são "
              "nomeados ENSG pela própria referência (sem símbolo HGNC oficial) "
              "e os 65 restantes são lncRNA/antisense. Nenhum marcador canônico "
              "está escondido aí. Severidade rebaixada de MAJOR para MINOR",
         onde="R01"),

    # ─── INFO / não-problemas ────────────────────────────────────────────────
    dict(id="C13", severidade="INFO", decisao="NAO_PROBLEMA",
         achado="suspeita de falta de .T em ho.Z_corr ao gravar X_emb_harmony",
         origem="processing.ipynb célula 057",
         acao="testado: harmonypy 2.0.0 devolve (n_cells × n_pcs). O código "
              "original está correto. Registrado para impedir correção indevida",
         onde="02B"),
    dict(id="C14", severidade="INFO", decisao="MANTIDO",
         achado="X e layers['log'] são cópias idênticas",
         origem="classificaModular_updated.ipynb",
         acao="duplicação de ~660 MB sem efeito no resultado; análises novas "
              "usam layer='log' explicitamente",
         onde="R01"),

    # ─── Etapas auditadas e consideradas corretas ────────────────────────────
    dict(id="M01", severidade="—", decisao="MANTIDO",
         achado="Scrublet executado por amostra, sobre contagens, antes do merge",
         origem="preprocessing.ipynb células 030–035",
         acao="granularidade, matriz de entrada e momento estão corretos. Só o "
              "threshold falhou (C06)",
         onde="—"),
    dict(id="M02", severidade="—", decisao="MANTIDO",
         achado="HVG com flavor='seurat_v3' sobre a layer de contagens e "
                "batch_key='library_id'",
         origem="processing.ipynb célula 054",
         acao="é a prática recomendada: seurat_v3 exige contagens, e batch_key "
              "evita que HVGs sejam dominados pelas amostras grandes. Mantido "
              "idêntico na reconstrução",
         onde="R01"),
    dict(id="M03", severidade="—", decisao="MANTIDO",
         achado="normalize_total(1e4) + log1p aplicados à layer 'log'",
         origem="classificaModular_updated.ipynb célula 017",
         acao="normalização correta e verificada por reprodução exata da "
              "fórmula (erro máximo 3,4e-07). É a matriz usada em todas as "
              "análises de expressão",
         onde="R01"),
    dict(id="M04", severidade="—", decisao="MANTIDO",
         achado="remoção de genes MT/RPS/RPL antes da normalização",
         origem="classificaModular_updated.ipynb células 014–017",
         acao="escolha defensável — remove a dominância ribossomal do fator de "
              "tamanho. Mantida, e documentada como parte da definição da matriz",
         onde="R01"),
    dict(id="M05", severidade="—", decisao="MANTIDO",
         achado="remoção do cluster 8 (leiden_0_3) por baixa qualidade",
         origem="decisão do usuário, classificaModular_updated célula 047",
         acao="decisão do pesquisador, informada por inspeção de QC. Mantida; o "
              "objeto principal já parte de após essa remoção",
         onde="—"),
    dict(id="M06", severidade="—", decisao="MANTIDO",
         achado="library_id como variável de batch na integração",
         origem="processing.ipynb célula 057",
         acao="é a única variável de batch existente. Mantida, com a ressalva "
              "estrutural de que está aninhada no grupo clínico (01B) — o que é "
              "limitação do desenho, não erro do pipeline",
         onde="R01, R08"),
]


def registry() -> pd.DataFrame:
    """Tabela completa de decisões da reanálise."""
    df = pd.DataFrame(_ROWS)
    order = {"CRITICAL": 0, "MAJOR": 1, "MINOR": 2, "INFO": 3, "—": 4}
    df["_o"] = df["severidade"].map(order)
    return (df.sort_values(["_o", "id"]).drop(columns="_o")
              .reset_index(drop=True)[["id", "severidade", "decisao", "achado",
                                       "origem", "acao", "onde"]])


def summary() -> pd.DataFrame:
    df = registry()
    return (df.groupby(["decisao"]).size().rename("n")
              .reindex(["CORRIGIDO", "MANTIDO", "MARCADO", "IRRECUPERAVEL",
                        "NAO_PROBLEMA"], fill_value=0).to_frame())


def applied_in(stage: str) -> pd.DataFrame:
    df = registry()
    return df[df["onde"].str.contains(stage, regex=False)].reset_index(drop=True)
