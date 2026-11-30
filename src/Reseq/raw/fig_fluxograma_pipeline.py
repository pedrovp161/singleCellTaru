"""Fluxograma editável (draw.io) de todo o pipeline do ressequenciamento: P01–P20, o ramo de avaliação
(C01–C03, A01–A06) e a 1ª rodada arquivada.

Cada bloco é um vértice nativo do draw.io e cada seta é um conector com ``source``/``target``: abrir em
https://app.diagrams.net (ou no draw.io desktop) e editar bloco a bloco. O arquivo é XML sem compressão.

Grava ``resultsReseq/figures/fluxograma_pipeline/pipeline_reseq.drawio`` (nunca sobrescreve: cria _v2, _v3…).
Uso: python raw/fig_fluxograma_pipeline.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path("/mnt/SATA/singleCellTaru/resultsReseq/figures/fluxograma_pipeline")

# ── estilos por categoria (as cores da legenda) ───────────────────────────────
FONTE = "fontFamily=Helvetica;fontColor=#1f2933;"
BASE = "whiteSpace=wrap;html=1;" + FONTE
ESTILO = {
    "entrada":   BASE + "shape=parallelogram;perimeter=parallelogramPerimeter;fixedSize=1;size=18;"
                        "fillColor=#eceff1;strokeColor=#607d8b;strokeWidth=1.5;fontSize=12;",
    "processo":  BASE + "rounded=1;arcSize=12;fillColor=#dae8fc;strokeColor=#6c8ebf;strokeWidth=1.5;fontSize=12;",
    "anotacao":  BASE + "rounded=1;arcSize=12;fillColor=#e1d5e7;strokeColor=#9673a6;strokeWidth=1.5;fontSize=12;",
    "decisao":   BASE + "rhombus;fillColor=#fff2cc;strokeColor=#d6b656;strokeWidth=1.5;fontSize=12;fontStyle=1;",
    "objeto":    BASE + "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=10;"
                        "fillColor=#d5e8d4;strokeColor=#82b366;strokeWidth=1.5;fontSize=12;",
    "analise":   BASE + "rounded=1;arcSize=12;fillColor=#ffe6cc;strokeColor=#d79b00;strokeWidth=1.5;fontSize=11;",
    "achado":    BASE + "shape=note;size=14;fillColor=#f8cecc;strokeColor=#b85450;strokeWidth=1.2;fontSize=11;"
                        "align=left;verticalAlign=top;spacingLeft=8;spacingRight=16;spacingTop=6;",
    "paralelo":  BASE + "rounded=1;arcSize=12;fillColor=#f5f5f5;strokeColor=#9e9e9e;dashed=1;strokeWidth=1.2;"
                        "fontSize=11;fontColor=#424242;",
    "rejeitado": BASE + "rounded=1;arcSize=12;fillColor=#ffffff;strokeColor=#bdbdbd;dashed=1;fontSize=10.5;"
                        "fontColor=#757575;",
    "saida":     BASE + "shape=document;boundedLbl=1;size=0.18;fillColor=#fbe9e7;strokeColor=#b85450;"
                        "strokeWidth=1.5;fontSize=12;",
    "faixa":     "rounded=0;whiteSpace=wrap;html=1;strokeColor=#cfd8dc;strokeWidth=1;",
    "faixa_rot": "rounded=0;whiteSpace=wrap;html=1;horizontal=0;fillColor=#455a64;strokeColor=none;"
                 "fontColor=#ffffff;fontSize=12;fontStyle=1;fontFamily=Helvetica;",
    "container": "rounded=1;arcSize=3;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#9e9e9e;dashed=1;"
                 "verticalAlign=top;align=left;spacingLeft=10;spacingTop=6;fontSize=12;fontStyle=1;"
                 "fontColor=#424242;fontFamily=Helvetica;",
    "texto":     "text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;align=left;verticalAlign=middle;"
                 + FONTE,
}
SETA = ("edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;"
        "endArrow=block;endFill=1;strokeColor=#546e7a;strokeWidth=1.5;fontSize=10.5;fontColor=#37474f;"
        "fontFamily=Helvetica;labelBackgroundColor=#ffffff;")
SETA_TRAC = SETA.replace("strokeColor=#546e7a", "strokeColor=#9e9e9e") + "dashed=1;"

celulas: list[str] = []


def no(cid, x, y, w, h, rotulo, tipo, extra=""):
    celulas.append(f'<mxCell id="{cid}" value="{escape(rotulo, {chr(34): "&quot;"})}" '
                   f'style="{ESTILO[tipo]}{extra}" vertex="1" parent="1">'
                   f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def seta(cid, origem, destino, rotulo="", tracejada=False, saida=None, entrada=None, extra=""):
    st = SETA_TRAC if tracejada else SETA
    if saida:
        st += f"exitX={saida[0]};exitY={saida[1]};exitDx=0;exitDy=0;"
    if entrada:
        st += f"entryX={entrada[0]};entryY={entrada[1]};entryDx=0;entryDy=0;"
    celulas.append(f'<mxCell id="{cid}" value="{escape(rotulo, {chr(34): "&quot;"})}" style="{st}{extra}" '
                   f'edge="1" parent="1" source="{origem}" target="{destino}">'
                   f'<mxGeometry relative="1" as="geometry"/></mxCell>')


def b(titulo, *linhas):
    return f"<b>{titulo}</b>" + "".join(f"<br>{l}" for l in linhas if l)


# ── geometria ─────────────────────────────────────────────────────────────────
X0, LARG = 20, 1760                      # faixas
XL, WL = 76, 330                         # coluna esquerda (ramo paralelo, 1ª rodada)
WM = 400
XM = 660                                 # coluna principal
XR, WR = 1130, 300                       # coluna direita (alternativas não escolhidas)
H, GAP = 64, 34                          # bloco e espaço vertical
HD = 96                                  # losango

faixas = []                              # (y0, y1, rótulo, cor)


def faixa(y0, y1, rotulo, cor):
    faixas.append((y0, y1, rotulo, cor))


# ── título e legenda ──────────────────────────────────────────────────────────
no("titulo", X0, 14, 1100, 30,
   "<b>Pipeline scRNA-seq · células T CD4⁺ na hanseníase (ressequenciamento, src/Reseq)</b>",
   "texto", "fontSize=18;")
no("subtitulo", X0, 44, 1100, 22,
   "14 bibliotecas 10x 3' v3 · 7 pacientes × não estimulado (NS) / estimulado com <i>M. leprae</i> (ML) · "
   "2ª rodada só com CD4 (P09 em diante)", "texto", "fontSize=12;fontColor=#546e7a;")

LX, LY = 1430, 96
no("leg_quadro", LX, LY, 350, 286, "<b>Legenda</b>", "container", "dashed=0;strokeColor=#cfd8dc;fillColor=#ffffff;")
leg = [("entrada", "Entrada de dados"), ("processo", "Processamento / QC / integração"),
       ("decisao", "Decisão (o escolhido segue a seta)"), ("rejeitado", "Alternativa não escolhida"),
       ("objeto", "Objeto h5ad salvo"), ("anotacao", "Anotação"), ("analise", "Análise"),
       ("achado", "Achado principal"), ("paralelo", "Ramo paralelo / arquivado")]
for i, (tipo, texto) in enumerate(leg):
    y = LY + 32 + i * 27
    no(f"leg_{tipo}", LX + 14, y, 46, 20, "", tipo, "fontSize=8;")
    no(f"leg_{tipo}_t", LX + 70, y - 2, 270, 24, texto, "texto", "fontSize=11;")

# ── faixa 1: entrada ──────────────────────────────────────────────────────────
y = 96
faixa(86, 300, "Entrada", "#f7f9fb")
no("ent", XM, y, WM, 72, b("14 bibliotecas 10x Genomics 3' v3",
                           "7 pacientes × NS / ML (<i>M. leprae</i>)",
                           "controle 3 · PB 2 · MB 1 · NP 1"), "entrada")
y += 72 + GAP
no("cr", XM, y, WM, H, b("Cell Ranger 10.1.0 (ressequenciamento)",
                         "matrizes raw e filtrada · molecule_info · sem BAM"), "processo")
seta("e_ent_cr", "ent", "cr")

# ── faixa 2: pré-processamento a partir da raw ───────────────────────────────
y0 = 316
y = y0 + 34
no("p01", XM, y, WM, H, b("P01 · Gotas vazias", "knee plot · emptyDrops / emptyDropsCellRanger (matriz raw)"),
   "processo")
seta("e_cr_p01", "cr", "p01")
y += H + GAP
no("p02", XM, y, WM, H, b("P02 · CellBender", "segunda opinião: células e RNA ambiente (GPU)"), "processo")
seta("e_p01_p02", "p01", "p02")
y += H + GAP
no("d1", XM + (WM - 260) / 2, y, 260, HD, "Critério de chamada<br>e de QC?", "decisao")
no("d1_nao", XR, y + (HD - 50) / 2, WR, 50, "5 MADs por biblioteca", "rejeitado")
seta("e_p02_d1", "p02", "d1")
seta("e_d1_nao", "d1", "d1_nao", "não escolhido", tracejada=True, saida=(1, 0.5), entrada=(0, 0.5))
y += HD + GAP + 6
no("p03", XM, y, WM, H, b("P03 · Controle de qualidade (sc-best-practices)",
                          "UMIs, genes, top-20: 5 MADs · MT: 3 MADs (logit) e &gt; 8 %"), "processo")
seta("e_d1_p03", "d1", "p03", "corte único: 200 UMIs")
y += H + GAP
no("p04", XM, y, WM, H, b("P04 · RNA ambiente e doublets",
                          "SoupX · scDblFinder calibrado pela taxa do 10x + doublets T+B"), "processo")
seta("e_p03_p04", "p03", "p04")
y += H + GAP
no("p05", XM, y, WM, H, b("P05 · Integração inicial",
                          "genes em ≥ 20 células · HVG · PCA · Harmony · Leiden"), "processo")
seta("e_p04_p05", "p04", "p05")
y += H + GAP
no("p06", XM, y, WM, H, b("P06 · Balanço final", "pré-processamento antigo × novo, biblioteca a biblioteca"),
   "processo")
seta("e_p05_p06", "p05", "p06")
y += H + GAP
no("obj1", XM + 40, y, WM - 80, 74, b("reseq_raw_integrado__v2.h5ad", "35.247 células"), "objeto")
seta("e_p06_obj1", "p06", "obj1")
y += 74 + 26
faixa(y0, y, "Pré-processamento a partir da matriz raw (P01–P06)", "#ffffff")

# ── faixa 3: integração e clusterização ──────────────────────────────────────
y0 = y + 16
y = y0 + 34
no("p07", XM, y, WM, H, b("P07 · Benchmark de integração (scIB)",
                          "14 métodos (Luecken et al. 2022) + preservação do estímulo"), "processo")
seta("e_obj1_p07", "obj1", "p07")
y += H + GAP
no("d2", XM + (WM - 260) / 2, y, 260, HD, "Método de<br>integração?", "decisao")
no("d2_nao", XR, y + (HD - 50) / 2, WR, 50, "Harmony do P05 (9º de 14)", "rejeitado")
seta("e_p07_d2", "p07", "d2")
seta("e_d2_nao", "d2", "d2_nao", "não escolhido", tracejada=True, saida=(1, 0.5), entrada=(0, 0.5))
y += HD + GAP + 6
no("p08", XM, y, WM, H, b("P08 · Clusterização", "Leiden 1,0 → 19 clusters (estabilidade em 5 sementes)"),
   "processo")
seta("e_d2_p08", "d2", "p08", "ComBat (escore geral 0,566)")
y_p08 = y
y += H + 30
faixa(y0, y, "Integração e clusterização (P07–P08)", "#f7f9fb")

# 1ª rodada arquivada, à esquerda do P08
no("rodada1", XL, y_p08 - 30, WL, 124,
   b("1ª rodada (arquivada em analises_previas/)",
     "P09–P17: anotação com contaminantes, NMF k = 14,", "benchmarks, razão Treg/Teff, composição, GSEA",
     "<i>substituída pela 2ª rodada, só CD4</i>"), "paralelo")
seta("e_p08_r1", "p08", "rodada1", "1ª rodada", tracejada=True, saida=(0, 0.5), entrada=(1, 0.5))

# ── faixa 4: só CD4, limpeza e anotação ─────────────────────────────────────
y0 = y + 16
y = y0 + 34
no("d3", XM + (WM - 260) / 2, y, 260, HD, "Que células<br>remover?", "decisao")
no("d3_nao", XR, y + (HD - 60) / 2, WR, 60,
   "pelo rótulo do Azimuth<br>(chama CD4 citotóxica de CD8)", "rejeitado")
seta("e_p08_d3", "p08", "d3")
seta("e_d3_nao", "d3", "d3_nao", "não escolhido", tracejada=True, saida=(1, 0.5), entrada=(0, 0.5))
y += HD + GAP + 14
no("p09", XM, y, WM, 78, b("P09 · Só células T CD4",
                           "sai baixa qualidade (7, 10, 11) e contaminantes (14, 15, 17, 18)",
                           "30.933 CD4 · HVG, ComBat e UMAP refeitos"), "processo")
seta("e_d3_p09", "d3", "p09", "por cluster do P08")
y += 78 + GAP + 10
WS = 300
no("p10", XM - 130, y, WS, H, b("P10 · Subconjunto Treg", "Treg naive · Treg ativada · eTreg"), "anotacao")
no("p11", XM + WM - WS + 130, y, WS, H, b("P11 · Naive e memória",
                                          "Tnaive (IFN⁺, SOX4⁺) · Tcm/Tem Th1, Th2, Th17, Tfh"), "anotacao")
seta("e_p09_p10", "p09", "p10", saida=(0.25, 1), entrada=(0.5, 0))
seta("e_p09_p11", "p09", "p11", saida=(0.75, 1), entrada=(0.5, 0))
y += H + GAP + 10
no("p12", XM, y, WM, H, b("P12 · anotacaoSubset", "marcadores, top-5 genes, composição por biblioteca"),
   "anotacao")
seta("e_p10_p12", "p10", "p12", saida=(0.5, 1), entrada=(0.25, 0))
seta("e_p11_p12", "p11", "p12", saida=(0.5, 1), entrada=(0.75, 0))
y += H + GAP
no("p13", XM, y, WM, H, b("P13 · Objeto único das CD4",
                          "contagens SoupX e brutas, UMAPs, rótulos, atlas e NMF"), "processo")
seta("e_p12_p13", "p12", "p13")
y += H + GAP
no("p14a", XM, y, WM, H, b("P14a · Renomeação das subpopulações", "→ anotacaoFinal"), "anotacao")
seta("e_p13_p14a", "p13", "p14a")
y += H + GAP
no("p14b", XM, y, WM, H, b("P14b · Subclusterizações restantes", "Tcm, Tact e Temra → anotacaoFinal_v2"),
   "anotacao")
seta("e_p14a_p14b", "p14a", "p14b")
y += H + GAP
no("obj2", XM + 20, y, WM - 40, 80, b("reseq_cd4_final_v2.h5ad", "30.933 CD4 · 20 populações em 7 famílias"),
   "objeto")
seta("e_p14b_obj2", "p14b", "obj2")
y += 80 + GAP
no("d4", XM + (WM - 280) / 2, y, 280, HD + 8, "102 células com<br>perfil γδ T / NK?", "decisao")
no("d4_nao", XR, y + (HD + 8 - 50) / 2, WR, 50, "manter como contaminante", "rejeitado")
seta("e_obj2_d4", "obj2", "d4")
seta("e_d4_nao", "d4", "d4_nao", "não escolhido", tracejada=True, saida=(1, 0.5), entrada=(0, 0.5))
y_d4_fim = y + HD + 8
y = y_d4_fim + 24
faixa(y0, y, "Só CD4: limpeza e anotação (P09–P14b)", "#ffffff")

# ── faixa 5: análises ────────────────────────────────────────────────────────
y0 = y + 16
y = y0 + 70
analises = [
    ("p15", b("P15 · Composição", "CLR por biblioteca; lm pareado", "~ estímulo + paciente + %MT")),
    ("p16", b("P16 · CD45RA/RO imputados", "referência CITE-seq do Azimuth", "(228 proteínas), Seurat 5")),
    ("p18", b("P18 · Comunicação", "CellChat v2 · 9 grupos", "Treg × T efetora, NS × ML")),
    ("p19", b("P19 · Trajetória", "DPT + PAGA", "raiz nas Tnaive")),
    ("p17", b("P17 · GSEA por população", "Reactome · KEGG · Hallmark", "ranking completo; Jaccard 5 %")),
    ("p20", b("P20 · GSEA InnateDB", "lista curada + PID, BioCarta,", "WikiPathways; usa P17 e P14a")),
    ("p14de", b("P14a · Expressão diferencial", "ML × NS: Wilcoxon e vulcão;", "consistência por paciente")),
]
NA = len(analises)
XA0, WA, GA = 64, 214, 34
HA = 86
for i, (cid, rot) in enumerate(analises):
    no(cid, XA0 + i * (WA + GA), y, WA, HA, rot, "analise")
    if cid != "p20":
        seta(f"e_d4_{cid}", "d4", cid, saida=(0.5, 1), entrada=(0.5, 0))
seta("e_d4_p20", "d4", "p20", saida=(0.5, 1), entrada=(0.5, 0))
no("d4_sim", XM + WM / 2 + 10, y_d4_fim + 6, 220, 22, "somadas à Temra (Th1)", "texto",
   "fontSize=10.5;fontColor=#37474f;fontStyle=2;")
seta("e_p17_p20", "p17", "p20", saida=(1, 0.5), entrada=(0, 0.5))
seta("e_de_p20", "p14de", "p20", saida=(0, 0.5), entrada=(1, 0.5))
y += HA + 30
faixa(y0, y, "Análises (P14a–P20)", "#f7f9fb")

# ── faixa 6: achados ─────────────────────────────────────────────────────────
y0 = y + 16
y = y0 + 30
achados = {
    "p15": "Tact ↑ com o estímulo em 7/7 pacientes (FDR 0,014); Tcm (Th17) ↓ 7/7. Grupos clínicos: nada passa "
           "no BH.",
    "p16": "Temra (Th1) = CD4 CTL (RA⁺ CD27⁻ CD28⁻ CD57⁺); Tcm, Tact e Treg RO⁺; Tnaive mapeia mal na "
           "referência.",
    "p18": "eTreg é o maior emissor. Treg → Teff: galectina-9, MHC-II. Teff → Treg: CCL5 → CCR4; LTA → TNFR2 "
           "só em ML.",
    "p19": "Pontas robustas: Tnaive SOX4⁺ no início; eTreg e Temra no fim. Caminho mais forte Tcm → Tem → "
           "Temra; meio instável.",
    "p17": "Treg ↑ interferon e MHC-II; Teff ↑ ribossomo e tradução. Tact concentra IL-2/STAT5, TNF e IFN-γ.",
    "p20": "ML: interferon tipo II (não tipo I). Genes do InnateDB ↑ no ML (OR 4,4). Nada novo em Treg × Teff.",
    "p14de": "ML induz IFN-γ/STAT1 e IL-2/STAT5 em todas as populações (7/7) e reduz quiescência. MB34 sem "
             "resposta; queda de genes longos é técnica.",
}
HN = 104
for i, (cid, _) in enumerate(analises):
    no(f"a_{cid}", XA0 + i * (WA + GA), y, WA, HN, achados[cid], "achado")
    seta(f"e_{cid}_a", cid, f"a_{cid}")
y += HN + 50
no("saida", XM, y, WM, 70, b("Síntese: resultsReseq/README_achados.md",
                             "figuras em resultsReseq/figures/ · tabelas em resultsReseq/tables/"), "saida")
for cid, _ in analises:
    seta(f"e_a_{cid}_s", f"a_{cid}", "saida", saida=(0.5, 1), entrada=(0.5, 0))
y += 70 + 30
faixa(y0, y, "Achados", "#ffffff")

# ── ramo paralelo: avaliação do ressequenciamento ───────────────────────────
ramo = [
    ("c01", b("C01 · Web summaries e métricas", "do Cell Ranger")),
    ("c02", b("C02 · Corrida antiga × nova", "célula a célula")),
    ("c03", b("C03 · Rarefação e citocinas", "molecule_info, suporte de reads")),
    ("a01", b("A01 · Réplica do pré-processamento", "original")),
    ("a02", b("A02 · Falta pré-processamento?", "")),
    ("a03", b("A03 · Doublets explicam a baixa", "recuperação? (Scrublet)")),
    ("a04", b("A04 · Processamento e integração", "original e duas correções (V3)")),
    ("a05", b("A05 · Avaliação da clusterização", "")),
    ("a06", b("A06 · Outros detectores de doublets", "Solo e cxds")),
]
YC = 350
no("ramo", XL - 10, YC - 4, WL + 20, 46 + len(ramo) * 62 + 112,
   "Ramo paralelo · avaliação do ressequenciamento", "container")
yy = YC + 34
ant = None
for cid, rot in ramo:
    no(cid, XL, yy, WL, 48, rot, "paralelo")
    if ant:
        seta(f"e_{ant}_{cid}", ant, cid, tracejada=True)
    ant = cid
    yy += 62
no("ramo_ach", XL, yy, WL, 92,
   "Bibliotecas saturadas (89–99,5 %); ganho de +4 % a +48 % de UMIs por célula. Mais sequenciamento não "
   "recupera citocinas. Doublets não explicam a baixa recuperação. Linha de base: V3.", "achado")
seta("e_a06_ach", "a06", "ramo_ach", tracejada=True)
seta("e_cr_ramo", "cr", "ramo", tracejada=True, saida=(0, 0.5), entrada=(0.88, 0))

# ── faixas (atrás de tudo) ────────────────────────────────────────────────────
fundo = []
for i, (y0, y1, rot, cor) in enumerate(faixas):
    fundo.append(f'<mxCell id="faixa{i}" value="" style="{ESTILO["faixa"]}fillColor={cor};" vertex="1" parent="1">'
                 f'<mxGeometry x="{X0}" y="{y0}" width="{LARG}" height="{y1 - y0}" as="geometry"/></mxCell>')
    fundo.append(f'<mxCell id="faixa{i}_rot" value="{escape(rot)}" style="{ESTILO["faixa_rot"]}" vertex="1" '
                 f'parent="1"><mxGeometry x="{X0}" y="{y0}" width="34" height="{y1 - y0}" as="geometry"/></mxCell>')

ALT = max(f[1] for f in faixas) + 20
xml = ('<mxfile host="app.diagrams.net" type="device">'
       f'<diagram id="pipeline-reseq" name="Pipeline Reseq">'
       f'<mxGraphModel dx="1800" dy="{ALT}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       f'fold="1" page="1" pageScale="1" pageWidth="1800" pageHeight="{ALT}" math="0" shadow="0">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(fundo) + "".join(celulas) +
       "</root></mxGraphModel></diagram></mxfile>")

OUT_DIR.mkdir(parents=True, exist_ok=True)
alvo, k = OUT_DIR / "pipeline_reseq.drawio", 2
while alvo.exists():
    alvo, k = OUT_DIR / f"pipeline_reseq_v{k}.drawio", k + 1
alvo.write_text(xml, encoding="utf-8")
print(alvo)
print(f"{sum('vertex=' in c for c in celulas) + len(fundo)} blocos, {sum('edge=' in c for c in celulas)} setas")
