# Achados da 2ª rodada (só CD4): da anotação às vias

Situação em 18/11/2026. Cobre os passos `src/Reseq/raw/P09` a `P19`. O pré-processamento (P01–P08) e
a 1ª rodada estão em [`src/Reseq/README.md`](../src/Reseq/README.md).

## Resumo

1. **30.933 células T CD4 de boa qualidade**, de 14 bibliotecas (7 pacientes × não estimulado NS /
   estimulado com *M. leprae* ML). A anotação final (`anotacaoFinal_v2`) tem **20 populações em 7
   famílias**: Tnaive, transição Tnaive/Tcm, Tcm, Tem, Temra, Tact e Treg.
2. **As populações se sustentam por três vias independentes:** marcadores canônicos, o atlas de
   Yasumizu et al. 2024 (NMF) e, para o eixo naive → efetora, a proteína imputada de uma referência
   CITE-seq. A exceção são as Tnaive no CITE-seq (ver 3).
3. **O efeito mais firme do estímulo é a expansão das CD4 ativadas (Tact):** sobem em 7 de 7
   pacientes (mediana 0,6 % → 4,9 %; FDR 0,014). As Tcm (Th17) caem em 7 de 7; a Treg como um todo não
   muda, e a eTreg tende a subir.
4. **Grupos clínicos: nada passa a correção.** A tendência repetida em todas as versões da anotação
   é que os **controles ativam mais** que os doentes no estímulo (mais Tact em ML), e os doentes têm
   mais Tnaive. É hipótese.
5. **Treg × T efetora:** a Treg tem mais interferon e MHC classe II; a T efetora, mais ribossomo,
   rRNA e tradução. O eixo IL-2/STAT5 na Treg depende da forma de ranquear os genes.
6. **Comunicação (CellChat):** a eTreg é o maior emissor da rede. Sinais específicos de Treg → Teff:
   galectina-9 (só eTreg) e MHC-II; de Teff → Treg: CCL5 → CCR4 (Tem/Temra recrutando eTreg) e
   linfotoxina (LTA) → TNFR2 (Tact → Treg), este só com estímulo. O IL-2 → IL2RA não é detectável.
7. **Trajetória (pseudotempo a partir das Tnaive):** as pontas são robustas (Tnaive SOX4⁺ no início;
   eTreg e Temra no fim; Treg naive → ativada → eTreg em ordem), e o caminho mais forte é
   Tcm → Tem → Temra. O meio da ordem (transição, Tact, Tcm) muda com as células usadas.
8. **Pontos frágeis:** um paciente (PB21) dá 41 % das células; os subtipos de Tact vêm quase todos
   de um controle (CTH97); 102 células com perfil γδ/NK foram somadas à Temra; o "Tcm (GZMK⁺)" não
   parece Tcm.

## Desenho e limites de inferência

| | |
| --- | --- |
| pacientes | 7: controle 3 (CTH92, CTH94, CTH97), PB 2 (PB20, PB21), MB 1 (MB34), NP 1 (HNP44) |
| bibliotecas | 14: NS e ML de cada paciente; 10x Genomics **3' v3** |
| células | 30.933 CD4; PB21 dá 12.766 (41 %); HNP44_NS só 95 |
| contrastes que admitem inferência | **ML × NS pareado** (7 pares); PB × controle (2 × 3) com ressalvas |
| contrastes descritivos | tudo que envolve MB ou NP (1 paciente cada); hanseníase (4) × controle (3) |

Toda composição usa a biblioteca como unidade, e todo contraste entre pacientes usa um ponto por
paciente. Os testes de vias e marcadores (FindAllMarkers, GSEA) usam a célula como unidade e,
por isso, **descrevem** as populações; não testam o estímulo nem os grupos clínicos.

## 1. As células (P09)

- Saíram **4.314 de 35.247 células (12 %)**, por cluster do P08: baixa qualidade (clusters 7, 10 e
  11; 3.897 células, com UMIs e genes muito abaixo dos demais) e contaminantes de outras linhagens
  (14, 15, 17 e 18; 417 células: B, monócito, progenitor CD34⁺, basófilo). A biblioteca mais
  afetada foi a CTH97_ML (39 % removidas, quase tudo baixa qualidade).
- **Nenhuma célula saiu pelo rótulo do Azimuth do Cell Ranger.** Ele chama 61 % das CD4 citotóxicas
  de "GZMB CD8 T cell", mas essas células expressam CD4 como as demais (42 % × 36 %) e quase não
  expressam CD8A/CD8B (4,8 %). A referência dele não tem CD4 citotóxica.
- HVG, ComBat, PCA, grafo e UMAP foram refeitos só nas CD4. A mistura entre bibliotecas ficou igual
  (iLISI 3,5) e a separação NS × ML dentro do paciente se manteve (0,32 × 0,34): a integração não
  apaga o estímulo.

## 2. A anotação (P09 → P14b)

A anotação foi construída em camadas. Cada subconjunto foi reprocessado ou subclusterizado à parte,
com a resolução do Leiden escolhida por uma regra fixada antes de olhar os nomes (estabilidade
entre 5 sementes), e o nome dado só quando os marcadores e o atlas concordavam.

| passo | o que fez |
| --- | --- |
| P09 | transferiu a `anotacao` da 1ª rodada (marcadores canônicos) para as CD4 limpas |
| P10 | Treg: 3 estados (naive, ativada, eTreg) pelo eixo naive → efetora; consenso de nomenclatura de Masopust et al. 2026 |
| P11 | naive (IFN⁺, emigrante tímica SOX4⁺) e memória (sufixos Th1/Th2/Th17/Tfh com atlas ≥ 25 % e marcadores) → `anotacaoSubset` |
| P14b | subclusterizou as três populações ainda misturadas (Tcm, ativadas, citotóxicas) → `anotacaoFinal_v2` |
| P15 em diante | as 102 células "contaminante (γδ T / NK)" passam a contar como Temra (Th1), por decisão do usuário |

### As 20 populações

"% ML" = fração de células de bibliotecas estimuladas (o total é 55 %). "Paciente dominante" só
aparece quando passa de 50 %.

| família | população | células | % ML | paciente dominante | marcadores e evidência |
| --- | --- | ---: | ---: | --- | --- |
| Tnaive | Tnaive | 10.170 | 57 | | CCR7, SELL, LEF1, TCF7, FHIT, BACH2; MYC targets e rRNA ↑ |
| | Tnaive (IFN⁺) | 1.597 | 63 | PB21 63 % | IFIT3, MX1, ISG15, RSAD2; 65 % TnaiveMX1 no atlas; IFN-α/γ ↑ |
| | Tnaive (SOX4⁺) | 49 | 35 | | SOX4, CR2, PECAM1 (CD31): emigrante tímica recente; 83 % TnaiveSOX4 no atlas |
| transição | shift Tnaive/Tcm | 2.574 | 51 | | entre naive e Tcm; ribossomo/tradução ↑ |
| Tcm | Tcm (Tfh) | 3.048 | 57 | | MAF, BCL6, CXCR5 baixo; atlas TcmTfh |
| | Tcm (Th1) | 2.227 | 47 | | CXCR3, CCL5, GZMK; atlas TemTh1pre |
| | Tcm (Th2) | 1.944 | 55 | | CCR4, GATA3; sem PTGDR2 nem IL4/5/13 (atlas TcmTh0) |
| | Tcm (Th17) | 1.709 | 33 | | RORC, CCR6, KLRB1, IL23R; 69 % TcmTh17 no atlas |
| | Tcm (Th0) | 1.533 | 71 | | veio do cluster "ativada" sem marca de ativação; IFN-α ↑ |
| | Tcm | 1.410 | 40 | | sem eixo de helper dominante; subcluster instável |
| | Tcm (GZMK⁺) | 53 | 36 | | GZMK com CCR7/TCF7 altos; **ver pontos frágeis** |
| Tem | Tem (GZMK⁺) | 105 | 48 | PB21 53 % | GZMK, EOMES, CXCR3; CD27⁺ CD28⁺ |
| Temra | Temra (Th1) | 1.215 | 51 | | GZMB, PRF1, GNLY, NKG7, CX3CR1, B3GAT1 (CD57); CD27⁻ CD28⁻; inclui as 102 γδ/NK |
| Tact | Tact | 551 | 92 | CTH97 52 % | IL2RA, TNFRSF4 (OX40), MIR155HG, CXCL10 |
| | Tact (IFNG⁺) | 539 | 96 | **CTH97 87 %** | IFNG, LTA, IL22, IL4I1 |
| | Tact (Th17) | 357 | 93 | PB21 72 % | TNFRSF18, CCL20, RGS16 |
| | Tact (HLA-DR⁺) | 119 | 94 | **CTH97 92 %** | HLA-DRA, HLA-DQ |
| Treg | eTreg (Eff) | 735 | 60 | PB21 52 % | FOXP3 86 %, ICOS, IRF4, CCR8, CD39, HLA-DR, TNFRSF9 |
| | Treg (Naive) | 569 | 56 | | CCR7, SELL, LEF1, SATB1; HLA-DR quase ausente |
| | Treg (Act) | 429 | 57 | PB21 53 % | intermediária; FOXP3 70 %, Helios 67 % (os menores) |

**Treg tímica × periférica não é separável no RNA.** O consenso de nomenclatura diz que não há
marcador humano estabelecido; pelos critérios de camundongo, aplicados por célula, Helios⁺ está em
72 % das eTreg, 63 % das naive e 49 % das ativadas. Há ainda 974 CD4 FOXP3⁺ Helios⁻ fora do cluster
Treg, 77 % em ML: é o FOXP3 transitório de T convencional ativada, que o RNA não separa de pTreg.

## 3. Validação por proteína imputada: CD45RA/RO (P16)

As isoformas CD45RA e CD45RO (éxons 4–6 do PTPRC) não podem ser medidas nestes dados: a química é
3', os reads ficam na ponta 3' do mRNA, e o Cell Ranger rodou sem BAM. Por isso as proteínas foram
**imputadas**: cada célula foi projetada na referência PBMC CITE-seq do Azimuth (Hao et al. 2021;
36.433 células com 228 proteínas medidas) e recebeu a média da proteína dos seus vizinhos. Isso
valida a anotação contra uma coorte externa; **não é medida de proteína nestas células.**

- **Temra (Th1) confirmada:** CD45RA 1,11, CD27 1,48, CD28 1,38, CD57 1,73, o perfil da CD4 CTL da
  referência (0,99 / 1,04 / 1,18 / 1,82). 64 % das células são TEMRA-like (RA⁺ RO⁻ CD27⁻ CD28⁻);
  nenhuma outra população passa de 2 %. O Azimuth chama 44 % delas de "CD8 TEM" e 30 % de "NK", o
  mesmo erro de rótulo do P09.
- **Tcm, Tact e Treg: 87–100 % RA⁻RO⁺**, como esperado para memória e ativação.
- **Tnaive mapeiam mal:** mapping score mediano de 0,23 em NS; 86 % caem em "CD4 TCM" da referência.
  O CD45RA imputado (0,88) fica entre o naive (1,37) e o TCM (0,50) da referência. A ordem relativa
  está certa (Tnaive > qualquer Tcm em RA), mas o valor sozinho não sustenta "RA⁺". A causa não foi
  identificada.

## 4. Composição: o que muda com o estímulo e com o grupo clínico (P12, P15)

Método do `forest_composicao` do projeto espacial: proporção por biblioteca → CLR com pseudocontagem
na escala de contagem → `lm(CLR ~ estímulo + paciente + %MT)` → BH entre os tipos. Grupo clínico:
um ponto por paciente (média do CLR de NS e ML).

**O filtro de prevalência foi relaxado.** A regra original (≥ 1 % em ≥ 3 bibliotecas de cada grupo)
excluía o Tact, que quase não existe sem estímulo. Como esse é justamente o efeito do estímulo, a
análise principal roda sem o filtro; a versão filtrada fica ao lado.

### Estímulo (ML × NS, 7 pares)

| | efeito (CLR) | pacientes ML > NS | FDR | mediana NS → ML |
| --- | ---: | ---: | ---: | --- |
| **Tact (família)** | +1,74 | 7/7 | **0,014** | 0,6 % → 4,9 % |
| Tact, Tact (Th17), Tact (IFNG⁺), cada | +0,7 a +1,7 | 6–7/7 | 0,08–0,24 | |
| Tact (HLA-DR⁺) | −0,60 | 1/4 | 0,24 | quase ausente em NS; 92 % de um paciente |
| Tcm (Th17) | −0,56 | 0/7 | 0,24 | 5,1 % → 3,0 % |
| eTreg (Eff) | +0,28 | 5/7 | 0,24 | 1,4 % → 2,2 % |
| Treg (família) | −0,09 | 5/7 | 0,50 | 5,3 % → 6,0 % |

- O estímulo expande as células ativadas; a queda da Tcm (Th17) é, ao menos em parte, Th17 que se
  ativa e passa para Tact (Th17).
- A Treg como um todo não muda; o que tende a subir é a eTreg.
- O mesmo padrão apareceu na 1ª rodada e na `anotacaoSubset` (P12), com rótulos diferentes.
- Ajustar pela profundidade apaga o efeito, porque a profundidade cai em ML junto com a ativação;
  por isso ela fica como sensibilidade, não como covariável.

### Grupos clínicos (descritivo)

Nada passa FDR; os p mais baixos ficam entre 0,05 e 0,10:

- **hanseníase (4) × controle (3):** Tact menor nos doentes (p 0,075) e Tnaive maior (p 0,09).
- **PB (2) × controle (3):** Tnaive e transição maiores no PB (p 0,06–0,12).
- **Hipótese que se repete:** em ML, os 3 controles têm mais CD4 ativada que qualquer um dos 4
  doentes. Os controles responderiam mais ao *M. leprae*. Com 3 × 4 pacientes, a separação completa
  dá no máximo p ≈ 0,06 num teste exato.

## 5. Vias (GSEA: Reactome, KEGG, Hallmark; P17)

Mesmo pipeline da 1ª rodada (`functions/gsea_vias.R`, cópia do `GSEA.rmd` do espacial): FindAllMarkers
com o ranking completo de genes, score `avg_log2FC × −log10(p)`, GSEA pré-ranqueado, filtro de
redundância e 5 vias marcadoras por cluster.

**Por família:**

- **Tact:** concentra as vias inflamatórias (58 Reactome e 18 Hallmark, quase todas ↑): IL2–STAT5,
  TNF-α/NF-κB, IFN-γ, IL6–JAK–STAT3, sinalização por interleucinas, apresentação cruzada.
- **Treg:** MHC classe II e interferon ↑; tradução e rRNA ↓.
- **Tnaive:** MYC targets e rRNA ↑; TNF-α e MHC II ↓.
- **Tcm, Tem, Temra:** quase só vias ↓ (rRNA, ribossomo, MYC targets): células diferenciadas, com
  pouca biossíntese.

**Por população:** os subtipos se confirmam pelas vias. Tnaive (IFN⁺) tem IFN-α/γ ↑; Tact (IFNG⁺),
fosforilação oxidativa e inflamação; Tact (Th17), inflamação e IL2–STAT5; Tact (HLA-DR⁺), IFN-γ;
eTreg, IFN-γ ↑ e MYC targets ↓.

**Treg × T efetora.** Teff ampla = transição + Tcm + Tem + Temra + Tact (a mesma da 1ª rodada).

| ranking | vias Reactome com p.adj ≤ 0,05 |
| --- | ---: |
| score do espacial (log2FC × −log10 p) | 17 |
| sinal(log2FC) × −log10 p | 41 |
| só log2FC | 129 |
| Teff estrita (Tact + Temra + Tem), score do espacial | 0 |

- **↑ Teff, robusto:** ribossomo, rRNA e tradução, com o mesmo sinal nos quatro rankings (KEGG
  Ribosome p.adj 0,007).
- **↑ Treg:** sinalização por interferon (p.adj 0,008) e MHC classe II (0,043); com os outros
  rankings, também TCR, IFN-α, G2M e E2F.
- **IL2–STAT5 na Treg** depende do ranking: p.adj 0,018 com sinal × −log10 p; o sinal inverte com
  só log2FC.
- **Teff estrita não dá nada.** Ela agora inclui Tact e Temra, que também têm interferon e
  tradução altos, e o contraste com a Treg se anula. Na 1ª rodada a estrita dava 30 vias.

## 6. Comunicação célula-célula (CellChat; P18)

CellChat v2, fluxo padrão (CellChatDB humano sem "Non-protein Signaling", média truncada,
`population.size = FALSE`, ≥ 10 células por grupo), em 9 grupos: as famílias com a Treg dividida em
Treg naive, Treg ativada e eTreg. T efetora = Tcm, Tem, Temra e Tact. Três objetos: todas as células,
só NS e só ML.

**Limites que mudam a leitura:**

- só há células T CD4, sem células apresentadoras: a comunicação real da Treg com APC (CTLA-4 →
  CD80/CD86, MHC-II de monócito e B) não está aqui;
- as células dos 7 pacientes são somadas (PB21 = 41 %); os p do CellChat são de permutação entre
  células, não entre pacientes;
- citocinas são mal capturadas em 3' (ver o ressequenciamento): **IL-2 → IL2RA não aparece**, nem em
  ML;
- as bibliotecas ML têm menos UMIs que as NS, o que baixa a detecção dos pares; a queda global da
  comunicação em ML pode ser técnica.

**A rede (todas as células):** 667 pares ligante-receptor em 22 vias. A **eTreg é o maior emissor**
(138 interações; força 2,06, junto com a Tact, 2,04); Temra e Tem são os maiores receptores. O fluxo é
dominado por vias genéricas de linfócito: MIF → CD74/CD44/CXCR4 (8,3 de ~14), CD99, CLEC2D → KLRB1
(CD161), ciclofilina A → BSG.

**Treg → T efetora (26 pares).** Os mais específicos:

- **galectina-9 (LGALS9) → CD45, CD44 e P4HB, só da eTreg**, para Tcm, Tem, Temra e Tact: eixo
  supressor conhecido da Treg efetora;
- **MHC-II (HLA-DR, -DP, -DQ) → CD4**, da eTreg e da Treg ativada: as Treg ativadas expressam MHC
  classe II, o que bate com o GSEA (P17);
- TGFB1 → TGFBR1/2, das três Treg para a Temra, mas também de todos os outros grupos: não é
  específico da Treg aqui;
- HLA-E → KLRK1 (NKG2D) e CD55 → ADGRE5 (CD97), para a Temra.

**T efetora → Treg (15 pares).** Os mais específicos:

- **CCL5 → CCR4**, da Tem e da Temra para a eTreg e a Treg ativada: a quimiocina efetora recruta as
  Treg CCR4⁺ (p máximo 0,12 em NS);
- **linfotoxina-α (LTA) → TNFR2 (TNFRSF1B) e HVEM (TNFRSF14)**, da Tact para as três Treg. O TNFR2 é
  o receptor que expande e ativa Treg;
- CCL20 → CCR6, da Tact para a eTreg.

**Estímulo (NS × ML, descritivo):** 747 pares em NS e 589 em ML.

- **Só em ML:** linfotoxina (LTA da Tact e da eTreg → TNFR2/HVEM) e um traço de CXCL.
- **Só em NS:** TGF-β, MHC-I, APP, colágeno, EPHA, TRAIL.
- MHC-II, galectina, SELPLG e CLEC caem em ML.

O LTA → TNFR2 é o sinal novo do estímulo com sentido biológico (Tact ativada sinalizando para
Treg). As perdas em ML devem ser lidas com a ressalva da profundidade.

## 7. Trajetória: pseudotempo a partir das Tnaive (P19)

Pseudotempo de difusão (DPT) no grafo do ComBat das CD4, com a raiz numa Tnaive escolhida pela regra
do DPT (a mais extrema, no sentido naive, do componente de difusão mais ligado ao escore naive), e
PAGA para a conectividade entre grupos. RNA velocity não é possível (sem BAM).

| | pseudotempo mediano |
| --- | --- |
| Tnaive (SOX4⁺) → Tnaive → Tnaive (IFN⁺) | 0,015 → 0,032 → 0,041 |
| Tcm (todas) | 0,064–0,108 |
| Tact | 0,084–0,137 |
| shift Tnaive/Tcm | 0,125 |
| Treg (Naive) → Treg (Act) → eTreg | 0,115 → 0,153 → 0,228 |
| Tem (GZMK⁺) | 0,178 |
| Temra (Th1) | **0,556** |

- **O que é robusto.** As pontas: as emigrantes tímicas (SOX4⁺) são as mais próximas da raiz, e
  eTreg e Temra são as mais distantes. A Treg segue a ordem naive → ativada → eTreg do P10. Com 10
  raízes alternativas, a ordem das populações se mantém (ρ mediano 0,998; mínimo 0,80).
- **O caminho efetor.** No PAGA, a ligação mais forte é Tcm → Tem → Temra. A Temra fica tão longe
  que comprime o resto da escala.
- **A Treg se liga à Tact**, não direto à Tnaive. Isso é esperado: no sangue, a Treg não vem da
  Tnaive convencional, e no estímulo Treg e Tact compartilham o programa de ativação.
- **O que não é robusto.** O meio da ordem. Só com as células NS, a correlação da ordem das
  populações cai para 0,66: a "shift Tnaive/Tcm" passa de 14º para 1º lugar e a Tcm (GZMK⁺) de 18º
  para 7º. No UMAP, a transição fica ao lado da Tact, não entre naive e Tcm; ela tem ribossomo e
  tradução altos (P17), o que pode ser em parte técnico.
- **Concordância com a proteína imputada (P16):** pseudotempo × CD45RO ρ = 0,38; × CD45RA ρ = −0,41.

## 8. Pontos frágeis e pendências

| ponto | por que importa | o que fazer |
| --- | --- | --- |
| PB21 dá 41 % das células (63 % das Tnaive IFN⁺, 72 % das Tact Th17) | populações e vias podem refletir um paciente | toda composição já usa a biblioteca como unidade; ler os subtipos dominados por um paciente como dele |
| Tact (IFNG⁺) e Tact (HLA-DR⁺): 87 % e 92 % de CTH97 | podem ser a resposta de um controle, não um tipo celular | não interpretar esses subtipos isoladamente; a família Tact é robusta (7/7) |
| 102 células "γδ T / NK" somadas à Temra (Th1) | no P14b elas tinham TRDC, TYROBP, FCER1G, KLRF1 e quase nenhum CD4/TRAC | rodar as análises de Temra com e sem essas células |
| Tcm (GZMK⁺), 53 células | CD45RA imputado alto, 96 % "dnT" no Azimuth: não parece Tcm | revisar o nome |
| Tnaive no CITE-seq | mapeamento ruim; RA imputado só intermediário | refazer com `counts_raw` e olhar o mapping score por biblioteca |
| populações < 120 células (SOX4⁺, Tcm GZMK⁺, Tem, Tact HLA-DR⁺) | ranking de genes ruidoso | vias desses grupos são frágeis |
| CD45RA/RO, CCR7 etc. sem proteína medida | toda a separação naive/memória/Temra vem do RNA | citometria (CD45RA, CD45RO, CCR7, CD27, CD57) se houver PBMC guardado |

## Onde estão os arquivos

| passo | código | figuras e tabelas |
| --- | --- | --- |
| P09–P12 | `src/Reseq/raw/P09_cd4_limpo.ipynb` … `P12_anotacaoSubset.ipynb` | `figures/`, `tables/` `P09`…`P12` |
| P14b | `src/Reseq/raw/P14b_subclusterizacoes_restantes.ipynb` | `figures/`, `tables/P14b_subclusterizacoes_restantes/` |
| P15 composição | `src/Reseq/raw/P15_composicao_v2.py` | `figures/P15_composicao_v2/` (principal: `forest_estimulo_sem_filtro_familia.png`) |
| P16 CD45 imputado | `src/Reseq/raw/P16_cd45_imputado.py`, `functions/azimuth_adt.R` | `figures/P16_cd45_imputado/` (principal: `heatmap_adt_imputado.png`) |
| P17 vias | `src/Reseq/raw/P17_gsea_vias.py`, `functions/gsea_vias.R` | `figures/P17_gsea_vias/<execução>/`; `tables/P17_gsea_vias/treg_vs_teff_sensibilidade.csv` |
| P18 CellChat | `src/Reseq/raw/P18_cellchat.py`, `functions/cellchat.R` | `figures/P18_cellchat/` (`todas_*`, `NS_*`, `ML_*`, `comp_*`); `tables/P18_cellchat/pares_Treg_para_Teff.csv`, `pares_Teff_para_Treg.csv` |
| P19 trajetória | `src/Reseq/raw/P19_trajetoria.py` | `figures/P19_trajetoria/`; pseudotempo por célula em `dataReseq/P19_trajetoria/pseudotempo.parquet` |

O objeto com a `anotacaoFinal_v2` fica no NVMe:
`/home/pedrovp/singleCellTaru_claude/reseq_raw/P14b_subclusterizacoes_restantes/reseq_cd4_final_v2.h5ad`
(`X` = lognorm das contagens SoupX; `layers["counts"]` = SoupX; UMAP do ComBat só nas CD4).
