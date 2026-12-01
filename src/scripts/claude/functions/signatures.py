"""
Assinaturas de células T CD4⁺, com proveniência declarada por marcador.

Duas famílias de anotação convivem aqui, por decisão do projeto:

* ``LITERATURE_CD4`` — esquema **convencional** da literatura de CD4⁺:
  eixo de diferenciação/memória (Naive, TCM, TEM, TEMRA) × polarização
  funcional (TH1, TH2, TH17, TH9, TFH, Treg, CD4-CTL) + estados
  (proliferação, resposta a interferon). É a linguagem em que a maior parte
  da imunologia de hanseníase está escrita, e serve de ponte com a literatura.

* ``MODULAR`` — esquema **modular** do consenso de nomenclatura de células T
  (Masopust et al., Nat Rev Immunol, nov/2025). Em vez de forçar cada célula a
  um subtipo, descreve propriedades independentes: linhagem, função,
  diferenciação, migração e contexto antigênico.

Proveniência de cada marcador (campo ``origem``):

===============  ============================================================
``consenso``     marcador canônico, amplamente aceito para aquele subtipo
``proxy``        substituto de um alvo proteico não medido diretamente
                 (ex.: ``TCF7`` para a proteína TCF1, ``SELL`` para CD62L)
``adicionado``   presente na definição original do usuário, mas não canônico
                 para aquele subtipo
``problematico`` real, porém de detecção muito baixa ou pouco específico em
                 scRNA-seq — usável como evidência de cluster, não por célula
``nao_resolvivel`` impossível de medir nesta tecnologia (isoformas, proteína)
===============  ============================================================

A coluna de proveniência não é decoração: ela é o que permite responder à
pergunta "esta anotação está sustentada por evidência de consenso ou por
marcador adicionado?" para cada rótulo, que é o que a seção 14 do briefing pede.

**Sobre a fonte primária.** O artigo do consenso está atrás de paywall e não
pôde ser lido diretamente. Foi possível verificar de forma independente: os
módulos (linhagem, função, migração, estado de diferenciação, contexto
antigênico), os códigos de estado N/A/M/X/G e o descritor de migração D com
subscrito R. Os demais códigos vêm da transcrição feita pelo usuário em
``classificaModular_updated.ipynb`` e estão marcados como tal. A atribuição
``consenso``/``proxy``/``problematico`` de cada gene é **avaliação imunológica
deste pipeline**, não citação do artigo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Tradução proteína → gene
# ─────────────────────────────────────────────────────────────────────────────

#: Nomes de proteína/CD usados nas definições originais e seus símbolos de gene.
#: `memory_subsets_consensus` (classificaModular_updated célula 092) usava 10 de
#: 18 marcadores nesta forma, e todos eram descartados silenciosamente pelo
#: filtro `if g in adata.var_names`.
PROTEIN_TO_GENE = {
    "CD62L": "SELL",
    "CD127": "IL7R",
    "CD95": "FAS",
    "CD103": "ITGAE",
    "CD49a": "ITGA1",
    "CD57": "B3GAT1",
    "TCF1": "TCF7",
    "PSGL1": "SELPLG",
    "CRTh2": "PTGDR2",
    "PD-1": "PDCD1",
    "GITR": "TNFRSF18",
    "T-bet": "TBX21",
    "RORgt": "RORC",
    "PU.1": "SPI1",
    "Helios": "IKZF2",
    "neuropilin-1": "NRP1",
    "PPARg": "PPARG",
}

#: Alvos que **não existem** como gene distinto: são isoformas de splicing de
#: PTPRC. Um ensaio 3' de 10x sequencia a extremidade 3′ do transcrito e não
#: distingue as isoformas — nem com o gene PTPRC presente no objeto.
#: Toda definição de naive/memória que dependa deles é não avaliável aqui.
NON_RESOLVABLE = {
    "CD45RA": "isoforma de PTPRC — não distinguível em scRNA-seq 3'",
    "CD45RO": "isoforma de PTPRC — não distinguível em scRNA-seq 3'",
}


def translate_markers(markers) -> tuple[list[str], dict]:
    """Converte nomes de proteína para símbolo de gene e separa os não resolvíveis.

    Devolve ``(genes, relatorio)`` onde ``relatorio`` mapeia o nome original
    para o que aconteceu com ele.
    """
    genes, rel = [], {}
    for m in markers:
        if m in NON_RESOLVABLE:
            rel[m] = f"descartado: {NON_RESOLVABLE[m]}"
        elif m in PROTEIN_TO_GENE:
            g = PROTEIN_TO_GENE[m]
            genes.append(g)
            rel[m] = f"traduzido para {g}"
        else:
            genes.append(m)
            rel[m] = "usado como está"
    return genes, rel


# ─────────────────────────────────────────────────────────────────────────────
# Proveniência por marcador
# ─────────────────────────────────────────────────────────────────────────────

#: (assinatura, gene) → origem. Só entradas que não são ``consenso`` precisam
#: aparecer; o resto assume consenso.
MARKER_PROVENANCE = {
    # TNF em TH1: produzido por praticamente toda célula T ativada
    ("TH1", "TNF"): ("adicionado", "TNF é citocina de ativação geral, não "
                                   "específica de TH1; infla o score em qualquer "
                                   "célula estimulada"),
    ("TH2", "IL4"): ("problematico", "detectado em 79 células (0,2%)"),
    ("TH2", "IL13"): ("problematico", "detectado em 55 células (0,2%)"),
    ("TH2", "PTGDR2"): ("problematico", "detectado em 31 células (0,1%) — "
                                        "CRTh2 é marcador de superfície de "
                                        "expressão transcricional baixa"),
    ("TH9", "IL9"): ("problematico", "detectado em 114 células (0,3%)"),
    ("TH9", "SPI1"): ("adicionado", "PU.1 é fator de TH9, mas também é fator "
                                    "mieloide dominante; alto risco de marcar "
                                    "contaminação em vez de TH9"),
    ("TH9", "IRF4"): ("adicionado", "IRF4 é induzido por ativação em qualquer "
                                    "T CD4, não específico de TH9"),
    ("TH9", "BATF"): ("adicionado", "BATF é compartilhado por TH17, TFH e TH9"),
    ("TH9", "CCR4"): ("adicionado", "compartilhado com TH2"),
    ("TH17", "IL17A"): ("problematico", "detectado em 71 células (0,2%)"),
    ("TH17", "IL17F"): ("problematico", "detectado em 228 células (0,7%)"),
    ("TH17", "CCR3"): ("adicionado", "CCR3 é marcador de eosinófilo/TH2, não "
                                     "negativo canônico de TH17"),
    ("CD4_CTL", "EOMES"): ("adicionado", "EOMES é mais associado a CD8 e NK; "
                                         "em CD4 CTL humano o achado é variável"),
    ("TFH", "IL21"): ("problematico", "detectado em 67 células (0,2%)"),
    ("TFH", "TOX2"): ("consenso", ""),
    ("GC_TFH", "*"): ("nao_inferivel", "centro germinativo é uma localização "
                                       "anatômica em tecido linfoide; a amostra "
                                       "é PBMC. GC-TFH não pode existir aqui por "
                                       "definição de compartimento"),
    ("MZ_TFH", "*"): ("nao_inferivel", "zona marginal é localização anatômica; "
                                       "não inferível de PBMC"),
    ("TFHM", "CXCR4"): ("adicionado", "CXCR4 é expresso amplamente em linfócitos"),
    ("tTreg", "IKZF2"): ("proxy", "Helios é usado como proxy de origem tímica, "
                                  "mas é também induzido por ativação em pTreg — "
                                  "a distinção tTreg/pTreg NÃO é determinável "
                                  "por transcriptoma"),
    ("tTreg", "NRP1"): ("proxy", "neuropilina-1 discrimina tTreg em camundongo; "
                                 "em humano o marcador não é confiável"),
    ("pTreg", "IKZF2"): ("proxy", "mesma limitação de tTreg, em sentido inverso"),
    ("pTreg", "NRP1"): ("proxy", "idem"),
    ("eTreg", "IL10"): ("problematico", "detectado em 47 células (0,1%)"),
    ("eTreg", "TGFB1"): ("adicionado", "TGFB1 é expresso ubiquamente"),
    ("TFR", "IL10"): ("problematico", "detectado em 47 células (0,1%)"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Esquema 1 — anotação convencional da literatura CD4⁺
# ─────────────────────────────────────────────────────────────────────────────

#: Eixo de diferenciação/memória.
#:
#: ATENÇÃO: a definição clássica de flow (CD45RA vs CD45RO) **não é aplicável**
#: aqui. O eixo é reconstruído com CCR7/SELL/LEF1/TCF7 (acesso a órgão linfoide
#: secundário) e marcadores de efetor, que é o que scRNA-seq mede de fato.
#: **Naive e TCM foram deliberadamente colapsados.**
#:
#: Na literatura, o que separa naive de memória central é CD45RA⁺ vs CD45RO⁺ —
#: e R03 estabeleceu que essas isoformas de PTPRC não são mensuráveis em
#: scRNA-seq 3'. Todo o resto (CCR7, SELL, LEF1, TCF7, IL7R) as duas populações
#: compartilham. Uma primeira versão deste dicionário tentou separá-las mesmo
#: assim, e produziu scores praticamente idênticos (margem de 0,06 a 0,14 entre
#: os dois níveis) — ou seja, repetiu em código o erro que a auditoria apontou
#: nas definições originais.
#:
#: Declarar a fusão é mais honesto do que produzir um rótulo que o dado não
#: sustenta. `Tn_Tcm` é a nomenclatura usual em scRNA-seq para essa população.
LITERATURE_MEMORY = {
    "Tn_Tcm": {                  # naive + memória central, não separáveis aqui
        "high": ["CCR7", "SELL", "LEF1", "TCF7", "IL7R", "MAL", "NOSIP"],
        "low": ["GZMB", "GZMA", "NKG7", "CCL5", "KLRG1", "CX3CR1"],
    },
    "Tem": {                     # memória efetora
        "high": ["CCL5", "GZMA", "KLRB1", "S100A4", "ANXA1", "AQP3"],
        "low": ["CCR7", "SELL", "LEF1", "MAL"],
    },
    "Temra_eff": {               # efetora terminalmente diferenciada
        "high": ["GZMB", "GNLY", "NKG7", "PRF1", "CX3CR1", "KLRG1", "FGFBP2"],
        "low": ["CCR7", "SELL", "IL7R", "CD27", "TCF7"],
    },
}

#: Polarização funcional — o eixo clássico TH.
LITERATURE_POLARIZATION = {
    "TH1": {
        "high": ["TBX21", "IFNG", "CXCR3", "IL12RB2", "STAT4"],
        "low": ["CCR4", "CCR6", "CXCR5", "GATA3"],
    },
    "TH2": {
        "high": ["GATA3", "CCR4", "IL4", "IL5", "IL13", "PTGDR2", "STAT6"],
        "low": ["CXCR3", "CCR6", "TBX21"],
    },
    "TH17": {
        "high": ["RORC", "CCR6", "IL23R", "KLRB1", "IL17A", "IL17F", "CCR4"],
        "low": ["CXCR3", "TBX21", "GATA3"],
    },
    "TH9": {
        "high": ["IL9", "PPARG", "CCR8"],
        "low": ["CXCR3", "CCR6", "CXCR5"],
    },
    "TFH": {
        "high": ["CXCR5", "BCL6", "PDCD1", "ICOS", "IL21", "TOX2", "CD200"],
        "low": ["CCR7", "IL2RA"],
    },
    "Treg": {
        "high": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18", "IKZF2", "TNFRSF4"],
        "low": ["IL7R"],       # CD127-low é o critério clássico de Treg humano
    },
    "CD4_CTL": {
        "high": ["GZMB", "GNLY", "PRF1", "NKG7", "GZMH", "KLRG1", "CX3CR1"],
        "low": ["CCR7", "CD27", "SELL"],
    },
}

#: Estados transversais — não são subtipos, e por isso ficam separados.
LITERATURE_STATES = {
    "Proliferating": {"high": ["MKI67", "TOP2A", "STMN1", "TUBB", "TYMS"], "low": []},
    "IFN_response": {"high": ["ISG15", "IFI6", "MX1", "IFIT3", "OAS1", "STAT1"], "low": []},
    "Activated": {"high": ["CD69", "IL2RA", "TNFRSF9", "NR4A1", "EGR1", "JUN", "FOS"], "low": []},
    "Stressed": {"high": ["HSPA1A", "HSPA1B", "DNAJB1", "HSPH1"], "low": []},
}


# ─────────────────────────────────────────────────────────────────────────────
# Esquema 2 — módulos do consenso
# ─────────────────────────────────────────────────────────────────────────────

#: Cada módulo é avaliado **independentemente**. Uma célula recebe um valor por
#: módulo, nunca um rótulo único — é isso que distingue o esquema modular do
#: convencional (seção 17 do briefing).
MODULES = {
    # ── linhagem ────────────────────────────────────────────────────────────
    "lineage": {
        "descricao": "linhagem: convencional (Tconv) vs regulatória (Treg)",
        "verificado_no_artigo": True,
        "niveis": {
            "Treg": {"high": ["FOXP3", "IL2RA", "CTLA4", "TNFRSF18", "TNFRSF4"],
                     "low": ["IL7R"]},
            "Tconv": {"high": ["IL7R"], "low": ["FOXP3", "CTLA4"]},
        },
    },
    # ── estado de diferenciação: N / A / M / X / G ──────────────────────────
    "differentiation": {
        "descricao": "estado de diferenciação — códigos N/A/M/X/G do consenso",
        "verificado_no_artigo": True,
        "niveis": {
            "N": {"high": ["CCR7", "SELL", "LEF1", "TCF7", "MAL", "NOSIP"],
                  "low": ["CCL5", "GZMA", "NKG7", "CD69"]},
            "A": {"high": ["CD69", "TNFRSF9", "NR4A1", "IL2RA", "EGR1", "MKI67"],
                  "low": []},
            "M": {"high": ["CCL5", "S100A4", "ANXA1", "KLRB1", "IL7R"],
                  "low": ["LEF1", "MAL"]},
            "X": {"high": ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "CTLA4", "ENTPD1"],
                  "low": ["TCF7", "IL7R"]},
            "G": {"high": ["EGR2", "EGR3", "CBLB", "ITCH", "NR4A2"], "low": ["IL2"]},
        },
    },
    # ── migração: S (acesso a órgão linfoide) vs D (disseminada) ────────────
    "migration": {
        "descricao": "migração — S: acessa órgão linfoide secundário (CCR7⁺/CD62L⁺); "
                     "D: disseminada. Subscrito R (residente) NÃO é inferível de PBMC",
        "verificado_no_artigo": True,   # códigos D e D_R verificados
        "niveis": {
            "S": {"high": ["CCR7", "SELL"], "low": ["CX3CR1", "S100A4"]},
            "D": {"high": ["S100A4", "ANXA1", "CX3CR1", "ITGB1"], "low": ["CCR7", "SELL"]},
        },
    },
    # ── função ──────────────────────────────────────────────────────────────
    "function": {
        "descricao": "programa funcional efetor — não exclusivo entre si",
        "verificado_no_artigo": True,
        "niveis": {
            "TH1_like": {"high": ["TBX21", "IFNG", "CXCR3", "IL12RB2"], "low": []},
            "TH2_like": {"high": ["GATA3", "CCR4", "IL4", "IL5", "IL13"], "low": []},
            "TH17_like": {"high": ["RORC", "CCR6", "IL23R", "KLRB1", "IL17A", "IL17F"],
                          "low": []},
            "TFH_like": {"high": ["CXCR5", "BCL6", "PDCD1", "IL21", "TOX2"], "low": []},
            "regulatory": {"high": ["FOXP3", "IL2RA", "CTLA4", "IKZF2"], "low": []},
            "cytotoxic": {"high": ["GZMB", "GNLY", "PRF1", "NKG7", "GZMH"], "low": []},
        },
    },
}

#: Módulos que o consenso define mas que **este dado não pode informar**.
#: Declará-los explicitamente é exigência da seção 18 do briefing.
MODULES_NOT_DETERMINABLE = {
    "antigen_context": (
        "contexto antigênico (+ antígeno persiste / 0 antígeno eliminado) exige "
        "conhecer a cinética do antígeno in vivo. Não é inferível de um "
        "transcriptoma de PBMC em um único ponto no tempo."
    ),
    "tissue_residence": (
        "subscrito R (residência tecidual) exige amostra de tecido. Estas são "
        "PBMCs — por definição de compartimento, todas as células são de sangue "
        "(subscrito B), e nenhuma pode ser classificada como residente."
    ),
    "ontogeny_tTreg_pTreg": (
        "origem tímica vs periférica de Treg. IKZF2 (Helios) e NRP1 são proxies "
        "com desempenho ruim em humano, e IKZF2 também é induzido por ativação. "
        "A distinção não é determinável por transcriptoma."
    ),
    "germinal_center_position": (
        "GC-TFH e MZ-TFH são definidos por posição anatômica em tecido linfoide "
        "secundário. Em PBMC só existem TFH circulantes (cTFH)."
    ),
    "clonality": (
        "expansão clonal exigiria TCR-seq, que não foi feito."
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────────────────────────────────────────

def signature_coverage(signatures: dict, var_names, *, translate: bool = True) -> pd.DataFrame:
    """Cobertura de cada assinatura no objeto, com proveniência dos marcadores."""
    V = set(var_names)
    rows = []
    for nome, d in signatures.items():
        hi_raw = list(d.get("high", []) or [])
        lo_raw = list(d.get("low", []) or [])
        hi, _ = translate_markers(hi_raw) if translate else (hi_raw, {})
        lo, _ = translate_markers(lo_raw) if translate else (lo_raw, {})

        hi_pres = [g for g in hi if g in V]
        lo_pres = [g for g in lo if g in V]

        origens = []
        for g in hi_pres:
            o = MARKER_PROVENANCE.get((nome, g), ("consenso", ""))[0]
            origens.append(o)

        rows.append({
            "assinatura": nome,
            "n_high": len(hi_raw),
            "n_high_presentes": len(hi_pres),
            "n_low_presentes": len(lo_pres),
            "high_presentes": ", ".join(hi_pres),
            "high_ausentes": ", ".join([g for g in hi if g not in V]),
            "nao_resolviveis": ", ".join([m for m in hi_raw + lo_raw
                                          if m in NON_RESOLVABLE]),
            "n_consenso": sum(1 for o in origens if o == "consenso"),
            "n_adicionado": sum(1 for o in origens if o == "adicionado"),
            "n_problematico": sum(1 for o in origens if o == "problematico"),
            "n_proxy": sum(1 for o in origens if o == "proxy"),
        })
    df = pd.DataFrame(rows)
    df["frac_consenso"] = df["n_consenso"] / df["n_high_presentes"].replace(0, np.nan)
    return df


def build_broad_signatures(cd4_signatures: dict, var_names) -> dict:
    """Versão **corrigida** do `broad_signatures` de classificaModular_updated.

    O original fazia::

        for j in cd4_signatures[i]      # itera as CHAVES "high"/"low"
        if j in adata.var_names         # "high" e "low" não são genes → tudo cai

    e produzia cinco listas vazias. A correção itera os genes dentro de cada
    categoria.
    """
    V = set(var_names)

    def coletar(nomes):
        out = []
        for nome in nomes:
            d = cd4_signatures.get(nome, {})
            for categoria in ("high",):          # só marcadores positivos
                for g in d.get(categoria, []) or []:
                    if g in V and g not in out:
                        out.append(g)
        return out

    return {
        "TH": coletar([k for k in cd4_signatures if k.startswith("TH")]),
        "Treg": coletar([k for k in cd4_signatures if k.endswith("Treg")]),
        "TFH": coletar([k for k in ["TFH", "GC_TFH", "MZ_TFH", "TFHM"]
                        if k in cd4_signatures]),
        "TFR": coletar(["TFR"]) if "TFR" in cd4_signatures else [],
        "CD4_CTL": coletar(["CD4_CTL"]) if "CD4_CTL" in cd4_signatures else [],
    }


def score_signatures(adata, signatures: dict, *, layer="log", key_prefix="sig_",
                     ctrl_size=50, random_state=42, penalize_low=True,
                     min_genes=1, verbose=True) -> pd.DataFrame:
    """Score = f(high) − f(low) via ``sc.tl.score_genes``, com relatório.

    Diferente da versão original, **nunca pula uma assinatura em silêncio**: se
    não houver genes suficientes, a assinatura entra no relatório com
    ``status='nao_avaliavel'`` e a coluna não é criada. Assinatura ausente sem
    aviso foi exatamente o modo de falha do `broad_signatures`.
    """
    import scanpy as sc

    V = set(adata.var_names)
    rel = []
    for nome, d in signatures.items():
        hi_raw = list(d.get("high", []) or [])
        lo_raw = list(d.get("low", []) or [])
        hi, _ = translate_markers(hi_raw)
        lo, _ = translate_markers(lo_raw)
        hi = [g for g in hi if g in V]
        lo = [g for g in lo if g in V] if penalize_low else []

        col = f"{key_prefix}{nome}"
        if len(hi) < min_genes:
            rel.append({"assinatura": nome, "coluna": None, "n_high": 0,
                        "n_low": len(lo), "status": "nao_avaliavel",
                        "motivo": f"nenhum gene 'high' presente de {hi_raw}"})
            if verbose:
                print(f"  [{nome}] NÃO AVALIÁVEL — 0 genes 'high' presentes")
            continue

        tmp = f"__{col}_h"
        sc.tl.score_genes(adata, hi, score_name=tmp, layer=layer,
                          ctrl_size=ctrl_size, random_state=random_state,
                          use_raw=False)
        score = adata.obs[tmp].to_numpy(dtype=float)
        del adata.obs[tmp]

        if lo:
            tmp2 = f"__{col}_l"
            sc.tl.score_genes(adata, lo, score_name=tmp2, layer=layer,
                              ctrl_size=ctrl_size, random_state=random_state,
                              use_raw=False)
            score = score - adata.obs[tmp2].to_numpy(dtype=float)
            del adata.obs[tmp2]

        adata.obs[col] = score
        rel.append({"assinatura": nome, "coluna": col, "n_high": len(hi),
                    "n_low": len(lo), "status": "ok",
                    "motivo": f"{len(hi)}/{len(hi_raw)} high, {len(lo)}/{len(lo_raw)} low"})
        if verbose:
            print(f"  [{nome}] ok — {len(hi)} high, {len(lo)} low → obs['{col}']")

    return pd.DataFrame(rel)


def cluster_positivity(adata, genes, *, cluster_key: str, layer="counts") -> pd.DataFrame:
    """Fração de células positivas por cluster, para genes de baixa detecção.

    É o uso legítimo das citocinas recuperadas em R01: com 31–228 células
    positivas em 34.660, um score por célula é ruído, mas a **fração de
    positivos por cluster** é informativa e comparável entre clusters.
    """
    import scipy.sparse as sp

    genes = [g for g in genes if g in adata.var_names]
    if not genes:
        return pd.DataFrame()

    idx = [adata.var_names.get_loc(g) for g in genes]
    M = adata.layers[layer][:, idx]
    M = M.toarray() if sp.issparse(M) else np.asarray(M)
    pos = pd.DataFrame(M > 0, columns=genes, index=adata.obs_names)
    pos["_c"] = adata.obs[cluster_key].astype(str).values

    frac = pos.groupby("_c", observed=True)[genes].mean()
    n = pos.groupby("_c", observed=True).size().rename("n_celulas")
    out = frac.join(n)
    out.index.name = cluster_key
    return out
