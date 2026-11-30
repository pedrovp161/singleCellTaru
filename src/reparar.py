import json
import re
from pathlib import Path

arquivo_corrompido = Path(r"C:\Users\pcgamer\Documents\singleCellTaru\src\scripts\classificaModular_updated.ipynb")
arquivo_limpo = Path(r"C:\Users\pcgamer\Documents\singleCellTaru\src\scripts\classificaModular_recuperado.ipynb")

texto = arquivo_corrompido.read_text(encoding="utf-8", errors="ignore")

# Encontra o início de cada célula no JSON bruto
padrao_celula = re.compile(r'\{\s*"cell_type"\s*:\s*"(code|markdown|raw)"')
posicoes = [m.start() for m in padrao_celula.finditer(texto)]

decoder = json.JSONDecoder()
celulas_recuperadas = []

for pos in posicoes:
    try:
        # Tenta decodificar a célula normalmente
        celula, _ = decoder.raw_decode(texto, pos)
        if celula.get("cell_type") == "code":
            celula["outputs"] = []
            celula["execution_count"] = None
        celulas_recuperadas.append(celula)
    except json.JSONDecodeError:
        # Se a célula quebrou por causa de uma imagem corrompida no "outputs",
        # extrai apenas o bloco "source" dela
        trecho = texto[pos:pos + 200_000]
        match_tipo = re.search(r'"cell_type"\s*:\s*"(code|markdown|raw)"', trecho)
        match_source = re.search(r'"source"\s*:\s*(\[.*?\])\s*[,}]', trecho, re.DOTALL)
        
        if match_tipo and match_source:
            try:
                source_list = json.loads(match_source.group(1))
                nova_celula = {
                    "cell_type": match_tipo.group(1),
                    "metadata": {},
                    "source": source_list
                }
                if nova_celula["cell_type"] == "code":
                    nova_celula["outputs"] = []
                    nova_celula["execution_count"] = None
                celulas_recuperadas.append(nova_celula)
            except json.JSONDecodeError:
                pass

notebook_novo = {
    "cells": celulas_recuperadas,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

arquivo_limpo.write_text(json.dumps(notebook_novo, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Sucesso! {len(celulas_recuperadas)} células recuperadas em: {arquivo_limpo}")