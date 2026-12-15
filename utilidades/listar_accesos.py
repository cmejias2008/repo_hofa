#!/usr/bin/env python3
"""Escribe en datos/ la lista de números de acceso de cada conjunto, uno por línea.

Esas listas sirven para volver a bajar los genomas desde NCBI (Batch Entrez) y
comprobar que son los mismos: ver datos/LEEME.md.
"""
import csv
import sys
from pathlib import Path

TABLAS = {"accesos_diez_especies_300.txt": "diez_especies_300.tsv",
          "accesos_pcv2_genotipos.txt": "pcv2_genotipos.tsv",
          "accesos_especies_88.txt": "especies_88.tsv"}

carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "datos")
for salida, tsv in TABLAS.items():
    accs = [r["acceso"] for r in csv.DictReader((carpeta / tsv).open(encoding="utf-8"), delimiter="\t")]
    (carpeta / salida).write_text("\n".join(accs) + "\n", encoding="utf-8")
    print(f"{salida}: {len(accs)} accesos")
