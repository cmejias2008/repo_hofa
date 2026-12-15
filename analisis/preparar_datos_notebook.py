"""Exporta los datos de la presentación a notebook_presentacion/datos/ (para el notebook autocontenido).
Uso: python analisis/preparar_datos_notebook.py"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capa_orden as co                                                     # noqa: E402
import mapa_especies as me                                                  # noqa: E402
import mapa_marco as mm                                                     # noqa: E402
from genotipos_pcv2_u3 import leer_fasta                                    # noqa: E402
from que_detecta_u3 import cds                                              # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAIZ, "notebook_presentacion", "datos")
L = "ACGT"


def fasta(ruta, pares):
    with open(ruta, "w") as f:
        for a, s in pares:
            f.write(f">{a}\n")
            for i in range(0, len(s), 70):
                f.write(s[i:i + 70] + "\n")


# 1) diez especies, 300 genomas
especies, todos, muestra, idx = co.pc.genomas()
_, elegidos, _ = co.elegir()
sem = {a: 900 + j for j, (a, _) in enumerate(elegidos)}
fasta(os.path.join(OUT, "diez_especies_300.fasta"), [(a, "".join(L[i] for i in idx[a])) for a, _ in muestra])
with open(os.path.join(OUT, "diez_especies_300.tsv"), "w") as f:
    f.write("acceso\tespecie\tlargo\n")
    for a, e in muestra:
        f.write(f"{a}\t{e}\t{len(idx[a])}\n")
print("300:", len(muestra), "ejemplo MW757319.1 semilla", sem.get("MW757319.1"))

# 2) PCV2 con genotipo
G = list(csv.DictReader(open(os.path.join(co.pc.SALIDA, "pcv2_genotipos.tsv"), encoding="utf-8"), delimiter="\t"))
seqs = leer_fasta({r["acceso"] for r in G})
fasta(os.path.join(OUT, "pcv2_genotipos.fasta"), [(r["acceso"], seqs[r["acceso"]]) for r in G])
with open(os.path.join(OUT, "pcv2_genotipos.tsv"), "w") as f:
    f.write("acceso\tgenotipo\tlargo\n")
    for r in G:
        f.write(f"{r['acceso']}\t{r['genotipo']}\t{len(seqs[r['acceso']])}\n")
print("pcv2:", len(G))

# 3) 88 especies con Rep y Cap en marco
esp = me.elegir()
principal = [k for k, v in esp.items() if me.tramo_mas_largo(v[2])[0] < 20]
regs = me.regs_genbank({esp[k][0] for k in principal})
genes = {k: cds(regs[esp[k][0]], len(esp[k][2])) if esp[k][0] in regs else [] for k in principal}
con = [k for k in principal if {"Rep", "Cap"} <= {g[3] for g in mm.genes_en_marco(genes[k])}]
fasta(os.path.join(OUT, "especies_88.fasta"), [(esp[k][0], "".join(L[i] for i in esp[k][2])) for k in con])
with open(os.path.join(OUT, "especies_88.tsv"), "w") as f:
    f.write("orden\tacceso\tespecie\tgenero\tlargo\n")
    for j, k in enumerate(con):
        f.write(f"{j}\t{esp[k][0]}\t{k}\t{esp[k][1]}\t{len(esp[k][2])}\n")
with open(os.path.join(OUT, "especies_88_genes.tsv"), "w") as f:
    f.write("acceso\tinicio\tfin\thebra\ttipo\n")
    for k in con:
        for a, b, h, t in genes[k]:
            f.write(f"{esp[k][0]}\t{a}\t{b}\t{h}\t{t}\n")
# resultados ya calculados (cerca(25) y demás medidas) para no esperar 20 min
with open(os.path.join(OUT, "marco_resultados_guardados.tsv"), "w") as f:
    f.write("acceso\tsenal\tversion\trepeticion\t" + "\t".join(mm.MEDIDAS[:5]) + "\n")
    for s in mm.SENALES:
        for k in con:
            d = np.load(os.path.join(mm.SALIDA, f"{esp[k][0]}__{s}.npz"))
            for t in ["real", "B", "M2", "Marco"]:
                v = d[t].reshape(-1, 6)
                for r, fila in enumerate(v):
                    f.write(f"{esp[k][0]}\t{s}\t{t}\t{r}\t" + "\t".join(f"{x:.10g}" for x in fila[:5]) + "\n")
print("88:", len(con))
