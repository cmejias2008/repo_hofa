"""El termómetro en otras familias de virus pequeños y en genes mitocondriales.

A. Genomas completos de referencia (RefSeq) de 8 familias de virus pequeños (30 por familia;
   datos/virus_pequenos/refseq_familias.gb), en Z/N (genoma completo).
B. Genes de proteína de 100 genomas mitocondriales (20 de mamíferos, aves, peces, insectos y moluscos;
   datos/mitocondrias/refseq_mito.gb), cada gen completo leído en su propia hebra.
Índice: z de U^3 (purina-pirimidina, cubos no degenerados) frente a 6 controles con exactamente los mismos
módulos de Fourier (con 6 controles, por azar |z| > 2 en 15,2 %). Se compara con los circovirus
(analisis/resultados/indice_especies.tsv).

Uso (2 procesos, ~1 h; continúa lo ya guardado):
    python analisis/familias_y_mito.py
Escribe analisis/resultados/familias_y_mito.tsv (se va completando) y familias_y_mito.txt.
"""
import csv
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import fases_aleatorias                                   # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from ecoli_genes_indice import prob_azar, s_nd                              # noqa: E402
from pcv2_indicios import COMP                                              # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
K = 6
PROCESOS = int(os.environ.get("PROCESOS", "2"))
AZAR = prob_azar(K)
FAMILIAS = ["Anelloviridae", "Genomoviridae", "Smacoviridae", "Geminiviridae", "Microviridae", "Polyomaviridae",
            "Parvoviridae", "Papillomaviridae"]
GRUPOS = ["Mammalia", "Aves", "Actinopterygii", "Insecta", "Mollusca"]


def indice(args):
    clave, idx, semilla = args
    rng = np.random.default_rng(semilla)
    f = codificar_enteros(idx, "purina-pirimidina")
    real = s_nd(f)
    ctrl = np.array([s_nd(fases_aleatorias(f, rng)) for _ in range(K)])
    return clave, float((real - ctrl.mean())/ctrl.std())


def fichas(ruta):
    for reg in open(ruta, encoding="utf-8", errors="replace").read().split("\n//"):
        m = re.search(r"^VERSION\s+(\S+)", reg, re.M)
        if not m:
            continue
        seq = "".join(re.findall(r"[a-z]+", reg.split("\nORIGIN")[-1])).upper()
        linaje = " ".join((re.search(r"^  ORGANISM\s+.+\n((?:\s{12}.+\n)+)", reg, re.M) or [None, ""])[1].split())
        organismo = (re.search(r"^  ORGANISM\s+(.+)$", reg, re.M) or [None, ""])[1].strip()
        yield m.group(1), seq, reg, linaje, organismo


def cds_simples(reg):
    out = []
    for c in re.finditer(r"^     CDS             (complement\()?<?(\d+)\.\.>?(\d+)\)?\s*\n((?:\s{21}.+\n)+)", reg, re.M):
        a, b = int(c.group(2)) - 1, int(c.group(3))
        nombre = re.search(r'/(?:gene|product)="([^"]+)"', c.group(4))
        out.append((a, b, -1 if c.group(1) else 1, nombre.group(1) if nombre else "?"))
    return out


def tareas():
    lista, info = [], {}
    for acc, seq, reg, linaje, org in fichas(os.path.join(RAIZ, "datos", "virus_pequenos", "refseq_familias.gb")):
        fam = next((f for f in FAMILIAS if f in linaje), None)
        if fam is None and "Microviricetes" in linaje:                       # los antiguos Microviridae (fagos), hoy una clase
            fam = "Microviridae"
        idx = a_enteros(seq)
        if fam and (idx >= 0).all():
            cds = cds_simples(reg)
            sup = any(x[2] != y[2] and min(x[1], y[1]) - max(x[0], y[0]) >= 150 for x in cds for y in cds)
            clave = f"virus|{fam}|{acc}"
            info[clave] = {"grupo": fam, "nombre": org, "largo": len(seq), "gc": float(np.mean((idx == 1) | (idx == 2))),
                           "superpuesto": int(sup)}
            lista.append((clave, idx))
    for acc, seq, reg, linaje, org in fichas(os.path.join(RAIZ, "datos", "mitocondrias", "refseq_mito.gb")):
        grupo = next((g for g in GRUPOS if g in linaje), None)
        if not grupo:
            continue
        genoma = a_enteros(seq)
        for a, b, hebra, nombre in cds_simples(reg):
            if not 150 <= b - a <= 2400 or a < 0 or b > len(genoma):
                continue
            idx = genoma[a:b] if hebra == 1 else COMP[genoma[a:b]][::-1]
            if (idx < 0).any():
                continue
            clave = f"mito|{grupo}|{acc}|{nombre}|{a}"
            info[clave] = {"grupo": grupo, "nombre": nombre.upper().replace(" ", ""), "largo": b - a,
                           "gc": float(np.mean((idx == 1) | (idx == 2))), "superpuesto": 0}
            lista.append((clave, idx))
    return lista, info


def linea(nombre, zs):
    zs = np.array(zs)
    return (f"  {nombre:24s} n={len(zs):4d} | z medio {zs.mean():+.2f} ({zs.std(ddof=1)/np.sqrt(len(zs)) if len(zs) > 1 else 0:.2f}) | "
            f"|z|>2 {np.mean(np.abs(zs) > 2):.2f} (z>2 {np.mean(zs > 2):.2f}, z<-2 {np.mean(zs < -2):.2f})")


def main():
    t0 = time.time()
    lista, info = tareas()
    ruta = os.path.join(SALIDA, "familias_y_mito.tsv")
    hechos = {}
    if os.path.exists(ruta):
        for r in csv.DictReader(open(ruta, encoding="utf-8"), delimiter="\t"):
            hechos[r["clave"]] = float(r["z"])
    pendientes = [(c, i, 20000 + j) for j, (c, i) in enumerate(lista) if c not in hechos]
    pendientes.sort(key=lambda t: -len(t[1]))                               # los largos primero, mejor reparto
    nv = sum(c.startswith("virus") for c, _ in lista)
    print(f"[{time.strftime('%H:%M:%S')}] {nv} genomas de virus y {len(lista) - nv} genes mitocondriales; "
          f"ya calculados {len(hechos)}, faltan {len(pendientes)}", flush=True)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(PROCESOS, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        if nuevo:
            w.writerow(["clave", "grupo", "nombre", "largo", "gc", "superpuesto", "z"])
        for n, fu in enumerate(as_completed([ex.submit(indice, t) for t in pendientes]), 1):
            c, z = fu.result()
            hechos[c] = z
            i = info[c]
            w.writerow([c, i["grupo"], i["nombre"], i["largo"], f"{i['gc']:.4f}", i["superpuesto"], f"{z:.4f}"])
            fh.flush()
            if n % 100 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pendientes)}", flush=True)
    L = [f"Índice (z de U^3 frente a {K} controles con los mismos módulos de Fourier; por azar |z| > 2 en {AZAR:.3f}).", "",
         "A. Genomas completos de virus pequeños (más los circovirus del índice de especies, para comparar):"]
    circo = [float(r["z"]) for r in csv.DictReader(open(os.path.join(SALIDA, "indice_especies.tsv"), encoding="utf-8"), delimiter="\t")]
    L.append(linea("Circoviridae (índice)", circo))
    for f in FAMILIAS:
        zs = [hechos[c] for c in hechos if c.startswith(f"virus|{f}|")]
        if zs:
            L.append(linea(f, zs))
    zv = np.array([hechos[c] for c in hechos if c.startswith("virus|")])
    sup = np.array([info[c]["superpuesto"] for c in hechos if c.startswith("virus|")], bool)
    L += [linea("todos los virus pequeños", zv),
          f"  con gen superpuesto anotado: |z|>2 {np.mean(np.abs(zv[sup]) > 2):.2f} (n={sup.sum()}) | sin: {np.mean(np.abs(zv[~sup]) > 2):.2f} (n={(~sup).sum()})",
          f"  correlación de z con el largo {np.corrcoef(zv, [info[c]['largo'] for c in hechos if c.startswith('virus|')])[0, 1]:+.2f}, "
          f"con el GC {np.corrcoef(zv, [info[c]['gc'] for c in hechos if c.startswith('virus|')])[0, 1]:+.2f}",
          "", "B. Genes de proteína mitocondriales:"]
    for g in GRUPOS:
        zs = [hechos[c] for c in hechos if c.startswith(f"mito|{g}|")]
        if zs:
            L.append(linea(g, zs))
    zm = [hechos[c] for c in hechos if c.startswith("mito|")]
    L.append(linea("todos los genes mito", zm))
    por_gen = defaultdict(list)
    for c in hechos:
        if c.startswith("mito|"):
            por_gen[info[c]["nombre"]].append(hechos[c])
    L.append("  por gen (los que aparecen en al menos 30 genomas):")
    for nombre, zs in sorted(por_gen.items(), key=lambda kv: -np.mean(kv[1])):
        if len(zs) >= 30:
            L.append("  " + linea(nombre, zs))
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "familias_y_mito.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
