"""¿Qué parte del orden de los codones ve U^3 en PCV2: la proteína o los pares de codones?

El exceso de U^3 sobre Fourier vive en el orden de los codones dentro de Rep y Cap
(pcv2_genes_vs_intergen.py). Dos barajados de los genes, con los tramos entre genes originales:
- sinónimos: dentro de cada gen se intercambian al azar codones que codifican el mismo aminoácido.
  La proteína queda idéntica y el uso de codones exactamente igual; se pierde el orden de los codones
  más allá del aminoácido (pares de codones, patrones de letras, pliegues del ARN).
- pares: barajado de Altschul-Erickson sobre la secuencia de codones de cada gen. Conserva exactamente
  cuántas veces aparece cada par de codones vecinos (y el primero y el último), y es uniforme entre
  todas las secuencias que cumplen eso. En genes cortos deja poco margen, así que se mide cuántos
  codones quedan en su lugar.
Referencias en los mismos genomas: el original y los codones en orden al azar (como antes).
Medida: exceso de U^3 (purina-pirimidina, cubos no degenerados) sobre 5 controles con los mismos
módulos de Fourier, en los mismos 60 genomas (genotipos b y d).

Uso (2 procesos, ~10 min):
    python analisis/pcv2_sinonimos_pares.py
Escribe analisis/resultados/pcv2_sinonimos_pares.tsv (se va completando) y pcv2_sinonimos_pares.txt.
"""
import csv
import itertools
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas.codificacion import a_enteros                             # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from pcv2_indicios import alinear                                           # noqa: E402
from pcv2_marco_lectura import CAP, K, LARGO, REP, SALIDA, exceso, rc, resumen, sint_codones, codones   # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASES = "ACGT"
AMINO = ("FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")   # código estándar, orden TCAG
ORDEN_TCAG = "TCAG"
CODIGO = {}
for i, (x, y, z) in enumerate(itertools.product(ORDEN_TCAG, repeat=3)):
    CODIGO[16*BASES.index(x) + 4*BASES.index(y) + BASES.index(z)] = AMINO[i]


def a_codones(gen):
    c = codones(gen)
    return c[:, 0]*16 + c[:, 1]*4 + c[:, 2]


def a_letras(cods):
    return np.column_stack([cods//16, (cods//4) % 4, cods % 4]).ravel()


def sinonimos(cods, rng):
    out = cods.copy()
    por_aa = defaultdict(list)
    for i, c in enumerate(cods):
        por_aa[CODIGO[int(c)]].append(i)
    for posiciones in por_aa.values():
        out[posiciones] = cods[rng.permutation(posiciones)]
    return out


def pares(cods, rng):
    """Barajado de Altschul-Erickson: mismos pares de vecinos, mismo primero y último (árbol de Wilson)."""
    cods = [int(c) for c in cods]
    salidas = defaultdict(list)
    for a, b in zip(cods[:-1], cods[1:]):
        salidas[a].append(b)
    raiz = cods[-1]
    en_arbol, siguiente = {raiz}, {}
    for u in list(salidas):
        v = u
        while v not in en_arbol:
            siguiente[v] = salidas[v][rng.integers(len(salidas[v]))]
            v = siguiente[v]
        v = u
        while v not in en_arbol:
            en_arbol.add(v)
            v = siguiente[v]
    listas = {}
    for v, destinos in salidas.items():
        d = list(destinos)
        if v != raiz:
            d.remove(siguiente[v])
            d = [d[i] for i in rng.permutation(len(d))] + [siguiente[v]]
        else:
            d = [d[i] for i in rng.permutation(len(d))]
        listas[v] = d
    out, v, usado = [cods[0]], cods[0], defaultdict(int)
    for _ in range(len(cods) - 1):
        v = listas[v][usado[v]]
        usado[out[-1]] += 1
        out.append(v)
    return np.array(out)


def rehacer(idx, rng, modo):
    rep_c = a_codones(idx[REP[0]:REP[1]])
    cap_c = a_codones(rc(idx[CAP[0]:CAP[1]]))
    if modo == "azar":
        rep = sint_codones(idx[REP[0]:REP[1]], rng)
        cap = rc(sint_codones(rc(idx[CAP[0]:CAP[1]]), rng))
        return np.concatenate([idx[:REP[0]], rep, idx[REP[1]:CAP[0]], cap, idx[CAP[1]:]]), np.nan
    f = sinonimos if modo == "sinonimos" else pares
    nr, nc = f(rep_c, rng), f(cap_c, rng)
    igual = (np.sum(nr == rep_c) + np.sum(nc == cap_c))/(len(rep_c) + len(cap_c))
    nuevo = np.concatenate([idx[:REP[0]], a_letras(nr), idx[REP[1]:CAP[0]], rc(a_letras(nc)), idx[CAP[1]:]])
    # comprobaciones: mismos pares de codones (pares) o misma proteína (sinónimos)
    if modo == "pares":
        assert sorted(zip(nr[:-1], nr[1:])) == sorted(zip(rep_c[:-1], rep_c[1:]))
    else:
        assert [CODIGO[int(c)] for c in nr] == [CODIGO[int(c)] for c in rep_c]
    return nuevo, igual


VERSIONES = [("original", None, 1), ("sinónimos barajados (misma proteína)", "sinonimos", 2),
             ("pares de codones conservados", "pares", 2), ("codones en orden al azar", "azar", 1)]


def tarea(args):
    clave, idx, semilla = args
    rng = np.random.default_rng(semilla)
    fila = {"clave": clave}
    for nombre, modo, reps in VERSIONES:
        for j in range(reps):
            v, igual = (idx, 1.0) if modo is None else rehacer(idx, rng, modo)
            fila[f"{nombre}#{j}"] = (*exceso(v, rng), igual)
    return fila


def main():
    t0 = time.time()
    F = list(csv.DictReader(open(os.path.join(SALIDA, "pcv2_genotipos.tsv")), delimiter="\t"))
    rng = np.random.default_rng(4)                                           # los mismos 60 genomas
    elegidos = []
    for g in ("b", "d"):
        grupo = [f["acceso"] for f in F if f["genotipo"] == g and int(f["largo"]) == LARGO]
        elegidos += [(g, a) for a in rng.choice(grupo, 30, replace=False)]
    todos = {f["acceso"] for f in F}
    seqs, acc = {}, None
    for linea in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genomas.fasta")):
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            if acc in todos:
                seqs[acc] = []
        elif acc in seqs:
            seqs[acc].append(linea.strip().upper())
    idxs = {a: a_enteros("".join(v)) for a, v in seqs.items()}
    ref = idxs[next(f["acceso"] for f in F if f["genotipo"] == "b")]
    tareas = [(f"PCV2{g}|{a}", alinear(idxs[a], ref), 3100 + i) for i, (g, a) in enumerate(elegidos)]
    print(f"[{time.strftime('%H:%M:%S')}] {len(tareas)} genomas", flush=True)
    filas = []
    with open(os.path.join(SALIDA, "pcv2_sinonimos_pares.tsv"), "w", newline="") as fh, \
            ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clave", "version", "codones_en_su_lugar", "real"] + [f"control{j}" for j in range(K)])
        for n, fila in enumerate(ex.map(tarea, tareas), 1):
            filas.append(fila)
            for k, (r, c, igual) in ((k, v) for k, v in fila.items() if k != "clave"):
                w.writerow([fila["clave"], k, igual, r] + c)
            fh.flush()
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)}", flush=True)
    L = ["Exceso de U^3 (purina-pirimidina, cubos no degenerados) sobre 5 controles con los mismos módulos de Fourier.",
         "Fracción que supera a sus 5 controles (azar 0.17) | distancia media en desviaciones | exceso medio (x10^5) | codones que quedan en su lugar", ""]
    for nombre, *_ in VERSIONES:
        vals = [v for f in filas for k, v in f.items() if k.split("#")[0] == nombre]
        a, z, e = resumen([(r, c) for r, c, _ in vals])
        igual = np.nanmean([i for *_, i in vals])
        L.append(f"  {nombre:40s} n={len(vals):3d} | {a:.2f} | {z:+.2f} | {1e5*e:+.3f} | {igual:.2f}")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "pcv2_sinonimos_pares.txt"), "w").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
