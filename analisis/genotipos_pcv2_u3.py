"""¿U^3 ayuda a distinguir genotipos del circovirus porcino 2 (PCV2)?

Datos: genomas completos de PCV2 de datos/ncbi_virus cuyo propio registro (título, aislado,
cepa o nota) declara un único genotipo PCV2a..f. Se quitan copias exactas y secuencias con
letras ambiguas, y se usan los genotipos con al menos 15 genomas distintos.

Características de cada genoma (todas sobre Z/N, el genoma es circular):
- referencia: largo, proporción de A, C, G, T, frecuencias de palabras de 2, 3 y 4 letras;
- normas del plan: U^2 y U^3 de los cuatro indicadores centrados 1{s_n=b} - p_b;
- normas de las tres codificaciones complejas en {1, i, -1, -i} (no dependen de la hebra).

Regla: promedio más cercano con coordenadas estandarizadas (escala y promedios sólo con los
genomas de construcción), 20 separaciones al azar mitad y mitad por genotipo. Se informa el
acierto medio por genotipo (con 3 genotipos, el azar da 0.33).

Uso (2 procesos, ~10 min):
    python analisis/genotipos_pcv2_u3.py
Escribe analisis/resultados/pcv2_genotipos.tsv (características) y pcv2_genotipos.txt (resultados).
"""
import csv
import hashlib
import itertools
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from herramientas import Dominio, norma_gowers                              # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(RAIZ, "datos", "ncbi_virus")
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
ESQUEMAS = ("fuerte-debil", "purina-pirimidina", "amino-ceto")
MIN_GENOMAS = 15


def etiquetas_genotipo():
    """Acceso -> genotipo, sólo si el propio registro declara uno solo (no cuenta las referencias bibliográficas)."""
    gb = open(os.path.join(DATOS, "circoviridae_genbank.gb"), encoding="utf-8", errors="replace").read()
    out = {}
    for reg in gb.split("\n//"):
        m = re.search(r"^VERSION\s+(\S+)", reg, re.M)
        if not m or "Porcine circovirus 2" not in reg:
            continue
        campos = " ".join(re.findall(r"^DEFINITION\s+(.+)$", reg, re.M)) + " " + " ".join(
            re.findall(r'/(?:isolate|strain|genotype|note)="([^"]+)"', reg))
        g = set(x.lower() for x in re.findall(r"PCV-?2([a-f])\b", campos, re.I))
        if len(g) == 1:
            out[m.group(1)] = g.pop()
    return out


def leer_fasta(accesos):
    seqs, acc = {}, None
    for linea in open(os.path.join(DATOS, "circoviridae_genomas.fasta")):
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            if acc in accesos:
                seqs[acc] = []
        elif acc in seqs:
            seqs[acc].append(linea.strip().upper())
    return {a: "".join(s) for a, s in seqs.items()}


def palabras(s, k):
    cuenta = Counter(s[i:i + k] for i in range(len(s) - k + 1))
    total = len(s) - k + 1
    return [cuenta["".join(p)]/total for p in itertools.product("ACGT", repeat=k)]


def normas(args):
    acc, s = args
    idx = a_enteros(s)
    dom = Dominio.para(np.zeros(len(idx)), ciclico=True)
    fila = {}
    for b, letra in enumerate("ACGT"):
        g = (idx == b).astype(float) - np.mean(idx == b)
        fila[f"U2_{letra}"], fila[f"U3_{letra}"] = norma_gowers(g, 2, dom), norma_gowers(g, 3, dom)
    for e in ESQUEMAS:
        f = codificar_enteros(idx, e)
        fila[f"U2_{e}"], fila[f"U3_{e}"] = norma_gowers(f, 2, dom), norma_gowers(f, 3, dom)
    return acc, fila


def evaluar(X, y, clases, rng, repeticiones=20):
    acc = defaultdict(list)
    for _ in range(repeticiones):
        tr = np.zeros(len(y), bool)
        for c in clases:
            i = np.flatnonzero(y == c)
            rng.shuffle(i)
            tr[i[:len(i)//2]] = True
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Z = (X - mu)/sd
        cent = np.array([Z[tr & (y == c)].mean(0) for c in clases])
        pred = np.array(clases)[np.argmin(((Z[~tr][:, None, :] - cent[None])**2).sum(-1), axis=1)]
        for c in clases:
            acc[c].append(np.mean(pred[y[~tr] == c] == c))
    return float(np.mean([np.mean(v) for v in acc.values()])), {c: float(np.mean(v)) for c, v in acc.items()}


def main():
    t0 = time.time()
    etq = etiquetas_genotipo()
    seqs = leer_fasta(set(etq))
    vistos, filas = set(), []
    for a, s in seqs.items():
        h = hashlib.md5(s.encode()).hexdigest()
        if h in vistos or set(s) - set("ACGT"):
            continue
        vistos.add(h)
        filas.append((a, s))
    cuenta = Counter(etq[a] for a, _ in filas)
    clases = sorted(c for c, n in cuenta.items() if n >= MIN_GENOMAS)
    filas = [(a, s) for a, s in filas if etq[a] in clases]
    print(f"[{time.strftime('%H:%M:%S')}] {len(filas)} genomas distintos: " + ", ".join(f"PCV2{c} {cuenta[c]}" for c in clases), flush=True)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        norm = dict(ex.map(normas, filas, chunksize=8))
    print(f"[{time.strftime('%H:%M:%S')}] normas listas ({(time.time() - t0)/60:.1f} min)", flush=True)
    tabla = []
    for a, s in filas:
        fila = {"acceso": a, "genotipo": etq[a], "largo": len(s)}
        fila.update({f"p_{b}": s.count(b)/len(s) for b in "ACGT"})
        fila.update(norm[a])
        tabla.append((fila, palabras(s, 2), palabras(s, 3), palabras(s, 4)))
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "pcv2_genotipos.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tabla[0][0]), delimiter="\t")
        w.writeheader()
        w.writerows(f for f, *_ in tabla)
    y = np.array([f["genotipo"] for f, *_ in tabla])
    col = lambda nombres: np.array([[f[n] for n in nombres] for f, *_ in tabla], float)
    ind_U2, ind_U3 = [f"U2_{b}" for b in "ACGT"], [f"U3_{b}" for b in "ACGT"]
    cpx_U2, cpx_U3 = [f"U2_{e}" for e in ESQUEMAS], [f"U3_{e}" for e in ESQUEMAS]
    comp = col(["largo"] + [f"p_{b}" for b in "ACGT"])
    k2, k3, k4 = (np.array([t[i] for t in tabla]) for i in (1, 2, 3))
    conjuntos = [
        ("largo", col(["largo"])),
        ("composición (A,C,G,T)", col([f"p_{b}" for b in "ACGT"])),
        ("largo + composición", comp),
        ("palabras de 2 letras (16)", k2),
        ("palabras de 3 letras (64)", k3),
        ("palabras de 4 letras (256)", k4),
        ("U2 indicadores (4) = Fourier", col(ind_U2)),
        ("U3 indicadores (4)", col(ind_U3)),
        ("U2 + U3 indicadores (8, plan)", col(ind_U2 + ind_U3)),
        ("U2 complejas (3)", col(cpx_U2)),
        ("U3 complejas (3)", col(cpx_U3)),
        ("U2 + U3 complejas (6)", col(cpx_U2 + cpx_U3)),
        ("largo + composición + 8 normas", np.hstack([comp, col(ind_U2 + ind_U3)])),
        ("largo + composición + U2 (sin U3)", np.hstack([comp, col(ind_U2 + cpx_U2)])),
        ("largo + composición + U2 + U3 (todas)", np.hstack([comp, col(ind_U2 + ind_U3 + cpx_U2 + cpx_U3)])),
        ("palabras de 2 letras + U3 (todas)", np.hstack([k2, col(ind_U3 + cpx_U3)])),
    ]
    rng = np.random.default_rng(0)
    lineas = [f"Genotipos de PCV2 con promedio más cercano ({len(y)} genomas; " +
              ", ".join(f"PCV2{c}: {np.sum(y == c)}" for c in clases) + f"; azar = {1/len(clases):.2f})", ""]
    for nombre, X in conjuntos:
        m, por = evaluar(X, y, clases, rng)
        lineas.append(f"{nombre:40s} acierto medio {m:.2f}   (" + ", ".join(f"{c}: {v:.2f}" for c, v in por.items()) + ")")
    lineas += ["", "Valores medios por genotipo:"]
    for n in ind_U2 + ind_U3 + cpx_U2 + cpx_U3:
        v = col([n])[:, 0]
        lineas.append(f"  {n:22s} " + "  ".join(f"PCV2{c}: {v[y == c].mean():.5f} ± {v[y == c].std():.5f}" for c in clases))
    texto = "\n".join(lineas)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "pcv2_genotipos.txt"), "w").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
