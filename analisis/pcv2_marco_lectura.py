"""¿El exceso de U^3 sobre Fourier en PCV2 es el marco de lectura de los genes?

Hipótesis: dentro de un gen, cada posición del codón (1.ª, 2.ª, 3.ª letra) tiene preferencias distintas,
lo que crea un patrón de período 3 coherente a lo largo de todo el gen. Eso no lo conservan los controles
con los mismos módulos de Fourier (pierden las fases) ni las cadenas de Markov de orden 2 (no saben en qué
posición del codón está cada letra).

Para cada genoma (genotipos b y d, de largo 1.767, alineados a la referencia: Rep = 51..995 en la hebra
directa, Cap = complemento de 1033..1734) se fabrican dos tipos de genoma sintético, 2 de cada uno:
- codones: Rep y Cap rehechos con codones elegidos al azar según la frecuencia de codones de ese gen en
  ese genoma (Cap en la hebra opuesta, como el real); los tramos entre genes se barajan;
- posiciones: cada letra de Rep y Cap elegida al azar sólo según su posición en el codón (frecuencias de
  A, C, G, T en la 1.ª, 2.ª y 3.ª posición del gen); tramos entre genes barajados.
En el original y en cada sintético se mide el exceso de U^3 (cubos no degenerados, purina-pirimidina)
sobre 5 controles con los mismos módulos de Fourier.

Lectura: si los sintéticos tienen un exceso parecido al real, lo que ve U^3 es el marco de lectura; si el
real queda muy por encima, hay algo más (orden de los aminoácidos, estructura del ARN, etc.).

Uso (2 procesos, ~10 min):
    python analisis/pcv2_marco_lectura.py
Escribe analisis/resultados/pcv2_marco_lectura.tsv (se va completando) y pcv2_marco_lectura.txt.
"""
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import fases_aleatorias                                   # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from prueba1_exceso_fourier import s_nd                                     # noqa: E402
from pcv2_indicios import alinear, COMP                                     # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
K = 5
REP = (50, 995)                 # 0-based, extremo derecho excluido: 945 letras = 315 codones
CAP = (1032, 1734)              # 702 letras = 234 codones, en la hebra opuesta
LARGO = 1767


def rc(x):
    return COMP[x][::-1]


def codones(gen):
    return gen[:len(gen)//3*3].reshape(-1, 3)


def sint_codones(gen, rng):
    """Mismo largo, codones elegidos al azar (con reposición) entre los codones del propio gen."""
    c = codones(gen)
    return c[rng.integers(0, len(c), len(c))].ravel()


def sint_posiciones(gen, rng):
    """Cada letra elegida al azar entre las letras que el gen tiene en esa misma posición del codón."""
    c = codones(gen)
    return np.column_stack([c[rng.integers(0, len(c), len(c)), j] for j in range(3)]).ravel()


def armar(idx, rng, modelo):
    rep_dir = idx[REP[0]:REP[1]]
    cap_dir = rc(idx[CAP[0]:CAP[1]])                       # Cap leído en su propia hebra
    nuevo_rep = modelo(rep_dir, rng)
    nuevo_cap = rc(modelo(cap_dir, rng))                    # de vuelta a la hebra opuesta
    tramos = [rng.permutation(idx[:REP[0]]), nuevo_rep, rng.permutation(idx[REP[1]:CAP[0]]),
              nuevo_cap, rng.permutation(idx[CAP[1]:])]
    return np.concatenate(tramos)


def exceso(idx, rng):
    f = codificar_enteros(idx, "purina-pirimidina")
    return s_nd(f), [s_nd(fases_aleatorias(f, rng)) for _ in range(K)]


def tarea(args):
    clave, idx, semilla = args
    rng = np.random.default_rng(semilla)
    fila = {"clave": clave, "original": exceso(idx, rng)}
    for nombre, modelo in (("codones", sint_codones), ("posiciones", sint_posiciones)):
        for j in range(2):
            fila[f"{nombre}{j}"] = exceso(armar(idx, rng, modelo), rng)
    return fila


def resumen(pares):
    r = np.array([x for x, _ in pares])
    c = np.array([y for _, y in pares])
    return np.mean(r > c.max(1)), np.mean((r - c.mean(1))/(c.std(1) + 1e-30)), np.mean(r - c.mean(1))


def main():
    t0 = time.time()
    F = list(csv.DictReader(open(os.path.join(SALIDA, "pcv2_genotipos.tsv")), delimiter="\t"))
    rng = np.random.default_rng(4)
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
    tareas = []
    for i, (g, a) in enumerate(elegidos):
        al = alinear(idxs[a], ref)
        tareas.append((f"PCV2{g}|{a}", al, 1300 + i))
    # comprobación: el marco de Rep y Cap alineado debe dar pocos codones de término dentro de los genes
    stops = {(3, 0, 0), (3, 0, 2), (3, 2, 0)}                # TAA, TAG, TGA con A,C,G,T = 0,1,2,3
    internos = [sum(tuple(c) in stops for c in codones(t[1][REP[0]:REP[1]])[:-1]) +
                sum(tuple(c) in stops for c in codones(rc(t[1][CAP[0]:CAP[1]]))[:-1]) for t in tareas]
    print(f"[{time.strftime('%H:%M:%S')}] {len(tareas)} genomas alineados; codones de término dentro de Rep y Cap "
          f"(debería ser ~0 si el marco es correcto): media {np.mean(internos):.2f}", flush=True)
    filas = []
    with open(os.path.join(SALIDA, "pcv2_marco_lectura.tsv"), "w", newline="") as fh, \
            ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clave", "version", "real"] + [f"control{j}" for j in range(K)])
        for n, fila in enumerate(ex.map(tarea, tareas), 1):
            filas.append(fila)
            for k, (r, c) in ((k, v) for k, v in fila.items() if k != "clave"):
                w.writerow([fila["clave"], k, r] + c)
            fh.flush()
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)}", flush=True)
    L = ["Exceso de U^3 (purina-pirimidina, cubos no degenerados) sobre 5 controles con los mismos módulos de Fourier.",
         "Fracción que supera a sus 5 controles (azar 0.17) | distancia media en desviaciones de los controles | exceso medio (x10^5)", ""]
    for nombre, claves in (("genomas reales", ["original"]), ("sintéticos: codones al azar en su marco", ["codones0", "codones1"]),
                           ("sintéticos: letras según posición del codón", ["posiciones0", "posiciones1"])):
        for g in ("b", "d", "todos"):
            pares = [f[k] for f in filas for k in claves if g == "todos" or f["clave"].startswith(f"PCV2{g}")]
            a, z, e = resumen(pares)
            L.append(f"  {nombre:46s} {('PCV2' + g) if g != 'todos' else 'todos':6s} n={len(pares):3d} | {a:.2f} | {z:+.2f} | {1e5*e:+.3f}")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "pcv2_marco_lectura.txt"), "w").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
