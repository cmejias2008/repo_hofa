"""Prueba 1: ¿tiene U^3 algo propio, que ningún coeficiente de Fourier contenga?

Para cada secuencia se fabrican 5 controles con EXACTAMENTE los mismos módulos de Fourier y fases al
azar, y se compara su U^3 con la de la secuencia real, usando sólo cubos no degenerados (sin la parte
que depende del largo) y dividiendo por la energía^4 (igual en real y controles). Si la real queda
sistemáticamente por encima de sus controles, hay estructura que ningún coeficiente de Fourier contiene.

Validación (N = 1024): un "ADN" con fase cuadrática plantada da 0.145 contra 0.0002 de sus controles;
letras al azar, un ritmo de período 3 (puro o con ruido) y dos ritmos dan lo mismo que sus controles.
(Una primera versión con controles que conservaban las letras exactas reproducía mal el espectro, un 37 %
de error, y daba falsos positivos con ritmos de período 3; se descartó.)

ADN (codificaciones complejas en {1, i, -1, -i}):
- ventanas de 2.048 bases de E. coli, M. tuberculosis y S. aureus (12 por genoma) y del ADN
  mitocondrial humano (8);
- 60 genomas completos de PCV2 (20 por genotipo).
Proteínas (SCOPe 2.08, subconjunto 40 %, clases a = todo hélices, b = todo láminas, c = alfa/beta,
d = alfa+beta; 200 dominios por clase de largo 100 a 400; hidrofobicidad de Kyte-Doolittle).
Todo en Z/N (el control con fases al azar es circular por naturaleza).

Lectura: fracción de secuencias cuya U^3 real supera a sus 5 controles (por azar, 1/6 = 0.17) y
distancia media a los controles en desviaciones típicas de ellos.

Uso (2 procesos, ~15 min):
    python analisis/prueba1_exceso_fourier.py
Escribe analisis/resultados/prueba1.tsv (se va completando) y prueba1.txt.
"""
import csv
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from herramientas import fases_aleatorias                                  # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros, leer_fasta   # noqa: E402
from herramientas.orbitas import _iniciar_trabajador, funcion_dual          # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
ESQUEMAS = ("fuerte-debil", "purina-pirimidina", "amino-ceto")
K = 5
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9,
          M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)


def s_nd(f):
    """U^3^8 sobre cubos no degenerados en Z/N, dividida por la energía^4 (vale para cualquier señal)."""
    f = np.asarray(f, complex)
    return float(np.real(np.vdot(f, funcion_dual(f, 2, no_degenerado=True)))/len(f)/np.mean(np.abs(f)**2)**4)


def tarea_adn(args):
    clave, idx, semilla = args
    rng = np.random.default_rng(semilla)
    out = {"clave": clave}
    for e in ESQUEMAS:
        f = codificar_enteros(idx, e)
        out[f"{e}_real"] = s_nd(f)
        out[f"{e}_ctrl"] = [s_nd(fases_aleatorias(f, rng)) for _ in range(K)]
    return out


def tarea_proteina(args):
    clave, x, semilla = args
    rng = np.random.default_rng(semilla)
    return {"clave": clave, "real": s_nd(x), "ctrl": [s_nd(fases_aleatorias(x, rng)) for _ in range(K)]}


def ventanas_adn():
    tareas = []
    for nombre, acc, n in [("E. coli", "NC_000913.3", 12), ("M. tuberculosis", "NC_000962.3", 12),
                           ("S. aureus", "NC_007795.1", 12), ("ADN mitocondrial humano", "NC_012920.1", 8)]:
        idx = a_enteros(leer_fasta(os.path.join(RAIZ, "datos", "ncbi", acc + ".fasta"))[0][1])
        idx = idx[idx >= 0]
        for i, a in enumerate(np.linspace(0, len(idx) - 2048, n).astype(int)):
            tareas.append((f"{nombre}|{a}", idx[a:a + 2048]))
    F = list(csv.DictReader(open(os.path.join(SALIDA, "pcv2_genotipos.tsv")), delimiter="\t"))
    rng = np.random.default_rng(3)
    elegidos = set()
    for g in ("a", "b", "d"):
        grupo = [f["acceso"] for f in F if f["genotipo"] == g]
        elegidos |= set(rng.choice(grupo, 20, replace=False))
    acc = None
    seqs = {}
    for linea in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genomas.fasta")):
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            if acc in elegidos:
                seqs[acc] = []
        elif acc in seqs:
            seqs[acc].append(linea.strip().upper())
    gen = {f["acceso"]: f["genotipo"] for f in F}
    tareas += [(f"PCV2{gen[a]}|{a}", a_enteros("".join(s))) for a, s in seqs.items()]
    return tareas


def dominios_proteina(por_clase=200):
    texto = open(os.path.join(RAIZ, "datos", "proteinas", "astral_scope_2.08_40.fa")).read()
    porc = defaultdict(list)
    for bloque in texto.split(">")[1:]:
        cab, *lineas = bloque.split("\n")
        m = re.match(r"(\S+) ([a-g])\.", cab)
        if not m or m.group(2) not in "abcd":
            continue
        seq = "".join(lineas).upper()
        if 100 <= len(seq) <= 400 and sum(c in KD for c in seq) > 0.98*len(seq):
            porc[m.group(2)].append((m.group(1), seq))
    rng = np.random.default_rng(5)
    tareas = []
    for c in "abcd":
        for j in rng.choice(len(porc[c]), por_clase, replace=False):
            dom, seq = porc[c][j]
            x = np.array([KD.get(a, 0.0) for a in seq])
            tareas.append((f"clase {c}|{dom}", (x - x.mean())/x.std()))
    return tareas


def resumen(grupos):
    lineas = []
    for g, filas in grupos.items():
        reales = np.array([r for r, _ in filas])
        ctrls = np.array([c for _, c in filas])
        sobre = np.mean(reales > ctrls.max(1))
        z = np.mean((reales - ctrls.mean(1))/(ctrls.std(1) + 1e-30))
        lineas.append(f"  {g:44s} n={len(filas):3d} | supera a sus 5 controles: {sobre:.2f} (azar 0.17) | distancia media {z:+.2f} desv.")
    return lineas


def main():
    t0 = time.time()
    adn = ventanas_adn()
    prot = dominios_proteina()
    print(f"[{time.strftime('%H:%M:%S')}] {len(adn)} secuencias de ADN y {len(prot)} dominios de proteína", flush=True)
    res_adn, res_prot = [], []
    with open(os.path.join(SALIDA, "prueba1.tsv"), "w", newline="") as fh, \
            ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["clave", "medida", "real"] + [f"control{j}" for j in range(K)])
        for n, r in enumerate(ex.map(tarea_adn, [(c, i, 100 + j) for j, (c, i) in enumerate(adn)], chunksize=2), 1):
            res_adn.append(r)
            for e in ESQUEMAS:
                w.writerow([r["clave"], e, r[f"{e}_real"]] + r[f"{e}_ctrl"])
            fh.flush()
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] ADN {n}/{len(adn)}", flush=True)
        for n, r in enumerate(ex.map(tarea_proteina, [(c, x, 900 + j) for j, (c, x) in enumerate(prot)], chunksize=8), 1):
            res_prot.append(r)
            w.writerow([r["clave"], "hidrofobicidad", r["real"]] + r["ctrl"])
            fh.flush()
            if n % 200 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] proteínas {n}/{len(prot)}", flush=True)
    L = ["Prueba 1: U^3 (cubos no degenerados) de la secuencia real frente a 5 controles con el mismo espectro de Fourier", ""]
    for e in ESQUEMAS:
        grupos = defaultdict(list)
        for r in res_adn:
            nombre = r["clave"].split("|")[0]
            grupos[f"ADN {e}: {nombre}"].append((r[f"{e}_real"], r[f"{e}_ctrl"]))
        L += resumen(grupos)
    grupos = defaultdict(list)
    for r in res_prot:
        grupos["proteínas, hidrofobicidad: " + r["clave"].split("|")[0]].append((r["real"], r["ctrl"]))
    L += [""] + resumen(grupos)
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "prueba1.txt"), "w").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
