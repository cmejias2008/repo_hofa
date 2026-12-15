"""Recalcula cifras sin sorteo del informe y el reparto por capas del orden cercano.

Datos: notebook_presentacion/datos/. Cada linea da el valor recalculado y, entre corchetes, el que aparece en el informe.

Uso:  python analisis/numeros_informe.py [exactas | capas | todo]
Requiere numpy.
"""
import csv
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = next(d for d in (os.path.join(RAIZ, c, "datos") for c in ("notebook_presentacion",)) if os.path.isdir(d))
COMPLEJAS = {"fuerte/debil": [1, 1j, -1j, -1], "purina/pirimidina": [1, 1j, -1, -1j], "amino/ceto": [1, -1, 1j, -1j]}


def decir(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ lectura
def fasta(nombre):
    out, clave = {}, None
    for l in open(os.path.join(DATOS, nombre), encoding="utf-8"):
        if l.startswith(">"):
            clave = l[1:].split()[0]; out[clave] = []
        else:
            out[clave].append(l.strip())
    return {k: np.array(["ACGT".index(c) for c in "".join(v)], np.int8) for k, v in out.items()}


def tsv(nombre):
    return list(csv.DictReader(open(os.path.join(DATOS, nombre), encoding="utf-8"), delimiter="\t"))


# ------------------------------------------------------------------ normas y parte de orden
def u2_4(f):
    return float((np.abs(np.fft.fft(f)/f.size)**4).sum())


def u3_8(f):
    """||f||_{U^3}^8 exacta: promedio sobre h de ||Delta_h f||_{U^2}^4, usando la simetria h <-> -h."""
    N = f.size
    M = N//2
    x = np.arange(N)
    tot = 0.0
    for a in range(0, M + 1, 256):
        h = np.arange(a, min(a + 256, M + 1))
        G = f[(x[None] + h[:, None]) % N]*np.conj(f)[None]
        v = (np.abs(np.fft.fft(G, axis=1)/N)**4).sum(1)
        tot += (v*np.where((h == 0) | (2*h == N), 1, 2)).sum()
    return tot/N


def corte(f):
    """(U^3^8, D, R) con la formula exacta de la proposicion del corte."""
    N = f.size
    g = np.abs(f)**2
    D = (3*N**3*u2_4(g) - 3*(g**2).sum()**2 + (g**4).sum())/N**4
    u = u3_8(f)
    return u, D, u - D


# ------------------------------------------------------------------ etapas
def exactas():
    decir("== Cifras sin sorteo")
    for nombre, A in (("A", [0, 1, 2, 4, 7]), ("B", [0, 1, 3, 5, 6])):
        f = np.zeros(12); f[A] = 1; f -= 5/12
        decir(f"Z/12, {nombre}: U2 {u2_4(f)**.25:.4f} [0,2819]; U3^8 x 12^8 = {u3_8(f)*12**8:.1f} [A 489001, B 611881]; U3 {u3_8(f)**.125:.4f}")
    rho = (5**.5 - 1)/2
    f = (((.137 + np.arange(509)*rho) % 1) >= 1 - rho).astype(float)
    decir(f"rotacion: unos {int(f.sum())} [314]"); f -= f.mean()
    rng = np.random.default_rng(0)
    P = [rng.permutation(f) for _ in range(199)]
    u, D, R = corte(f)
    rp = [abs(c[2])/c[1] for c in map(corte, P)]
    decir(f"rotacion: U2 {u2_4(f)**.25:.4f} [0,2802]; permutada {np.mean([u2_4(g)**.25 for g in P]):.4f} [0,1216]; R/D {R/D:.1f} [11]; "
          f"permutada |R|/D mediana {np.median(rp):.4f} [< 0,01]")
    a = np.array(COMPLEJAS["purina/pirimidina"])*np.exp(1j*np.pi/4)
    b = np.exp(1j*np.pi/4*np.array([1, 3, -3, -1]))
    decir("codificacion de espejo = purina/pirimidina por e^{i pi/4}:", np.allclose(a, b))
    u, D, R = corte(np.array(COMPLEJAS["purina/pirimidina"])[fasta("diez_especies_300.fasta")["MW757319.1"]])
    decir(f"MW757319.1: U3^8 {u:.7f} [0,0015011]; D {D:.7f} [0,0014993]; R {R:.3e} [1,84e-6]")


def etapa_capas():
    decir("\n== Capas del orden cercano (tabla guardada de las 88 especies)")
    m = {}
    for r in tsv("marco_resultados_guardados.tsv"):
        m.setdefault((r["senal"], r["version"]), {}).setdefault(r["acceso"], []).append(float(r["cerca(25)"]))
    decir("versiones guardadas:", sorted({k[1] for k in m}))
    for b, inf in (("C", "19, 25 - 1, 56"), ("G", "7, 24 + 1, 68")):
        M = {v: np.mean([np.mean(x) for x in m[(b, v)].values()]) for (c, v) in m if c == b}
        T = M["real"] - M["B"]
        v = [M["M2"] - M["B"], M["Marco"] - M["M2"], M["real"] - M["Marco"]]
        decir(f"senal {b}: tripletes, zonas + ritmo de los codones, lo que queda: " + ", ".join(f"{100*x/T:.0f}" for x in v) + f" % [{inf}]")


if __name__ == "__main__":
    E = {"exactas": exactas, "capas": etapa_capas}
    pedida = sys.argv[1] if len(sys.argv) > 1 else "todo"
    t0 = time.time()
    for k, f in E.items():
        if pedida in (k, "todo"):
            f()
    decir(f"\nTiempo {time.time() - t0:.0f} s")
