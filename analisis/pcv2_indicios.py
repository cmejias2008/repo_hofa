"""Indicios: ¿U^3 ve orden de largo alcance en los genomas de PCV2? ¿Dónde vive el orden que detecta?

Usa los 466 genomas de pcv2_genotipos.tsv y la codificación purina-pirimidina (salvo en la parte 2,
que usa las tres). Todas las U^3 van sin la parte de los cubos degenerados (E_nd).

0. Alineación de origen: cada registro corta el anillo en un punto distinto. Se gira cada genoma (y se
   toma su complementaria inversa si conviene) para que coincida lo mejor posible con un genoma de
   referencia, por correlación vía FFT. Así las regiones de distintos genomas se corresponden.
1. Dónde vive: el genoma alineado se divide en 4 regiones; en cada una se compara E_nd real con la de
   la misma región barajada (2 veces), y se clasifican genotipos con la E_nd de cada región.
2. Largo alcance: el genoma se corta en 4 y en 8 trozos que se reordenan (sin rotar). Los conteos de
   palabras de 3 letras casi no cambian. Si la E_nd tampoco cambia y sigue clasificando igual, la
   información de U^3 es local; si cambia o deja de clasificar, U^3 ve el orden a gran escala.

Uso (2 procesos, ~15 min):
    python analisis/pcv2_indicios.py
Escribe analisis/resultados/pcv2_indicios.txt.
"""
import csv
import itertools
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import Dominio, norma_gowers                              # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from genotipos_pcv2_u3 import ESQUEMAS, SALIDA, evaluar                     # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP = np.array([3, 2, 1, 0])                                                # A<->T, C<->G
ORDEN4 = [0, 2, 1, 3]
ORDEN8 = [0, 4, 2, 6, 1, 5, 3, 7]


def e_nd(idx, esquema="purina-pirimidina"):
    f = codificar_enteros(idx, esquema)
    N = len(f)
    q = (1 - 1/N)**3
    u = norma_gowers(f, 3, Dominio.para(np.zeros(N), ciclico=True))
    return (u**8 - (1 - q))/q


def alinear(idx, ref):
    """Gira idx (o su complementaria inversa) para que se parezca lo más posible a ref."""
    mejor = (-np.inf, idx)
    r = codificar_enteros(ref, "purina-pirimidina")
    for cand in (idx, COMP[idx][::-1]):
        f = codificar_enteros(cand, "purina-pirimidina")
        M = len(f) + len(r)
        c = np.fft.ifft(np.fft.fft(np.concatenate([f, f]), 2*M) * np.conj(np.fft.fft(r, 2*M)))[:len(f)]
        k = int(np.argmax(np.real(c)))
        if np.real(c[k]) > mejor[0]:
            mejor = (np.real(c[k]), np.roll(cand, -k))
    return mejor[1]


def trozos(idx, orden):
    partes = np.array_split(idx, len(orden))
    return np.concatenate([partes[i] for i in orden])


def palabras3(idx):
    s = np.concatenate([idx, idx[:2]])
    codigos = s[:-2]*16 + s[1:-1]*4 + s[2:]
    return np.bincount(codigos, minlength=64)/len(idx)


def tarea(args):
    acc, idx, semilla = args
    rng = np.random.default_rng(semilla)
    out = {"acceso": acc}
    for r, seg in enumerate(np.array_split(idx, 4)):                         # parte 1
        out[f"reg{r}_real"] = e_nd(seg)
        out[f"reg{r}_barajado"] = float(np.mean([e_nd(rng.permutation(seg)) for _ in range(2)]))
        out[f"reg{r}_barajado_max"] = float(np.max([e_nd(rng.permutation(seg)) for _ in range(2)]))
    for nombre, orden in (("t4", ORDEN4), ("t8", ORDEN8)):                   # parte 2
        reord = trozos(idx, orden)
        for e in ESQUEMAS:
            out[f"{nombre}_{e}"] = e_nd(reord, e)
        out[f"{nombre}_dif_palabras"] = float(np.abs(palabras3(reord) - palabras3(idx)).sum())
    for e in ESQUEMAS:
        out[f"real_{e}"] = e_nd(idx, e)
    return out


def main():
    t0 = time.time()
    F = list(csv.DictReader(open(os.path.join(SALIDA, "pcv2_genotipos.tsv")), delimiter="\t"))
    accesos = {f["acceso"] for f in F}
    seqs, acc = {}, None
    for linea in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genomas.fasta")):
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            if acc in accesos:
                seqs[acc] = []
        elif acc in seqs:
            seqs[acc].append(linea.strip().upper())
    idxs = {a: a_enteros("".join(v)) for a, v in seqs.items()}
    ref = idxs[next(f["acceso"] for f in F if f["genotipo"] == "b")]
    alineados = {a: alinear(v, ref) for a, v in idxs.items()}
    print(f"[{time.strftime('%H:%M:%S')}] {len(alineados)} genomas alineados al mismo origen", flush=True)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        res = {r["acceso"]: r for r in ex.map(tarea, [(f["acceso"], alineados[f["acceso"]], 500 + i)
                                                     for i, f in enumerate(F)], chunksize=8)}
    print(f"[{time.strftime('%H:%M:%S')}] cálculo listo ({(time.time() - t0)/60:.1f} min)", flush=True)
    y = np.array([f["genotipo"] for f in F])
    clases = sorted(set(y))
    col = lambda n: np.array([res[f["acceso"]][n] for f in F], float)
    rng = np.random.default_rng(0)
    L = ["1. ¿Dónde vive el orden? (genomas alineados, 4 regiones de ~440 letras, purina-pirimidina; E_nd x10^5)"]
    for r in range(4):
        real, bar, bmax = col(f"reg{r}_real"), col(f"reg{r}_barajado"), col(f"reg{r}_barajado_max")
        m, por = evaluar(real[:, None], y, clases, rng)
        mx, _ = evaluar((real - bar)[:, None], y, clases, rng)
        L.append(f"  región {r+1}: real {1e5*real.mean():+.2f}  barajada {1e5*bar.mean():+.2f}  exceso {1e5*(real-bar).mean():+.2f}"
                 f" | real > ambas barajadas en {np.mean(real > bmax):.2f} | clasifica genotipos: E_nd {m:.2f}, exceso {mx:.2f}"
                 f" | medias por genotipo: " + ", ".join(f"{c} {1e5*real[y == c].mean():+.2f}" for c in clases))
    m4, _ = evaluar(np.column_stack([col(f"reg{r}_real") for r in range(4)]), y, clases, rng)
    L.append(f"  las 4 regiones juntas: {m4:.2f}")
    L += ["", "2. ¿Ve U3 el orden de largo alcance? (trozos reordenados, sin rotar)"]
    real3 = np.column_stack([col(f"real_{e}") for e in ESQUEMAS])
    mr, _ = evaluar(real3, y, clases, rng)
    L.append(f"  genomas originales (3 codificaciones): clasifica {mr:.2f}")
    for nombre, n in (("t4", 4), ("t8", 8)):
        X = np.column_stack([col(f"{nombre}_{e}") for e in ESQUEMAS])
        m, _ = evaluar(X, y, clases, rng)
        corr = [np.corrcoef(col(f"real_{e}"), col(f"{nombre}_{e}"))[0, 1] for e in ESQUEMAS]
        cambio = [np.mean(np.abs(col(f"{nombre}_{e}") - col(f"real_{e}")))/np.std(col(f"real_{e}")) for e in ESQUEMAS]
        L.append(f"  {n} trozos reordenados: clasifica {m:.2f} | correlación con la original " +
                 ", ".join(f"{c:.2f}" for c in corr) + " | cambio medio (en desviaciones típicas entre genomas) " +
                 ", ".join(f"{c:.2f}" for c in cambio) +
                 f" | cambio en palabras de 3 letras (suma de diferencias de frecuencia) {col(nombre + '_dif_palabras').mean():.4f}")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "pcv2_indicios.txt"), "w").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
