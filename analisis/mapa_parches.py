"""¿El orden cercano en C y G entre especies es sólo composición local? Y ¿dónde está a lo largo de los genes?

Antecedente (mapa_especies.py): en 132 especies, cerca(w) de C, G y la señal compleja supera a sus 19 M2 mucho más que el azar, y por el
criterio de ese script hay candidatos (C 25, 50; G 25, 50, 100). Pero ningún control de esa escalera conserva la composición LOCAL: un
M2 del genoma es homogéneo, y uno por zona sólo distingue Rep, Cap y entre genes. Un parche rico en una base subiría cerca(w) sin que
haya patrón alguno entre posiciones. Además S (sinónimos) conserva casi todo y C (codones) no: el exceso parece vivir en las dos primeras
posiciones del codón, es decir, en la secuencia de aminoácidos.

A. Control de ventanas, CRITERIO FIJADO ANTES DE CORRER. L_W: se cortan el genoma en ventanas consecutivas de W letras (con inicio al azar) y se
   barajan las letras dentro de cada ventana. Conserva la composición a escala >= W y destruye el orden exacto dentro de ella. W = 20, 50, 100; 9
   controles por especie; especies y combinaciones de mapa_especies.py. Conserva = (media L_W - media M2)/(media real - media M2), %. Como barajar quita
   también los tripletes (B queda bajo M2, unos -7 a -35 %), un valor >= 75 % en algún W significa que la composición local lo explica. Si en ningún
   W llega a 50 %, la composición local no lo explica; entre medio, en parte.
B. Dónde (exploratorio, descriptivo, sin criterio): reparto de cerca(25) por posición, en especies con Rep y Cap anotados en marco, en 10 tramos de cada gen en
   el sentido de lectura y entre genes. Enriquecimiento = (fracción del exceso en el tramo)/(fracción del genoma). Intervalo de 95 % remuestreando especies. Un
   M2 de cada genoma tratado como real da la referencia sin estructura. Ojo con la hebra: Cap suele leerse en la hebra opuesta, así que su señal C
   del genoma es G en su ARN mensajero.

Uso (2 procesos, ~10 min):
    python analisis/mapa_parches.py
Escribe analisis/resultados/mapa_parches.txt.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
import mapa_cerca_lejos as m                                                # noqa: E402
import mapa_especies as me                                                  # noqa: E402
from que_detecta_u3 import cds                                              # noqa: E402

VENTANAS = (20, 50, 100)
KV = 9
W_POS = 25
NB = 10


def barajar_ventanas(idx, W, rng):
    N = len(idx)
    r = int(rng.integers(N))
    s = np.roll(idx, -r).copy()
    for a in range(0, N, W):
        s[a:a + W] = rng.permutation(s[a:a + W])
    return np.roll(s, r)


def tarea_a(args):
    acc, idx, sen, semilla = args
    rng = np.random.default_rng(semilla)
    return acc, sen, {W: np.mean([me.valores_cerca(m.senal(barajar_ventanas(idx, W, rng), sen)) for _ in range(KV)], 0) for W in VENTANAS}


def aporte_por_posicion(f, w=W_POS):
    """c(x): reparto de cerca(w) por posición. La suma de c es cerca(w); cada casilla se atribuye a la esquina x."""
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    c = np.zeros(N)
    for h1 in range(1, w + 1):
        g = f*np.conj(np.roll(f, -h1))
        for h2 in range(1, w + 1):
            D = g*np.conj(np.roll(g, -h2))
            C = D.sum()
            c += 2*2*(np.real(np.conj(C)*D) - np.abs(D)**2)/norma
    return c


def tramos(N, genes):
    """Etiqueta cada posición con su tramo: (gen, 0..NB-1 en sentido de lectura) o -1 entre genes u otros."""
    et = np.full(N, -1)
    tipos = {"Rep": 0, "Cap": NB}
    for a, b, hebra, tipo in genes:
        if tipo in tipos and (b - a) % 3 == 0:
            rel = (np.arange(b - a)*NB)//(b - a)
            et[a:b] = tipos[tipo] + (rel if hebra == 1 else rel[::-1])
    return et


def tarea_b(args):
    acc, idx, genes, sen, semilla = args
    rng = np.random.default_rng(semilla)
    N = len(idx)
    et = tramos(N, genes)
    bins = lambda v: np.bincount(et + 1, weights=v, minlength=2*NB + 1)
    frac = np.bincount(et + 1, minlength=2*NB + 1)/N
    M2 = [m.senal(markov(idx, 2, rng), sen) for _ in range(5)]
    base = np.mean([me.valores_cerca(f)[np.searchsorted(m.WS, W_POS)] for f in M2])
    real = aporte_por_posicion(m.senal(idx, sen)) - base/N
    nulo = aporte_por_posicion(M2[0]) - base/N
    return acc, sen, bins(real), bins(nulo), frac


def main():
    t0 = time.time()
    esp = me.elegir()
    tr = {k: me.tramo_mas_largo(v[2]) for k, v in esp.items()}
    principal = [k for k in esp if tr[k][0] < 20]
    D = {k: dict(np.load(os.path.join(me.SALIDA, esp[k][0] + ".npz"))) for k in principal}
    pasan = [("C", p) for p in ("cerca10", "cerca25", "cerca50", "cerca100", "cerca150")] + [("G", p) for p in ("cerca10", "cerca25", "cerca50", "cerca100")] + [(m.PP, p) for p in ("cerca10", "cerca25", "cerca50", "cerca100")]
    regs = me.regs_genbank({esp[k][0] for k in principal})
    genes = {k: cds(regs[esp[k][0]], len(esp[k][2])) if esp[k][0] in regs else [] for k in principal}
    con_genes = [k for k in principal if {"Rep", "Cap"} <= {t for a, b, h, t in genes[k] if (b - a) % 3 == 0}]
    L = [f"¿Es composición local? {len(principal)} especies, {KV} controles por ventana W. Conserva % del exceso sobre M2 (>= 75 explica, < 50 no explica en ningún W).", ""]
    resA, resB = {}, {}
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        futs = [ex.submit(tarea_a, (esp[k][0], esp[k][2], s, 700000 + 1000*me.SENALES.index(s) + j)) for s in ("C", "G", m.PP) for j, k in enumerate(principal)]
        for n, fu in enumerate(as_completed(futs), 1):
            a, s, d = fu.result()
            resA[(a, s)] = d
            if n % 40 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] parte A {n}/{len(futs)}", flush=True)
        futs = [ex.submit(tarea_b, (esp[k][0], esp[k][2], genes[k], s, 800000 + j)) for s in ("C", "G") for j, k in enumerate(con_genes)]
        for n, fu in enumerate(as_completed(futs), 1):
            a, s, r, nu, fr = fu.result()
            resB[(a, s)] = (r, nu, fr)
            if n % 40 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] parte B {n}/{len(futs)}", flush=True)
    L.append("A. Control de ventanas.")
    L.append(f"   {'señal':20s} {'banda':10s} {'exceso':>10s} " + " ".join(f"{'W=' + str(W):>7s}" for W in VENTANAS) + "   lectura")
    for s, p in pasan:
        i = me.PARTES.index(p)
        base = np.array([D[k][s + "_M2"][:, i].mean() for k in principal])
        real = np.array([D[k][s + "_real"][i] for k in principal])
        exc = np.mean(real - base)
        ret = [100*np.mean([resA[(esp[k][0], s)][W][i] - b for k, b in zip(principal, base)])/exc for W in VENTANAS]
        lect = "composición local lo explica" if max(ret) >= 75 else "no lo explica" if max(ret) < 50 else "en parte"
        L.append(f"   {s:20s} {p:10s} {exc*1e6:+8.3f}e-6 " + " ".join(f"{r:7.0f}" for r in ret) + "   " + lect)
    L += ["", f"B. Dónde está cerca({W_POS}), en {len(con_genes)} especies con Rep y Cap anotados en marco (exploratorio). Enriquecimiento por tramo, sentido de lectura de cada gen.",
          "   (1 = reparto según el largo; entre corchetes, 95 % remuestreando especies; 'nulo' = un M2 tratado como real.)"]
    rng = np.random.default_rng(1)
    nombres = ["entre genes y otros"] + [f"Rep {10*j}-{10*j + 10} %" for j in range(NB)] + [f"Cap {10*j}-{10*j + 10} %" for j in range(NB)]
    for s in ("C", "G"):
        accs = [esp[k][0] for k in con_genes]
        R = np.array([resB[(a, s)][0] for a in accs])
        Nu = np.array([resB[(a, s)][1] for a in accs])
        Fr = np.array([resB[(a, s)][2] for a in accs])
        def enr(M, idxs):
            return (M[idxs].sum(0)/M[idxs].sum())/Fr[idxs].mean(0)
        puntual = enr(R, np.arange(len(accs)))
        muestras = np.array([enr(R, rng.integers(len(accs), size=len(accs))) for _ in range(1000)])
        lo, hi = np.percentile(muestras, [2.5, 97.5], axis=0)
        nulo = enr(Nu, np.arange(len(accs)))
        L.append(f"   Señal {s} (del genoma): exceso total {R.sum(1).mean()*1e6:+.3f}e-6 por especie; nulo {Nu.sum(1).mean()*1e6:+.3f}e-6.")
        for j, n in enumerate(nombres):
            L.append(f"      {n:22s} {puntual[j]:6.2f} [{lo[j]:5.2f},{hi[j]:5.2f}]   nulo {nulo[j]:6.2f}   ({100*Fr[:, j].mean():4.1f} % del genoma)")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_parches.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
