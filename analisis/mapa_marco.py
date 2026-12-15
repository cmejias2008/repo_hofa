"""¿Qué parte de lo que U^3 ve de cerca viene de los tripletes, del marco de lectura, y qué queda?

Antecedente (mapa_promedio.py): al promediar entre especies, C y G muestran una firma a distancia 3: la fila h = 3 y las casillas (3,3), (6,6), (9,9). Distancia 3 es el paso de los codones,
pero M2 no conoce el marco de lectura: es una sola cadena para todo el genoma. Nada se etiqueta aquí como trivial: que U^3 vea tripletes o el ritmo de codones sin que se le pida también
dice qué mide. La pregunta es cuánto de lo que ve se reparte en cada nivel.

Especies: las de mapa_especies.py sin tramos iguales >= 20 y con Rep y Cap anotados en marco. Señales C y G. Medidas, de la casilla V(h1, h2) con saltos <= 100:
  fila 3 (h1 = 3); diagonal 3 ((3,3)+(6,6)+(9,9)); múltiplos de 3 (ambos saltos múltiplos de 3); cerca(25); cerca(100).
Escalera de versiones fabricadas, cada una conserva más:
  B: letras barajadas (sólo composición).  M2: tripletes en todo el genoma.  R: tripletes por zona (Rep, Cap, fuera).
  Marco: dentro de Rep y Cap, cadena de orden 2 distinta por posición del codón, ajustada en el sentido de lectura (conserva uso de codones y el ritmo de 3); fuera, M2 de esa zona.
  Marco+fuera: igual, pero con las letras REALES fuera de Rep y Cap.
  F: fases de Fourier al azar (conserva todo el espectro, incluida la frecuencia 1/3).
Quitar, sobre el genoma real: QuitarGenes = revolver las 3 letras dentro de cada codón de Rep y Cap (borra el marco, conserva la composición muy local). QuitarFuera = lo mismo en tríos fuera de Rep y Cap.

CRITERIO, fijado antes de mirar los genomas reales, por señal y medida: el marco lo explica si Marco conserva >= 75 % del exceso sobre M2 y las especies cuyo valor real supera a sus 9 Marco no exceden al azar (binomial con 0,10, p > 0,001). No lo
explica si conserva < 50 %. Entre medio, en parte. Además, descriptivo: reparto de lo que U^3 ve sobre el desorden: (M2 - B), (Marco - M2), (real - Marco), como % de (real - B).

VALIDACIÓN: (a) genoma fabricado cuya única estructura es Marco tratado como real: ¿produce la firma sobre M2? Marco debe conservarla cerca de 100 %, sin exceder al azar. (b) Lo mismo con un patrón plantado C en (x, x+3, x+7, x+10) en 40
sitios: en la casilla (3,7), Marco NO debe explicarlo.

Uso (2 procesos, ~20 min): python analisis/mapa_marco.py
Escribe analisis/resultados/mapa_marco/ y mapa_marco.txt.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import fases_aleatorias, markov                           # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
import mapa_cerca_lejos as m                                                # noqa: E402
import mapa_especies as me                                                  # noqa: E402
from mapa_orden import generar                                              # noqa: E402
from mapa_promedio import mapa_cerca, plantar                               # noqa: E402
from que_detecta_u3 import COMP, cds, zonas                                 # noqa: E402

SALIDA = os.path.join(co.SALIDA, "mapa_marco")
SENALES = ("C", "G")
K = {"B": 9, "M2": 19, "R": 9, "Marco": 9, "Marco+fuera": 9, "F": 9, "QuitarGenes": 9, "QuitarFuera": 9}
MEDIDAS = ["fila 3", "diagonal 3", "múltiplos de 3", "cerca(25)", "cerca(100)", "casilla (3,7)"]
R3 = (np.arange(1, 101) % 3 == 0)


def medidas(V):
    return np.array([V[2, :].sum(), V[2, 2] + V[5, 5] + V[8, 8], V[np.ix_(R3, R3)].sum(), V[:25, :25].sum(), V.sum(), V[2, 6]])


def genes_en_marco(genes):
    return [g for g in genes if g[3] in ("Rep", "Cap") and (g[1] - g[0]) % 3 == 0]


def mascara_fuera(N, genes):
    m_ = np.ones(N, bool)
    for a, b, _, _ in genes_en_marco(genes):
        m_[a:b] = False
    return m_


def cadena_marco(gen, rng):
    """Cadena de orden 2 con una tabla por posición del codón; gen en el sentido de lectura."""
    n = len(gen)
    cuentas = np.zeros((3, 16, 4))
    ctx = gen[:-2]*4 + gen[1:-1]
    np.add.at(cuentas, (np.arange(2, n) % 3, ctx, gen[2:]), 1)
    tot = cuentas.sum(2, keepdims=True)
    acum = (np.cumsum(cuentas, 2)/np.where(tot > 0, tot, 1)).tolist()
    tiene = (tot[..., 0] > 0).tolist()
    por_pos = [np.bincount(gen[(np.arange(n) % 3) == p], minlength=4)/np.sum((np.arange(n) % 3) == p) for p in range(3)]
    out = np.empty(n, dtype=np.int64)
    out[:2] = gen[:2]
    u = rng.random(n).tolist()
    c = int(out[0]*4 + out[1])
    for i in range(2, n):
        p = i % 3
        if tiene[p][c]:
            fila = acum[p][c]
            b = 0
            while b < 3 and fila[b] < u[i]:
                b += 1
        else:
            b = int(rng.choice(4, p=por_pos[p]))
        out[i] = b
        c = (c % 4)*4 + b
    return out


def rehacer_genes_marco(x, idx, genes, rng):
    for a, b, h, _ in genes_en_marco(genes):
        seg = idx[a:b] if h == 1 else COMP[idx[a:b]][::-1]
        nuevo = cadena_marco(seg, rng)
        x[a:b] = nuevo if h == 1 else COMP[nuevo][::-1]
    return x


def marco(idx, genes, rng, fuera_real=False):
    x = idx.copy()
    rehacer_genes_marco(x, idx, genes, rng)
    if not fuera_real:
        f = mascara_fuera(len(idx), genes)
        if f.sum() >= 12:
            x[f] = markov(idx[f], 2, rng)
    return x


def revolver_trios(v, rng):
    n = len(v) - len(v) % 3
    t = v[:n].reshape(-1, 3)
    o = rng.random(t.shape).argsort(1)
    s = v.copy()
    s[:n] = np.take_along_axis(t, o, 1).ravel()
    return s


def quitar(idx, genes, rng, donde):
    x = idx.copy()
    if donde == "genes":
        for a, b, _, _ in genes_en_marco(genes):
            x[a:b] = revolver_trios(idx[a:b], rng)
    else:
        f = np.flatnonzero(mascara_fuera(len(idx), genes))
        x[f] = revolver_trios(idx[f], rng)
    return x


def version(t, idx, genes, et, sen, rng):
    if t == "F":
        return fases_aleatorias(m.senal(idx, sen), rng)
    if t == "Marco":
        s = marco(idx, genes, rng)
    elif t == "Marco+fuera":
        s = marco(idx, genes, rng, fuera_real=True)
    elif t == "QuitarGenes":
        s = quitar(idx, genes, rng, "genes")
    elif t == "QuitarFuera":
        s = quitar(idx, genes, rng, "fuera")
    else:
        s = generar(t, idx, genes, et, rng)
    return m.senal(s, sen)


def tarea(args):
    etq, idx, genes, sen, semilla, tipos = args
    rng = np.random.default_rng(semilla)
    et = zonas(len(idx), genes)
    d = {"real": medidas(mapa_cerca(m.senal(idx, sen)))}
    for t in tipos:
        d[t] = np.array([medidas(mapa_cerca(version(t, idx, genes, et, sen, rng))) for _ in range(K[t])])
    return etq, d


def resumen(R, tipos, sen, medidas_ver=range(5)):
    """R: lista de resultados. Tabla por medida: % conservado sobre M2, reparto sobre B y rangos."""
    L = []
    n = len(R)
    real = np.array([d["real"] for d in R])
    m2 = np.array([d["M2"] for d in R])
    x_m2 = (real > m2.max(1)).sum(0)
    base = m2.mean(1)
    exc = (real - base).mean(0)
    media = {t: np.array([d[t] for d in R]).mean(1) for t in tipos if t != "M2"}
    otros = [t for t in tipos if t != "M2"]
    L.append(f"   {'medida':16s} {'especies sobre M2':>18s} " + " ".join(f"{t:>11s}" for t in otros) + f" {'sobre Marco':>12s}   lectura")
    for j in medidas_ver:
        ret = {t: 100*(media[t][:, j] - base[:, j]).mean()/exc[j] for t in otros}
        lect = ""
        xm = ""
        if "Marco" in tipos:
            ma = np.array([d["Marco"] for d in R])
            xr = int((real[:, j] > ma[:, :, j].max(1)).sum())
            pr = float(binom.sf(xr - 1, n, 0.1))
            xm = f"{xr}/{n}"
            lect = "el marco lo explica" if ret["Marco"] >= 75 and pr > 1e-3 else "no lo explica" if ret["Marco"] < 50 else "en parte"
        L.append(f"   {MEDIDAS[j]:16s} {x_m2[j]:>8d}/{n} (az {0.05*n:.1f}) " + " ".join(f"{ret[t]:10.0f}%" for t in otros) + f" {xm:>12s}   {lect}")
    if "B" in tipos and "Marco" in tipos:
        L.append("   Reparto de lo que U^3 ve sobre el desorden total (B), en % de (real - B):")
        for j in medidas_ver:
            b = media["B"][:, j].mean()
            r_ = real[:, j].mean()
            tot = r_ - b
            L.append(f"      {MEDIDAS[j]:16s} tripletes {100*(base[:, j].mean() - b)/tot:5.0f} %   marco {100*(media['Marco'][:, j].mean() - base[:, j].mean())/tot:5.0f} %   resto {100*(r_ - media['Marco'][:, j].mean())/tot:5.0f} %")
    return L


def main():
    os.makedirs(SALIDA, exist_ok=True)
    t0 = time.time()
    esp = me.elegir()
    principal = [k for k, v in esp.items() if me.tramo_mas_largo(v[2])[0] < 20]
    regs = me.regs_genbank({esp[k][0] for k in principal})
    genes = {k: cds(regs[esp[k][0]], len(esp[k][2])) if esp[k][0] in regs else [] for k in principal}
    con = [k for k in principal if {"Rep", "Cap"} <= {g[3] for g in genes_en_marco(genes[k])}]
    L = [f"Tripletes, marco de lectura y lo que queda en lo que U^3 ve de cerca. {len(con)} especies con Rep y Cap anotados en marco (criterios en el encabezado de mapa_marco.py).",
         "Columnas: % del exceso sobre M2 que conserva cada versión.", ""]
    rng = np.random.default_rng(77)
    tipos = list(K)
    res = {}
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        L.append("VALIDACIÓN")
        val = ["B", "M2", "Marco"]
        fabricados = {k: marco(esp[k][2], genes[k], rng) for k in con}
        futs = [ex.submit(tarea, (("solo", k), fabricados[k], genes[k], "C", 1500000 + j, val)) for j, k in enumerate(con)]
        futs += [ex.submit(tarea, (("plant", k), plantar(fabricados[k], 40, rng), genes[k], "C", 1510000 + j, val)) for j, k in enumerate(con)]
        rv = {}
        for n, fu in enumerate(as_completed(futs), 1):
            e, d = fu.result()
            rv[e] = d
            if n % 40 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] validación {n}/{len(futs)}", flush=True)
        L.append("   (a) Sólo marco, tratado como real, señal C:")
        L += resumen([rv[("solo", k)] for k in con], val, "C")
        L.append("   (b) Marco más patrón plantado en la casilla (3,7), señal C:")
        L += resumen([rv[("plant", k)] for k in con], val, "C", medidas_ver=[5])
        L.append("")
        print("\n".join(L), flush=True)
        ruta = lambda a, s: os.path.join(SALIDA, f"{a}__{s}.npz")
        tr = [((esp[k][0], s), esp[k][2], genes[k], s, 1600000 + 1000*SENALES.index(s) + j, tipos) for s in SENALES for j, k in enumerate(con) if not os.path.exists(ruta(esp[k][0], s))]
        for n, fu in enumerate(as_completed([ex.submit(tarea, t) for t in tr]), 1):
            (a, s), d = fu.result()
            np.savez_compressed(ruta(a, s), **d)
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] reales {n}/{len(tr)}", flush=True)
    L.append("RESULTADOS")
    for s in SENALES:
        R = [dict(np.load(ruta(esp[k][0], s))) for k in con]
        L.append(f"Señal {s}:")
        L += resumen(R, tipos, s)
        L.append("")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_marco.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
