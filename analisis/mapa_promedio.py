"""El mapa cercano de U^3 promediado entre especies independientes: ¿qué patrón hay detrás del orden en C y G?

Antecedente: en 132 especies, cerca(w) de C y G supera a sus controles mucho más que el azar (mapa_especies.py), no lo explica la composición local
(mapa_parches.py) y se concentra fuera de Rep y Cap y al inicio de Cap (exploratorio). En un solo genoma una casilla tiene muy poco poder. Las casillas miran
distancias y no posiciones, así que se pueden comparar entre especies sin alinear: si un patrón es común, debería aparecer al sumar especies.

Medida: casillas V(h1, h2) con 1 <= h1 <= h2 <= 100 (5050 distintas), señales C y G, 19 controles M2 por especie, las 132 especies sin tramos iguales >= 20.
X(h1, h2) = especies cuyo valor real supera a sus 19 controles. Bajo azar, X ~ Binomial(132, 0,05): es exacto porque real y controles serían intercambiables.

VALIDACIÓN (antes de los reales): (a) sin estructura (un M2 tratado como real): ninguna casilla pasa; (b) patrón plantado C en (x, x+3, x+7, x+10) en n sitios por
genoma, n = 10, 20, 40 (en un genoma solo hacían falta unos 160): debe pasar la casilla (3, 7) desde algún n.

CRITERIOS, fijados antes de mirar los genomas reales:
(1) Casilla común: p <= 0,05/(2*5050). Fila común: p <= 0,05/(2*100).
(2) Réplica sin sesgo de selección: especies divididas al azar en dos mitades; las 20 casillas con mayor X en una se evalúan en la otra. Se repite si su X medio
    supera claramente lo esperado (binomial p <= 0,001; optimista, porque las casillas no son independientes).
(3) Palabras cortas: en esas casillas, evaluado en la otra mitad, M3 o M4 "explican" si conservan >= 75 % del exceso sobre M2.
(4) Causa por zona, en especies con Rep y Cap en marco, con cerca(25). Zonas: fuera de Rep y Cap; primer 10 % de Cap; las dos juntas. BORRAR: barajar las letras de la zona.
    BLOQUE: barajar un bloque del mismo largo en otro lugar. IMPLANTAR: control M2 con las letras reales de la zona. Es causa si borrar deja <= 25 %, el bloque conserva
    >= 75 % e implantar recupera >= 50 %. Ojo: las zonas se eligieron mirando estos mismos datos (mapa_parches.py); esto confirma el mecanismo, no es una réplica independiente.
Lectura de letras y cercanía al origen de replicación: descriptivas.

Uso (2 procesos, ~20 min): python analisis/mapa_promedio.py
Escribe analisis/resultados/mapa_promedio.txt y mapa_promedio.npz.
"""
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.mapa_u3 import conteo_patrones                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
import mapa_cerca_lejos as m                                                # noqa: E402
import mapa_especies as me                                                  # noqa: E402
from mapa_parches import NB, aporte_por_posicion, tramos                    # noqa: E402
from que_detecta_u3 import COMP, cds                                        # noqa: E402

W = 100
KM2, KPAL, KZ = 19, 9, 5
SENALES = ("C", "G")
LETRA = {"C": 1, "G": 2}
PATRON_ORIGEN = re.compile("TA[AGT]TATTAC|TAATACTAT|TAGTATTAC|TATTATTAC")


def mapa_cerca(f):
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    hs = np.arange(1, W + 1)
    V = np.zeros((W, W), dtype=np.float32)
    for h in hs:
        g = f*np.conj(np.roll(f, -int(h)))
        ac = np.fft.ifft(np.abs(np.fft.fft(g))**2)
        r = np.fft.ifft(np.abs(np.fft.fft(np.abs(g)**2))**2).real[hs]
        V[h - 1] = 4*(np.abs(ac[hs])**2 - r)/norma
    return V


def tarea_mapa(args):
    etq, idx, sen, semilla, palabras = args
    rng = np.random.default_rng(semilla)
    real = mapa_cerca(m.senal(idx, sen))
    C = np.array([mapa_cerca(m.senal(markov(idx, 2, rng), sen)) for _ in range(KM2)])
    media = C.mean(0)
    d = dict(gana=real > C.max(0), exc=real - media, z=(real - media)/C.std(0, ddof=1),
             gana_fila=real.sum(1) > C.sum(2).max(0))
    if palabras:
        for k in (3, 4):
            d[f"M{k}"] = np.mean([mapa_cerca(m.senal(markov(idx, k, rng), sen)) for _ in range(KPAL)], 0) - media
    return etq, d


def cerca25(s, sen):
    return float(m.cerca(m.medir_cerca(m.senal(s, sen))[0], 25))


def tarea_zona(args):
    acc, idx, genes, sen, semilla = args
    rng = np.random.default_rng(semilla)
    N = len(idx)
    et = tramos(N, genes)
    zonas = {"fuera de Rep y Cap": et == -1, "inicio de Cap": et == NB, "las dos juntas": (et == -1) | (et == NB)}
    out = {}
    for nz, mask in zonas.items():
        n = int(mask.sum())
        resto = np.flatnonzero(~mask)
        if n < 12 or n > len(resto):
            continue
        bo, bl, im = [], [], []
        for _ in range(KZ):
            x = idx.copy()
            x[mask] = rng.permutation(idx[mask])
            bo.append(cerca25(x, sen))
            y = idx.copy()
            pos = resto[(int(rng.integers(len(resto))) + np.arange(n)) % len(resto)]
            y[pos] = rng.permutation(idx[pos])
            bl.append(cerca25(y, sen))
            z = markov(idx, 2, rng)
            z[mask] = idx[mask]
            im.append(cerca25(z, sen))
        out[nz] = (float(np.mean(bo)), float(np.mean(bl)), float(np.mean(im)))
    return acc, sen, out


def triangulo():
    return np.triu_indices(W)


def resumen_casillas(G):
    """G: especies x W x W booleano. Devuelve X y los p por casilla."""
    X = G.sum(0)
    return X, binom.sf(X - 1, G.shape[0], 0.05)


def correr(ex, tareas, etiqueta):
    res = {}
    for n, fu in enumerate(as_completed([ex.submit(tarea_mapa, t) for t in tareas]), 1):
        et, d = fu.result()
        res[et] = d
        if n % 40 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {etiqueta} {n}/{len(tareas)}", flush=True)
    return res


def plantar(s, n, rng):
    x = s.copy()
    N = len(x)
    for a in rng.choice(N - 11, n, replace=False):
        for d in (0, 3, 7, 10):
            x[a + d] = 1
    return x


def main():
    t0 = time.time()
    esp = me.elegir()
    tr = {k: me.tramo_mas_largo(v[2]) for k, v in esp.items()}
    principal = [k for k in esp if tr[k][0] < 20]
    n = len(principal)
    alfa_c, alfa_f = 0.05/(2*W*(W + 1)/2), 0.05/(2*W)
    L = [f"El mapa cercano promediado entre {n} especies independientes (criterios en el encabezado de mapa_promedio.py).", ""]
    rng = np.random.default_rng(99)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        # ------------------------------------------------- validación
        L.append("VALIDACIÓN")
        bases = {k: markov(esp[k][2], 2, rng) for k in principal}
        r = correr(ex, [((k,), bases[k], "C", 900000 + j, False) for j, k in enumerate(principal)], "nulo")
        G = np.array([r[(k,)]["gana"] for k in principal])
        X, p = resumen_casillas(G)
        iu = triangulo()
        L.append(f"   (a) Sin estructura: X máximo {X[iu].max()} (esperado {0.05*n:.1f}); casillas que pasan {int((p[iu] <= alfa_c).sum())}; filas que pasan {int((binom.sf(np.array([r[(k,)]['gana_fila'] for k in principal]).sum(0) - 1, n, 0.05) <= alfa_f).sum())}.")
        for sitios in (10, 20, 40):
            r = correr(ex, [((k,), plantar(bases[k], sitios, rng), "C", 910000 + 100*sitios + j, False) for j, k in enumerate(principal)], f"plantado {sitios}")
            G = np.array([r[(k,)]["gana"] for k in principal])
            X, p = resumen_casillas(G)
            orden = np.argsort(-X[iu])
            puesto = int(np.flatnonzero((iu[0][orden] == 2) & (iu[1][orden] == 6))[0]) + 1
            L.append(f"   (b) Plantado en {sitios} sitios por genoma: casilla (3,7) X = {X[2, 6]} (p = {p[2, 6]:.1e}, {'PASA' if p[2, 6] <= alfa_c else 'no pasa'}); puesto {puesto} de {len(iu[0])}; casillas que pasan {int((p[iu] <= alfa_c).sum())}.")
        L.append("")
        print("\n".join(L), flush=True)
        # ------------------------------------------------- reales
        tareas = [((k, s), esp[k][2], s, 1000000 + 1000*SENALES.index(s) + j, True) for s in SENALES for j, k in enumerate(principal)]
        res = correr(ex, tareas, "reales")
        print(f"[{time.strftime('%H:%M:%S')}] mapas reales listos ({(time.time() - t0)/60:.1f} min)", flush=True)
        reg = np.random.default_rng(1)
        mezcla = reg.permutation(n)
        mitad_a, mitad_b = mezcla[:n//2], mezcla[n//2:]
        guardar = {}
        L.append("RESULTADOS")
        arriba = {}
        for s in SENALES:
            G = np.array([res[(k, s)]["gana"] for k in principal])
            Z = np.array([res[(k, s)]["z"] for k in principal])
            E = np.array([res[(k, s)]["exc"] for k in principal])
            M3 = np.array([res[(k, s)]["M3"] for k in principal])
            M4 = np.array([res[(k, s)]["M4"] for k in principal])
            X, p = resumen_casillas(G)
            guardar[f"{s}_X"] = X
            guardar[f"{s}_z"] = Z.mean(0)
            pasa = (p <= alfa_c) & (np.arange(W)[:, None] <= np.arange(W)[None, :])
            fila = np.array([res[(k, s)]["gana_fila"] for k in principal]).sum(0)
            pf = binom.sf(fila - 1, n, 0.05)
            L.append(f"== Señal {s}: {int(pasa.sum())} casillas pasan de {len(iu[0])}; {int((pf <= alfa_f).sum())} filas pasan de {W}.")
            orden = np.argsort(-X[iu])[:15]
            L.append("   Casillas con mayor X: " + ", ".join(f"({iu[0][o] + 1},{iu[1][o] + 1}) {X[iu][o]}" for o in orden))
            of = np.argsort(-fila)[:12]
            L.append("   Filas con mayor X: " + ", ".join(f"h={h + 1} {fila[h]}" for h in of))
            # exceso por mayor salto, para ver a qué distancia se junta
            mayor = np.maximum(*np.meshgrid(np.arange(1, W + 1), np.arange(1, W + 1)))
            e = E.sum(0)
            suma_total = e.sum()
            L.append("   Exceso sumado por mayor salto: " + ", ".join(f"<={a}: {100*e[mayor <= a].sum()/suma_total:.0f} %" for a in (3, 5, 10, 25, 50, 100)))
            r3 = (np.arange(1, W + 1) % 3 == 0)
            L.append(f"   Casillas con ambos saltos múltiplos de 3: {100*e[np.ix_(r3, r3)].sum()/suma_total:.0f} % del exceso ({100*r3.mean()**2:.0f} % de las casillas).")
            # réplica entre mitades
            for nom, A, B in (("A a B", mitad_a, mitad_b), ("B a A", mitad_b, mitad_a)):
                XA = G[A].sum(0)
                top = np.argsort(-XA[iu])[:20]
                c1, c2 = iu[0][top], iu[1][top]
                XB = G[B][:, c1, c2].sum(0)
                pr = binom.sf(XB.sum() - 1, 20*len(B), 0.05)
                exc = E[B][:, c1, c2].sum()
                r_3, r_4 = 100*M3[B][:, c1, c2].sum()/exc, 100*M4[B][:, c1, c2].sum()/exc
                L.append(f"   Réplica {nom}: X medio {XB.mean():.1f} en la otra mitad (esperado {0.05*len(B):.1f}; p={pr:.1e}, {'SE REPITE' if pr <= 1e-3 else 'no se repite'}). M3 conserva {r_3:.0f} %, M4 {r_4:.0f} %.")
            arriba[s] = [(int(iu[0][o]) + 1, int(iu[1][o]) + 1) for o in orden[:6]]
            L.append("")
        np.savez_compressed(os.path.join(co.SALIDA, "mapa_promedio.npz"), **guardar)
        # ------------------------------------------------- letras
        L.append("LETRAS. Casillas con mayor X: cuántas veces las 4 posiciones son la misma letra (y 3 de 4), real frente a 5 M2, sumado en todas las especies (descriptivo).")
        controles = {k: [markov(esp[k][2], 2, rng) for _ in range(5)] for k in principal}
        for s in SENALES:
            b = LETRA[s]
            for h1, h2 in arriba[s]:
                def cuenta(x):
                    c = conteo_patrones(x, h1, h2)
                    tot = c.sum()
                    cuatro = c[b, b, b, b]
                    tres = sum(c[tuple(b if i != j else o for i in range(4))] for j in range(4) for o in range(4) if o != b)
                    return np.array([cuatro, tres])
                rr = sum(cuenta(esp[k][2]) for k in principal)
                cc = sum(np.mean([cuenta(x) for x in controles[k]], 0) for k in principal)
                L.append(f"   {s} ({h1},{h2}): todas {s}: {rr[0]} vs {cc[0]:.0f} (razón {rr[0]/max(cc[0], 1):.2f}); 3 de 4: {rr[1]} vs {cc[1]:.0f} (razón {rr[1]/max(cc[1], 1):.2f}).")
        L.append("")
        # ------------------------------------------------- zonas
        regs = me.regs_genbank({esp[k][0] for k in principal})
        genes = {k: cds(regs[esp[k][0]], len(esp[k][2])) if esp[k][0] in regs else [] for k in principal}
        con = [k for k in principal if {"Rep", "Cap"} <= {t for a, b, h, t in genes[k] if (b - a) % 3 == 0}]
        i25 = me.PARTES.index("cerca25")
        Dp = {k: dict(np.load(os.path.join(me.SALIDA, esp[k][0] + ".npz"))) for k in con}
        zona = {}
        tz = [(esp[k][0], esp[k][2], genes[k], s, 1100000 + 1000*SENALES.index(s) + j) for s in SENALES for j, k in enumerate(con)]
        for nn, fu in enumerate(as_completed([ex.submit(tarea_zona, t) for t in tz]), 1):
            a, s, o = fu.result()
            zona[(a, s)] = o
            if nn % 40 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] zonas {nn}/{len(tz)}", flush=True)
        L.append(f"CAUSA POR ZONA, {len(con)} especies, cerca(25). % del exceso sobre M2 (criterio: borrar <= 25, bloque >= 75, implantar >= 50).")
        for s in SENALES:
            for nz in ("fuera de Rep y Cap", "inicio de Cap", "las dos juntas"):
                ks = [k for k in con if nz in zona[(esp[k][0], s)]]
                base = np.array([Dp[k][s + "_M2"][:, i25].mean() for k in ks])
                real = np.array([Dp[k][s + "_real"][i25] for k in ks])
                exc = np.mean(real - base)
                val = [100*np.mean([zona[(esp[k][0], s)][nz][j] - b for k, b in zip(ks, base)])/exc for j in range(3)]
                ok = val[0] <= 25 and val[1] >= 75 and val[2] >= 50
                L.append(f"   {s} {nz:20s} ({len(ks)} especies): borrar deja {val[0]:5.0f} %, bloque conserva {val[1]:5.0f} %, implantar recupera {val[2]:5.0f} %.  {'CAUSA' if ok else 'no cumple'}")
        L.append("")
        # ------------------------------------------------- dónde, letras a la vista
        L.append("LECTURA DIRECTA (descriptivo): tramo de 51 letras con más aporte a cerca(25) en las especies con mayor exceso, y distancia al motivo de origen.")
        for s in SENALES:
            ordenadas = sorted(con, key=lambda k: -(Dp[k][s + "_real"][i25] - Dp[k][s + "_M2"][:, i25].mean())/Dp[k][s + "_M2"][:, i25].std(ddof=1))[:10]
            enr, enr_base = [], []
            for k in con:
                idx = esp[k][2]
                N = len(idx)
                t = "".join("ACGT"[i] for i in idx)
                t2 = t + t[:12]
                rc = "".join("ACGT"[i] for i in COMP[idx][::-1])
                pos = [mm.start() % N for mm in PATRON_ORIGEN.finditer(t2)] + [(N - 1 - mm.start()) % N for mm in PATRON_ORIGEN.finditer(rc + rc[:12])]
                if not pos:
                    continue
                cerca_m = np.zeros(N, bool)
                for q in pos:
                    cerca_m[(np.arange(q - 60, q + 61)) % N] = True
                c = aporte_por_posicion(m.senal(idx, s)) - Dp[k][s + "_M2"][:, i25].mean()/N
                enr.append(c[cerca_m].sum())
                enr_base.append((c.sum(), cerca_m.mean()))
            if enr:
                tot = sum(a for a, _ in enr_base)
                L.append(f"   Señal {s}: {len(enr)} especies con motivo de origen hallado; a menos de 60 letras de él está {100*sum(enr)/tot:.0f} % del exceso ({100*np.mean([b for _, b in enr_base]):.0f} % del genoma).")
            for k in ordenadas:
                idx = esp[k][2]
                N = len(idx)
                c = aporte_por_posicion(m.senal(idx, s))
                sm = np.convolve(np.concatenate([c, c[:51]]), np.ones(51), "valid")[:N]
                a = int(np.argmax(sm))
                et = tramos(N, genes[k])[(a + 25) % N]
                lugar = "fuera de Rep y Cap" if et == -1 else f"Rep {10*et}-{10*et + 10} %" if et < NB else f"Cap {10*(et - NB)}-{10*(et - NB) + 10} %"
                texto = "".join("ACGT"[i] for i in np.roll(idx, -a)[:51])
                L.append(f"      {s} {co.pc_corto(k)[:18]:18s} pos {a:5d} {lugar:20s} {texto}")
        L.append("")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_promedio.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
