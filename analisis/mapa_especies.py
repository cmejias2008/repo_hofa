"""¿Hay orden de U^3 que se repita en linajes independientes? Un genoma por especie de Circoviridae.

Un exceso en los genomas de UNA especie puede ser suerte heredada: comparten un ancestro. Entre especies distintas (identidad bajo
~80 %, ICTV) esa suerte no se comparte: lo que se repita es una propiedad y no una coincidencia. Medida: el corte exacto de la capa de
orden en cerca(w), mixto y lejos (mapa_cerca_lejos.py), contra 19 controles M2 de cada genoma (mismos tripletes).

MUESTRA, fijada antes de mirar: por especie oficial del ICTV sin letras ambiguas, su genoma de referencia ICTV si lo hay; si no, el
primero por acceso. Señales: A, C, G, T, compleja purina-pirimidina y binaria RY. Partes: cerca(10, 25, 50, 100, 150), mixto, lejos.
TÁNDEMS: una especie queda fuera de la prueba principal si tiene un tramo de >= 20 letras iguales a distancia <= 150 (definido sólo con
las letras). Sensibilidad: repetir excluyendo también las que tienen tramos de >= 12.

CRITERIOS, fijados antes de mirar:
(1) Prueba común: por señal y parte, X = especies cuyo valor real supera a sus 19 M2. Bajo azar, X ~ Binomial(n, 0,05). Pasa si
    p <= 0,05/42 = 0,0012 (42 pruebas), hacia arriba. Hacia abajo se informa como descriptivo con el mismo umbral.
(2) Escalera, sólo en lo que pasa (1): 9 controles por especie de B, M3, M4, M5 y, en especies con Rep y Cap anotados en marco, R, C,
    S, P. Un control explica si conserva >= 75 % del exceso medio. M3, M4, R y C cuentan para descartar; M5 casi copia trozos.
(3) Candidato a orden no trivial: pasa (1), sobrevive a la sensibilidad (p <= 0,0012 también sin tramos >= 12) y no lo explican M3, M4,
    R ni C. Si nada pasa: con esta prueba, los linajes independientes no respaldan un orden cercano común.
(4) Especies señaladas: en lo que pasa (1), las especies que superaron a sus 19 M2 se vuelven a medir con 199 controles nuevos
    (p <= 0,01). Además, a título exploratorio (w elegido después de verlo): 3 genomas de PCV2 con 199 M2 en cerca(150), compleja.

LÍMITES. Especies del mismo género no son del todo independientes. No se detectan repeticiones invertidas con el filtro de tándems.

Uso (2 procesos, ~15 min; continúa lo guardado):
    python analisis/mapa_especies.py
Escribe analisis/resultados/mapa_especies/ y mapa_especies.txt.
"""
import csv
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.codificacion import a_enteros                             # noqa: E402
from herramientas.mapa_u3 import corridas_iguales, pesos                    # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
import mapa_cerca_lejos as m                                                # noqa: E402
from genotipos_pcv2_u3 import leer_fasta                                    # noqa: E402
from mapa_orden import generar                                              # noqa: E402
from que_detecta_u3 import cds, zonas                                       # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(co.SALIDA, "mapa_especies")
SENALES = ["A", "C", "G", "T", m.PP, "RY"]
PARTES = [f"cerca{w}" for w in m.WS] + ["mixto", "lejos"]
KM2, KESC, KLARGO = 19, 9, 199
UMBRAL = 0.05/42
ESC_LIBRE = ["B", "M3", "M4", "M5"]
ESC_GENES = ["R", "C", "S", "P"]


def medir_partes(f):
    """Vector de valores por parte (cerca(w), mixto, lejos), y la fila cercana. Exacto: cerca(150) + mixto + lejos = capa de orden."""
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    T, filas, _, mix = m.medir_cerca(f)
    H = int(min(m.WS[-1], (N - 1)//2))
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    w = pesos(N)
    total = 0.0
    for h in range(1, N//2 + 1):
        g = f*np.conj(np.roll(f, -h))
        gg = np.abs(g)**2
        P = np.abs(np.fft.fft(g))**2
        s = gg.sum()
        total += w[h - 1]*(np.sum(P**2)/N - 2*s**2 + np.sum(gg**2))/norma
    cerca = [float(m.cerca(T, int(x))) for x in m.WS]
    return np.array(cerca + [2*mix, total - cerca[-1] - 2*mix]), filas


def medir_especie(args):
    acc, idx, semilla = args
    rng = np.random.default_rng(semilla)
    secs = [markov(idx, 2, rng) for _ in range(KM2)]
    d = {"N": len(idx)}
    for sen in SENALES:
        V, F = medir_partes(m.senal(idx, sen))
        d[sen + "_real"] = V
        d[sen + "_filas"] = F
        res = [medir_partes(m.senal(s, sen)) for s in secs]
        d[sen + "_M2"] = np.array([r[0] for r in res])
        d[sen + "_M2filas"] = np.array([r[1] for r in res])
    return acc, d


def valor_parte(f, parte):
    if parte.startswith("cerca"):
        return float(m.cerca(m.medir_cerca(f)[0], int(parte[5:])))
    return float(medir_partes(f)[0][PARTES.index(parte)])


def medir_escalera(args):
    acc, idx, genes, sen, parte, tiene_genes, semilla = args
    rng = np.random.default_rng(semilla)
    et = zonas(len(idx), genes)
    out = {}
    for t in ESC_LIBRE + (ESC_GENES if tiene_genes else []):
        out[t] = float(np.mean([valor_parte(m.senal(generar(t, idx, genes, et, rng), sen), parte) for _ in range(KESC)]))
    return acc, sen, parte, out


def medir_largo(args):
    etq, idx, sen, parte, semilla = args
    rng = np.random.default_rng(semilla)
    real = valor_parte(m.senal(idx, sen), parte)
    ctrl = np.array([valor_parte(m.senal(markov(idx, 2, rng), sen), parte) for _ in range(KLARGO)])
    return etq, real, ctrl


def valores_cerca(f):
    T = m.medir_cerca(f)[0]
    return np.array([m.cerca(T, int(w)) for w in m.WS])


def medir_escalera_senal(args):
    """Una medición entrega todas las bandas cercanas a la vez: una tarea por especie y señal."""
    acc, idx, genes, sen, tiene_genes, semilla = args
    rng = np.random.default_rng(semilla)
    et = zonas(len(idx), genes)
    out = {}
    for t in ESC_LIBRE + (ESC_GENES if tiene_genes else []):
        out[t] = np.mean([valores_cerca(m.senal(generar(t, idx, genes, et, rng), sen)) for _ in range(KESC)], 0)
    return os.path.join("escalera", f"{acc}__{sen}.npz"), out


def medir_largo_senal(args):
    acc, idx, sen, semilla = args
    rng = np.random.default_rng(semilla)
    d = {"real": valores_cerca(m.senal(idx, sen)), "ctrl": np.array([valores_cerca(m.senal(markov(idx, 2, rng), sen)) for _ in range(KLARGO)])}
    return os.path.join("largo", f"{acc}__{sen}.npz"), d


def elegir():
    meta = list(csv.DictReader(open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_metadatos.tsv"), encoding="utf-8"), delimiter="\t"))
    por = defaultdict(list)
    for r in meta:
        if r["especie_ictv"] and r["bases_ambiguas"] == "0":
            por[r["especie_ictv"]].append(r)
    elegidos = {}
    for e, v in sorted(por.items()):
        ref = sorted((x for x in v if x["es_referencia_ictv"] not in ("", "0", "no", "No", "False", "false")), key=lambda x: x["acceso"])
        elegidos[e] = (ref or sorted(v, key=lambda x: x["acceso"]))[0]
    seqs = leer_fasta({r["acceso"] for r in elegidos.values()})
    return {e: (r["acceso"], r["genero"], a_enteros(seqs[r["acceso"]])) for e, r in elegidos.items() if r["acceso"] in seqs}


def tramo_mas_largo(idx):
    mejor = (0, 0, 0)
    for h in range(1, 151):
        c = corridas_iguales(idx, h, minimo=12)
        if c and c[0][1] > mejor[0]:
            mejor = (c[0][1], h, c[0][0])
    return mejor


def prueba(D, sen, i, abajo=False):
    s = -1.0 if abajo else 1.0
    fuera = [s*d[sen + "_real"][i] > (s*d[sen + "_M2"][:, i]).max() for d in D]
    x, n = int(np.sum(fuera)), len(D)
    return x, n, float(binom.sf(x - 1, n, 0.05)), fuera


def regs_genbank(accs):
    regs = {}
    for reg in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genbank.gb"), encoding="utf-8", errors="replace").read().split("\n//"):
        mm = re.search(r"^VERSION\s+(\S+)", reg, re.M)
        if mm and mm.group(1) in accs:
            regs[mm.group(1)] = reg
    return regs


def main():
    os.makedirs(SALIDA, exist_ok=True)
    t0 = time.time()
    esp = elegir()
    print(f"[{time.strftime('%H:%M:%S')}] {len(esp)} especies; largos {min(len(v[2]) for v in esp.values())}-{max(len(v[2]) for v in esp.values())}", flush=True)
    ruta = lambda a: os.path.join(SALIDA, a + ".npz")
    tareas = [(v[0], v[2], 200000 + j) for j, v in enumerate(esp.values()) if not os.path.exists(ruta(v[0]))]
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        for n, fu in enumerate(as_completed([ex.submit(medir_especie, t) for t in tareas]), 1):
            a, d = fu.result()
            np.savez_compressed(ruta(a), **d)
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)}", flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] medición por especie lista ({(time.time() - t0)/60:.1f} min)", flush=True)

        tramos = {e: tramo_mas_largo(v[2]) for e, v in esp.items()}
        principal = [e for e in esp if tramos[e][0] < 20]
        sensible = [e for e in esp if tramos[e][0] < 12]
        D = {e: dict(np.load(ruta(esp[e][0]))) for e in esp}
        L = [f"¿Orden de U^3 que se repite entre linajes independientes? Un genoma por especie, {len(esp)} especies, contra {KM2} M2 (criterios en el encabezado).",
             f"Especies con tramo igual >= 20 letras a distancia <= 150 (fuera de la prueba principal): {len(esp) - len(principal)}; con >= 12: {len(esp) - len(sensible)}.", ""]
        con = sorted(((tramos[e][0], tramos[e][1], e) for e in esp if tramos[e][0] >= 20), reverse=True)
        L.append("Con tándem o repetición >= 20 (largo, distancia): " + (", ".join(f"{co.pc_corto(e)} ({a}, {b})" for a, b, e in con) or "ninguna"))
        L.append("")
        L.append(f"1. Especies que superan a sus {KM2} M2, de {len(principal)} sin tándem (esperado por azar {0.05*len(principal):.1f}). '*' = pasa el criterio (p <= {UMBRAL:.4f}).")
        L.append("   " + f"{'señal':20s}" + " ".join(f"{p:>9s}" for p in PARTES))
        pasan = []
        for sen in SENALES:
            celdas = []
            for i, p in enumerate(PARTES):
                x, n, pv, _ = prueba([D[e] for e in principal], sen, i)
                ok = pv <= UMBRAL
                celdas.append(f"{x:>4d}{'*' if ok else ' '}    ")
                if ok:
                    pasan.append((sen, i, p))
            L.append("   " + f"{sen:20s}" + " ".join(celdas))
        L.append("")
        L.append("   Hacia abajo (bajo todos sus M2; descriptivo):")
        for sen in SENALES:
            celdas = []
            for i, p in enumerate(PARTES):
                x, n, pv, _ = prueba([D[e] for e in principal], sen, i, abajo=True)
                celdas.append(f"{x:>4d}{'*' if pv <= UMBRAL else ' '}    ")
            L.append("   " + f"{sen:20s}" + " ".join(celdas))
        L.append("")
        L.append("   z mediano por parte (real respecto de sus M2):")
        for sen in SENALES:
            zs = [np.median([(D[e][sen + "_real"][i] - D[e][sen + "_M2"][:, i].mean())/D[e][sen + "_M2"][:, i].std(ddof=1) for e in principal]) for i in range(len(PARTES))]
            L.append("   " + f"{sen:20s}" + " ".join(f"{z:+8.2f} " for z in zs))
        L.append("")
        if not pasan:
            L.append("Nada pasó la prueba común: con esta prueba, los linajes independientes no respaldan un orden común.")
        else:
            regs = regs_genbank({v[0] for v in esp.values()})
            tiene = {}
            for e, v in esp.items():
                g = cds(regs[v[0]], len(v[2])) if v[0] in regs else []
                tipos = {t for a, b, h, t in g if (b - a) % 3 == 0}
                tiene[e] = (g, {"Rep", "Cap"} <= tipos)
            L.append(f"Especies con Rep y Cap anotados en marco: {sum(t[1] for t in tiene.values())} de {len(esp)}.")
            L.append("2. Escalera y sensibilidad, sólo en lo que pasó. Conserva = (media del control - media M2)/(media real - media M2), %.")
            assert all(p.startswith("cerca") for _, _, p in pasan), pasan      # sólo se usan las bandas cercanas de cada medición
            os.makedirs(os.path.join(SALIDA, "escalera"), exist_ok=True)
            os.makedirs(os.path.join(SALIDA, "largo"), exist_ok=True)
            r_esc = lambda a, s: os.path.join(SALIDA, "escalera", f"{a}__{s}.npz")
            r_lar = lambda a, s: os.path.join(SALIDA, "largo", f"{a}__{s}.npz")
            senales_pasan = sorted({s for s, _, _ in pasan}, key=SENALES.index)
            fuera_por = {(s, p): dict(zip(principal, prueba([D[e] for e in principal], s, i)[3])) for s, i, p in pasan}
            tareas_e, tareas_l = [], []
            for s in senales_pasan:
                bandas = [p for ss, _, p in pasan if ss == s]
                for j, e in enumerate(principal):
                    v = esp[e]
                    if not os.path.exists(r_esc(v[0], s)):
                        tareas_e.append((v[0], v[2], tiene[e][0], s, tiene[e][1], 300000 + 1000*SENALES.index(s) + j))
                    if any(fuera_por[(s, p)][e] for p in bandas) and not os.path.exists(r_lar(v[0], s)):
                        tareas_l.append((v[0], v[2], s, 500000 + 1000*SENALES.index(s) + j))
            print(f"[{time.strftime('%H:%M:%S')}] {len(pasan)} combinaciones en {len(senales_pasan)} señales; faltan {len(tareas_e)} escaleras y {len(tareas_l)} especies con 199 controles", flush=True)
            futs = [ex.submit(medir_escalera_senal, t) for t in tareas_e] + [ex.submit(medir_largo_senal, t) for t in tareas_l]
            for n, fu in enumerate(as_completed(futs), 1):
                ruta_f, d = fu.result()
                np.savez_compressed(os.path.join(SALIDA, ruta_f), **d)
                if n % 20 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] etapa 2: {n}/{len(futs)}", flush=True)
            for sen, i, p in pasan:
                base = {e: D[e][sen + "_M2"][:, i].mean() for e in principal}
                real = {e: D[e][sen + "_real"][i] for e in principal}
                exc = np.mean([real[e] - base[e] for e in principal])
                x2, n2, pv2, _ = prueba([D[e] for e in sensible], sen, i)
                esc = {e: dict(np.load(r_esc(esp[e][0], sen))) for e in principal}
                fila, explican = [], []
                for t in ESC_LIBRE + ESC_GENES:
                    espe = [e for e in principal if t in esc[e]]
                    if not espe:
                        fila.append(f"{t} -")
                        continue
                    e2 = np.mean([real[e] - base[e] for e in espe])
                    r = 100*np.mean([esc[e][t][i] - base[e] for e in espe])/e2
                    fila.append(f"{t} {r:.0f}")
                    if t in ("M3", "M4", "R", "C") and r >= 75:
                        explican.append(t)
                candidato = pv2 <= UMBRAL and not explican
                L.append(f"   {sen} {p}: exceso medio {exc*1e6:+.3f}e-6; " + ", ".join(fila) + f"; sin tramos >= 12: {x2}/{n2} (p={pv2:.1e}). " +
                         (f"Explican {explican}." if explican else "Ninguno lo explica.") + (" CANDIDATO." if candidato else ""))
            L.append("")
            L.append("3. Especies señaladas, con 199 controles nuevos (p <= 0,01):")
            for sen, i, p in pasan:
                conf = []
                sen_fuera = [e for e in principal if fuera_por[(sen, p)][e]]
                for e in sen_fuera:
                    d = np.load(r_lar(esp[e][0], sen))
                    pv = float((1 + np.sum(d["ctrl"][:, i] >= d["real"][i]))/(1 + KLARGO))
                    if pv <= 0.01:
                        conf.append((e, pv))
                L.append(f"   {sen} {p}: {len(conf)} de {len(sen_fuera)}: " + ", ".join(f"{co.pc_corto(e)} ({pv:.3f})" for e, pv in sorted(conf)))
            L.append("")
        # exploratorio PCV2
        elegidos, idx, _ = m.cargar_todo()
        accs = sorted(a for a, e in elegidos if e == m.PCV2)
        trio = (accs[0], accs[len(accs)//2], accs[-1])
        f3 = [ex.submit(medir_largo, ((a,), idx[a], m.PP, "cerca150", 600000 + j)) for j, a in enumerate(trio)]
        ps = []
        for fu in f3:
            (a,), real, ctrl = fu.result()
            ps.append((a, float((1 + np.sum(ctrl >= real))/(1 + KLARGO))))
        L.append("Exploratorio (w elegido después de verlo): PCV2 compleja, cerca(150), 199 M2: " + ", ".join(f"{a} p={pv:.3f}" for a, pv in ps))
        k = [e for e in esp if "porcine" in e.lower()]
        for e in sorted(k):
            i150 = PARTES.index("cerca150")
            d = D[e]
            L.append(f"   {co.pc_corto(e)} ({esp[e][0]}), compleja, cerca(150): real supera a {int(np.sum(d[m.PP + '_real'][i150] > d[m.PP + '_M2'][:, i150]))} de {KM2} M2.")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_especies.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
