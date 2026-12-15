"""¿El corrimiento del índice en genes mitocondriales sigue al vuelo?

Antecedente (familias_y_mito.py): en genes de proteína mitocondriales el índice medio se corre en aves (+0,43) e insectos
(+0,40), y no en mamíferos ni peces. Ambos grupos vuelan. Hipótesis, una apuesta: el corrimiento acompaña al vuelo.

Datos: datos/mitocondrias_vuelo/ (descargar_mitos_vuelo.py): murciélagos, otros mamíferos, aves voladoras, aves no voladoras,
insectos alados e insectos sin alas; una ficha por especie.
Medida: gen por gen (de 150 a 2400 letras, en su hebra), codificación purina-pirimidina, parte de orden de U^3:
- índice z frente a 6 controles con los mismos módulos de Fourier (F), el mismo del antecedente;
- además, 4 controles con letras barajadas (B) y 4 cadenas de Markov de orden 2 (M2).
Por especie: promedio del índice sobre sus genes (promediar cancela la parte de azar de cada gen). La especie es la unidad.

CRITERIO, fijado antes de mirar los resultados. Comparaciones (permutando especies, unilateral, 9.999 permutaciones):
  (1) murciélagos > otros mamíferos; (2) aves voladoras > aves no voladoras; (3) insectos alados > insectos sin alas.
La hipótesis se sostiene sólo si las tres dan diferencia positiva con p < 0,05. Si no, se descarta.
Además, réplica del antecedente: ¿aves voladoras e insectos alados quedan por encima de 0, y otros mamíferos en ~0?
Explicación rival que se revisa: la composición (correlación del índice por especie con el GC, y las mismas comparaciones
descontando el GC por regresión). Límites: los murciélagos son un solo origen del vuelo, así que (1) vale como un caso; hay
especies no voladoras sin marcar dentro de los grupos "voladores".

Uso (2 procesos, ~35 min; continúa lo ya guardado):
    python analisis/mitos_vuelo.py
Escribe analisis/resultados/mitos_vuelo.tsv (se va completando) y mitos_vuelo.txt.
"""
import csv
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import fases_aleatorias, markov                           # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.normas import u3_no_degenerada                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from familias_y_mito import cds_simples, fichas                             # noqa: E402
from pcv2_indicios import COMP                                              # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(RAIZ, "datos", "mitocondrias_vuelo")
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
GRUPOS = ["murcielagos", "otros_mamiferos", "aves_voladoras", "aves_no_voladoras", "insectos_alados", "insectos_sin_alas"]
COMPARACIONES = [("murcielagos", "otros_mamiferos"), ("aves_voladoras", "aves_no_voladoras"), ("insectos_alados", "insectos_sin_alas")]
KF, KB, KM = 6, 4, 4
COLUMNAS = ["real"] + [f"F{i}" for i in range(KF)] + [f"B{i}" for i in range(KB)] + [f"M{i}" for i in range(KM)]


def cargar():
    genomas, vistos = [], set()
    for grupo in GRUPOS:
        for acc, seq, reg, linaje, org in fichas(os.path.join(DATOS, grupo + ".gb")):
            idx = a_enteros(seq)
            if org in vistos or len(idx) == 0:
                continue
            vistos.add(org)
            genes = []
            for a, b, hebra, nombre in cds_simples(reg):
                if 150 <= b - a <= 2400 and 0 <= a and b <= len(idx):
                    g = idx[a:b] if hebra == 1 else COMP[idx[a:b]][::-1]
                    if (g >= 0).all() and (g <= 3).all():
                        genes.append((nombre.upper().replace(" ", ""), a, g))
            if genes:
                genomas.append({"grupo": grupo, "acceso": acc, "especie": org, "gc": float(np.mean((idx == 1) | (idx == 2))), "genes": genes})
    return genomas


def medir(args):
    acc, genes, semilla = args
    rng = np.random.default_rng(semilla)
    pp = lambda s: codificar_enteros(s, "purina-pirimidina")
    filas = []
    for nombre, a, g in genes:
        f = pp(g)
        fila = [u3_no_degenerada(f)]
        fila += [u3_no_degenerada(fases_aleatorias(f, rng)) for _ in range(KF)]
        fila += [u3_no_degenerada(pp(rng.permutation(g))) for _ in range(KB)]
        fila += [u3_no_degenerada(pp(markov(g, 2, rng))) for _ in range(KM)]
        filas.append((nombre, a, len(g), fila))
    return acc, filas


def permutacion(x, y, rng, n=9999):
    x, y = np.asarray(x), np.asarray(y)
    obs = x.mean() - y.mean()
    todo = np.concatenate([x, y])
    cuenta = 0
    for _ in range(n):
        p = rng.permutation(todo)
        cuenta += p[:len(x)].mean() - p[len(x):].mean() >= obs
    return obs, (1 + cuenta)/(n + 1)


def main():
    t0 = time.time()
    genomas = cargar()
    ruta = os.path.join(SALIDA, "mitos_vuelo.tsv")
    hechos = defaultdict(list)
    if os.path.exists(ruta):
        for r in csv.DictReader(open(ruta, encoding="utf-8"), delimiter="\t"):
            hechos[r["acceso"]].append((r["gen"], int(r["inicio"]), int(r["largo"]), [float(r[c]) for c in COLUMNAS]))
    pendientes = [(g["acceso"], g["genes"], 7000 + j) for j, g in enumerate(genomas) if g["acceso"] not in hechos]
    print(f"[{time.strftime('%H:%M:%S')}] {len(genomas)} especies, {sum(len(g['genes']) for g in genomas)} genes; "
          f"ya medidas {len(genomas) - len(pendientes)}, faltan {len(pendientes)}", flush=True)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        if nuevo:
            w.writerow(["acceso", "gen", "inicio", "largo"] + COLUMNAS)
        for n, fu in enumerate(as_completed([ex.submit(medir, t) for t in pendientes]), 1):
            a, filas = fu.result()
            hechos[a] = filas
            for nombre, ini, largo, fila in filas:
                w.writerow([a, nombre, ini, largo] + [f"{v:.8g}" for v in fila])
            fh.flush()
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pendientes)}", flush=True)

    por_especie = []
    for g in genomas:
        M = np.array([f[3] for f in hechos[g["acceso"]]])
        F = M[:, 1:1 + KF]
        B = M[:, 1 + KF:1 + KF + KB]
        M2 = M[:, 1 + KF + KB:]
        z = (M[:, 0] - F.mean(1))/F.std(1)                                   # como en el antecedente: ctrl.std()
        por_especie.append({**g, "z": float(z.mean()), "n_genes": len(z), "zs": z, "sobre_B": np.mean(M[:, 0] > B.max(1)), "sobre_M2": np.mean(M[:, 0] > M2.max(1)),
                            "nombres": [f[0] for f in hechos[g["acceso"]]]})
    grupo = lambda n: [e for e in por_especie if e["grupo"] == n]
    L = ["¿El corrimiento del índice en genes mitocondriales sigue al vuelo? Unidad: la especie (promedio del índice sobre sus genes).", "",
         "1. Por grupo.", f"   {'grupo':20s} {'especies':>8s} {'genes':>6s} {'índice medio (error)':>21s} {'GC medio':>9s} {'genes sobre B':>14s} {'genes sobre M2':>15s}"]
    for n in GRUPOS:
        E = grupo(n)
        z = np.array([e["z"] for e in E])
        L.append(f"   {n:20s} {len(E):8d} {sum(e['n_genes'] for e in E):6d} {z.mean():+13.2f} ({z.std(ddof=1)/np.sqrt(len(z)):.2f}) {np.mean([e['gc'] for e in E]):9.3f} "
                 f"{np.mean([e['sobre_B'] for e in E]):14.2f} {np.mean([e['sobre_M2'] for e in E]):15.2f}")
    L.append("   (genes sobre B o M2: fracción de genes cuya parte de orden supera a sus 4 controles; azar 0,20.)")
    rng = np.random.default_rng(0)
    L += ["", "2. Comparaciones del criterio (unilateral, permutando especies; se sostiene sólo si las tres dan p < 0,05).",
          f"   {'comparación':42s} {'diferencia':>11s} {'p':>7s} {'diferencia sin GC':>18s} {'p':>7s}"]
    decision = []
    for a, b in COMPARACIONES:
        Ea, Eb = grupo(a), grupo(b)
        za, zb = [e["z"] for e in Ea], [e["z"] for e in Eb]
        d, p = permutacion(za, zb, rng)
        gc = np.array([e["gc"] for e in Ea + Eb])
        zz = np.array(za + zb)
        pend = np.polyfit(gc, zz, 1)
        res = zz - np.polyval(pend, gc)
        d2, p2 = permutacion(res[:len(za)], res[len(za):], rng)
        decision.append(d > 0 and p < 0.05)
        L.append(f"   {a + ' > ' + b:42s} {d:+11.2f} {p:7.4f} {d2:+18.2f} {p2:7.4f}")
    L += [f"   Veredicto según el criterio: la hipótesis {'SE SOSTIENE' if all(decision) else 'NO SE SOSTIENE'} ({sum(decision)} de 3 comparaciones).", "",
          "3. Explicación rival: correlación del índice por especie con el GC del genoma."]
    z = np.array([e["z"] for e in por_especie])
    gc = np.array([e["gc"] for e in por_especie])
    L.append(f"   todas las especies: {np.corrcoef(z, gc)[0, 1]:+.2f}")
    for n in GRUPOS:
        E = grupo(n)
        L.append(f"   {n:20s} {np.corrcoef([e['z'] for e in E], [e['gc'] for e in E])[0, 1]:+.2f}")
    L += ["", "4. Por gen (índice medio y error; genes presentes en al menos 30 especies del grupo).",
          f"   {'gen':8s} " + " ".join(f"{n[:17]:>17s}" for n in GRUPOS)]
    por_gen = defaultdict(lambda: defaultdict(list))
    for e in por_especie:
        for nombre, v in zip(e["nombres"], e["zs"]):
            por_gen[nombre][e["grupo"]].append(v)
    for nombre, d in sorted(por_gen.items(), key=lambda kv: -sum(len(v) for v in kv[1].values())):
        if sum(len(v) >= 30 for v in d.values()) < 4:
            continue
        L.append(f"   {nombre[:8]:8s} " + " ".join((f"{np.mean(d[n]):+9.2f} ({np.std(d[n], ddof=1)/np.sqrt(len(d[n])):.2f})" if len(d[n]) >= 5 else f"{'-':>17s}") for n in GRUPOS))
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "mitos_vuelo.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
