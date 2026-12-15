"""La capa de orden de U^3: ¿supera al ruido y qué tipo de orden es?

En U^3 de las señales de una base (f_b = 1{s_n = b} - p_b) casi todo el valor viene de los cubos con algún paso nulo, que
sólo dependen de la composición y del largo; la capa de los cubos sin pasos nulos (el orden de las letras) es ~1.000
veces más chica. Aquí se mide sólo esa capa (herramientas.normas.u3_no_degenerada, dividida por la energía a la cuarta)
y se compara con una escalera de controles, cada uno conservando más cosas del genoma real:
- B,  letras barajadas: sólo la composición (ruido puro con esas letras);
- M1, cadena de Markov de orden 1: además, los pares de letras vecinas;
- M2, cadena de Markov de orden 2: además, los tripletes (codones);
- F,  fases de Fourier al azar (por señal): todo lo que ve Fourier, es decir, cuánta variación lenta de la composición
      hay a lo largo del genoma y el ritmo de los codones, pero no dónde ocurre.
Señales: las cuatro de una base (A, C, G, T) y la codificación purina-pirimidina en {1, i, -1, -i}.
Genomas: de la muestra de clasificar_especies.py, un genoma por grupo de semejanza (fragmentos circulares de 15 letras,
Jaccard >= 0,85), hasta 15 por especie.

Lectura: si la capa real supera a B, el orden de las letras no es azar para U^3. Si M1 (o M2, o F) la reproduce, ese
orden es el de los pares (tripletes, lo que ve Fourier). Si supera a F, es orden de U^3 más allá de Fourier.

Uso (2 procesos, ~30 min; continúa lo ya guardado):
    python analisis/capa_orden.py
Escribe analisis/resultados/capa_orden.tsv y capa_orden.txt.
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
from herramientas.codificacion import codificar_enteros                     # noqa: E402
from herramientas.normas import u3_no_degenerada                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import clasificar_especies as pc                                                    # noqa: E402
from clasificar_especies_grupos import grupos_semejanza, kmeros                     # noqa: E402

SALIDA = pc.SALIDA
K = 4
POR_ESPECIE = 15
SENALES = ["A", "C", "G", "T", "purina-pirimidina"]
FAMILIAS = ["B", "M1", "M2", "F"]


def senales(idx):
    out = [(idx == j).astype(float) - np.mean(idx == j) for j in range(4)]
    return out + [codificar_enteros(idx, "purina-pirimidina")]


def medir(args):
    acc, idx, semilla = args
    rng = np.random.default_rng(semilla)
    real = [u3_no_degenerada(f) for f in senales(idx)]
    ctrl = {fam: [[] for _ in SENALES] for fam in FAMILIAS}
    for _ in range(K):
        for fam, sec in (("B", rng.permutation(idx)), ("M1", markov(idx, 1, rng)), ("M2", markov(idx, 2, rng))):
            for j, f in enumerate(senales(sec)):
                ctrl[fam][j].append(u3_no_degenerada(f))
        for j, f in enumerate(senales(idx)):
            ctrl["F"][j].append(u3_no_degenerada(fases_aleatorias(f, rng)))
    return acc, real, ctrl


def elegir():
    especies, todos, muestra, idx = pc.genomas()
    rng = np.random.default_rng(11)
    elegidos = []
    for e in especies:
        accs = [a for a, ee in muestra if ee == e]
        g = grupos_semejanza([kmeros(idx[a]) for a in accs])
        reps = [accs[int(rng.choice(np.flatnonzero(g == k)))] for k in range(g.max() + 1)]
        rng.shuffle(reps)
        elegidos += [(a, e) for a in sorted(reps[:POR_ESPECIE])]
    return especies, elegidos, idx


def main():
    t0 = time.time()
    especies, elegidos, idx = elegir()
    ruta = os.path.join(SALIDA, "capa_orden.tsv")
    columnas = ["real"] + [f"{fam}{i}" for fam in FAMILIAS for i in range(K)]
    hechos = defaultdict(dict)
    if os.path.exists(ruta):
        for r in csv.DictReader(open(ruta, encoding="utf-8"), delimiter="\t"):
            hechos[r["acceso"]][r["senal"]] = np.array([float(r[c]) for c in columnas])
    especie_de = dict(elegidos)
    pendientes = [(a, idx[a], 900 + j) for j, (a, _) in enumerate(elegidos) if len(hechos.get(a, {})) < len(SENALES)]
    print(f"[{time.strftime('%H:%M:%S')}] {len(elegidos)} genomas (un representante por grupo de semejanza, hasta {POR_ESPECIE} por "
          f"especie); ya medidos {len(elegidos) - len(pendientes)}, faltan {len(pendientes)}", flush=True)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        if nuevo:
            w.writerow(["acceso", "especie", "senal"] + columnas)
        for n, fu in enumerate(as_completed([ex.submit(medir, t) for t in pendientes]), 1):
            a, real, ctrl = fu.result()
            for j, s in enumerate(SENALES):
                fila = [real[j]] + [v for fam in FAMILIAS for v in ctrl[fam][j]]
                hechos[a][s] = np.array(fila)
                w.writerow([a, especie_de[a], s] + [f"{v:.8g}" for v in fila])
            fh.flush()
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pendientes)}", flush=True)

    # resumen
    L = [f"Capa de orden de U^3 (cubos sin pasos nulos) frente a {K} controles de cada tipo. {len(elegidos)} genomas, uno por grupo de semejanza.",
         "B = letras barajadas (sólo composición); M1 = conserva pares; M2 = conserva tripletes; F = conserva todo lo que ve Fourier.", "",
         "1. ¿Supera al ruido? Fracción de genomas cuya capa real queda POR ENCIMA de sus 4 controles B (azar 0,20) y POR DEBAJO de",
         "   los 4 (azar 0,20); y exceso medio sobre B en desviaciones de B.",
         f"   {'especie':22s} " + " ".join(f"{s[:9]:>22s}" for s in SENALES)]
    def bloque(e_sel):
        return [a for a, e in elegidos if e in e_sel]
    for e in especies + ["TODAS"]:
        accs = bloque(especies if e == "TODAS" else [e])
        celdas = []
        for s in SENALES:
            M = np.array([hechos[a][s] for a in accs])
            r, Bc = M[:, 0], M[:, 1:1 + K]
            arriba = np.mean(r > Bc.max(1))
            abajo = np.mean(r < Bc.min(1))
            z = (r - Bc.mean(1))/Bc.std(1, ddof=1)
            celdas.append(f"{arriba:.2f}/{abajo:.2f} z{np.median(z):+5.1f}")
        L.append(f"   {pc_corto(e):22s} " + " ".join(f"{c:>22s}" for c in celdas))

    L += ["", "2. ¿Qué tipo de orden es? Para cada control, qué parte del exceso real sobre B reproduce (100 % = lo explica entero):",
          "   (media del control - media de B) / (real - media de B), con medias sobre los genomas de la especie. Y la fracción de",
          "   genomas cuya capa real supera a sus 4 controles F (más allá de Fourier; azar 0,20).",
          f"   {'especie':22s} {'señal':18s} {'exceso sobre B':>15s} {'M1 explica':>11s} {'M2 explica':>11s} {'F explica':>10s} {'sobre F':>8s}"]
    for e in especies + ["TODAS"]:
        accs = bloque(especies if e == "TODAS" else [e])
        for s in SENALES:
            M = np.array([hechos[a][s] for a in accs])
            r = M[:, 0]
            med = {fam: M[:, 1 + i*K:1 + (i + 1)*K].mean(1) for i, fam in enumerate(FAMILIAS)}
            sdB = M[:, 1:1 + K].std(1, ddof=1)
            exceso = np.mean(r - med["B"])
            zB = np.median((r - med["B"])/sdB)
            expl = {fam: np.mean(med[fam] - med["B"])/exceso if exceso != 0 else np.nan for fam in ("M1", "M2", "F")}
            sobreF = np.mean(r > M[:, 1 + 3*K:1 + 4*K].max(1))
            L.append(f"   {pc_corto(e):22s} {s:18s} {zB:+12.1f} sd {100*expl['M1']:10.0f}% {100*expl['M2']:10.0f}% {100*expl['F']:9.0f}% {sobreF:8.2f}")
        L.append("")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "capa_orden.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


def pc_corto(e):
    return e.replace("Circovirus ", "").replace("Cyclovirus ", "Cy. ").replace("porcine", "PCV")


if __name__ == "__main__":
    main()
