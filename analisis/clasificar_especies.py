"""Especies de Circoviridae: clasificación con etiquetas y agrupación sin etiquetas.

Datos: las especies oficiales (ICTV) con al menos 20 genomas distintos y sin letras dudosas (10 especies);
hasta 30 genomas por especie, elegidos al azar (semilla fija), sin copias exactas.

Lo que se mide de cada genoma (sobre Z/N, el genoma circular):
- referencia: largo, proporciones de letras (4), frecuencias de pares (16) y de palabras de 3 letras (64), y la
  firma genómica (cada par dividido por lo esperable según las proporciones: orden de vecinos sin composición);
- el vector de ocho normas: ||g_b||_{U^2} y ||g_b||_{U^3} de las cuatro señales centradas
  g_b(n) = 1{s_n = b} - p_b (8 números);
- control: el mismo vector de ocho normas sobre el genoma con sus letras barajadas (mismas proporciones, ningún
  orden). Si clasifica igual, lo que separa las especies es la composición, no el orden de las letras;
- U^3 sin la parte que sólo depende del largo y de las proporciones (promedio sobre cubos sin pasos nulos,
  dividido por la energía a la cuarta), para las 4 señales de una base y para las 3 codificaciones complejas.

1. Con etiquetas: promedio más cercano, escalas y promedios calculados sólo con la mitad de
   construcción, 20 separaciones mitad y mitad por especie, acierto medio por especie (azar 0,10).
2. Sin etiquetas: k-medias sobre cada conjunto de características escaladas, con k = 5, 10 y 20 fijados antes de
   mirar las etiquetas (10 = número de especies), 50 inicios. Recién después se comparan los grupos con las
   especies: índice de Rand ajustado (0 = como al azar, 1 = idénticos), pureza y, con k = 10, acierto emparejando
   cada grupo con una especie. Estabilidad: Rand ajustado entre dos corridas con semillas distintas.
3. Lo mismo sin etiquetas con TODOS los genomas distintos de las 10 especies (muy desbalanceado), sólo con las
   características baratas, para ver el efecto del desbalance.

Uso (2 procesos, ~15-20 min; continúa lo ya guardado):
    python analisis/clasificar_especies.py
Escribe analisis/resultados/clasificar_especies.tsv, clasificar_especies.txt y clasificar_especies.png.
"""
import csv
import hashlib
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import Dominio, norma_gowers                              # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros          # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from ecoli_genes_indice import s_nd                                         # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
MINIMO = 20
POR_ESPECIE = 30
LETRAS = "ACGT"
ESQUEMAS = ("fuerte-debil", "purina-pirimidina", "amino-ceto")
COLUMNAS = (["U2_" + b for b in LETRAS] + ["U3_" + b for b in LETRAS] + ["U2bar_" + b for b in LETRAS]
            + ["U3bar_" + b for b in LETRAS] + ["U3nd_" + b for b in LETRAS] + ["U3nd_" + e for e in ESQUEMAS])


def medir(args):
    acc, idx, semilla = args
    N = len(idx)
    dom = Dominio((N,), ciclico=True)

    def ocho_normas(sec):
        g = [(sec == j).astype(float) - np.mean(sec == j) for j in range(4)]
        return [norma_gowers(x, 2, dom) for x in g] + [norma_gowers(x, 3, dom) for x in g], g

    phi, g = ocho_normas(idx)
    phi_bar, _ = ocho_normas(np.random.default_rng(semilla).permutation(idx))
    nd_ind = [s_nd(x) for x in g]
    nd_cx = [s_nd(codificar_enteros(idx, e)) for e in ESQUEMAS]
    return acc, phi + phi_bar + nd_ind + nd_cx


def palabras(idx, k):
    cod = np.zeros(len(idx) - k + 1, dtype=np.int64)
    for j in range(k):
        cod = cod*4 + idx[j:len(idx) - k + 1 + j]
    return np.bincount(cod, minlength=4**k)/len(cod)


def genomas():
    """Todas las secuencias distintas de las especies con al menos MINIMO, y la muestra de hasta POR_ESPECIE."""
    meta = {r["acceso"]: r["especie_ictv"] for r in csv.DictReader(open(os.path.join(RAIZ, "datos", "ncbi_virus",
            "circoviridae_metadatos.tsv"), encoding="utf-8"), delimiter="\t") if r["especie_ictv"] and r["bases_ambiguas"] == "0"}
    seqs, acc = {}, None
    for linea in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genomas.fasta")):
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            if acc in meta:
                seqs[acc] = []
        elif acc in seqs:
            seqs[acc].append(linea.strip().upper())
    distintas = defaultdict(dict)                                           # especie -> md5 -> acceso
    for a in sorted(seqs):
        s = "".join(seqs[a])
        if set(s) <= set(LETRAS):
            distintas[meta[a]].setdefault(hashlib.md5(s.encode()).hexdigest(), a)
            seqs[a] = s
    especies = sorted(e for e, d in distintas.items() if len(d) >= MINIMO)
    rng = np.random.default_rng(7)
    todos, muestra = [], []
    for e in especies:
        accs = sorted(distintas[e].values())
        todos += [(a, e) for a in accs]
        muestra += [(a, e) for a in sorted(rng.choice(accs, min(POR_ESPECIE, len(accs)), replace=False))]
    return especies, todos, muestra, {a: a_enteros(seqs[a]) for a, _ in todos}


def evaluar(X, y, clases, rng, repeticiones=20):
    """Promedio más cercano; escalas y promedios sólo con la mitad de construcción. Acierto medio por especie."""
    aciertos, conf = [], np.zeros((len(clases), len(clases)))
    for _ in range(repeticiones):
        tr = np.zeros(len(y), bool)
        for c in clases:
            i = np.flatnonzero(y == c)
            rng.shuffle(i)
            tr[i[:len(i)//2]] = True
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Z = (X - mu)/sd
        cent = np.array([Z[tr & (y == c)].mean(0) for c in clases])
        pred = np.argmin(((Z[~tr][:, None, :] - cent[None])**2).sum(-1), axis=1)
        real = np.array([clases.index(c) for c in y[~tr]])
        np.add.at(conf, (real, pred), 1)
        aciertos.append(np.mean([np.mean(pred[real == j] == j) for j in range(len(clases))]))
    return float(np.mean(aciertos)), float(np.std(aciertos)), conf


def agrupar(X, y, k, semilla=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from scipy.optimize import linear_sum_assignment
    Z = (X - X.mean(0))/np.where(X.std(0) > 0, X.std(0), 1)
    grupos = KMeans(n_clusters=k, n_init=50, random_state=semilla).fit_predict(Z)
    clases = sorted(set(y))
    tabla = np.array([[np.sum((grupos == g) & (y == c)) for c in clases] for g in range(k)])
    pureza = tabla.max(1).sum()/len(y)
    emparejado = np.nan
    if k == len(clases):
        f, c = linear_sum_assignment(-tabla)
        emparejado = tabla[f, c].sum()/len(y)
    return grupos, adjusted_rand_score(y, grupos), pureza, emparejado, tabla


def main():
    t0 = time.time()
    especies, todos, muestra, idx = genomas()
    ruta = os.path.join(SALIDA, "clasificar_especies.tsv")
    hechos = {}
    if os.path.exists(ruta):
        for r in csv.DictReader(open(ruta, encoding="utf-8"), delimiter="\t"):
            hechos[r["acceso"]] = [float(r[c]) for c in COLUMNAS]
    pendientes = [(a, idx[a], 300 + j) for j, (a, _) in enumerate(muestra) if a not in hechos]
    print(f"[{time.strftime('%H:%M:%S')}] {len(especies)} especies; muestra de {len(muestra)} genomas "
          f"({Counter(e for _, e in muestra)}); ya medidos {len(hechos)}, faltan {len(pendientes)}", flush=True)
    especie_de = dict(todos)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        if nuevo:
            w.writerow(["acceso", "especie", "largo"] + COLUMNAS)
        for n, fu in enumerate(as_completed([ex.submit(medir, t) for t in pendientes]), 1):
            a, v = fu.result()
            hechos[a] = v
            w.writerow([a, especie_de[a], len(idx[a])] + [f"{x:.8g}" for x in v])
            fh.flush()
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pendientes)}", flush=True)

    accs = [a for a, _ in muestra]
    y = np.array([especie_de[a] for a in accs])
    V = np.array([hechos[a] for a in accs])
    col = {c: i for i, c in enumerate(COLUMNAS)}
    sel = lambda pref: V[:, [col[c] for c in COLUMNAS if c.startswith(pref)]]
    largo = np.array([[len(idx[a])] for a in accs], float)
    prop = np.array([palabras(idx[a], 1) for a in accs])
    pares = np.array([palabras(idx[a], 2) for a in accs])
    tripl = np.array([palabras(idx[a], 3) for a in accs])
    firma = pares/np.einsum("ni,nj->nij", prop, prop).reshape(len(accs), 16)          # pares / lo esperable por las proporciones
    U2, U3, U2b, U3b = sel("U2_"), sel("U3_"), sel("U2bar_"), sel("U3bar_")
    ND_ind, ND_cx = V[:, [col["U3nd_" + b] for b in LETRAS]], V[:, [col["U3nd_" + e] for e in ESQUEMAS]]
    conjuntos = [
        ("largo", largo), ("proporciones de letras", prop), ("largo + proporciones", np.hstack([largo, prop])),
        ("pares de letras", pares), ("palabras de 3 letras", tripl),
        ("firma genómica: pares / esperado por proporciones", firma),
        ("Normas: sólo U2", U2), ("Normas: sólo U3", U3), ("Normas: U2 + U3", np.hstack([U2, U3])),
        ("Normas con las letras barajadas", np.hstack([U2b, U3b])),
        ("largo + proporciones + normas", np.hstack([largo, prop, U2, U3])),
        ("U3 sin largo ni proporciones, 4 señales de una base", ND_ind),
        ("U3 sin largo ni proporciones, 3 codificaciones complejas", ND_cx),
        ("U3 sin largo ni proporciones, las 7 juntas", np.hstack([ND_ind, ND_cx])),
    ]
    L = [f"Clasificación y agrupación en {len(especies)} especies de Circoviridae ({len(accs)} genomas; hasta {POR_ESPECIE} por especie):",
         "  " + ", ".join(f"{e} ({np.sum(y == e)})" for e in especies), "",
         "1. Con etiquetas: promedio más cercano, 20 separaciones mitad y mitad (acierto medio por especie; azar 0,10).",
         f"  {'características':58s} {'números':>7s}  acierto (desv.)"]
    rng = np.random.default_rng(0)
    confusiones = {}
    for nombre, X in conjuntos:
        m, s, conf = evaluar(X, y, especies, rng)
        confusiones[nombre] = conf
        L.append(f"  {nombre:58s} {X.shape[1]:7d}  {m:.3f} ({s:.3f})")

    L += ["", "   ¿Cuánto del vector de ocho normas es sólo composición y largo?"]
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_score
    base = np.hstack([prop, prop*(1 - prop), np.log(largo), 1/largo])
    r2 = [np.mean(cross_val_score(LinearRegression(), base, X8, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")) for X8 in np.hstack([U2, U3]).T]
    L.append(f"   R^2 al predecir cada uno de los 8 números desde proporciones y largo (validación cruzada): "
             f"U2 {np.mean(r2[:4]):.3f}, U3 {np.mean(r2[4:]):.3f}")
    corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(np.hstack([U2, U3]).T, np.hstack([U2b, U3b]).T)]
    L.append(f"   correlación entre el número del genoma real y el del mismo genoma barajado: U2 {np.mean(corr[:4]):.3f}, "
             f"U3 {np.mean(corr[4:]):.3f}")
    c = confusiones["Normas: U2 + U3"]
    L.append("   confusiones del vector de ocho normas (filas = especie real, columnas = asignada; suma de las 20 separaciones):")
    corto = [e.replace("Circovirus ", "C.").replace("Cyclovirus ", "Cy.") for e in especies]
    L.append("   " + " "*16 + " ".join(f"{e[:8]:>8s}" for e in corto))
    for i, e in enumerate(corto):
        L.append(f"   {e[:16]:16s}" + " ".join(f"{int(v):8d}" for v in c[i]))

    L += ["", "2. Sin etiquetas: k-medias (k fijado antes de mirar las etiquetas; 50 inicios). Rand ajustado (0 azar, 1 idéntico),",
          "   pureza, acierto emparejando grupos con especies (sólo k = 10) y estabilidad (Rand entre dos semillas).",
          f"  {'características':58s}   k=5 Rand/pureza   k=10 Rand/pureza/emparejado/estab.   k=20 Rand/pureza"]
    tablas = {}
    for nombre, X in conjuntos:
        partes = []
        for k in (5, 10, 20):
            grupos, ari, pur, emp, tabla = agrupar(X, y, k)
            if k == 10:
                estab = __import__("sklearn.metrics", fromlist=["adjusted_rand_score"]).adjusted_rand_score(grupos, agrupar(X, y, k, 1)[0])
                partes.append(f"{ari:.2f}/{pur:.2f}/{emp:.2f}/{estab:.2f}")
                tablas[nombre] = (grupos, tabla)
            else:
                partes.append(f"{ari:.2f}/{pur:.2f}")
        L.append(f"  {nombre:58s}   {partes[0]:15s}   {partes[1]:34s}   {partes[2]}")
    for nombre in ("proporciones de letras", "Normas: U2 + U3"):
        tabla = tablas[nombre][1]
        L += ["", f"   Grupos de k-medias (k = 10) con {nombre}: cuántos genomas de cada especie cayeron en cada grupo",
              "   " + " "*8 + " ".join(f"{e[:8]:>8s}" for e in corto)]
        for g in range(tabla.shape[0]):
            L.append(f"   grupo {g:<2d}" + " ".join(f"{int(v):8d}" for v in tabla[g]))

    yt = np.array([e for _, e in todos])
    Xt = {"proporciones de letras": np.array([palabras(idx[a], 1) for a, _ in todos]),
          "pares de letras": np.array([palabras(idx[a], 2) for a, _ in todos])}
    Xt["largo + proporciones"] = np.hstack([np.array([[len(idx[a])] for a, _ in todos], float), Xt["proporciones de letras"]])
    L += ["", f"3. Sin etiquetas con TODOS los genomas distintos de las 10 especies ({len(yt)}; desbalanceado):",
          "  " + ", ".join(f"{e} ({np.sum(yt == e)})" for e in especies),
          f"  {'características':30s}   k=10: Rand / pureza / emparejado | grupos que ocupa la especie mayor"]
    mayor = Counter(yt).most_common(1)[0][0]
    for nombre, X in Xt.items():
        grupos, ari, pur, emp, tabla = agrupar(X, yt, 10)
        j = especies.index(mayor)
        ocupa = int(np.sum(tabla[:, j] > 0.05*tabla[:, j].sum()))
        L.append(f"  {nombre:30s}   {ari:.2f} / {pur:.2f} / {emp:.2f} | {mayor} reparte su 95 % en {ocupa} grupos")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    fig, ejes = plt.subplots(2, 2, figsize=(12, 10))
    colores = plt.cm.tab10(np.arange(len(especies)))
    paneles = [("Vector de ocho normas, color = especie", np.hstack([U2, U3]), None),
               ("Vector de ocho normas, color = grupo de k-medias (k = 10)", np.hstack([U2, U3]), tablas["Normas: U2 + U3"][0]),
               ("Vector de Normas con las letras barajadas, color = especie", np.hstack([U2b, U3b]), None),
               ("Proporciones de letras, color = especie", prop, None)]
    for ax, (titulo, X, grupos) in zip(ejes.ravel(), paneles):
        Z = (X - X.mean(0))/np.where(X.std(0) > 0, X.std(0), 1)
        P = PCA(2).fit_transform(Z)
        if grupos is None:
            for j, e in enumerate(especies):
                m = y == e
                ax.scatter(P[m, 0], P[m, 1], s=14, color=colores[j], label=corto[j])
        else:
            ax.scatter(P[:, 0], P[:, 1], s=14, c=grupos, cmap="tab10")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("componente principal 1")
        ax.set_ylabel("componente principal 2")
    ejes[0, 0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "clasificar_especies.png"), dpi=130)

    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "clasificar_especies.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
