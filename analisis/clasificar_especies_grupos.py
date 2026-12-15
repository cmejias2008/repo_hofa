"""Duplicados y grupos de semejanza en la muestra de clasificar_especies.py.

Agrega dos controles:
1. quitar duplicados que son el mismo genoma rotado (otro punto de inicio del círculo) o leído en la otra hebra
   (complementaria inversa), no sólo las copias idénticas;
2. separar construcción y evaluación por GRUPOS DE SEMEJANZA (fragmentos circulares de 15 letras, umbral 0,85), de
   modo que dos genomas casi idénticos nunca queden uno en cada lado.
Aquí: (a) se cuentan en la muestra de 300 los duplicados por rotación o complementaria inversa y los grupos de
semejanza (Jaccard de los conjuntos de fragmentos de 15 letras del genoma circular, en ambas hebras; un grupo = genomas
unidos por semejanza >= 0,85); (b) se repite la clasificación del promedio más cercano separando por grupos
(20 separaciones; en cada especie, grupos enteros a construcción o evaluación hasta ~la mitad de los genomas).

Uso (~1 min):  python analisis/clasificar_especies_grupos.py
Escribe analisis/resultados/clasificar_especies_grupos.txt.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clasificar_especies as pc                                                    # noqa: E402

K = 15
UMBRAL = 0.85
COMP = np.array([3, 2, 1, 0])


def kmeros(idx):
    """Conjunto de fragmentos de K letras del genoma circular, en las dos hebras."""
    def de(sec):
        ext = np.concatenate([sec, sec[:K - 1]])
        cod = np.zeros(len(sec), dtype=np.int64)
        for j in range(K):
            cod = cod*4 + ext[j:j + len(sec)]
        return set(cod.tolist())
    return de(idx) | de(COMP[idx][::-1])


def rotacion_minima(s):
    """Rotación lexicográficamente mínima (algoritmo de Booth)."""
    s2, f, k = s + s, [-1]*(2*len(s)), 0
    for j in range(1, len(s2)):
        i = f[j - k - 1]
        while i != -1 and s2[j] != s2[k + i + 1]:
            if s2[j] < s2[k + i + 1]:
                k = j - i - 1
            i = f[i]
        if i == -1 and s2[j] != s2[k + i + 1]:
            if s2[j] < s2[k]:
                k = j
            f[j - k] = -1
        else:
            f[j - k] = i + 1
    return s2[k:k + len(s)]


def grupos_semejanza(sets):
    n = len(sets)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if len(sets[i] & sets[j])/len(sets[i] | sets[j]) >= UMBRAL:
                padre[raiz(i)] = raiz(j)
    r = [raiz(i) for i in range(n)]
    mapa = {v: k for k, v in enumerate(dict.fromkeys(r))}
    return np.array([mapa[v] for v in r])


def evaluar_por_grupos(X, y, grupos, clases, rng, repeticiones=20):
    aciertos, saltadas = [], 0
    for _ in range(repeticiones):
        tr = np.zeros(len(y), bool)
        ok = True
        for c in clases:
            gs = np.unique(grupos[y == c])
            if len(gs) < 2:
                ok = False
                break
            rng.shuffle(gs)
            total, acum = np.sum(y == c), 0
            for g in gs[:-1]:                                               # al menos un grupo queda para evaluar
                if acum >= total/2:
                    break
                m = (y == c) & (grupos == g)
                tr |= m
                acum += m.sum()
        if not ok:
            saltadas += 1
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Z = (X - mu)/sd
        cent = np.array([Z[tr & (y == c)].mean(0) for c in clases])
        pred = np.argmin(((Z[~tr][:, None, :] - cent[None])**2).sum(-1), axis=1)
        real = np.array([clases.index(c) for c in y[~tr]])
        aciertos.append(np.mean([np.mean(pred[real == j] == j) for j in range(len(clases))]))
    return (float(np.mean(aciertos)) if aciertos else np.nan), saltadas


def main():
    especies, todos, muestra, idx = pc.genomas()
    accs = [a for a, _ in muestra]
    y = np.array([e for _, e in muestra])
    letras = np.array(list("ACGT"))
    canon = {}
    for a in accs:
        s = "".join(letras[idx[a]])
        rc = "".join(letras[COMP[idx[a]][::-1]])
        canon[a] = min(rotacion_minima(s), rotacion_minima(rc))
    L = [f"Duplicados y grupos de semejanza en la muestra de {len(accs)} genomas (10 especies x 30).", ""]
    dup = len(accs) - len(set(canon.values()))
    L.append(f"(a) Duplicados por rotación o complementaria inversa (no detectados antes): {dup}")
    sets = {a: kmeros(idx[a]) for a in accs}
    grupos = np.zeros(len(accs), int)
    base = 0
    L.append(f"    Grupos de semejanza (fragmentos de {K} letras, Jaccard >= {UMBRAL}) por especie:")
    for e in especies:
        m = np.flatnonzero(y == e)
        g = grupos_semejanza([sets[accs[i]] for i in m])
        grupos[m] = g + base
        base += g.max() + 1
        tam = np.bincount(g)
        L.append(f"      {e:22s} {len(tam):2d} grupos; tamaños {sorted(tam.tolist(), reverse=True)}")
    filas = {r["acceso"]: r for r in csv.DictReader(open(os.path.join(pc.SALIDA, "clasificar_especies.tsv"), encoding="utf-8"), delimiter="\t")}
    col = lambda c: np.array([[float(filas[a][f"{c}_{b}"]) for b in pc.LETRAS] for a in accs])
    prop = np.array([pc.palabras(idx[a], 1) for a in accs])
    pares = np.array([pc.palabras(idx[a], 2) for a in accs])
    largo = np.array([[len(idx[a])] for a in accs], float)
    nd = np.array([[float(filas[a][c]) for c in pc.COLUMNAS if c.startswith("U3nd_")] for a in accs])
    conjuntos = [("largo", largo), ("proporciones de letras", prop), ("largo + proporciones", np.hstack([largo, prop])),
                 ("pares de letras", pares), ("Normas: sólo U2", col("U2")), ("Normas: sólo U3", col("U3")),
                 ("Normas: U2 + U3", np.hstack([col("U2"), col("U3")])), ("Normas con letras barajadas", np.hstack([col("U2bar"), col("U3bar")])),
                 ("U3 sin largo ni proporciones (7)", nd)]
    L += ["", "(b) Promedio más cercano: separación al azar dentro de cada especie (como clasificar_especies.py) frente a separación por",
          "    grupos de semejanza. Acierto medio por especie, 20 separaciones; azar 0,10.",
          f"    {'características':36s} al azar   por grupos"]
    for nombre, X in conjuntos:
        a1 = pc.evaluar(X, y, especies, np.random.default_rng(0))[0]
        a2, salt = evaluar_por_grupos(X, y, grupos, especies, np.random.default_rng(0))
        L.append(f"    {nombre:36s} {a1:.3f}    {a2:.3f}" + (f"   ({salt} separaciones imposibles)" if salt else ""))
    texto = "\n".join(L)
    print(texto)
    open(os.path.join(pc.SALIDA, "clasificar_especies_grupos.txt"), "w", encoding="utf-8").write(texto + "\n")


if __name__ == "__main__":
    main()
