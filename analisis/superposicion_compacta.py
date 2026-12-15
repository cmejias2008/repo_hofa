"""Rasgo compacto de U^3 para genes superpuestos, diseñado con las familias de desarrollo y probado en familias NUEVAS.

ANTECEDENTE: superposicion_u3.py (la zona con dos marcos deja firma en el cumulante, P1 y P2 p = 0,0002) y superposicion_deteccion.py
(2.304 rasgos de U^3 no agregaron de forma demostrable: +0,017 de AUC, IC -0,030 a +0,064; probablemente demasiado ruido para 434
ventanas). Aquí la firma se resume en UN número, diseñado sólo con los datos de desarrollo, y se prueba en familias que nunca se vieron.

DESARROLLO: datos/virus_pequenos/refseq_familias.gb (8 familias; mismas ventanas que superposicion_u3.py, misma semilla).
PRUEBA: datos/virus_superpuestos/refseq_familias_nuevas.gb (9 familias nuevas: Hepadna, Paramyxo, Tymo, Betaflexi, Alphaflexi,
Tombus, Solemo, Fiers, Luteo; descargar_superpuestos.py). Mismas reglas para elegir ventanas (CDS simples >= 150, superposición en otro
marco >= 90 letras, control del mismo gen, alineado a codones).

RASGO COMPACTO (fijado antes de mirar las familias nuevas):
  K por clase = cumulante de U^3 promediado por clase de casilla (h1 mod 3, h2 mod 3) y combinación de letras (256 x 9).
  Se estandariza cada componente con media y desviación de las ventanas de desarrollo; molde w = promedio sobre los pares de desarrollo
  de (superpuesta - control). Puntaje U^3 de una ventana = <z(ventana), w> / |w|: cuánto se parece su cumulante a la firma.
  Variante B (descriptiva): sin la clase (0,0), o sea sólo casillas cuyas 4 esquinas caen en fases de codón distintas.
  Placebo: lo mismo, pero con el cumulante de las ventanas con los codones barajados (molde y puntaje).
MODELOS (entrenados SÓLO con desarrollo; fuerza L2 elegida dejando una familia fuera dentro de desarrollo):
  base = composición + uso de codones + pares (548 rasgos); base + puntaje U^3 (549); base + puntaje placebo (549).
  Además, el puntaje U^3 solo, sin modelo (AUC directo).

CRITERIOS, fijados antes de mirar las familias nuevas (AUC en las ventanas de las familias nuevas; IC 95 % por remuestreo de genomas):
  (i)   AUC(base + U^3) - AUC(base) >= 0,02 con IC que excluye 0;
  (ii)  la mejora aparece en al menos la mitad de las familias nuevas con >= 5 genomas con superposición;
  (iii) base + placebo NO cumple (i).
  => "U^3 agrega información para detectar superposiciones en familias nuevas" si (i), (ii) y (iii).
  (iv)  secundario: "la firma de U^3 generaliza a familias nuevas" si AUC(puntaje U^3 solo) > 0,5 con IC que excluye 0,5.
Escribe analisis/resultados/superposicion_compacta.txt.
"""
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "analisis"))
import superposicion_u3 as su                                                    # noqa: E402
from familias_y_mito import fichas, cds_simples                                  # noqa: E402
from herramientas.codificacion import a_enteros                                 # noqa: E402
from sklearn.linear_model import LogisticRegression                              # noqa: E402
from sklearn.metrics import roc_auc_score                                        # noqa: E402
from sklearn.pipeline import make_pipeline                                       # noqa: E402
from sklearn.preprocessing import StandardScaler                                 # noqa: E402

warnings.filterwarnings("ignore")
CS = [1e-3, 1e-2, 1e-1, 1.0]
SIN00 = np.tile(np.arange(9) != 0, 256)                                           # columnas (combinación, clase) sin la clase (0,0)


def codones(s):
    t = s[:s.size//3*3].reshape(-1, 3)
    return np.bincount(t[:, 0]*16 + t[:, 1]*4 + t[:, 2], minlength=64)/t.shape[0]


def kclase(c):
    return (c["  constante"][:, None] + c["  ritmo 3"].reshape(256, 9)).reshape(-1)


def ventanas(genomas, rng):
    filas = []
    for acc, fam, idx, cds in genomas:
        for sup, ctl, t, interno in su.ventanas_genoma(idx, cds, rng):
            par = []
            for s in (sup, ctl):
                c = su.capas_ventana(s)
                cb = su.capas_ventana(su.barajar_codones(s, rng))
                if c is None or cb is None:
                    break
                par.append((np.concatenate([c["composición"], codones(s), c["pares"]]), kclase(c), kclase(cb)))
            if len(par) == 2:
                for (b, k, kb), y in zip(par, (1, 0)):
                    filas.append((acc, fam, y, b, k, kb))
    return filas


def cargar_nuevas():
    out = []
    for acc, seq, reg, linaje, org in fichas(os.path.join(RAIZ, "datos", "virus_superpuestos", "refseq_familias_nuevas.gb")):
        idx = a_enteros(seq).astype(np.int16)
        idx[idx < 0] = 255
        out.append((acc, su.familia(linaje), idx.astype(np.uint8), cds_simples(reg)))
    return out


def molde(K, y, mascara=None):
    mu, sd = K.mean(0), K.std(0)
    sd[sd == 0] = 1
    Z = (K - mu)/sd
    w = Z[y == 1].mean(0) - Z[y == 0].mean(0)                                     # pares balanceados: igual a promedio de diferencias
    if mascara is not None:
        w = w*mascara
    return mu, sd, w/np.linalg.norm(w)


def puntaje(K, m):
    mu, sd, w = m
    return ((K - mu)/sd) @ w


def entrenar(X, y, g):
    mejor, mejor_auc = CS[0], -1
    for C in CS:
        pred, ys = [], []
        for f in np.unique(g):
            tr, te = g != f, g == f
            if len(np.unique(y[te])) < 2:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])
            pred.append(m.decision_function(X[te]))
            ys.append(y[te])
        a = roc_auc_score(np.concatenate(ys), np.concatenate(pred))
        if a > mejor_auc:
            mejor, mejor_auc = C, a
    return make_pipeline(StandardScaler(), LogisticRegression(C=mejor, max_iter=3000)).fit(X, y), mejor


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261114)
    dev = ventanas(su.cargar_refseq(), rng)
    gd = np.array([f[1] for f in dev])
    yd = np.array([f[2] for f in dev])
    Bd = np.stack([f[3] for f in dev])
    Kd = np.stack([f[4] for f in dev])
    KBd = np.stack([f[5] for f in dev])
    mA, mB, mP = molde(Kd, yd), molde(Kd, yd, SIN00), molde(KBd, yd)
    sA, sB, sP = puntaje(Kd, mA), puntaje(Kd, mB), puntaje(KBd, mP)
    modelos = {}
    for nombre, X in (("base", Bd), ("base + U3", np.column_stack([Bd, sA])), ("base + placebo", np.column_stack([Bd, sP]))):
        modelos[nombre] = entrenar(X, yd, gd)
    L = [f"RASGO COMPACTO DE U3. Desarrollo: {len(dev)} ventanas de {len(set(gd))} familias. AUC en desarrollo del puntaje U3 solo "
         f"(dentro de muestra, sólo referencia): A {roc_auc_score(yd, sA):.3f}, B {roc_auc_score(yd, sB):.3f}, placebo {roc_auc_score(yd, sP):.3f}. "
         f"C elegido: " + "; ".join(f"{k} {v[1]}" for k, v in modelos.items()), ""]
    nuevas = cargar_nuevas()
    prueba = ventanas(nuevas, rng)
    gen = np.array([f[0] for f in prueba])
    fam = np.array([f[1] for f in prueba])
    y = np.array([f[2] for f in prueba])
    B = np.stack([f[3] for f in prueba])
    K = np.stack([f[4] for f in prueba])
    KB = np.stack([f[5] for f in prueba])
    pA, pB, pP = puntaje(K, mA), puntaje(K, mB), puntaje(KB, mP)
    pred = {"base": modelos["base"][0].decision_function(B),
            "base + U3": modelos["base + U3"][0].decision_function(np.column_stack([B, pA])),
            "base + placebo": modelos["base + placebo"][0].decision_function(np.column_stack([B, pP])),
            "U3 solo (A)": pA, "U3 solo (B)": pB, "placebo solo": pP}
    gpf = {f: len(set(gen[fam == f])) for f in set(fam)}
    L.append(f"PRUEBA (familias nuevas): {len(nuevas)} genomas descargados; {len(prueba)} ventanas ({y.sum()} superpuestas) en {len(set(gen))} genomas; "
             f"genomas con superposición por familia {dict(sorted(gpf.items()))}")
    auc = {k: roc_auc_score(y, v) for k, v in pred.items()}
    L.append("AUC en familias nuevas: " + "; ".join(f"{k} {v:.3f}" for k, v in auc.items()))
    ug = np.unique(gen)
    por_gen = {g: np.flatnonzero(gen == g) for g in ug}
    br = np.random.default_rng(5)
    dif = {"base + U3": [], "base + placebo": []}
    solo = []
    for _ in range(2000):
        idx = np.concatenate([por_gen[g] for g in br.choice(ug, ug.size)])
        if len(np.unique(y[idx])) < 2:
            continue
        a0 = roc_auc_score(y[idx], pred["base"][idx])
        for k in dif:
            dif[k].append(roc_auc_score(y[idx], pred[k][idx]) - a0)
        solo.append(roc_auc_score(y[idx], pA[idx]))
    for k, v in dif.items():
        v = np.array(v)
        L.append(f"   {k} - base: {auc[k] - auc['base']:+.3f} (IC 95 % {np.percentile(v, 2.5):+.3f} a {np.percentile(v, 97.5):+.3f})")
    solo = np.array(solo)
    L.append(f"   U3 solo (A): {auc['U3 solo (A)']:.3f} (IC 95 % {np.percentile(solo, 2.5):.3f} a {np.percentile(solo, 97.5):.3f})")
    L.append("")
    L.append(f"   {'familia':18s} {'genomas':>7s} " + " ".join(f"{k:>15s}" for k in pred))
    mejoras, n5 = 0, 0
    for f in sorted(set(fam)):
        te = fam == f
        if len(np.unique(y[te])) < 2:
            continue
        a = {k: roc_auc_score(y[te], v[te]) for k, v in pred.items()}
        if gpf[f] >= 5:
            n5 += 1
            mejoras += a["base + U3"] > a["base"]
        L.append(f"   {f:18s} {gpf[f]:7d} " + " ".join(f"{a[k]:15.3f}" for k in pred))
    L.append("")
    d = np.array(dif["base + U3"])
    dp = np.array(dif["base + placebo"])
    c1 = auc["base + U3"] - auc["base"] >= 0.02 and np.percentile(d, 2.5) > 0
    c2 = n5 > 0 and mejoras >= n5/2
    c3 = not (auc["base + placebo"] - auc["base"] >= 0.02 and np.percentile(dp, 2.5) > 0)
    c4 = np.percentile(solo, 2.5) > 0.5
    L.append("CRITERIOS")
    L.append(f"   (i) {'sí' if c1 else 'no'}; (ii) mejora en {mejoras} de {n5} familias con >= 5 genomas: {'sí' if c2 else 'no'}; (iii) placebo no cumple (i): {'sí' if c3 else 'no'}")
    L.append("   => " + ("U3 AGREGA INFORMACIÓN para detectar superposiciones en familias nuevas" if c1 and c2 and c3 else "no se cumple: U3 no agrega información demostrable en familias nuevas"))
    L.append(f"   (iv) la firma de U3 generaliza a familias nuevas (puntaje solo, IC sobre 0,5): {'SÍ' if c4 else 'no'}")
    texto = "\n".join(L)
    open(os.path.join(su.SALIDA, "superposicion_compacta.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(texto, flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
