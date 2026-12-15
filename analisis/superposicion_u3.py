"""¿Dos genes superpuestos (dos marcos de lectura a la vez) dejan una firma en el tensor de U^3 que un gen solo no deja?

PROBLEMA. Muchos virus esconden un gen dentro de otro, leído en otro marco o en la otra hebra. Detectarlos sin alineamientos es
difícil (Firth y Brown 2006: largo de marcos abiertos; Pavesi: uso de codones; CodScr: codones de término evitados). Idea: en una
zona superpuesta, 4 letras pueden repartirse entre codones de DOS marcos; las casillas de U^3 con 4 letras miden justamente patrones
de 4 posiciones con huecos, y su cumulante K (lo que no se arma con pares) es lo propio de U^3.

DATOS (ya descargados): datos/virus_pequenos/refseq_familias.gb (240 genomas de referencia de 8 familias, con anotación de genes);
réplica en datos/ncbi_virus/circoviridae_genbank.gb (un genoma por especie del ICTV con una superposición anotada).
Genes: CDS simples (sin empalmes) de >= 150 letras. Superposición: dos CDS en marcos distintos (desfase 1 o 2 en la misma hebra, o
en hebras opuestas) que comparten >= 90 letras. Gen de referencia = el más largo del par; todo se lee en su hebra y alineado a sus
codones; ventana = la zona superpuesta (hasta 600 letras). Control pareado = un tramo del mismo largo, alineado a codones, del MISMO
gen de referencia donde no hay otro CDS (si no cabe, de otro gen del mismo genoma sin superposición).

MEDIDA (herramientas/simetria.py, tensor_ventana; Hm = 15, casillas 1 <= h1 < h2 <= 15): por ventana, composición (4), pares
C_ab(h) (h = 1..30, 16 combinaciones), casilla completa M_abcd(h1,h2) (256 combinaciones x 105 casillas) y cumulante K = M - pares,
partido por patrón sobre las casillas en: constante (promedio), ritmo 3 (promedio por clase (h1 mod 3, h2 mod 3) menos la constante)
y resto. Cada ventana se centra con su propia composición.

PRUEBAS (unidad = genoma; por genoma se promedia sobre sus superposiciones; prueba de signos al azar entre genomas, Q y máximo):
 P1  diferencia superpuesta - control, capa "cumulante".
 P2  diferencia en diferencias: (superpuesta - control) - (lo mismo con los codones del gen de referencia barajados dentro de cada
     ventana, 5 barajados). Barajar conserva la composición y el uso de codones del marco de referencia y destruye el segundo marco;
     si la firma de P1 se debe al segundo marco, P2 la conserva.
CRITERIOS, fijados antes de correr: P1 se cumple si min(p de Q, p del máximo) <= 0,005; P2 igual. Conclusión:
 "la superposición deja una firma propia de 4 posiciones" si P1; "y depende del segundo marco, más allá del uso de codones" si P1 y P2.
 Descriptivo: todas las capas, por tipo de superposición y familia, y las combinaciones/clases con mayor |z|.
 Réplica en circovirus: mismas pruebas; y si la dirección coincide (correlación entre los vectores medios de K por clase y combinación).
VALIDACIÓN: (1) exactitud del tensor (en el código de la herramienta); (2) nulo: reemplazar la ventana superpuesta por OTRO tramo de un
solo marco del mismo genoma; P1 y P2 deben dar p > 0,005 (2 semillas).

Uso: python analisis/superposicion_u3.py   (~5 min)
Escribe analisis/resultados/superposicion_u3.txt y superposicion_u3.npz.
"""
import csv
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "analisis"))
from herramientas import simetria as si                                          # noqa: E402
from herramientas.codificacion import a_enteros                                 # noqa: E402
from familias_y_mito import fichas, cds_simples                                  # noqa: E402

SALIDA = os.path.join(RAIZ, "analisis", "resultados")
HM = 15
MIN_SUP = 90
MAX_VENT = 600
KSH = 5
U = 0.005
H1, H2 = si.celdas_fuera(HM)
CLASE = (H1 % 3)*3 + (H2 % 3)
CAPAS = ["composición", "pares", "4 pos. (M)", "cumulante", "  constante", "  ritmo 3", "  resto"]


def familia(linaje):
    m = re.search(r"(\w+viridae)", linaje)
    return m.group(1) if m else "?"


def gen(idx, c):
    a, b, hebra, _ = c
    g = idx[a:b]
    return g if hebra == 1 else (3 - g)[::-1]


def a_gen(c, x):
    """Posición genómica x en coordenadas del gen c (en su hebra)."""
    a, b, hebra, _ = c
    return x - a if hebra == 1 else b - 1 - x


def desfase(ref, otro):
    if ref[2] != otro[2]:
        return "antisentido"
    d = ((otro[0] - ref[0]) % 3) if ref[2] == 1 else ((ref[1] - otro[1]) % 3)
    return None if d == 0 else f"desfase {d}"


def ventanas_genoma(idx, cds, rng):
    """Pares (superpuesta, control, tipo) alineados a codones del gen de referencia."""
    cds = [c for c in cds if c[1] - c[0] >= 150 and 0 <= c[0] and c[1] <= idx.size]
    cubierto = np.zeros(idx.size, int)
    for c in cds:
        cubierto[c[0]:c[1]] += 1
    pares = []
    for i in range(len(cds)):
        for j in range(i + 1, len(cds)):
            ini, fin = max(cds[i][0], cds[j][0]), min(cds[i][1], cds[j][1])
            if fin - ini < MIN_SUP:
                continue
            ref, otro = (cds[i], cds[j]) if cds[i][1] - cds[i][0] >= cds[j][1] - cds[j][0] else (cds[j], cds[i])
            t = desfase(ref, otro)
            if t is None:
                continue
            g = gen(idx, ref)
            u0, u1 = sorted((a_gen(ref, ini), a_gen(ref, fin - 1)))
            u0 = int(np.ceil(u0/3)*3)
            largo = min((u1 + 1 - u0)//3*3, MAX_VENT)
            if largo < MIN_SUP - 3:
                continue
            sup = g[u0:u0 + largo]
            # control: tramo del mismo gen sin otro CDS (cubierto == 1), alineado a codones
            libre = np.array([cubierto[x] == 1 for x in range(ref[0], ref[1])])
            if ref[2] == -1:
                libre = libre[::-1]
            inicios = [s for s in range(0, g.size - largo + 1, 3) if libre[s:s + largo].all()]
            if inicios:
                s0 = int(rng.choice(inicios))
                ctl = g[s0:s0 + largo]
            else:
                ctl = None
                for c in rng.permutation(len(cds)):
                    c = cds[c]
                    if c is ref or c is otro:
                        continue
                    g2 = gen(idx, c)
                    lib2 = np.array([cubierto[x] == 1 for x in range(c[0], c[1])])
                    if c[2] == -1:
                        lib2 = lib2[::-1]
                    ini2 = [s for s in range(0, g2.size - largo + 1, 3) if lib2[s:s + largo].all()]
                    if ini2:
                        s0 = int(rng.choice(ini2))
                        ctl = g2[s0:s0 + largo]
                        break
            if ctl is None or np.any(sup > 3) or np.any(ctl > 3):
                continue
            interno = bool(u0 >= 30 and u0 + largo <= g.size - 30)
            pares.append((sup.astype(np.uint8), ctl.astype(np.uint8), t, interno))
    return pares


def capas_ventana(s):
    r = si.tensor_ventana(s, HM)
    if r is None:
        return None
    p, C, M, K = r
    Kp = K.T                                                                      # (256, T)
    cuenta = np.bincount(CLASE, minlength=9)
    medias = np.stack([Kp[:, CLASE == c].mean(1) for c in range(9)], 1)          # (256, 9)
    const = Kp.mean(1)
    return {"composición": p, "pares": C[1:].reshape(-1), "4 pos. (M)": M.T.reshape(-1), "cumulante": Kp.reshape(-1),
            "  constante": const, "  ritmo 3": (medias - const[:, None]).reshape(-1), "  resto": (Kp - medias[:, CLASE]).reshape(-1)}


def barajar_codones(s, rng):
    t = s[:s.size//3*3].reshape(-1, 3)
    return t[rng.permutation(t.shape[0])].reshape(-1)


def medir_par(sup, ctl, rng):
    """Diferencia superpuesta - control, real y con codones barajados (promedio de KSH)."""
    a, b = capas_ventana(sup), capas_ventana(ctl)
    if a is None or b is None:
        return None
    d = {k: a[k] - b[k] for k in CAPAS}
    acum = {k: 0.0 for k in CAPAS}
    for _ in range(KSH):
        a2, b2 = capas_ventana(barajar_codones(sup, rng)), capas_ventana(barajar_codones(ctl, rng))
        for k in CAPAS:
            acum[k] = acum[k] + (a2[k] - b2[k])/KSH
    return d, {k: d[k] - acum[k] for k in CAPAS}


def nombre_col(capa, j):
    if capa == "composición":
        return "ACGT"[j]
    if capa == "pares":
        h, k = divmod(j, 16)
        return f"{si.nombre_combo(k, 2)} h={h + 1}"
    if capa == "  constante":
        return si.nombre_combo(j)
    if capa == "  ritmo 3":
        k, c = divmod(j, 9)
        return f"{si.nombre_combo(k)} clase ({c // 3},{c % 3})"
    k, t = divmod(j, H1.size)
    return f"{si.nombre_combo(k)} ({H1[t]},{H2[t]})"


def pruebas(D, rng):
    """D: dict capa -> (G, columnas) diferencias por genoma."""
    out = {}
    for capa in CAPAS:
        X = D[capa]
        idx = np.arange(X.shape[0])
        cols = np.arange(X.shape[1])
        r = si.prueba_signos(si.gram(X, idx, cols), 4999, rng)
        m = si.prueba_max(X, idx, cols, 1999, rng)
        z = X.sum(0)/np.sqrt(np.maximum((X**2).sum(0), 1e-300))
        top = np.argsort(-np.abs(z))[:6]
        out[capa] = (r["R"], r["p_arriba"], m["p_max"], [(nombre_col(capa, int(j)), float(z[j])) for j in top])
    return out


def por_genoma(lista, cual):
    """lista de (genoma, tipo, (d, dd)): promedio por genoma de d (cual=0) o dd (cual=1)."""
    grupos = defaultdict(list)
    for g, t, r in lista:
        grupos[g].append(r[cual])
    claves = sorted(grupos)
    return {capa: np.stack([np.mean([x[capa] for x in grupos[g]], 0) for g in claves]) for capa in CAPAS}, claves


def tabla(titulo, res):
    L = [titulo, f"   {'capa':14s} {'R':>7s} {'p(Q)':>7s} {'p(máx)':>7s}   mayores |z|"]
    for capa in CAPAS:
        R, pq, pm, top = res[capa]
        marca = "*" if min(pq, pm) <= U else " "
        L.append(f"   {capa:14s} {R:7.2f} {pq:7.4f} {pm:7.4f}{marca}  " + "; ".join(f"{n} {z:+.1f}" for n, z in top[:4]))
    return L


def cargar_refseq():
    out = []
    for acc, seq, reg, linaje, org in fichas(os.path.join(RAIZ, "datos", "virus_pequenos", "refseq_familias.gb")):
        idx = a_enteros(seq).astype(np.int16)
        idx[idx < 0] = 255
        out.append((acc, familia(linaje), idx.astype(np.uint8), cds_simples(reg)))
    return out


def cargar_circo():
    meta = {r["acceso"]: r["especie_ictv"] for r in csv.DictReader(open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_metadatos.tsv"), encoding="utf-8"), delimiter="\t")}
    por_especie = {}
    for acc, seq, reg, linaje, org in fichas(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genbank.gb")):
        esp = meta.get(acc, "")
        if not esp or esp in por_especie:
            continue
        cds = cds_simples(reg)
        hay = any(min(c1[1], c2[1]) - max(c1[0], c2[0]) >= MIN_SUP and desfase(c1, c2) is not None
                  for i, c1 in enumerate(cds) for c2 in cds[i + 1:] if c1[1] - c1[0] >= 150 and c2[1] - c2[0] >= 150)
        if hay:
            idx = a_enteros(seq).astype(np.int16)
            idx[idx < 0] = 255
            por_especie[esp] = (acc, "Circoviridae", idx.astype(np.uint8), cds)
    return list(por_especie.values())


def analizar(genomas, rng, nulo=False):
    """Lista de (genoma, tipo, (d, dd)). Con nulo=True la ventana 'superpuesta' se cambia por otro tramo de un solo marco."""
    lista = []
    for acc, fam, idx, cds in genomas:
        for sup, ctl, t, interno in ventanas_genoma(idx, cds, rng):
            if nulo:
                otros = ventanas_genoma(idx, cds, rng)
                if not otros:
                    continue
                sup = otros[int(rng.integers(len(otros)))][1]
                if sup.size != ctl.size:
                    largo = min(sup.size, ctl.size)//3*3
                    sup, ctl = sup[:largo], ctl[:largo]
            r = medir_par(sup, ctl, rng)
            if r is not None:
                lista.append((acc, (fam, t, interno), r))
    return lista


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261114)
    L = ["GENES SUPERPUESTOS Y EL TENSOR DE U^3 (256 combinaciones, casillas h1 < h2 <= 15). Unidad: genoma. '*' = min(p) <= 0,005.", ""]
    ref = cargar_refseq()
    lista = analizar(ref, rng)
    tipos = Counter(k[1] for _, k, _ in lista)
    fams = Counter(k[0] for _, k, _ in lista)
    L.append(f"RefSeq 8 familias: {len(lista)} pares (superpuesta, control) en {len({g for g, _, _ in lista})} genomas; tipos {dict(tipos)}; familias {dict(fams)}")
    L.append("")
    resultados = {}
    for cual, titulo in ((0, "P1  superpuesta - control"), (1, "P2  diferencia en diferencias (menos lo mismo con codones barajados)")):
        D, claves = por_genoma(lista, cual)
        res = pruebas(D, rng)
        resultados[cual] = (D, res)
        L += tabla(titulo, res)
        L.append("")
    # validación nula
    for semilla in (1, 2):
        nl = analizar(ref, np.random.default_rng(700 + semilla), nulo=True)
        for cual, titulo in ((0, "P1"), (1, "P2")):
            D, _ = por_genoma(nl, cual)
            res = pruebas(D, rng)
            L.append(f"NULO semilla {semilla}, {titulo} ({len(nl)} pares): " + "; ".join(f"{c.strip()} p={min(res[c][1], res[c][2]):.4f}" for c in CAPAS))
    L.append("")
    # por tipo y familia (descriptivo, P1, cumulante y ritmo 3)
    for clave, nombre in ((1, "tipo"), (0, "familia")):
        for valor in sorted({k[clave] for _, k, _ in lista}):
            sub = [x for x in lista if x[1][clave] == valor]
            if len({g for g, _, _ in sub}) < 8:
                continue
            for cual in (0, 1):
                D, _ = por_genoma(sub, cual)
                res = pruebas(D, rng)
                L.append(f"   {nombre} {valor:14s} {'P1' if cual == 0 else 'P2'} ({len({g for g, _, _ in sub})} genomas): "
                         + "; ".join(f"{c.strip()} R={res[c][0]:.2f} p={min(res[c][1], res[c][2]):.4f}" for c in ("composición", "pares", "cumulante", "  ritmo 3", "  resto")))
    L.append("")
    # réplica en circovirus
    circo = cargar_circo()
    lc = analizar(circo, rng)
    L.append(f"RÉPLICA circovirus: {len(lc)} pares en {len({g for g, _, _ in lc})} especies; tipos {dict(Counter(k[1] for _, k, _ in lc))}")
    for cual, titulo in ((0, "P1"), (1, "P2")):
        D, _ = por_genoma(lc, cual)
        res = pruebas(D, rng)
        L += tabla(f"   {titulo}", res)
        a = resultados[cual][0]["  ritmo 3"].mean(0)
        b = D["  ritmo 3"].mean(0)
        L.append(f"   correlación de la firma media 'ritmo 3' RefSeq vs circovirus ({titulo}): {np.corrcoef(a, b)[0, 1]:+.2f}")
    L.append("")
    D1, res1 = resultados[0]
    D2, res2 = resultados[1]
    p1 = min(res1["cumulante"][1], res1["cumulante"][2])
    p2 = min(res2["cumulante"][1], res2["cumulante"][2])
    L.append("CRITERIOS")
    L.append(f"   P1 (cumulante, superpuesta - control): p = {p1:.4f} -> {'SE CUMPLE' if p1 <= U else 'no se cumple'}")
    L.append(f"   P2 (cumulante, menos codones barajados): p = {p2:.4f} -> {'SE CUMPLE' if p2 <= U else 'no se cumple'}")
    L.append("   Conclusión: " + ("la superposición deja una firma propia de 4 posiciones que depende del segundo marco" if p1 <= U and p2 <= U else
                                   "la superposición deja una firma propia de 4 posiciones (sin probar que dependa del segundo marco)" if p1 <= U else
                                   "no se detecta firma propia de 4 posiciones"))
    np.savez_compressed(os.path.join(SALIDA, "superposicion_u3.npz"), **{f"P1_{k.strip()}": v for k, v in D1.items()}, **{f"P2_{k.strip()}": v for k, v in D2.items()})
    texto = "\n".join(L)
    open(os.path.join(SALIDA, "superposicion_u3.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(texto, flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
