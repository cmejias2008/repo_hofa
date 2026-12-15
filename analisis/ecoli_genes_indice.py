"""El termómetro gen por gen en Escherichia coli.

Para cada gen que codifica proteína (CDS de un solo tramo, 300 a 2.400 letras, sin "pseudo"), leído en su
propia hebra, se calcula el índice: z de su U^3 (purina-pirimidina, cubos no degenerados) frente a 5
controles con exactamente los mismos módulos de Fourier. Para cruzar después se guardan: largo, GC,
GC en la tercera posición del codón, si se superpone con otro gen (>= 30 letras), y el producto.

Uso (1 proceso por defecto, ~1 h; continúa lo ya guardado):
    python analisis/ecoli_genes_indice.py
Escribe analisis/resultados/ecoli_genes_indice.tsv (se va completando) y ecoli_genes_indice.txt.
"""
import csv
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import fases_aleatorias                                   # noqa: E402
from herramientas.codificacion import a_enteros, codificar_enteros, leer_fasta   # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
from pcv2_indicios import COMP                                              # noqa: E402
from herramientas.orbitas import funcion_dual                               # noqa: E402


def s_nd(f, elementos_max=2**19):
    """Como prueba1_exceso_fourier.s_nd, pero en trozos más chicos para usar poca memoria (~0,2 GB)."""
    f = np.asarray(f, complex)
    D = funcion_dual(f, 2, elementos_max=elementos_max, no_degenerado=True)
    return float(np.real(np.vdot(f, D))/len(f)/np.mean(np.abs(f)**2)**4)


def prob_azar(K, umbral=2.0):
    """P(|z| > umbral) si la serie no se distingue de sus K controles. La z usa ctrl.std() (divide por K), así
    que z ~ t con K-1 grados por sqrt((K+1)/(K-1)): 0,178 con 5 controles, 0,152 con 6, 0,121 con 8, 0,104
    con 10, 0,063 con 30."""
    from scipy import stats
    return float(2*stats.t.sf(umbral/np.sqrt((K + 1)/(K - 1)), K - 1))


RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "analisis", "resultados")
K = 5
PROCESOS = int(os.environ.get("PROCESOS", "1"))


def leer_cds():
    """(inicio0, fin0, hebra, gen, locus, producto) de los CDS de un solo tramo."""
    texto = open(os.path.join(RAIZ, "datos", "ecoli", "NC_000913.3_caracteristicas.txt")).read()
    cds, actual = [], None
    for linea in texto.split("\n"):
        m = re.match(r"^(\d+)\t(\d+)\t(\w+)\s*$", linea)
        if m:
            if actual:
                cds.append(actual)
            a, b, tipo = int(m.group(1)), int(m.group(2)), m.group(3)
            actual = {"a": a, "b": b, "tipo": tipo, "gen": "", "locus": "", "producto": "", "pseudo": False, "tramos": 1}
            continue
        if re.match(r"^\d+\t\d+\s*$", linea) and actual:                    # tramo adicional (gen partido)
            actual["tramos"] += 1
            continue
        if actual and linea.startswith("\t\t\t"):
            partes = linea.strip().split("\t")
            clave, valor = partes[0], (partes[1] if len(partes) > 1 else "")
            nombres = {"gene": "gen", "locus_tag": "locus", "product": "producto"}
            if clave in nombres:
                actual[nombres[clave]] = valor
            if clave == "pseudo":
                actual["pseudo"] = True
    if actual:
        cds.append(actual)
    out, ultimo_gen = [], None
    for c in cds:
        if c["tipo"] == "gene":
            ultimo_gen = c
            continue
        if c["tipo"] != "CDS" or c["tramos"] != 1 or c["pseudo"]:
            continue
        if ultimo_gen and (ultimo_gen["a"], ultimo_gen["b"]) == (c["a"], c["b"]):   # nombre e id vienen en "gene"
            c["gen"], c["locus"] = c["gen"] or ultimo_gen["gen"], c["locus"] or ultimo_gen["locus"]
            if ultimo_gen["pseudo"]:
                continue
        if not c["locus"]:
            continue
        hebra = 1 if c["b"] > c["a"] else -1
        ini, fin = (c["a"] - 1, c["b"]) if hebra == 1 else (c["b"] - 1, c["a"])
        if (fin - ini) % 3 == 0:
            out.append((ini, fin, hebra, c["gen"], c["locus"], c["producto"]))
    return out


def indice(args):
    clave, idx, semilla = args
    rng = np.random.default_rng(semilla)
    f = codificar_enteros(idx, "purina-pirimidina")
    real = s_nd(f)
    ctrl = np.array([s_nd(fases_aleatorias(f, rng)) for _ in range(K)])
    return clave, real, ctrl.tolist(), float((real - ctrl.mean())/ctrl.std())


def main():
    t0 = time.time()
    genoma = a_enteros(leer_fasta(os.path.join(RAIZ, "datos", "ncbi", "NC_000913.3.fasta"))[0][1])
    cds = leer_cds()
    todos = sorted(cds)
    tareas, info = [], {}
    for j, (ini, fin, hebra, gen, locus, prod) in enumerate(todos):
        L = fin - ini
        if not 300 <= L <= 2400:
            continue
        seq = genoma[ini:fin] if hebra == 1 else COMP[genoma[ini:fin]][::-1]
        if (seq < 0).any():
            continue
        superp = any(o is not todos[j] and min(fin, o[1]) - max(ini, o[0]) >= 30 for o in todos[max(0, j - 5):j + 6] if o != todos[j])
        tercera = seq[2::3]
        info[locus] = {"gen": gen, "producto": prod, "largo": L, "hebra": hebra,
                       "gc": float(np.mean((seq == 1) | (seq == 2))), "gc3": float(np.mean((tercera == 1) | (tercera == 2))),
                       "superpuesto": int(superp)}
        tareas.append((locus, seq, j))
    ruta = os.path.join(SALIDA, "ecoli_genes_indice.tsv")
    hechos = {}
    if os.path.exists(ruta):
        for r in csv.DictReader(open(ruta, encoding="utf-8"), delimiter="\t"):
            hechos[r["locus"]] = float(r["z"])
    pendientes = [t for t in tareas if t[0] not in hechos]
    print(f"[{time.strftime('%H:%M:%S')}] {len(cds)} CDS de un tramo; {len(tareas)} entre 300 y 2.400 letras; "
          f"ya calculados {len(hechos)}, faltan {len(pendientes)}", flush=True)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as fh, ProcessPoolExecutor(PROCESOS, initializer=_iniciar_trabajador) as ex:
        w = csv.writer(fh, delimiter="\t")
        if nuevo:
            w.writerow(["locus", "gen", "producto", "largo", "hebra", "gc", "gc3", "superpuesto", "z", "real"] + [f"control{j}" for j in range(K)])
        futuros = [ex.submit(indice, t) for t in pendientes]
        for n, fu in enumerate(as_completed(futuros), 1):
            locus, real, ctrl, z = fu.result()
            hechos[locus] = z
            i = info[locus]
            w.writerow([locus, i["gen"], i["producto"], i["largo"], i["hebra"], f"{i['gc']:.4f}", f"{i['gc3']:.4f}",
                        i["superpuesto"], f"{z:.4f}", real] + ctrl)
            fh.flush()
            if n % 200 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pendientes)}", flush=True)
    z = np.array([hechos[l] for l in info if l in hechos])
    locs = [l for l in info if l in hechos]
    cat = lambda patron: np.array([bool(re.search(patron, info[l]["producto"], re.I)) for l in locs])
    L = [f"Índice gen por gen en E. coli: {len(z)} genes. z medio {z.mean():+.2f}; |z| > 2 en {np.mean(np.abs(z) > 2):.2f} "
         f"(z > 2: {np.mean(z > 2):.2f}; z < -2: {np.mean(z < -2):.2f}); con 5 controles, por azar 0.18.", ""]
    for nombre, mascara in [("proteínas ribosomales", cat(r"ribosomal (subunit )?protein")),
                            ("transposasas, fagos, profagos", cat(r"transposase|phage|prophage|insertion element|IS\d")),
                            ("proteínas hipotéticas / sin caracterizar", cat(r"hypothetical|uncharacterized|DUF")),
                            ("superpuestos con otro gen", np.array([info[l]["superpuesto"] == 1 for l in locs]))]:
        if mascara.sum():
            L.append(f"  {nombre:42s} n={mascara.sum():4d} | z medio {z[mascara].mean():+.2f} | |z|>2 {np.mean(np.abs(z[mascara]) > 2):.2f}"
                     f" | resto: z medio {z[~mascara].mean():+.2f}")
    for prop in ("largo", "gc", "gc3"):
        L.append(f"  correlación de z con {prop}: {np.corrcoef(z, [info[l][prop] for l in locs])[0, 1]:+.2f}")
    orden = np.argsort(z)
    L += ["", "Los 12 genes con z más alto:"] + [f"  {z[i]:+6.2f}  {locs[i]:6s} {info[locs[i]]['gen']:7s} {info[locs[i]]['producto'][:60]}" for i in orden[::-1][:12]]
    L += ["", "Los 12 genes con z más bajo:"] + [f"  {z[i]:+6.2f}  {locs[i]:6s} {info[locs[i]]['gen']:7s} {info[locs[i]]['producto'][:60]}" for i in orden[:12]]
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "ecoli_genes_indice.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
