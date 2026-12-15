"""¿Qué es el orden que detecta la capa de orden de U^3? Dónde está, a qué distancias y si vive en los sinónimos.

Casos: las combinaciones especie x señal de capa_orden.py donde la capa de orden real supera a sus 4 controles de
Markov de orden 2 (que conservan los tripletes) en al menos la mitad de los genomas (regla fijada antes de mirar lo que
sigue). Genomas: los representantes de capa_orden.py (uno por grupo de semejanza).

(a) Dónde. La capa de orden es un promedio sobre posiciones: s_nd = media_x c(x), con c(x) = Re(conj f(x) D f(x))/(E|f|^2)^4
    y D la función dual de U^3 sin cubos degenerados. Exceso por posición: c(x) menos la capa media de 4 controles de
    Markov 2. Se suma el exceso por zona (anotación de la ficha: gen Rep, gen Cap, otros genes, zonas donde se superponen
    dos genes, entre genes) y por dos señales calculadas desde la secuencia:
    - marcos abiertos: en cuántos de los 6 marcos de lectura la posición está dentro de un tramo sin codones de término de
      al menos 100 codones (2 o más = dos lecturas posibles de las mismas letras, como en los genes superpuestos);
    - repeticiones: cuántas veces el trozo de 8 letras que empieza en la posición aparece en otra parte del genoma (ambas hebras).
    Se informa el enriquecimiento: (fracción del exceso en la zona) / (fracción del genoma que ocupa la zona).
(b) A qué distancias. U^3 sin cubos degenerados con pasos de a lo más w letras (herramientas/alcance.py), w = 10 ... 150,
    real frente a 4 controles de Markov 2: fracción de genomas que supera a los 4 (azar 0,20).
(c) Sinónimos. 4 versiones con los codones sinónimos barajados dentro de cada gen Rep y Cap (misma proteína y mismo uso
    de codones): fracción de genomas cuya capa real supera a sus 4 versiones (azar 0,20). Si el orden vive en qué sinónimo
    va en cada lugar, la real las supera.

Uso (2 procesos, ~25 min):
    python analisis/que_detecta_u3.py
Escribe analisis/resultados/que_detecta_u3.txt.
"""
import csv
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.alcance import u3_por_alcance                             # noqa: E402
from herramientas.normas import u3_no_degenerada                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador, funcion_dual          # noqa: E402
import capa_orden as co                                                     # noqa: E402
from pcv2_sinonimos_pares import a_codones, a_letras, sinonimos             # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = co.SALIDA
K = 4
WS = (10, 25, 50, 100, 150)
COMP = np.array([3, 2, 1, 0])
TERMINOS = {48, 50, 56}


def cds(reg, N):
    out = []
    for m in re.finditer(r"^     CDS             (complement\()?<?(\d+)\.\.>?(\d+)\)?\s*\n((?:\s{21}.+\n)+)", reg, re.M):
        a, b = int(m.group(2)) - 1, int(m.group(3))
        nombres = " ".join(re.findall(r'/(?:product|gene)="([^"]+)"', m.group(4))).lower()
        tipo = "Rep" if re.search(r"\brep|replica|^orf1\b", nombres) else "Cap" if re.search(r"\bcap|capsid|coat|^orf2\b", nombres) else "otro"
        if 0 <= a < b <= N:
            out.append((a, b, -1 if m.group(1) else 1, tipo))
    return out


def zonas(N, genes):
    cubre = np.zeros(N, int)
    etiqueta = np.full(N, "entre genes", dtype=object)
    for a, b, _, tipo in genes:
        cubre[a:b] += 1
    for a, b, _, tipo in sorted(genes, key=lambda g: g[3] != "otro"):         # Rep/Cap encima de "otro"
        etiqueta[a:b] = "gen " + tipo if tipo != "otro" else "otro gen"
    etiqueta[cubre >= 2] = "dos genes superpuestos"
    return etiqueta


def marcos_abiertos(idx, minimo=100):
    N = len(idx)
    cuenta = np.zeros(N, int)
    for sec, hebra in ((idx, 1), (COMP[idx][::-1], -1)):
        ext = np.concatenate([sec, sec])                                     # genoma circular
        for marco in range(3):
            n = (2*N - marco)//3
            cod = ext[marco:marco + 3*n].reshape(-1, 3) @ np.array([16, 4, 1])
            stop = np.isin(cod, list(TERMINOS))
            abiertos = np.zeros(2*N, bool)
            ini = 0
            for j in list(np.flatnonzero(stop)) + [n]:
                if j - ini >= minimo:
                    abiertos[marco + 3*ini:marco + 3*j] = True
                ini = j + 1
            pos = np.flatnonzero(abiertos) % N
            m = np.zeros(N, bool)
            m[pos] = True
            cuenta += m if hebra == 1 else m[::-1]
    return np.minimum(cuenta, 6)


def repeticiones(idx, k=8):
    N = len(idx)
    def cods(sec):
        ext = np.concatenate([sec, sec[:k - 1]])
        c = np.zeros(N, dtype=np.int64)
        for j in range(k):
            c = c*4 + ext[j:j + N]
        return c
    directo, inverso = cods(idx), cods(COMP[idx][::-1])
    cuenta = Counter(directo.tolist()) + Counter(inverso.tolist())
    return np.array([cuenta[c] - 1 for c in directo.tolist()])


def barajar_sinonimos(idx, genes, rng):
    out = idx.copy()
    for a, b, hebra, tipo in genes:
        if tipo == "otro" or (b - a) % 3:
            continue
        gen = out[a:b] if hebra == 1 else COMP[out[a:b]][::-1]
        c = a_codones(gen)
        nuevo = a_letras(np.concatenate([sinonimos(c[:-1], rng), c[-1:]]))
        out[a:b] = nuevo if hebra == 1 else COMP[nuevo][::-1]
    return out


def medir(args):
    acc, idx, j, genes, semilla = args
    rng = np.random.default_rng(semilla)
    f = co.senales(idx)[j]
    N = len(idx)
    D = funcion_dual(np.asarray(f, complex), 2, elementos_max=2**19, no_degenerado=True)
    c = np.real(np.conj(f)*D)/np.mean(np.abs(f)**2)**4
    m2 = [markov(idx, 2, rng) for _ in range(K)]
    m2_f = [co.senales(s)[j] for s in m2]
    base = np.mean([u3_no_degenerada(g) for g in m2_f])
    alc_real = u3_por_alcance(f, max(WS))
    alc_m2 = [u3_por_alcance(g, max(WS)) for g in m2_f]
    sino = [u3_no_degenerada(co.senales(barajar_sinonimos(idx, genes, rng))[j]) for _ in range(K)]
    return acc, {"exceso": c - base, "zona": zonas(N, genes), "marcos": marcos_abiertos(idx), "rep": repeticiones(idx),
                 "alc_real": alc_real[list(WS)], "alc_m2": np.array([a[list(WS)] for a in alc_m2]),
                 "real": u3_no_degenerada(f), "sino": np.array(sino), "base": base}


def main():
    t0 = time.time()
    especies, elegidos, idx = co.elegir()
    especie_de = dict(elegidos)
    filas = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(SALIDA, "capa_orden.tsv"), encoding="utf-8"), delimiter="\t"):
        filas[(r["especie"], r["senal"])][r["acceso"]] = np.array([float(r[c]) for c in ["real"] + [f"{fam}{i}" for fam in co.FAMILIAS for i in range(co.K)]])
    casos = []
    for (e, s), d in filas.items():
        M = np.array(list(d.values()))
        if np.mean(M[:, 0] > M[:, 1 + 2*co.K:1 + 3*co.K].max(1)) >= 0.5:
            casos.append((e, s))
    casos.sort()
    regs = {}
    accs_necesarios = {a for a, e in elegidos if any(e == c[0] for c in casos)}
    for reg in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genbank.gb"), encoding="utf-8", errors="replace").read().split("\n//"):
        m = re.search(r"^VERSION\s+(\S+)", reg, re.M)
        if m and m.group(1) in accs_necesarios:
            regs[m.group(1)] = reg
    tareas = []
    for e, s in casos:
        j = co.SENALES.index(s)
        for a in [a for a, ee in elegidos if ee == e]:
            tareas.append(((e, s), (a, idx[a], j, cds(regs[a], len(idx[a])), hash((a, s)) % 10**6)))
    print(f"[{time.strftime('%H:%M:%S')}] casos (supera a Markov 2 en >= 50 % de genomas): {casos}; {len(tareas)} mediciones", flush=True)
    res = defaultdict(list)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        for n, (caso, (a, r)) in enumerate(zip([t[0] for t in tareas], ex.map(medir, [t[1] for t in tareas])), 1):
            res[caso].append(r)
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)}", flush=True)

    nombres_zona = ["gen Rep", "gen Cap", "dos genes superpuestos", "otro gen", "entre genes"]
    L = ["¿Qué detecta la capa de orden de U^3? Casos donde supera a los controles que conservan tripletes (Markov 2).", "",
         "(a) Dónde: enriquecimiento del exceso sobre Markov 2 = (fracción del exceso en la zona) / (fracción del genoma).",
         "    1 = el exceso se reparte como el largo; >1 = se concentra ahí. Suma sobre los genomas del caso.",
         f"    {'caso':30s} " + " ".join(f"{z[:12]:>12s}" for z in nombres_zona) + f" {'marcos>=2':>10s} {'marcos=1':>9s} {'repetido':>9s}"]
    for caso in casos:
        R = res[caso]
        exc = np.concatenate([r["exceso"] for r in R])
        zon = np.concatenate([r["zona"] for r in R])
        mar = np.concatenate([r["marcos"] for r in R])
        rep = np.concatenate([r["rep"] for r in R])
        total = exc.sum()
        def enr(m):
            return (exc[m].sum()/total)/m.mean() if m.any() and total != 0 else np.nan
        celdas = [enr(zon == z) for z in nombres_zona] + [enr(mar >= 2), enr(mar == 1), enr(rep >= 1)]
        L.append(f"    {co.pc_corto(caso[0])[:10] + ' ' + caso[1]:30s} " + " ".join(f"{c:12.2f}" if not np.isnan(c) else f"{'-':>12s}" for c in celdas[:5])
                 + f" {celdas[5]:10.2f} {celdas[6]:9.2f} {celdas[7]:9.2f}")
        frac = {z: np.mean(zon == z) for z in nombres_zona}
        L.append(f"    {'':30s} " + " ".join(f"{100*frac[z]:11.0f}%" for z in nombres_zona) + f" {100*np.mean(mar >= 2):9.0f}% {100*np.mean(mar == 1):8.0f}% {100*np.mean(rep >= 1):8.0f}%   (fracción del genoma)")
    L += ["", "(b) A qué distancias: fracción de genomas cuya U3 sin cubos degenerados con pasos <= w supera a sus 4 controles de",
          "    Markov 2 (azar 0,20). La última columna es el genoma completo (todos los pasos).",
          f"    {'caso':30s} " + " ".join(f"{'w=' + str(w):>7s}" for w in WS) + f" {'completo':>9s}"]
    for caso in casos:
        R = res[caso]
        fr = [np.mean([r["alc_real"][i] > r["alc_m2"][:, i].max() for r in R]) for i in range(len(WS))]
        full = np.mean([r["real"] > max(filas[caso][a][1 + 2*co.K:1 + 3*co.K]) for r, a in zip(R, [a for a, ee in elegidos if ee == caso[0]])])
        L.append(f"    {co.pc_corto(caso[0])[:10] + ' ' + caso[1]:30s} " + " ".join(f"{v:7.2f}" for v in fr) + f" {full:9.2f}")
    L += ["", "(c) Sinónimos: fracción de genomas cuya capa real supera a sus 4 versiones con sinónimos barajados en Rep y Cap",
          "    (azar 0,20), y cuánto del exceso sobre Markov 2 queda en las versiones barajadas.",
          f"    {'caso':30s} {'real > sinónimos':>17s} {'exceso que conservan los barajados':>36s}"]
    for caso in casos:
        R = res[caso]
        sup = np.mean([r["real"] > r["sino"].max() for r in R])
        conserva = np.mean([r["sino"].mean() - r["base"] for r in R])/np.mean([r["real"] - r["base"] for r in R])
        L.append(f"    {co.pc_corto(caso[0])[:10] + ' ' + caso[1]:30s} {sup:17.2f} {100*conserva:35.0f}%")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(SALIDA, "que_detecta_u3.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
