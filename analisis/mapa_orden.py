"""¿Qué es el orden que ve U^3 en los circovirus? Mapa por pares de saltos, lectura de letras y prueba de la causa.

La capa de orden se abre EXACTAMENTE en casillas V(h1, h2) (herramientas/mapa_u3.py): el desequilibrio al cuadrado del patrón
de 4 letras en las posiciones (x, x+h1, x+h2, x+h1+h2). Las casillas sueltas tienen poco poder (validado: una repetición
perfecta necesita ~90 letras en N=1767 para destacar en su fila; un patrón con huecos, ~160 sitios), así que el mapa se
agrega por distancia (mayor salto) y por la clase módulo 3 de los saltos (sin pérdida: la suma de todo es la capa).

Casos, elegidos antes de mirar: pato A, pato G, PCV2 purina-pirimidina, ganso T, ganso purina-pirimidina (hacia abajo).
Genomas: los de capa_orden.py (uno por grupo de semejanza, hasta 15 por especie).

CONTROLES por genoma: 19 M2 (mismos tripletes; define el exceso) y, para la escalera de causas, 9 de cada uno de:
B (letras barajadas), M3, M4, M5 (palabras de 4, 5, 6 letras; M5 casi copia trozos del genoma), R (M2 ajustado por zona:
quita la explicación "el genoma no es una sola cadena homogénea"), C (codones barajados en marco dentro de cada gen),
S (sinónimos barajados: misma proteína, mismo uso de codones) y P (mismos pares de codones vecinos en cada gen).
Causalidad por zona (Rep, Cap, entre genes), 5 repeticiones: BORRAR = genoma real con esa zona reemplazada por M2 de la zona;
IMPLANTAR = control M2 del genoma entero con las letras reales de esa zona.

CRITERIOS, fijados antes de mirar los genomas reales:
(1) Moneda heredada. Tres genomas por caso (primero, central y último en orden de acceso), 199 controles M2 cada uno, sobre la
    capa completa y sobre las casillas con saltos <= w, w prefijado por caso (PCV2 10; pato 100; ganso T y ganso pp, completo).
    p = (1 + controles >= real)/200, unilateral (hacia abajo en ganso pp). El caso pasa si al menos 2 de 3 genomas tienen
    p <= 0,01 (Bonferroni por 5 casos).
(2) Concentración. Un conjunto de clases (distancia x módulo 3) es "lugar del exceso" si contiene <= 5 % de las casillas, lleva
    >= 50 % del exceso del caso, y en >= 50 % de los genomas su exceso supera a sus 19 controles (azar 0,05). Si ninguna clase
    única lo cumple, el caso se declara "repartido".
(3) Patrón legible. Fila h (o casilla) caliente si su z respecto de 19 M2 supera el máximo alcanzado por cada uno de los controles
    (mismo cálculo dejando uno fuera) en >= 50 % de los genomas, con el mismo h en >= 5 genomas. Las letras se leen sólo
    en filas o casillas que cumplan esto, y en las más altas de cada caso a título descriptivo (se marca como tal).
(4) Causa. Una zona es causa si borrarla deja <= 25 % del exceso e implantarla recupera >= 50 %. Un control de la escalera
    "explica" el exceso si conserva >= 75 % de él.

Uso (2 procesos, ~40 min; continúa lo guardado):
    python analisis/mapa_orden.py medir
Validación con estructura plantada: python analisis/mapa_orden.py validar
Resumen: python analisis/mapa_orden.py resumen
"""
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.mapa_u3 import pesos                                      # noqa: E402
from herramientas.normas import u3_no_degenerada                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
from pcv2_sinonimos_pares import a_codones, a_letras, pares                 # noqa: E402
from que_detecta_u3 import COMP, barajar_sinonimos, cds, zonas              # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(co.SALIDA, "mapa_orden")
CASOS = [("Circovirus duck", "A"), ("Circovirus duck", "G"), ("Circovirus porcine2", "purina-pirimidina"),
         ("Circovirus goose", "T"), ("Circovirus goose", "purina-pirimidina")]
W_PREFIJADO = {("Circovirus duck", "A"): 100, ("Circovirus duck", "G"): 100, ("Circovirus porcine2", "purina-pirimidina"): 10,
               ("Circovirus goose", "T"): None, ("Circovirus goose", "purina-pirimidina"): None}
BANDAS = np.array([10, 25, 50, 100, 150, 300, 10**9])
NOMBRES_BANDA = ["1-10", "11-25", "26-50", "51-100", "101-150", "151-300", ">300"]
NB = len(BANDAS)
LOCAL = 30
KM2, KESC, KZONA, KLARGO = 19, 9, 5, 199
ESCALERA = ["B", "M3", "M4", "M5", "R", "C", "S", "P"]
ZONAS = ["gen Rep", "gen Cap", "entre genes"]


def senal(idx, j):
    return co.senales(idx)[j]


def medir_secuencia(f):
    """Tabla exacta de la capa de orden: T[banda de h1, banda de h2, h1 mod 3, h2 mod 3], filas, casillas locales y ritmos."""
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    E = np.mean(np.abs(f)**2)
    norma = float(N)**4*E**4
    H = N//2
    w = pesos(N)
    hs = np.arange(1, H + 1)
    banda = np.searchsorted(BANDAS, hs)
    clase = banda*3 + hs % 3
    T = np.zeros((NB*3, NB*3))
    filas = np.zeros(H)
    local = np.zeros((LOCAL, LOCAL))
    Q = np.zeros(N)
    unimodular = np.allclose(np.abs(f), np.abs(f[0]))
    nuevo = np.arange(1, H + 1)
    for h in hs:
        g = f*np.conj(np.roll(f, -int(h)))
        P = np.abs(np.fft.fft(g))**2
        ac = np.fft.ifft(P)
        if unimodular:
            resta = float(N)*np.abs(f[0])**8
            resta_c = np.full(H, resta)
            resta_tot = resta*(N - 1)
        else:
            gg = np.abs(g)**2
            r = np.fft.ifft(np.abs(np.fft.fft(gg))**2).real
            resta_c = r[nuevo]
            resta_tot = r[1:].sum()
        v = (np.abs(ac[nuevo])**2 - resta_c)/norma
        pond = w*v
        filas[h - 1] = pond.sum()
        T[clase[h - 1]] += w[h - 1]*np.bincount(clase, weights=pond, minlength=NB*3)
        if h <= LOCAL:
            local[h - 1] = v[:LOCAL]
        P0 = P - P.mean()
        Q += w[h - 1]*(P0**2/(N*norma) - resta_tot/(N*norma))
    k = np.minimum(np.arange(N), N - np.arange(N))
    xi = k/N
    ritmos = np.array([Q[k == 0].sum(), Q[(k >= 1) & (k <= 10)].sum(), Q[np.abs(xi - 1/3) <= 3/N].sum()])
    ritmos = np.append(ritmos, Q.sum() - ritmos.sum())
    return T, filas, local, ritmos


def m2_por_zona(idx, etiquetas, rng):
    out = idx.copy()
    for z in np.unique(etiquetas):
        m = etiquetas == z
        if m.sum() >= 12:
            out[m] = markov(idx[m], 2, rng)
    return out


def rehacer_genes(idx, genes, rng, modo):
    """Baraja codones ("C") o conserva pares de codones ("P") dentro de cada gen Rep/Cap sin tocar el resto."""
    out = idx.copy()
    for a, b, hebra, tipo in genes:
        if tipo == "otro" or (b - a) % 3:
            continue
        gen = out[a:b] if hebra == 1 else COMP[out[a:b]][::-1]
        c = a_codones(gen)
        cuerpo = c[:-1]
        cuerpo = rng.permutation(cuerpo) if modo == "C" else pares(cuerpo, rng)
        nuevo = a_letras(np.concatenate([cuerpo, c[-1:]]))
        out[a:b] = nuevo if hebra == 1 else COMP[nuevo][::-1]
    return out


def generar(tipo, idx, genes, etiquetas, rng):
    if tipo == "M2":
        return markov(idx, 2, rng)
    if tipo == "B":
        return rng.permutation(idx)
    if tipo in ("M3", "M4", "M5"):
        return markov(idx, int(tipo[1]), rng)
    if tipo == "R":
        return m2_por_zona(idx, etiquetas, rng)
    if tipo == "S":
        return barajar_sinonimos(idx, genes, rng)
    if tipo in ("C", "P"):
        return rehacer_genes(idx, genes, rng, tipo)
    if tipo.startswith("borrar:"):
        m = etiquetas == tipo.split(":")[1]
        out = idx.copy()
        if m.sum() >= 12:
            out[m] = markov(idx[m], 2, rng)
        return out
    if tipo.startswith("implantar:"):
        m = etiquetas == tipo.split(":")[1]
        out = markov(idx, 2, rng)
        out[m] = idx[m]
        return out
    raise ValueError(tipo)


def plan_controles():
    plan = [("M2", KM2)] + [(t, KESC) for t in ESCALERA]
    for z in ZONAS:
        plan += [("borrar:" + z, KZONA), ("implantar:" + z, KZONA)]
    return plan


def medir_genoma(args):
    acc, especie, sen, idx, genes, semilla = args
    rng = np.random.default_rng(semilla)
    j = co.SENALES.index(sen)
    etiquetas = zonas(len(idx), genes)
    T, fi, lo, ri = medir_secuencia(senal(idx, j))
    salida = {"real_T": T, "real_filas": fi, "real_local": lo, "real_ritmos": ri, "N": len(idx),
              "real_capa": u3_no_degenerada(senal(idx, j))}
    assert abs(T.sum() - salida["real_capa"]) <= 1e-9*max(abs(salida["real_capa"]), 1e-12), (T.sum(), salida["real_capa"])
    for tipo, K in plan_controles():
        Ts, Fs, Ls, Rs = [], [], [], []
        for _ in range(K):
            s = generar(tipo, idx, genes, etiquetas, rng)
            t, f2, l2, r2 = medir_secuencia(senal(s, j))
            Ts.append(t)
            Rs.append(r2)
            if tipo == "M2":
                Fs.append(f2)
                Ls.append(l2)
        salida[tipo + "_T"] = np.array(Ts)
        salida[tipo + "_ritmos"] = np.array(Rs)
        if tipo == "M2":
            salida["M2_filas"] = np.array(Fs)
            salida["M2_local"] = np.array(Ls)
    return acc, especie, sen, salida


def ruta(acc, sen):
    return os.path.join(SALIDA, f"{acc}__{sen}.npz")


def capa_hasta(T, w):
    """Suma de las casillas con ambos saltos <= w (T con las dos primeras dimensiones por clase)."""
    n = NB*3 if w is None else 3*(int(np.searchsorted(BANDAS, w)) + 1)
    return T[..., :n, :n].sum((-1, -2))


def medir_largo(args):
    acc, especie, sen, idx, w, semilla = args
    rng = np.random.default_rng(semilla)
    j = co.SENALES.index(sen)
    real = medir_secuencia(senal(idx, j))[0]
    ctrl = np.array([medir_secuencia(senal(markov(idx, 2, rng), j))[0] for _ in range(KLARGO)])
    return acc, especie, sen, {"w": -1 if w is None else w, "real": capa_hasta(real, w), "ctrl": capa_hasta(ctrl, w),
                               "real_c": real.sum(), "ctrl_c": ctrl.sum((1, 2))}


def cargar():
    especies, elegidos, idx = co.elegir()
    necesarios = {a for a, e in elegidos if any(e == c[0] for c in CASOS)}
    regs = {}
    for reg in open(os.path.join(RAIZ, "datos", "ncbi_virus", "circoviridae_genbank.gb"), encoding="utf-8", errors="replace").read().split("\n//"):
        m = re.search(r"^VERSION\s+(\S+)", reg, re.M)
        if m and m.group(1) in necesarios:
            regs[m.group(1)] = reg
    return elegidos, idx, regs


def medir():
    os.makedirs(SALIDA, exist_ok=True)
    t0 = time.time()
    elegidos, idx, regs = cargar()
    tareas = []
    for ic, (e, s) in enumerate(CASOS):
        for ia, a in enumerate(sorted(x for x, ee in elegidos if ee == e)):
            if not os.path.exists(ruta(a, s)):
                tareas.append((a, e, s, idx[a], cds(regs[a], len(idx[a])), 50000 + 100*ic + ia))
    print(f"[{time.strftime('%H:%M:%S')}] faltan {len(tareas)} genoma-caso", flush=True)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        for n, fu in enumerate(as_completed([ex.submit(medir_genoma, t) for t in tareas]), 1):
            a, e, s, d = fu.result()
            np.savez_compressed(ruta(a, s), **d)
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)} {a} {s}", flush=True)
        tareas2 = []
        for ic, (e, s) in enumerate(CASOS):
            accs = sorted(x for x, ee in elegidos if ee == e)
            for ia, a in enumerate((accs[0], accs[len(accs)//2], accs[-1])):
                if not os.path.exists(ruta(a, s + "__largo")):
                    tareas2.append((a, e, s, idx[a], W_PREFIJADO[(e, s)], 70000 + 100*ic + ia))
        for n, fu in enumerate(as_completed([ex.submit(medir_largo, t) for t in tareas2]), 1):
            a, e, s, d = fu.result()
            np.savez_compressed(ruta(a, s + "__largo"), **d)
            print(f"[{time.strftime('%H:%M:%S')}] controles largos {n}/{len(tareas2)} {a} {s}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


# ---------------------------------------------------------------- resumen de un caso a partir de lo guardado


def resumir_caso(D, abajo=False):
    """D: lista de diccionarios de medir_genoma. Devuelve las tablas de la lectura."""
    L = []
    signo = -1.0 if abajo else 1.0
    real = np.array([d["real_T"] for d in D])
    m2 = np.array([d["M2_T"] for d in D])                                     # genomas x K x clases x clases
    capa = real.sum((1, 2))
    capa_m2 = m2.sum((2, 3))
    base = capa_m2.mean(1)
    exc = signo*(capa - base)
    sd = capa_m2.std(1, ddof=1)
    total = exc.mean()
    arriba = np.mean(signo*capa > (signo*capa_m2).max(1))
    L.append(f"   Capa completa: exceso medio {signo*total*1e6:+.2f}e-6, z mediano {np.median(signo*exc/sd):+.2f}, supera a sus {KM2} M2 en {arriba:.2f} de los genomas (azar 0.05).")
    # distancias: por mayor salto
    L.append("   Por distancia (mayor de los dos saltos): % del exceso y fracción de genomas que supera a sus 19 M2 en esa banda.")
    def suma_mayor(T, b):
        n0 = 3*b
        n1 = 3*(b + 1)
        return T[..., n0:n1, :n1].sum((-1, -2)) + T[..., :n0, n0:n1].sum((-1, -2))
    fila1, fila2, fila3 = [], [], []
    for b in range(NB):
        r, c = suma_mayor(real, b), suma_mayor(m2, b)
        e = signo*(r - c.mean(1))
        fila1.append(100*e.mean()/total if total else np.nan)
        fila2.append(np.mean(signo*r > (signo*c).max(1)))
        fila3.append(np.median(e/c.std(1, ddof=1)))
    L.append("      banda     " + " ".join(f"{n:>8s}" for n in NOMBRES_BANDA))
    L.append("      % exceso  " + " ".join(f"{v:8.0f}" for v in fila1))
    L.append("      supera    " + " ".join(f"{v:8.2f}" for v in fila2))
    L.append("      z mediano " + " ".join(f"{v:8.2f}" for v in fila3))
    # módulo 3 (todas las distancias y sólo locales)
    def clases_mod3(T, w_bandas):
        out = np.zeros(T.shape[:-2] + (3, 3))
        for b1 in range(w_bandas):
            for b2 in range(w_bandas):
                out += T[..., b1*3:b1*3 + 3, b2*3:b2*3 + 3]
        return out
    for nombre, wb in (("todas las distancias", NB), ("saltos <= 10", 1), ("saltos <= 100", 4)):
        r, c = clases_mod3(real, wb), clases_mod3(m2, wb)
        e = signo*(r - c.mean(1))
        L.append(f"   Saltos módulo 3, {nombre} (% del exceso de esta parte; fracción sobre 19 M2 entre paréntesis):")
        tot = e.mean(0).sum()
        for i in range(3):
            celdas = []
            for k in range(3):
                celdas.append(f"{100*e[:, i, k].mean()/tot:7.0f} ({np.mean(signo*r[:, i, k] > (signo*c[:, :, i, k]).max(1)):.2f})")
            L.append(f"      h1 mod 3 = {i}: " + "  ".join(celdas))
    # ritmos
    R, Rc = np.array([d["real_ritmos"] for d in D]), np.array([d["M2_ritmos"] for d in D])
    e = signo*(R - Rc.mean(1))
    L.append("   Por ritmo (xi): % del exceso.  xi=0 (autocorrelación)  lento (<=10 ciclos)  codón (cerca de 1/3)  resto")
    L.append("      " + "  ".join(f"{100*e[:, i].mean()/total:8.0f}" for i in range(4)) + f"   (fracción sobre M2: " + " ".join(f"{np.mean(signo*R[:, i] > (signo*Rc[:, :, i]).max(1)):.2f}" for i in range(4)) + ")")
    # concentración, criterio 2
    N = int(D[0]["N"])
    hs = np.arange(1, N//2 + 1)
    cl = np.searchsorted(BANDAS, hs)*3 + hs % 3
    cuenta = np.bincount(cl, weights=pesos(N), minlength=NB*3)
    ncel = np.outer(cuenta, cuenta)
    ncel = ncel/ncel.sum()
    e = signo*(real - m2.mean(1))
    medio = e.mean(0)
    orden = np.dstack(np.unravel_index(np.argsort(-medio.ravel()), medio.shape))[0]
    L.append("   Clases (distancia x módulo 3) con más exceso, contando (a,b) y (b,a) por separado:")
    lugar = False
    for i, k in orden[:6]:
        frac = medio[i, k]/total if total else np.nan
        sobre = np.mean(signo*real[:, i, k] > (signo*m2[:, :, i, k]).max(1))
        par = frac*2 if (i != k) else frac
        cel = ncel[i, k]*2 if (i != k) else ncel[i, k]
        marca = ""
        if cel <= 0.05 and par >= 0.5 and sobre >= 0.5:
            marca = "  <-- cumple criterio 2"
            lugar = True
        L.append(f"      h1 {NOMBRES_BANDA[i//3]:>7s} mod3={i % 3}, h2 {NOMBRES_BANDA[k//3]:>7s} mod3={k % 3}: {100*frac:6.1f} % del exceso (con simétrica {100*par:5.1f} %), {100*cel:6.3f} % de las casillas, sobre M2 {sobre:.2f}{marca}")
    L.append(f"   Criterio 2: {'hay un lugar concentrado' if lugar else 'REPARTIDO (ninguna clase cumple)'}.")
    # filas calientes
    filas_info = []
    for d in D:
        c = d["M2_filas"]
        z = signo*(d["real_filas"] - c.mean(0))/c.std(0, ddof=1)
        maximos = []
        for i in range(c.shape[0]):
            otros = np.delete(c, i, 0)
            maximos.append((signo*(c[i] - otros.mean(0))/otros.std(0, ddof=1)).max())
        filas_info.append((z, np.max(maximos)))
    cal = np.mean([z.max() > m for z, m in filas_info])
    posiciones = {}
    for z, m in filas_info:
        for h in np.flatnonzero(z > m) + 1:
            posiciones[int(h)] = posiciones.get(int(h), 0) + 1
    H = min(len(z) for z, _ in filas_info)
    Zm = np.mean([z[:H] for z, _ in filas_info], 0)
    tope = np.argsort(-Zm)[:8] + 1
    L.append(f"   Filas: fracción de genomas con una fila más alta que el máximo de sus controles {cal:.2f} (azar ~0.05). Filas repetidas en >=5 genomas: " +
             (", ".join(f"h={h} ({n})" for h, n in sorted(posiciones.items(), key=lambda t: -t[1]) if n >= 5) or "ninguna") + ".")
    L.append("      Filas con mayor z medio (descriptivo): " + ", ".join(f"h={h} ({Zm[h - 1]:+.1f})" for h in tope))
    # casillas locales
    loc = np.array([d["real_local"] for d in D])
    locc = np.array([d["M2_local"] for d in D])
    zl = signo*(loc - locc.mean(1))/locc.std(1, ddof=1)
    Zl = zl.mean(0)
    Zl[np.tril_indices(LOCAL, -1)] = -np.inf
    tope = np.dstack(np.unravel_index(np.argsort(-Zl.ravel()), Zl.shape))[0][:8]
    L.append(f"      Casillas con saltos <= {LOCAL} con mayor z medio (descriptivo): " + ", ".join(f"({a + 1},{b + 1}) {Zl[a, b]:+.1f}" for a, b in tope))
    return L, tope


def escalera(D, abajo=False):
    signo = -1.0 if abajo else 1.0
    real = np.array([d["real_T"] for d in D])
    m2 = np.array([d["M2_T"] for d in D])
    L = []
    niveles = (("completa", None), ("saltos<=10", 10), ("saltos<=100", 100))
    L.append("   Escalera: % del exceso sobre M2 que conserva cada control (100 = lo reproduce; 0 = se pierde). Criterio: >= 75 explica.")
    L.append("      " + f"{'':14s}" + " ".join(f"{t:>6s}" for t in ESCALERA))
    for nom, w in niveles:
        base = capa_hasta(m2, w).mean(1)
        exc = (signo*(capa_hasta(real, w) - base)).mean()
        fila = []
        for t in ESCALERA:
            c = np.array([d[t + "_T"] for d in D])
            fila.append(100*(signo*(capa_hasta(c, w).mean(1) - base)).mean()/exc if exc else np.nan)
        L.append(f"      {nom:14s}" + " ".join(f"{v:6.0f}" for v in fila) + f"   (exceso {signo*exc*1e6:+.2f}e-6)")
    L.append("   Por zona: % del exceso que queda al BORRAR la zona / que se recupera al IMPLANTARLA en un control. Causa: borrar <= 25 y implantar >= 50.")
    base = m2.sum((2, 3)).mean(1)
    exc = (signo*(real.sum((1, 2)) - base)).mean()
    for z in ZONAS:
        b = np.array([d["borrar:" + z + "_T"] for d in D]).sum((2, 3)).mean(1)
        i = np.array([d["implantar:" + z + "_T"] for d in D]).sum((2, 3)).mean(1)
        qb = 100*(signo*(b - base)).mean()/exc
        qi = 100*(signo*(i - base)).mean()/exc
        L.append(f"      {z:12s} borrar deja {qb:6.0f} %   implantar recupera {qi:6.0f} %" + ("   <-- causa según el criterio" if qb <= 25 and qi >= 50 else ""))
    return L


def resumen():
    elegidos, idx, regs = cargar()
    salida = ["¿Qué es el orden que ve U^3? Mapa, escalera de causas y moneda heredada (criterios en el encabezado de mapa_orden.py).", ""]
    for (e, s) in CASOS:
        accs = sorted(x for x, ee in elegidos if ee == e)
        D = [dict(np.load(ruta(a, s))) for a in accs if os.path.exists(ruta(a, s))]
        abajo = e == "Circovirus goose" and s == "purina-pirimidina"
        salida.append(f"== {co.pc_corto(e)} {s}: {len(D)} genomas" + ("  (hacia abajo: exceso = cuánto queda bajo los controles)" if abajo else ""))
        if not D:
            continue
        # moneda heredada
        w = W_PREFIJADO[(e, s)]
        ps = []
        for a in accs:
            r = ruta(a, s + "__largo")
            if os.path.exists(r):
                d = np.load(r)
                signo = -1.0 if abajo else 1.0
                p = (1 + np.sum(signo*d["ctrl"] >= signo*d["real"]))/(1 + KLARGO)
                pc = (1 + np.sum(signo*d["ctrl_c"] >= signo*d["real_c"]))/(1 + KLARGO)
                ps.append((a, p, pc))
        if ps:
            pasa = sum(p <= 0.01 for _, p, _ in ps) >= 2
            salida.append(f"   Moneda heredada ({KLARGO} controles M2, saltos {'todos' if w is None else '<= ' + str(w)}): " + "; ".join(f"{a} p={p:.3f} (capa completa p={pc:.3f})" for a, p, pc in ps) +
                          f". Criterio 1: {'PASA' if pasa else 'no pasa'}.")
        L, _ = resumir_caso(D, abajo)
        salida += L
        salida += escalera(D, abajo)
        salida.append("")
    texto = "\n".join(salida)
    print(texto)
    open(os.path.join(co.SALIDA, "mapa_orden.txt"), "w", encoding="utf-8").write(texto + "\n")


# ---------------------------------------------------------------- validación con estructura plantada


def plantar_terceras(idx, genes, rng, fuerza=0.85):
    """La tercera letra de cada codón copia la clase purina/pirimidina de la tercera anterior con probabilidad `fuerza`."""
    from pcv2_sinonimos_pares import CODIGO
    out = idx.copy()
    for a, b, hebra, tipo in genes:
        gen = out[a:b] if hebra == 1 else COMP[out[a:b]][::-1]
        c = a_codones(gen)
        for i in range(1, len(c)):
            prev = c[i - 1] % 4
            quiere_purina = (prev in (0, 2)) if rng.random() < fuerza else (prev not in (0, 2))
            opciones = [c[i] - c[i] % 4 + t for t in ((0, 2) if quiere_purina else (1, 3))]
            sinon = [o for o in opciones if CODIGO[int(o)] == CODIGO[int(c[i])]]
            if sinon:
                c[i] = sinon[rng.integers(len(sinon))]
        nuevo = a_letras(c)
        out[a:b] = nuevo if hebra == 1 else COMP[nuevo][::-1]
    return out


def validar():
    """Tres secuencias de prueba: tercera letra correlacionada, repeticiones en tándem entre genes y nulo."""
    rng = np.random.default_rng(2026)
    elegidos, idx, regs = cargar()
    base_acc = sorted(a for a, e in elegidos if e == "Circovirus porcine2")[0]
    pato_acc = sorted(a for a, e in elegidos if e == "Circovirus duck")[0]
    j_pp = co.SENALES.index("purina-pirimidina")
    L = []
    # (a) terceras letras correlacionadas
    real_pcv = idx[base_acc]
    genes = cds(regs[base_acc], len(real_pcv))
    grupo = []
    for r in range(3):
        s = plantar_terceras(barajar_sinonimos(real_pcv, genes, rng), [g for g in genes if g[3] != "otro" and (g[1] - g[0]) % 3 == 0], rng)
        grupo.append(medir_genoma(("v", "v", "purina-pirimidina", s, genes, 900 + r))[3])
    L.append("VALIDACIÓN (a): tercera letra correlacionada entre codones vecinos (sobre un PCV2 con sinónimos barajados).")
    L += resumir_caso(grupo)[0] + escalera(grupo)
    # (b) repetición en tándem entre genes, en un pato con letras azarosas
    real_pato = idx[pato_acc]
    genes_p = cds(regs[pato_acc], len(real_pato))
    et = zonas(len(real_pato), genes_p)
    pos = np.flatnonzero(et == "entre genes")
    grupo = []
    for r in range(3):
        s = markov(real_pato, 2, rng)
        tramo = 40
        cortes = np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1)
        pieza = max(cortes, key=len)
        ini = int(pieza[0])
        unidad = s[ini:ini + tramo].copy()
        n_cop = min(6, len(pieza)//tramo)
        for c in range(n_cop):
            s[ini + c*tramo:ini + (c + 1)*tramo] = unidad
        grupo.append(medir_genoma(("v", "v", "A", s, genes_p, 950 + r))[3])
    L.append("")
    L.append(f"VALIDACIÓN (b): {n_cop} copias en tándem de una unidad de 40 letras entre genes, sobre un M2 del pato.")
    L += resumir_caso(grupo)[0] + escalera(grupo)
    # (c) nulo
    grupo = []
    for r in range(3):
        s = markov(real_pcv, 2, rng)
        grupo.append(medir_genoma(("v", "v", "purina-pirimidina", s, genes, 980 + r))[3])
    L.append("")
    L.append("VALIDACIÓN (c): nulo (un M2 tratado como si fuera real).")
    L += resumir_caso(grupo)[0] + escalera(grupo)
    texto = "\n".join(L)
    print(texto)
    open(os.path.join(co.SALIDA, "mapa_orden_validacion.txt"), "w", encoding="utf-8").write(texto + "\n")


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "medir"
    {"medir": medir, "resumen": resumen, "validar": validar}[modo]()
