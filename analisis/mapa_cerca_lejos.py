"""La capa de orden de U^3 cortada en cerca y lejos, y la escalera de causas sólo donde lo cercano supera a sus controles.

Reemplaza a mapa_orden.py, cuya validación mostró que la capa completa y los porcentajes sobre ella no sirven: 5 copias
plantadas de un trozo de 40 letras se ven con z +11,5 en su banda y z -0,35 en la capa completa, y en un caso sin estructura
la regla por zonas marcó una "causa" falsa. Estos criterios se fijaron DESPUÉS de esa validación y ANTES de mirar genomas reales.

CORTE (exacto). capa de orden = cerca + mixto + lejos. cerca(w) = casillas V(h1, h2) con ambos saltos <= w (herramientas/mapa_u3.py);
mixto = un salto <= 150 y el otro > 150; lejos = ambos saltos > 150. Las casillas suman sobre todo el genoma: el tercer paso no se
limita. (La validación mostró por qué hay que separar el mixto: una correlación a distancia 3 entra a TODAS las casillas de la
fila h = 3, también las de c grande, así que subiría un "lejos" que no fuera realmente lejano.)

Casos, fijados antes de mirar: pato A, pato G, PCV2 purina-pirimidina, ganso T, ganso purina-pirimidina (hacia abajo) y, para
aclarar si la codificación compleja es ciega a la clase purina/pirimidina, la señal binaria RY (1 si purina, centrada) en PCV2,
pato y ganso. Genomas: los de capa_orden.py. Controles por genoma: 19 M2, y 9 de cada uno de B, M3, M4, M5, R, C, S, P (ver
mapa_orden.py).

CRITERIOS.
(1) Banda calificada: w en {10, 25, 50, 100, 150} donde cerca(w) real supera a sus 19 M2 en >= 50 % de los genomas (azar 0,05).
    Lo mismo para "lejos".
(2) Moneda heredada: 3 genomas por caso (primero, central y último por acceso), 199 M2, en el w prefijado (PCV2 pp 10, pato
    100, RY 150, ganso T y ganso pp capa completa). Pasa si >= 2 de 3 tienen p <= 0,01.
(3) Explicado: un control explica la banda si conserva >= 75 % de su exceso sobre M2. M3, M4 (palabras de 4 y 5 letras), R (M2
    por zona) y C (codones barajados en marco; conserva lo que está fuera de los genes) cuentan para descartar. M5 se informa
    aparte porque casi copia trozos del genoma; B, S y P son descriptivos.
(4) Candidato a orden no trivial: banda calificada, pasa (2) y ninguno de M3, M4, R, C la explica.
VALIDACIÓN (antes de los genomas reales). Debe cumplirse: (b) un tándem plantado califica en alguna banda con w >= 50, con la
fila h = 40 repetida en >= 5 genomas, y C lo conserva pero M3 y M4 no; (c) en secuencias sin estructura no califica ninguna banda
ni hay candidato; (a) la tercera letra correlacionada entre codones, si la sospecha es correcta, califica con RY (y S la borra) y
no con purina-pirimidina. Si (a) falla, se informa: la sospecha era falsa.

Uso (2 procesos):
    python analisis/mapa_cerca_lejos.py validar
    python analisis/mapa_cerca_lejos.py medir
Escribe analisis/resultados/mapa_cerca_lejos/ y mapa_cerca_lejos.txt, mapa_cerca_lejos_validacion.txt.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.codificacion import codificar_enteros                     # noqa: E402
from herramientas.normas import u3_no_degenerada                            # noqa: E402
from herramientas.orbitas import _iniciar_trabajador                        # noqa: E402
import capa_orden as co                                                     # noqa: E402
from mapa_orden import cargar as cargar_todo, generar, plantar_terceras     # noqa: E402
from que_detecta_u3 import barajar_sinonimos, cds, zonas                    # noqa: E402

SALIDA = os.path.join(co.SALIDA, "mapa_cerca_lejos")
PP = "purina-pirimidina"
PATO, PCV2, GANSO = "Circovirus duck", "Circovirus porcine2", "Circovirus goose"
CASOS = [(PATO, "A"), (PATO, "G"), (PCV2, PP), (GANSO, "T"), (GANSO, PP), (PCV2, "RY"), (PATO, "RY"), (GANSO, "RY")]
W_PREFIJADO = {(PATO, "A"): 100, (PATO, "G"): 100, (PCV2, PP): 10, (GANSO, "T"): None, (GANSO, PP): None,
               (PCV2, "RY"): 150, (PATO, "RY"): 150, (GANSO, "RY"): 150}
WS = np.array([10, 25, 50, 100, 150])
NW = len(WS)
LOCAL = 30
KM2, KESC, KLARGO = 19, 9, 199
ESCALERA = ["B", "M3", "M4", "M5", "R", "C", "S", "P"]
DESCARTAN = ["M3", "M4", "R", "C"]
UMBRAL_CALIFICA, UMBRAL_EXPLICA = 0.5, 75.0


def senal(idx, nombre):
    if nombre == PP:
        return codificar_enteros(idx, PP)
    if nombre == "RY":
        r = ((idx == 0) | (idx == 2)).astype(float)
        return r - r.mean()
    j = "ACGT".index(nombre)
    return (idx == j).astype(float) - np.mean(idx == j)


def medir_cerca(f):
    """Tabla T[clase h1, clase h2] con clase = 3*(banda de w) + h mod 3; filas y casillas locales, sólo con saltos <= 150."""
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    H = int(min(WS[-1], (N - 1)//2))
    hs = np.arange(1, H + 1)
    clase = np.searchsorted(WS, hs)*3 + hs % 3
    T = np.zeros((NW*3, NW*3))
    filas = np.zeros(H)
    local = np.zeros((LOCAL, LOCAL))
    mixto = 0.0
    unimodular = np.allclose(np.abs(f), np.abs(f[0]))
    for h in hs:
        g = f*np.conj(np.roll(f, -int(h)))
        ac = np.fft.ifft(np.abs(np.fft.fft(g))**2)
        if unimodular:
            resta = float(N)*np.abs(f[0])**8
        else:
            resta = np.fft.ifft(np.abs(np.fft.fft(np.abs(g)**2))**2).real
        todo = (np.abs(ac)**2 - resta)/norma
        v = 2*2*todo[hs]                                                   # h y -h en cada salto
        filas[h - 1] = v.sum()
        mixto += 2*todo[1:].sum() - v.sum()                                # casillas (h, c) con |c| > H, para h y -h
        T[clase[h - 1]] += np.bincount(clase, weights=v, minlength=NW*3)
        if h <= LOCAL:
            local[h - 1] = v[:LOCAL]
    return T, filas, local, mixto


def cerca(T, w):
    n = 3*(int(np.searchsorted(WS, w)) + 1)
    return T[..., :n, :n].sum((-1, -2))


def medir_genoma(args):
    etiqueta, sen, idx, genes, semilla = args
    rng = np.random.default_rng(semilla)
    et = zonas(len(idx), genes)
    f = senal(idx, sen)
    T, fi, lo, mx = medir_cerca(f)
    d = {"real_T": T, "real_filas": fi, "real_local": lo, "real_mixto": mx, "real_capa": u3_no_degenerada(f), "N": len(idx)}
    Ts, Fs, Ls, Cs, Xs = [], [], [], [], []
    for _ in range(KM2):
        g = senal(markov(idx, 2, rng), sen)
        t, f2, l2, x2 = medir_cerca(g)
        Ts.append(t)
        Fs.append(f2)
        Ls.append(l2)
        Xs.append(x2)
        Cs.append(u3_no_degenerada(g))
    d.update(M2_T=np.array(Ts), M2_filas=np.array(Fs), M2_local=np.array(Ls), M2_capa=np.array(Cs), M2_mixto=np.array(Xs))
    for tipo in ESCALERA:
        d[tipo + "_T"] = np.array([medir_cerca(senal(generar(tipo, idx, genes, et, rng), sen))[0] for _ in range(KESC)])
    return etiqueta, d


def medir_largo(args):
    etiqueta, sen, idx, w, semilla = args
    rng = np.random.default_rng(semilla)
    def valor(s):
        f = senal(s, sen)
        return u3_no_degenerada(f) if w is None else cerca(medir_cerca(f)[0], w)
    return etiqueta, {"real": valor(idx), "ctrl": np.array([valor(markov(idx, 2, rng)) for _ in range(KLARGO)])}


def ruta(*partes):
    return os.path.join(SALIDA, "__".join(str(p) for p in partes) + ".npz")


# ------------------------------------------------------------------------------------ lectura


def analizar(D, abajo=False, largos=None):
    """Devuelve (líneas, bandas calificadas, candidatos). D: lista de resultados de medir_genoma."""
    s = -1.0 if abajo else 1.0
    L = []
    real, m2 = np.array([d["real_T"] for d in D]), np.array([d["M2_T"] for d in D])
    c150r, c150m = cerca(real, 150), cerca(m2, 150)
    capa_r, capa_m = np.array([d["real_capa"] for d in D]), np.array([d["M2_capa"] for d in D])
    mix_r, mix_m = 2*np.array([d["real_mixto"] for d in D]), 2*np.array([d["M2_mixto"] for d in D])
    lej_r, lej_m = capa_r - c150r - mix_r, capa_m - c150m - mix_m
    def linea(nombre, r, c):
        exc = s*(r - c.mean(1))
        return (f"      {nombre:10s} exceso {s*exc.mean()*1e6:+8.3f}e-6  z mediano {np.median(exc/c.std(1, ddof=1)):+6.2f}  supera a los {KM2} M2 en {np.mean(s*r > (s*c).max(1)):.2f}"
                f"  (bajo todos: {np.mean(s*r < (s*c).min(1)):.2f})  desviación de controles {np.median(c.std(1, ddof=1))*1e6:.3f}e-6")
    L.append("   Cerca, mixto y lejos (azar 0.05):")
    L.append(linea("cerca <=150", c150r, c150m))
    L.append(linea("mixto", mix_r, mix_m))
    L.append(linea("lejos", lej_r, lej_m))
    L.append(linea("completa", capa_r, capa_m))
    calificadas = []
    L.append("   Por alcance w (ambos saltos <= w):")
    L.append("      w          " + " ".join(f"{w:>7d}" for w in WS))
    fr, zs = [], []
    for w in WS:
        r, c = cerca(real, w), cerca(m2, w)
        fr.append(np.mean(s*r > (s*c).max(1)))
        zs.append(np.median(s*(r - c.mean(1))/c.std(1, ddof=1)))
        if fr[-1] >= UMBRAL_CALIFICA:
            calificadas.append(int(w))
    L.append("      supera     " + " ".join(f"{v:7.2f}" for v in fr))
    L.append("      z mediano  " + " ".join(f"{v:7.2f}" for v in zs))
    L.append(f"      Bandas calificadas: {calificadas if calificadas else 'ninguna'}.")
    mixto_cal = np.mean(s*mix_r > (s*mix_m).max(1)) >= UMBRAL_CALIFICA
    lejos_cal = np.mean(s*lej_r > (s*lej_m).max(1)) >= UMBRAL_CALIFICA
    L.append(f"      Mixto califica: {'sí' if mixto_cal else 'no'}. Lejos califica: {'sí' if lejos_cal else 'no'}.")
    # escalera en cada banda calificada
    explicadas = {}
    if calificadas:
        L.append("   Escalera en las bandas calificadas: % del exceso sobre M2 que conserva cada control (>= 75 explica).")
        L.append("      " + f"{'w':>5s} " + " ".join(f"{t:>6s}" for t in ESCALERA))
        for w in calificadas:
            base = cerca(m2, w).mean(1)
            exc = (s*(cerca(real, w) - base)).mean()
            ret = {t: 100*(s*(cerca(np.array([d[t + "_T"] for d in D]), w).mean(1) - base)).mean()/exc for t in ESCALERA}
            L.append("      " + f"{w:5d} " + " ".join(f"{ret[t]:6.0f}" for t in ESCALERA))
            explicadas[w] = [t for t in DESCARTAN if ret[t] >= UMBRAL_EXPLICA]
    # módulo 3 en la banda más amplia calificada
    if calificadas:
        w = max(calificadas)
        n = 3*(int(np.searchsorted(WS, w)) + 1)
        def por_mod3(T):
            out = np.zeros(T.shape[:-2] + (3, 3))
            for a in range(n//3):
                for b in range(n//3):
                    out += T[..., a*3:a*3 + 3, b*3:b*3 + 3]
            return out
        r, c = por_mod3(real), por_mod3(m2)
        e = s*(r - c.mean(1))
        tot = e.mean(0).sum()
        L.append(f"   Saltos módulo 3 con w = {w}: % del exceso (fracción sobre sus M2).")
        for i in range(3):
            L.append(f"      h1 mod 3 = {i}: " + "  ".join(f"{100*e[:, i, k].mean()/tot:6.0f} ({np.mean(s*r[:, i, k] > (s*c[:, :, i, k]).max(1)):.2f})" for k in range(3)))
    # filas y casillas
    posiciones, alto = {}, []
    Zs = []
    for d in D:
        c = d["M2_filas"]
        z = s*(d["real_filas"] - c.mean(0))/c.std(0, ddof=1)
        maximos = [(s*(c[i] - np.delete(c, i, 0).mean(0))/np.delete(c, i, 0).std(0, ddof=1)).max() for i in range(c.shape[0])]
        tope = max(maximos)
        alto.append(z.max() > tope)
        for h in np.flatnonzero(z > tope) + 1:
            posiciones[int(h)] = posiciones.get(int(h), 0) + 1
        Zs.append(z)
    H = min(len(z) for z in Zs)
    Zm = np.mean([z[:H] for z in Zs], 0)
    rep = sorted(((h, n) for h, n in posiciones.items() if n >= 5), key=lambda t: -t[1])
    L.append(f"   Filas (saltos <= 150): genomas con una fila sobre el máximo de sus controles {np.mean(alto):.2f} (azar ~0.05). Repetidas en >= 5 genomas: " +
             (", ".join(f"h={h} ({n})" for h, n in rep) or "ninguna") + ".")
    L.append("      Filas con mayor z medio (descriptivo): " + ", ".join(f"h={h + 1} ({Zm[h]:+.1f})" for h in np.argsort(-Zm)[:8]))
    loc, locc = np.array([d["real_local"] for d in D]), np.array([d["M2_local"] for d in D])
    Zl = (s*(loc - locc.mean(1))/locc.std(1, ddof=1)).mean(0)
    Zl[np.tril_indices(LOCAL, -1)] = -np.inf
    tope = np.dstack(np.unravel_index(np.argsort(-Zl.ravel()), Zl.shape))[0][:8]
    L.append(f"      Casillas con saltos <= {LOCAL} con mayor z medio (descriptivo): " + ", ".join(f"({a + 1},{b + 1}) {Zl[a, b]:+.1f}" for a, b in tope))
    return L, calificadas, explicadas, rep, (mixto_cal, lejos_cal)


def medir():
    os.makedirs(SALIDA, exist_ok=True)
    t0 = time.time()
    elegidos, idx, regs = cargar_todo()
    tareas, tareas2 = [], []
    for ic, (e, s) in enumerate(CASOS):
        accs = sorted(x for x, ee in elegidos if ee == e)
        for ia, a in enumerate(accs):
            if not os.path.exists(ruta(a, s)):
                tareas.append(((a, s), s, idx[a], cds(regs[a], len(idx[a])), 60000 + 100*ic + ia))
        for ia, a in enumerate((accs[0], accs[len(accs)//2], accs[-1])):
            if not os.path.exists(ruta(a, s, "largo")):
                tareas2.append(((a, s, "largo"), s, idx[a], W_PREFIJADO[(e, s)], 80000 + 100*ic + ia))
    print(f"[{time.strftime('%H:%M:%S')}] faltan {len(tareas)} genoma-caso y {len(tareas2)} con {KLARGO} controles", flush=True)
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        futs = [ex.submit(medir_genoma, t) for t in tareas] + [ex.submit(medir_largo, t) for t in tareas2]
        for n, fu in enumerate(as_completed(futs), 1):
            et, d = fu.result()
            np.savez_compressed(ruta(*et), **d)
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(futs)}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] medición lista en {(time.time() - t0)/60:.1f} min", flush=True)
    resumen(elegidos)


def resumen(elegidos=None):
    if elegidos is None:
        elegidos, _, _ = cargar_todo()
    salida = ["La capa de orden de U^3 cortada en cerca y lejos (criterios en el encabezado de mapa_cerca_lejos.py). Exceso sobre M2 (mismos tripletes).", ""]
    tabla = []
    for e, s in CASOS:
        accs = sorted(x for x, ee in elegidos if ee == e)
        D = [dict(np.load(ruta(a, s))) for a in accs]
        abajo = e == GANSO and s == PP
        sg = -1.0 if abajo else 1.0
        salida.append(f"== {co.pc_corto(e)} {s}: {len(D)} genomas" + ("  (hacia abajo: exceso = cuánto queda bajo los controles)" if abajo else ""))
        w0 = W_PREFIJADO[(e, s)]
        ps = []
        for a in (accs[0], accs[len(accs)//2], accs[-1]):
            d = np.load(ruta(a, s, "largo"))
            ps.append(float((1 + np.sum(sg*d["ctrl"] >= sg*d["real"]))/(1 + KLARGO)))
        moneda = sum(p <= 0.01 for p in ps) >= 2
        salida.append(f"   Moneda heredada ({KLARGO} M2, {'capa completa' if w0 is None else 'saltos <= ' + str(w0)}): p = " + ", ".join(f"{p:.3f}" for p in ps) + f". {'PASA' if moneda else 'no pasa'}.")
        L, cal, expl, rep, lejos = analizar(D, abajo)
        salida += L
        cand = [w for w in cal if moneda and not expl.get(w)]
        salida.append(f"   Candidato a orden no trivial (criterio 4): {cand if cand else 'ninguno'}" + (f"; explican {expl}" if expl else "") + ".")
        salida.append("")
        tabla.append((co.pc_corto(e), s, cal, lejos, moneda, expl, cand))
    salida.append("RESUMEN")
    salida.append(f"   {'caso':28s} {'bandas calificadas':24s} {'mixto':6s} {'lejos':6s} {'moneda':7s} {'candidato':24s} qué lo explica")
    for e, s, cal, lej, mon, expl, cand in tabla:
        salida.append(f"   {e + ' ' + s:28s} {str(cal):24s} {'sí' if lej[0] else 'no':6s} {'sí' if lej[1] else 'no':6s} {'pasa' if mon else 'no':7s} {str(cand):24s} {expl if expl else '-'}")
    texto = "\n".join(salida)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_cerca_lejos.txt"), "w", encoding="utf-8").write(texto + "\n")


# ------------------------------------------------------------------------------------ validación


def validar():
    t0 = time.time()
    rng = np.random.default_rng(4242)
    elegidos, idx, regs = cargar_todo()
    a_pcv = sorted(a for a, e in elegidos if e == PCV2)[0]
    a_pato = sorted(a for a, e in elegidos if e == PATO)[0]
    g_pcv, g_pato = cds(regs[a_pcv], len(idx[a_pcv])), cds(regs[a_pato], len(idx[a_pato]))
    pos = np.flatnonzero(zonas(len(idx[a_pato]), g_pato) == "entre genes")
    pieza = max(np.split(pos, np.flatnonzero(np.diff(pos) > 1) + 1), key=len)
    n_cop = min(6, len(pieza)//40)
    tareas, grupos = [], {}
    def agregar(nombre, sen, s, genes):
        grupos.setdefault(nombre, 0)
        tareas.append(((nombre, grupos[nombre]), sen, s, genes, 90000 + len(tareas)))
        grupos[nombre] += 1
    genes_ok = [g for g in g_pcv if g[3] != "otro" and (g[1] - g[0]) % 3 == 0]
    for _ in range(8):
        s = plantar_terceras(barajar_sinonimos(idx[a_pcv], g_pcv, rng), genes_ok, rng)
        agregar(f"(a) tercera letra correlacionada, {PP}", PP, s, g_pcv)
        agregar("(a) tercera letra correlacionada, RY", "RY", s, g_pcv)
    for _ in range(8):
        s = markov(idx[a_pato], 2, rng)
        ini = int(pieza[0])
        unidad = s[ini:ini + 40].copy()
        for c in range(n_cop):
            s[ini + c*40:ini + (c + 1)*40] = unidad
        agregar(f"(b) {n_cop} copias en tándem de 40 letras entre genes, A", "A", s, g_pato)
    for _ in range(15):
        agregar(f"(c) sin estructura, {PP}", PP, markov(idx[a_pcv], 2, rng), g_pcv)
    for _ in range(15):
        agregar("(c) sin estructura, RY", "RY", markov(idx[a_pcv], 2, rng), g_pcv)
    print(f"[{time.strftime('%H:%M:%S')}] {len(tareas)} secuencias de prueba", flush=True)
    res = {}
    with ProcessPoolExecutor(2, initializer=_iniciar_trabajador) as ex:
        for n, fu in enumerate(as_completed([ex.submit(medir_genoma, t) for t in tareas]), 1):
            et, d = fu.result()
            res[et] = d
            if n % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tareas)}", flush=True)
    L = ["Validación de mapa_cerca_lejos.py con estructura plantada.", ""]
    for nombre, n in grupos.items():
        L.append(f"== {nombre}: {n} secuencias")
        l, cal, expl, rep, lej = analizar([res[(nombre, i)] for i in range(n)])
        L += l
        L.append(f"   Explican: {expl if expl else '-'}.")
        L.append("")
    texto = "\n".join(L)
    print(texto, flush=True)
    open(os.path.join(co.SALIDA, "mapa_cerca_lejos_validacion.txt"), "w", encoding="utf-8").write(texto + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] listo en {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "medir"
    {"medir": medir, "resumen": resumen, "validar": validar}[modo]()
