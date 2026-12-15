"""Deleciones del ADN mitocondrial humano: ¿agrega U^3 información sobre los puntos de corte, además de las repeticiones y la posición?

Datos: secuencia NC_012920.1 (datos/ncbi) y puntos de corte de MitoBreak (Damas y otros 2014; datos/mitobreak). Arco mayor = posiciones
5800..16099, en 206 bloques de 50 letras. Cada par de bloques es una casilla.

Medidas por casilla (máximo en la casilla y luego en su vecindad 3x3)
 Repetición directa:
  - U3 "R(H,W)": con g_D(t) = sum_a f_a(t) f_a(t+D), suma de g_D(t) g_D(t+h) sobre h = 1..H y t en t0 +- W, menos la parte explicada por
    pares. Variantes (H, W): (4,8), (8,12), (12,20), (16,30).
  - Comparación "A(mu)": alineamiento local sin huecos a lo largo de la diagonal D (+1 coincidencia, -mu error); mu = 1, 2, 3 e infinito.
 Complementariedad apilada:
  - U3 "S(W,H)": con gc(x) = sum_a f_a(x) f_a'(y) a lo largo de x + y = cte, suma de gc(x) gc(x+h) para h = 1..H, menos su parte de pares.
    W = 12; H = 1, 4, 8.
  - Comparación "I(mu)": alineamiento local sin huecos con el complemento invertido; mu = 1, 2, 3.

Modelo. Multinomial sobre las casillas: log mu_c = base(c) + beta . rasgos(c). La base usa la posición de los dos extremos y el largo
(8 gaussianas y un término lineal cada uno), con penalización L2. Validación cruzada en 5 grupos de estudios; las variantes se eligen en
entrenamiento. Ganancia por deleción, en nats, fuera de muestra:
  dA   = l(base + A) - l(base)
  dR   = l(base + R) - l(base)
  dR|A = l(base + A + R) - l(base + A)      lo que U3 agrega a las repeticiones
Los intervalos al 95 % se obtienen remuestreando estudios (1000 veces).

Criterio: U3 agrega información si el intervalo de dR|A queda sobre 0 y su media es >= 0.01 nats. Si no, se informa la cota superior.

Etapas
 verificar  identidades contra la suma directa y estructuras plantadas en secuencias al azar;
 validar    deleciones fabricadas sobre la secuencia real: falsos positivos (beta = 0) y potencia (beta = 0.1, 0.2, 0.4);
 zona       contraste de S entre la zona 6-9 kb x 13-16 kb y el resto, con tallos plantados en el arco barajado;
 zona2      el mismo contraste con un estadístico de densidad;
 umbral     número de tallos plantados necesario para que el contraste de zona los detecte;
 real       deleciones de MitoBreak. Los cortes son las letras conservadas a cada lado; se excluyen los que caen fuera del arco.
Las pruebas de zona no alcanzaron potencia suficiente y no se aplican a la secuencia real.

Uso:  python analisis/deleciones_mito.py <etapa>
Escribe analisis/resultados/deleciones_mito_<etapa>.txt (y los mapas en deleciones_mito_mapas.npz).
"""
import html
import os
import re
import sys
import time

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from herramientas.tallos import barajar_dinucleotidos  # noqa: E402

RES = os.path.join(RAIZ, "analisis", "resultados")
ARCO = (5800, 16099)
B = 50
VARIANTES_A = (1.0, 2.0, 3.0, 1e6)
VARIANTES_R = ((4, 8), (8, 12), (12, 20), (16, 30))
W_S = 12
MU_I = 2.0
VARIANTES_S = (1, 4, 8)
VARIANTES_I = (1.0, 2.0, 3.0)

_salida = []


def decir(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    _salida.append(t)


# ---------------------------------------------------------------- secuencia y datos
def leer_referencia():
    with open(os.path.join(RAIZ, "datos", "ncbi", "NC_012920.1.fasta")) as fh:
        txt = "".join(l.strip() for l in fh if not l.startswith(">")).upper()
    mapa = {"A": 0, "C": 1, "G": 2, "T": 3}
    return np.array([mapa.get(c, 9) for c in txt], dtype=np.int8)


def arco(s):
    a = s[ARCO[0] - 1:ARCO[1]]
    assert a.size == ARCO[1] - ARCO[0] + 1 and np.all(a <= 3)
    return a


def leer_mitobreak():
    """Filas de deleciones humanas: (corte5, corte3, ubicacion, referencias)."""
    t = open(os.path.join(RAIZ, "datos", "mitobreak", "homsap_Del.html"), encoding="utf-8", errors="replace").read()
    filas = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", t, flags=re.S):
        c = [html.unescape(re.sub("<[^>]+>", "", x)).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, flags=re.S)]
        if len(c) == 14 and c[1].isdigit():
            filas.append((int(c[1]), int(c[2]), c[5], c[13]))
    return filas


def tamanos_estudios():
    """SÓLO los tamaños de los grupos por referencia (deleciones dentro del arco mayor). No lee posiciones."""
    from collections import Counter
    cnt = Counter(f[3] for f in leer_mitobreak() if f[2] == "Inside the major arc")
    return np.array(sorted(cnt.values(), reverse=True))


# ---------------------------------------------------------------- medidas
def matriz_F(s):
    n = s.size
    p = np.bincount(s, minlength=4)[:4]/n
    return np.stack([(s == a) - p[a] for a in range(4)]).astype(np.float64)


def correlaciones(F):
    """C[a, b, d] = promedio_x F_a(x) F_b(x+d), d = 0..n-1 (secuencia lineal)."""
    n = F.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2*n)))
    FF = np.fft.rfft(F, nfft)
    C = np.fft.irfft(np.conj(FF)[:, None, :]*FF[None, :, :], nfft)[..., :n]
    return C/(n - np.arange(n))


def _C(C, a, b, d):
    """C_ab(d) para d entero de cualquier signo (array); 0 fuera de rango."""
    d = np.asarray(d)
    n = C.shape[2]
    out = np.where(d >= 0, C[a, b, np.clip(d, 0, n - 1)], C[b, a, np.clip(-d, 0, n - 1)])
    return np.where(np.abs(d) < n, out, 0.0)


def pares_directa(C, D, H):
    """Parte de pares de sum_h sum_ab K_abab(h, D): las tres formas de armar la casilla con pares."""
    D = np.asarray(D)
    T1 = sum(np.sum(C[:, :, h]**2) for h in range(1, H + 1))
    T2 = H*np.sum([C[a, a, np.clip(D, 0, C.shape[2] - 1)] for a in range(4)], 0)**2
    T3 = np.zeros(D.shape)
    for h in range(1, H + 1):
        for a in range(4):
            for b in range(4):
                T3 += _C(C, a, b, D + h)*_C(C, b, a, D - h)
    return T1 + T2 + T3


def pares_tallo(C, h2):
    """Parte de pares de sum_ab K_{a b b' a'}(1, h2), esquinas x, x+1, x+h2, x+h2+1."""
    h2 = np.asarray(h2)
    T = np.zeros(h2.shape)
    for a in range(4):
        for b in range(4):
            T += C[a, b, 1]*C[3 - b, 3 - a, 1] + _C(C, a, 3 - b, h2)*_C(C, b, 3 - a, h2) + _C(C, a, 3 - a, h2 + 1)*_C(C, b, 3 - b, h2 - 1)
    return T


def _acumular(M, filas, cols, vals):
    nb = M.shape[1]
    key = filas*nb + cols
    if key.size == 0:
        return
    st = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
    v = np.maximum.reduceat(vals, st)
    k = key[st]
    Mf = M.ravel()
    np.maximum.at(Mf, k, v)


def mapa_R(s, H, W):
    n = s.size
    nb = -(-n//B)
    F = matriz_F(s)
    C = correlaciones(F)
    pp = pares_directa(C, np.arange(n), H)
    M = np.full((nb, nb), -np.inf)
    for D in range(1, n - H - 1):
        m = n - D
        g = np.einsum("at,at->t", F[:, :m], F[:, D:])
        cs = np.concatenate([[0.0], np.cumsum(g)])
        t = np.arange(m)
        top = np.minimum(t + H, m - 1)
        v = g*(cs[top + 1] - cs[t + 1]) - pp[D]
        cv = np.concatenate([[0.0], np.cumsum(v)])
        R = cv[np.minimum(t + W, m - 1) + 1] - cv[np.maximum(t - W, 0)]
        _acumular(M, t//B, (t + D)//B, R)
    return M


def mapa_A(s, mu):
    n = s.size
    nb = -(-n//B)
    M = np.full((nb, nb), -np.inf)
    Hd = np.zeros(n)
    for t in range(n - 1):
        k = n - 1 - t
        sc = np.where(s[t + 1:t + 1 + k] == s[t], 1.0, -mu)
        Hd[1:k + 1] = np.maximum(0.0, Hd[1:k + 1] + sc)
        _acumular(M, np.full(k, t//B), (t + 1 + np.arange(k))//B, Hd[1:k + 1])
    return M


def mapa_I(s, mu):
    n = s.size
    nb = -(-n//B)
    M = np.full((nb, nb), -np.inf)
    Hv = np.zeros(n + 1)
    for x in range(n - 1):
        sc = np.where(s[x + 1:] == 3 - s[x], 1.0, -mu)
        nuevo = np.maximum(0.0, Hv[x + 2:n + 1] + sc)
        Hv[x + 1:n] = nuevo
        _acumular(M, np.full(n - 1 - x, x//B), np.arange(x + 1, n)//B, nuevo)
    return M


def tabla_pares_tallo(C, Hmax):
    """P[h, Lxy] = parte de pares de sum_ab K_{a b b' a'} con esquinas x, x+h, y-h, y (Lxy = y - x)."""
    n = C.shape[2]
    Lxy = np.arange(n + 1)
    P = np.zeros((Hmax + 1, n + 1))
    for h in range(1, Hmax + 1):
        for a in range(4):
            for b in range(4):
                P[h] += (C[a, b, h]*C[3 - b, 3 - a, h] + _C(C, a, 3 - b, Lxy - h)*_C(C, b, 3 - a, Lxy - h)
                         + _C(C, a, 3 - a, Lxy)*_C(C, b, 3 - b, Lxy - 2*h))
    return P


def mapa_S(s, W, H=1):
    """Tallo de U^3: en cada antidiagonal x + y = sig, gc(x) = sum_a f_a(x) f_a'(y); suma de gc(x) gc(x+h) (pares (x, y) y (x+h, y-h)
    apilados a distancia h) para h = 1..H, menos su parte de pares, sumado en x0 +- W."""
    n = s.size
    nb = -(-n//B)
    F = matriz_F(s)
    Fc = F[::-1]
    C = correlaciones(F)
    P = tabla_pares_tallo(C, H)
    M = np.full((nb, nb), -np.inf)
    for sig in range(1, 2*n - 3):
        xmin = max(0, sig - (n - 1))
        xmax = (sig - 1)//2
        if xmax < xmin:
            continue
        x = np.arange(xmin, xmax + 1)
        gc = np.sum(F[:, xmin:xmax + 1]*Fc[:, sig - xmax:sig - xmin + 1][:, ::-1], 0)
        m = x.size
        Lxy = sig - 2*x
        u = np.zeros(m)
        pp = np.zeros(m)
        for h in range(1, H + 1):
            k = min(m - h, (sig - 2*h - 1)//2 - xmin + 1)
            if k <= 0:
                continue
            u[:k] += gc[:k]*gc[h:h + k]
            pp[:k] += P[h, Lxy[:k]]
        v = u - pp
        cv = np.concatenate([[0.0], np.cumsum(v)])
        i = np.arange(m)
        Sv = cv[np.minimum(i + W, m - 1) + 1] - cv[np.maximum(i - W, 0)]
        _acumular(M, x//B, (sig - x)//B, Sv)
    return M


# ---------------------------------------------------------------- casillas y modelo
def casillas(nb):
    bi, bj = np.triu_indices(nb)
    return bi, bj


def rasgo(M, bi, bj, vecindad=True):
    Mv = maximum_filter(np.where(np.isfinite(M), M, -1e9), size=3, mode="nearest") if vecindad else M
    v = Mv[bi, bj]
    v = np.where(v < -1e8, np.nan, v)
    v = np.nan_to_num(v, nan=np.nanmin(v))
    return (v - v.mean())/v.std()


def base_diseno(bi, bj, n):
    ic, jc = (bi + .5)*B, (bj + .5)*B
    L = jc - ic
    cols = []
    for z, lo, hi in ((ic, 0, n), (jc, 0, n), (L, 0, n)):
        cen = np.linspace(lo, hi, 8)
        w = cen[1] - cen[0]
        cols += [np.exp(-.5*((z - c)/w)**2) for c in cen]
        cols.append(z/n)
    X = np.stack(cols, 1)
    return (X - X.mean(0))/X.std(0)


def ajustar(X, cuentas, lam=1.0, w0=None):
    N = cuentas.sum()
    Xt_c = X.T @ cuentas

    def f(w):
        eta = X @ w
        lse = logsumexp(eta)
        pr = np.exp(eta - lse)
        val = -(cuentas @ eta - N*lse) + .5*lam*(w @ w)
        gr = -(Xt_c - N*(X.T @ pr)) + lam*w
        return val, gr

    w0 = np.zeros(X.shape[1]) if w0 is None else w0
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x


def lnp(X, w):
    eta = X @ w
    return eta - logsumexp(eta)


def folds_estudios(tam, k=5, rng=None):
    orden = np.argsort(-tam + rng.random(tam.size)*.1)
    carga = np.zeros(k)
    f = np.empty(tam.size, int)
    for i in orden:
        j = int(np.argmin(carga + rng.random(k)*1e-6))
        f[i] = j
        carga[j] += tam[i]
    return f


def evaluar(cel_del, est_del, X0, rasgosA, rasgosR, nc, rng, k=5, elegidas=None):
    """cel_del: casilla de cada deleción; est_del: estudio. Devuelve ganancias por deleción fuera de muestra."""
    nest = est_del.max() + 1
    tam = np.bincount(est_del, minlength=nest)
    fold_est = folds_estudios(tam, k, rng)
    fd = fold_est[est_del]
    lb, lA, lR, lAR = (np.zeros(cel_del.size) for _ in range(4))
    for f in range(k):
        tr, te = fd != f, fd == f
        cu = np.bincount(cel_del[tr], minlength=nc).astype(float)
        wb = ajustar(X0, cu)
        lb[te] = lnp(X0, wb)[cel_del[te]]
        mejorA = None
        for a in rasgosA:
            X = np.column_stack([X0, a])
            w = ajustar(X, cu, w0=np.append(wb, 0))
            ll = cu @ lnp(X, w)
            if mejorA is None or ll > mejorA[0]:
                mejorA = (ll, a, w)
        _, aA, wA = mejorA
        iA = next(i for i, r in enumerate(rasgosA) if r is aA)
        lA[te] = lnp(np.column_stack([X0, aA]), wA)[cel_del[te]]
        mejorR = mejorAR = None
        for r in rasgosR:
            X = np.column_stack([X0, r])
            w = ajustar(X, cu, w0=np.append(wb, 0))
            ll = cu @ lnp(X, w)
            if mejorR is None or ll > mejorR[0]:
                mejorR = (ll, X, w)
            X2 = np.column_stack([X0, aA, r])
            w2 = ajustar(X2, cu, w0=np.append(wA, 0))
            ll2 = cu @ lnp(X2, w2)
            if mejorAR is None or ll2 > mejorAR[0]:
                mejorAR = (ll2, X2, w2)
        lR[te] = lnp(mejorR[1], mejorR[2])[cel_del[te]]
        lAR[te] = lnp(mejorAR[1], mejorAR[2])[cel_del[te]]
        if elegidas is not None:
            iR = next(i for i, r in enumerate(rasgosR) if np.array_equal(r, mejorR[1][:, -1]))
            iAR = next(i for i, r in enumerate(rasgosR) if np.array_equal(r, mejorAR[1][:, -1]))
            elegidas.append((iA, iR, iAR))
    out = {}
    for nombre, d in (("dA", lA - lb), ("dR", lR - lb), ("dR|A", lAR - lA)):
        sumas = np.bincount(est_del, weights=d, minlength=nest)
        boot = []
        for _ in range(1000):
            idx = rng.integers(0, nest, nest)
            boot.append(sumas[idx].sum()/tam[idx].sum())
        out[nombre] = (d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5))
    return out


# ---------------------------------------------------------------- etapas
def plantar_directa(s, i, j, L, errores, rng):
    s = s.copy()
    s[i:i + L] = rng.integers(0, 4, L)
    s[j:j + L] = s[i:i + L]
    for e in rng.choice(L, errores, replace=False):
        s[j + e] = (s[j + e] + rng.integers(1, 4)) % 4
    return s


def plantar_tallo(s, x, y, L, errores, rng):
    """Brazo s[x-L+1..x] apareado con s[y..y+L-1] (y + k con x - k)."""
    s = s.copy()
    brazo = rng.integers(0, 4, L)
    s[x - L + 1:x + 1] = brazo
    s[y:y + L] = 3 - brazo[::-1]
    for e in rng.choice(L, errores, replace=False):
        s[y + e] = (s[y + e] + rng.integers(1, 4)) % 4
    return s


def etapa_verificar():
    rng = np.random.default_rng(1)
    # v1 identidad
    n, D, H = 80, 17, 3
    s = rng.integers(0, 4, n).astype(np.int8)
    F = matriz_F(s)
    C = correlaciones(F)
    m = n - D
    g = np.einsum("at,at->t", F[:, :m], F[:, D:])
    err = 0.0
    for h in range(1, H + 1):
        T = m - h
        directo = sum(np.sum(F[a, :T]*F[b, h:h + T]*F[a, D:D + T]*F[b, D + h:D + h + T]) for a in range(4) for b in range(4))
        err = max(err, abs(directo - np.sum(g[:T]*g[h:h + T])))
    pp_dir = 0.0
    for h in range(1, H + 1):
        for a in range(4):
            for b in range(4):
                pp_dir += C[a, b, h]*C[a, b, h] + C[a, a, D]*C[b, b, D] + C[a, b, D + h]*C[b, a, D - h]
    err_pp = abs(pp_dir - pares_directa(C, np.array([D]), H)[0])
    h2 = 9
    pt = sum(C[a, b, 1]*C[3 - b, 3 - a, 1] + C[a, 3 - b, h2]*C[b, 3 - a, h2] + C[a, 3 - a, h2 + 1]*C[b, 3 - b, h2 - 1]
             for a in range(4) for b in range(4))
    err_pt = abs(pt - pares_tallo(C, np.array([h2]))[0])
    h, Lxy = 3, 20
    pt3 = sum(C[a, b, h]*C[3 - b, 3 - a, h] + C[a, 3 - b, Lxy - h]*C[b, 3 - a, Lxy - h] + C[a, 3 - a, Lxy]*C[b, 3 - b, Lxy - 2*h]
              for a in range(4) for b in range(4))
    err_pt = max(err_pt, abs(pt3 - tabla_pares_tallo(C, 3)[h, Lxy]), abs(pt - tabla_pares_tallo(C, 1)[1, h2 + 1]))
    decir(f"(v1) identidad g_D: error {err:.1e}; parte de pares directa {err_pp:.1e}; tallo {err_pt:.1e}  ->",
          "PASA" if max(err, err_pp, err_pt) < 1e-12 else "NO PASA")
    # v2 y v3
    n = ARCO[1] - ARCO[0] + 1
    base = rng.integers(0, 4, n).astype(np.int8)
    sd = plantar_directa(base, 2000, 7000, 25, 2, rng)
    obj = (2000//B, 7000//B)
    for nombre, fun in (("R(8,12)", lambda q: mapa_R(q, 8, 12)), ("A(2)", lambda q: mapa_A(q, 2.0)), ("A(inf)", lambda q: mapa_A(q, 1e6))):
        t0 = time.time()
        M = fun(sd)
        fin = np.isfinite(M)
        z = (M[obj] - M[fin].mean())/M[fin].std()
        arg = np.unravel_index(np.argmax(np.where(fin, M, -np.inf)), M.shape)
        rango = int(np.sum(M[fin] > M[obj])) + 1
        decir(f"(v2) rango {rango} de {int(fin.sum())}; directa plantada en casilla {obj}: {nombre} máximo en {tuple(int(v) for v in arg)}, z = {z:.1f}  ({time.time()-t0:.0f} s)")
    st = plantar_tallo(base, 3000, 8000, 20, 1, rng)
    obj = (3000//B, 8000//B)
    for nombre, fun in (("S(W12,H1)", lambda q: mapa_S(q, W_S, 1)), ("S(W12,H4)", lambda q: mapa_S(q, W_S, 4)),
                        ("S(W12,H8)", lambda q: mapa_S(q, W_S, 8)), ("I(2)", lambda q: mapa_I(q, MU_I))):
        t0 = time.time()
        M = fun(st)
        fin = np.isfinite(M)
        z = (M[obj] - M[fin].mean())/M[fin].std()
        arg = np.unravel_index(np.argmax(np.where(fin, M, -np.inf)), M.shape)
        vec = np.max(np.where(fin, M, -np.inf)[obj[0] - 1:obj[0] + 2, obj[1] - 1:obj[1] + 2])
        rango = int(np.sum(M[fin] > vec)) + 1
        decir(f"(v3) rango en vecindad 3x3 {rango} de {int(fin.sum())}; tallo plantado en casilla {obj}: {nombre} máximo en {tuple(int(v) for v in arg)}, z = {z:.1f}  ({time.time()-t0:.0f} s)")


def mapas_reales():
    ruta = os.path.join(RES, "deleciones_mito_mapas.npz")
    if os.path.exists(ruta):
        return dict(np.load(ruta))
    s = arco(leer_referencia())
    out = {}
    for mu in VARIANTES_A:
        t0 = time.time()
        out[f"A{mu:g}"] = mapa_A(s, mu)
        decir(f"  mapa A({mu:g}) {time.time()-t0:.0f} s")
    for H, W in VARIANTES_R:
        t0 = time.time()
        out[f"R{H}_{W}"] = mapa_R(s, H, W)
        decir(f"  mapa R({H},{W}) {time.time()-t0:.0f} s")
    np.savez_compressed(ruta, **out)
    return out


def etapa_validar():
    rng = np.random.default_rng(7)
    n = ARCO[1] - ARCO[0] + 1
    nb = -(-n//B)
    mapas = mapas_reales()
    bi, bj = casillas(nb)
    nc = bi.size
    X0 = base_diseno(bi, bj, n)
    rA = [rasgo(mapas[f"A{mu:g}"], bi, bj) for mu in VARIANTES_A]
    rR = [rasgo(mapas[f"R{H}_{W}"], bi, bj) for H, W in VARIANTES_R]
    decir(f"casillas {nc}; Spearman entre rasgos (A(2) contra R): " +
          ", ".join(f"R{H},{W} {spearmanr(rA[1], r)[0]:.2f}" for (H, W), r in zip(VARIANTES_R, rR)))
    decir("Spearman A(2) contra A(inf):", f"{spearmanr(rA[1], rA[3])[0]:.2f}")
    tam = tamanos_estudios()
    decir(f"estudios {tam.size}, deleciones {tam.sum()}, el mayor {tam[0]}")
    est_del = np.repeat(np.arange(tam.size), tam)
    ic, jc = (bi + .5)*B, (bj + .5)*B
    L = jc - ic
    with np.errstate(divide="ignore"):
        base_true = -.5*((np.log(L) - np.log(7000))/.35)**2 - .5*((ic - 4000)/4000)**2 + .3*(jc/n)
    zi, zL = (ic - ic.mean())/ic.std(), (L - L.mean())/L.std()

    def fabricar(beta, verdad):
        cel = np.empty(est_del.size, int)
        pos = 0
        for e, t in enumerate(tam):
            eta = base_true + rng.normal(0, .5)*zi + rng.normal(0, .5)*zL + (beta*verdad if verdad is not None else 0)
            p = np.exp(eta - logsumexp(eta))
            cel[pos:pos + t] = rng.choice(nc, t, p=p)
            pos += t
        return cel

    escenarios = [("N", 0.0, None, 20)]
    for beta in (0.1, 0.2, 0.4):
        escenarios.append(("T", beta, rA[1], 10))
    for beta in (0.1, 0.2, 0.4):
        escenarios.append(("U", beta, rR[1], 10))
    for nombre, beta, verdad, rep in escenarios:
        t0 = time.time()
        res = [evaluar(fabricar(beta, verdad), est_del, X0, rA, rR, nc, rng) for _ in range(rep)]
        linea = f"({nombre}) beta={beta:.1f}, {rep} réplicas:"
        for k in ("dA", "dR", "dR|A"):
            med = np.median([r[k][0] for r in res])
            det = sum(r[k][1] > 0 for r in res)
            linea += f"  {k}: mediana {med:+.4f} nats, detecta {det}/{rep}"
        decir(linea + f"  ({time.time()-t0:.0f} s)")
        guardar("validar")


def zona_stat(M, bi, bj):
    v = M[bi, bj]
    v = (v - v.mean())/v.std()
    ic, jc = (bi + .5)*B + ARCO[0], (bj + .5)*B + ARCO[0]
    L = jc - ic
    zona = (ic >= 6000) & (ic <= 9000) & (jc >= 13000) & (jc <= 16000)
    banda = (L >= 4000) & (L <= 10000)
    return v[zona].mean() - v[banda].mean()


def etapa_zona():
    rng = np.random.default_rng(11)
    s_real = arco(leer_referencia())
    n = s_real.size
    nb = -(-n//B)
    bi, bj = casillas(nb)
    funs = tuple((f"S{H}", (lambda q, H=H: mapa_S(q, W_S, H))) for H in VARIANTES_S) + \
        tuple((f"I{mu:g}", (lambda q, mu=mu: mapa_I(q, mu))) for mu in VARIANTES_I)

    def prueba(q):
        reales = {k: zona_stat(f(q), bi, bj) for k, f in funs}
        nulos = {k: [] for k, _ in funs}
        for _ in range(19):
            b = barajar_dinucleotidos(q, rng)
            for k, f in funs:
                nulos[k].append(zona_stat(f(b), bi, bj))
        return {k: (reales[k] - np.mean(nulos[k]))/np.std(nulos[k]) for k in reales}

    casos = [(0, 6)] + [(k, 3) for k in (10, 30, 60)]
    for ntallos, rep in casos:
        t0 = time.time()
        zs = []
        for _ in range(rep):
            q = barajar_dinucleotidos(s_real, rng)
            for _ in range(ntallos):
                x = int(rng.integers(6500, 8500)) - ARCO[0]
                y = int(rng.integers(13500, 15500)) - ARCO[0]
                q = plantar_tallo(q, x, y, 12, 1, rng)
            zs.append(prueba(q))
        decir(f"(zona) {ntallos} tallos plantados, {rep} réplicas: " +
              "; ".join(f"{k}: z = " + ", ".join(f"{z[k]:+.1f}" for z in zs) for k, _ in funs) + f"  ({time.time()-t0:.0f} s)")
        guardar("zona")


ZONA = (6000, 9000, 13000, 16000)      # x0, x1, y0, y1 en posiciones del genoma (Shamanskiy y otros 2023)
BANDA = (4000, 10000)                  # largo y - x de los pares de comparación (fuera de la zona)


def _geom(n, zona, banda):
    zx0, zx1, zy0, zy1 = (v - ARCO[0] for v in zona)
    return zx0, zx1, zy0, zy1, banda[0], banda[1]


def densidad_S(s, Hs=(1, 4, 8), zona=ZONA, banda=BANDA):
    """Densidad (promedio sobre TODOS los pares (x, y)) del cumulante de tallo S_H y de la complementariedad centrada P (nivel de pares),
    en la zona y en la banda. Devuelve {nombre: media_zona - media_banda}."""
    n = s.size
    zx0, zx1, zy0, zy1, L0, L1 = _geom(n, zona, banda)
    F = matriz_F(s)
    Fc = F[::-1]
    C = correlaciones(F)
    Hm = max(Hs)
    P = tabla_pares_tallo(C, Hm)
    suma = {k: np.zeros(2) for k in [f"S{H}" for H in Hs] + ["P"]}
    cuenta = np.zeros(2)
    for sig in range(1, 2*n - 3):
        xmin = max(0, sig - (n - 1))
        xmax = (sig - 1)//2
        if xmax < xmin:
            continue
        x = np.arange(xmin, xmax + 1)
        y = sig - x
        L = y - x
        enz = (x >= zx0) & (x <= zx1) & (y >= zy0) & (y <= zy1)
        enb = (L >= L0) & (L <= L1) & ~enz
        if not (enz.any() or enb.any()):
            continue
        gc = np.sum(F[:, xmin:xmax + 1]*Fc[:, sig - xmax:sig - xmin + 1][:, ::-1], 0)
        m = x.size
        cuenta += (enz.sum(), enb.sum())
        suma["P"] += (gc[enz].sum(), gc[enb].sum())
        v = np.zeros(m)
        for h in range(1, Hm + 1):
            k = min(m - h, (sig - 2*h - 1)//2 - xmin + 1)
            if k > 0:
                v[:k] += gc[:k]*gc[h:h + k] - P[h, L[:k]]
            if h in Hs:
                suma[f"S{h}"] += (v[enz].sum(), v[enb].sum())
    return {k: v[0]/cuenta[0] - v[1]/cuenta[1] for k, v in suma.items()}


def densidad_I(s, mus=(1.0, 2.0, 3.0), zona=ZONA, banda=BANDA):
    """Rival en la misma forma: promedio, sobre todos los pares, del puntaje local de repetición invertida (alineamiento sin huecos)."""
    n = s.size
    zx0, zx1, zy0, zy1, L0, L1 = _geom(n, zona, banda)
    out = {}
    for mu in mus:
        Hv = np.zeros(n + 1)
        sz = sb = cz = cb = 0.0
        for x in range(n - 1):
            sc = np.where(s[x + 1:] == 3 - s[x], 1.0, -mu)
            nuevo = np.maximum(0.0, Hv[x + 2:n + 1] + sc)
            Hv[x + 1:n] = nuevo
            y = np.arange(x + 1, n)
            enz = (x >= zx0) & (x <= zx1) & (y >= zy0) & (y <= zy1)
            enb = (y - x >= L0) & (y - x <= L1) & ~enz
            sz += nuevo[enz].sum(); cz += enz.sum(); sb += nuevo[enb].sum(); cb += enb.sum()
        out[f"I{mu:g}"] = sz/cz - sb/cb
    return out


def etapa_zona2():
    rng = np.random.default_rng(13)
    s_real = arco(leer_referencia())

    def stats(q):
        d = densidad_S(q)
        d.update(densidad_I(q))
        return d

    def prueba(q):
        r = stats(q)
        nul = [stats(barajar_dinucleotidos(q, rng)) for _ in range(19)]
        return {k: (r[k] - np.mean([u[k] for u in nul]))/np.std([u[k] for u in nul]) for k in r}

    casos = [(0, 6)] + [(k, 3) for k in (10, 30, 60)]
    for ntallos, rep in casos:
        t0 = time.time()
        zs = []
        for _ in range(rep):
            q = barajar_dinucleotidos(s_real, rng)
            for _ in range(ntallos):
                x = int(rng.integers(6500, 8500)) - ARCO[0]
                y = int(rng.integers(13500, 15500)) - ARCO[0]
                q = plantar_tallo(q, x, y, 12, 1, rng)
            zs.append(prueba(q))
        decir(f"(zona2) {ntallos} tallos plantados, {rep} réplicas: " +
              "; ".join(f"{k}: z = " + ", ".join(f"{z[k]:+.1f}" for z in zs) for k in zs[0]) + f"  ({time.time()-t0:.0f} s)")
        guardar("zona2")


def etapa_umbral():
    rng = np.random.default_rng(17)
    s_real = arco(leer_referencia())
    nb = -(-s_real.size//B)
    bi, bj = casillas(nb)
    funs = (("S4", lambda q: mapa_S(q, W_S, 4)), ("I2", lambda q: mapa_I(q, 2.0)))

    def prueba(q):
        r = {k: zona_stat(f(q), bi, bj) for k, f in funs}
        nul = {k: [] for k, _ in funs}
        for _ in range(19):
            b = barajar_dinucleotidos(q, rng)
            for k, f in funs:
                nul[k].append(zona_stat(f(b), bi, bj))
        return {k: (r[k] - np.mean(nul[k]))/np.std(nul[k]) for k in r}

    casos = [(0, 10)] + [(k, 5) for k in (30, 60, 90, 120, 150)]
    res = {}
    for ntallos, rep in casos:
        t0 = time.time()
        zs = []
        for _ in range(rep):
            q = barajar_dinucleotidos(s_real, rng)
            for _ in range(ntallos):
                x = int(rng.integers(6500, 8500)) - ARCO[0]
                y = int(rng.integers(13500, 15500)) - ARCO[0]
                q = plantar_tallo(q, x, y, 12, 1, rng)
            zs.append(prueba(q))
        res[ntallos] = zs
        decir(f"(umbral) {ntallos} tallos, {rep} réplicas: " +
              "; ".join(f"{k}: z = " + ", ".join(f"{z[k]:+.1f}" for z in zs) +
                        f" (z>=3: {sum(z[k] >= 3 for z in zs)}/{rep})" for k, _ in funs) + f"  ({time.time()-t0:.0f} s)")
        guardar("umbral")
    for k, _ in funs:
        z0 = [z[k] for z in res[0]]
        nulo_ok = sum(v > 2 for v in z0) <= 1 and all(v < 3 for v in z0)
        dosis = (30, 60, 90, 120, 150)
        pasa = [sum(z[k] >= 3 for z in res[d]) >= 4 for d in dosis]
        umbral = next((d for i, d in enumerate(dosis) if all(pasa[i:])), None)
        decir(f"{k}: nulo {'OK' if nulo_ok else 'FALLA (falsos positivos; umbral no interpretable)'}; umbral = " +
              (f"{umbral} tallos" if umbral else "> 150 tallos"))


def etapa_real():
    rng = np.random.default_rng(23)
    n = ARCO[1] - ARCO[0] + 1
    nb = -(-n//B)
    mapas = mapas_reales()
    bi, bj = casillas(nb)
    nc = bi.size
    X0 = base_diseno(bi, bj, n)
    rA = [rasgo(mapas[f"A{mu:g}"], bi, bj) for mu in VARIANTES_A]
    rR = [rasgo(mapas[f"R{H}_{W}"], bi, bj) for H, W in VARIANTES_R]
    filas = [f for f in leer_mitobreak() if f[2] == "Inside the major arc"]
    usadas = [f for f in filas if ARCO[0] <= f[0] < f[1] <= ARCO[1]]
    assert len({(a, b) for a, b, _, _ in usadas}) == len(usadas)
    indice = -np.ones((nb, nb), int)
    indice[bi, bj] = np.arange(nc)
    cel = np.array([indice[(a - ARCO[0])//B, (b - ARCO[0])//B] for a, b, _, _ in usadas])
    assert np.all(cel >= 0)
    refs = sorted({f[3] for f in usadas})
    est = np.array([refs.index(f[3]) for f in usadas])
    tam = np.bincount(est)
    decir(f"deleciones en el arco (MitoBreak) {len(filas)}; con los dos cortes en {ARCO[0]}-{ARCO[1]}: {len(usadas)}; "
          f"estudios {tam.size}, el mayor {tam.max()}; casillas distintas {np.unique(cel).size}")
    elegidas = []
    r = evaluar(cel, est, X0, rA, rR, nc, rng, elegidas=elegidas)
    for k in ("dA", "dR", "dR|A"):
        m, lo, hi = r[k]
        decir(f"  {k}: {m:+.4f} nats por deleción, IC 95 % por estudios [{lo:+.4f}, {hi:+.4f}]")
    nomA = [f"A({mu:g})" for mu in VARIANTES_A]
    nomR = [f"R({H},{W})" for H, W in VARIANTES_R]
    decir("  variantes elegidas por grupo (A en base+A; R en base+R; R en base+A+R): " +
          "; ".join(f"g{i}: {nomA[a]}, {nomR[b]}, {nomR[c]}" for i, (a, b, c) in enumerate(elegidas)))
    m, lo, _ = r["dR|A"]
    c1 = lo > 0 and m >= 0.01
    decir("C1 (humano): " + ("PASA (falta replicar en ratón)" if c1 else
          "NO PASA -> C3: inconcluso con límite; se descarta un aporte de U3 sobre el rival mayor que ~0.01 nats por deleción"))


def guardar(etapa):
    with open(os.path.join(RES, f"deleciones_mito_{etapa}.txt"), "w") as fh:
        fh.write("\n".join(_salida) + "\n")


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "verificar"
    t0 = time.time()
    decir(f"deleciones_mito, etapa {etapa}, {time.strftime('%Y-%m-%d %H:%M')}")
    {"verificar": etapa_verificar, "validar": etapa_validar, "zona": etapa_zona, "zona2": etapa_zona2, "umbral": etapa_umbral, "real": etapa_real}[etapa]()
    decir(f"tiempo total {time.time()-t0:.0f} s")
    guardar(etapa)
