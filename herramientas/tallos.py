"""Pares de bases con las casillas de U^3: tallos (pares anidados), pseudonudos (pares cruzados) y pares seguidos.

Las tres formas de emparejar las esquinas x, x+h1, x+h2, x+h1+h2 de una casilla de U^3 son las tres formas de armar dos pares de bases:
  anidados (tallo):        (x, x+h1+h2) y (x+h1, x+h2)     combinaciones (a,b,c,d) con a~d y b~c
  cruzados (pseudonudo):   (x, x+h2) y (x+h1, x+h1+h2)     a~c y b~d
  seguidos:                (x, x+h1) y (x+h2, x+h1+h2)     a~b y c~d
(~ = se aparean: A-T y C-G; con wobble también G-T). Con h1 = 1 los pares anidados están apilados en un tallo.

Para cada grupo se calcula, sumando sobre sus combinaciones,
  K_g(h1, h2) = M - [C_ab(h1)C_cd(h1) + C_ac(h2)C_bd(h2) + C_ad(h1+h2)C_bc(h2-h1)]
o sea, cuánto aparecen JUNTOS los dos pares más de lo que darían pares independientes (el cumulante de cuarto orden). Además, la
complementariedad de pares sola, P(d) = sum_{a~b} C_ab(d) (nivel de pares, U^2).
Ventana lineal (sin dar la vuelta), centrada con su composición, dividida por E^k con E = promedio de p(1-p).
"""
import itertools

import numpy as np

WC = {(0, 3), (3, 0), (1, 2), (2, 1)}
GU = WC | {(2, 3), (3, 2)}


def grupos(pareo=WC):
    combos = list(itertools.product(range(4), repeat=4))
    return {"tallo": [c for c in combos if (c[0], c[3]) in pareo and (c[1], c[2]) in pareo],
            "pseudonudo": [c for c in combos if (c[0], c[2]) in pareo and (c[1], c[3]) in pareo],
            "seguidos": [c for c in combos if (c[0], c[1]) in pareo and (c[2], c[3]) in pareo]}


def _xcorr(F, maxlag):
    """C[a, b, h] = promedio sobre x de F[a, x] F[b, x+h], h = 0..maxlag."""
    n = F.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2*n)))
    FF = np.fft.rfft(F, nfft)
    C = np.empty((4, 4, maxlag + 1))
    for a in range(4):
        C[a] = np.fft.irfft(np.conj(FF[a])[None, :]*FF, nfft)[:, :maxlag + 1]
    return C/(n - np.arange(maxlag + 1))


def medidas(s, h1max=3, h2max=120, pareo=WC):
    """Devuelve {grupo: K (h1max, h2max+1) con NaN donde no aplica}, P (h2max+1) y E. None si la secuencia no sirve."""
    s = np.asarray(s)
    n = s.size
    if np.any(s > 3) or n < 4*h2max:
        return None
    p = np.bincount(s, minlength=4)/n
    E = float(np.mean(p*(1 - p)))
    F = np.stack([(s == a) - p[a] for a in range(4)]).astype(np.float64)
    C = _xcorr(F, h1max + h2max)/E
    G = grupos(pareo)
    W = {}
    for g, combos in G.items():
        m = np.zeros((16, 16))
        for a, b, c, d in combos:
            m[a*4 + b, c*4 + d] = 1
        W[g] = m
    out = {g: np.full((h1max, h2max + 1), np.nan) for g in G}
    nfft = 1 << int(np.ceil(np.log2(2*n)))
    h2s = np.arange(h2max + 1)
    for h1 in range(1, h1max + 1):
        Gm = (F[:, None, :n - h1]*F[None, :, h1:]).reshape(16, n - h1)
        FG = np.fft.rfft(Gm, nfft)
        validos = h2s[(h2s > h1)]
        cuenta = n - h1 - validos
        for g, combos in G.items():
            T = W[g] @ FG
            xc = np.fft.irfft(np.sum(np.conj(FG)*T, 0), nfft)[validos]/cuenta/E**2
            gauss = np.zeros(validos.size)
            for a, b, c, d in combos:
                gauss += C[a, b, h1]*C[c, d, h1] + C[a, c, validos]*C[b, d, validos] + C[a, d, h1 + validos]*C[b, c, validos - h1]
            out[g][h1 - 1, validos] = xc - gauss
    P = sum(C[a, b, :h2max + 1] for a, b in pareo)
    return out, P, E


def barajar_dinucleotidos(s, rng):
    """Barajado que conserva exactamente las cuentas de pares de letras vecinas y la primera y última letra (Altschul-Erickson)."""
    s = np.asarray(s)
    n = s.size
    salidas = {v: list(s[1:][s[:-1] == v]) for v in range(4)}
    ultimo = int(s[-1])
    for _ in range(1000):
        ultima_arista = {}
        for v in range(4):
            if v != ultimo and salidas[v]:
                ultima_arista[v] = int(rng.choice(salidas[v]))
        bien = True
        for v in ultima_arista:                                                   # cada vértice debe llegar al último por sus últimas aristas
            w, pasos = v, 0
            while w != ultimo and pasos < 5:
                w = ultima_arista.get(w, ultimo)
                pasos += 1
            if w != ultimo:
                bien = False
                break
        if bien:
            break
    listas = {}
    for v in range(4):
        resto = list(salidas[v])
        if v in ultima_arista:
            resto.remove(ultima_arista[v])
        rng.shuffle(resto)
        listas[v] = resto + ([ultima_arista[v]] if v in ultima_arista else [])
    out = np.empty(n, dtype=s.dtype)
    out[0] = s[0]
    pos = {v: 0 for v in range(4)}
    for i in range(1, n):
        v = int(out[i - 1])
        out[i] = listas[v][pos[v]]
        pos[v] += 1
    return out
