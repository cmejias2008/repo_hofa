"""Mapa de la capa de orden de U^3: cuánto aporta cada par de saltos (h1, h2).

La capa de orden (cubos sin pasos nulos, herramientas.normas.u3_no_degenerada) se abre exactamente así. Para cada par de
saltos, sea D(x) = f(x) conj f(x+h1) conj f(x+h2) f(x+h1+h2), el producto en las 4 esquinas de un paralelogramo. Entonces

    capa de orden = (1/(N^4 E^4)) sum_{h1,h2 != 0} ( |sum_x D(x)|^2 - sum_x |D(x)|^2 ),     E = media de |f|^2 .

El término restado es el de los cubos con el tercer paso nulo (x = y en el cuadrado). Cada casilla V(h1, h2) es el aporte
de ese par de saltos: su desequilibrio al cuadrado a lo largo de todo el genoma. Es una función exacta de los conteos del
patrón de 4 letras con huecos en las posiciones (0, h1, h2, h1+h2). Si h1 = h2 sólo intervienen 3 posiciones.

Simetrías: V(h1, h2) = V(-h1, h2) = V(h2, h1), así que bastan los saltos 1..H con H = N//2 (un salto h = N/2 sólo existe una
vez, de ahí los pesos). Costo: dos o tres FFT de largo N por fila, N^2 log N en total.
"""
import numpy as np


def pesos(N):
    """Cuántos saltos con signo representa cada h = 1..N//2: 2, salvo h = N/2, que es uno solo."""
    w = np.full(N//2, 2.0)
    if N % 2 == 0:
        w[-1] = 1.0
    return w


def mapa_orden(f, h_max=None, guardar_hasta=0):
    """Devuelve (filas, celdas).

    filas[h-1]: suma de V(h, c) sobre todos los c != 0 con signo (aporte de cada salto h, para un signo de h).
    celdas: V(h, c) para h, c = 1..guardar_hasta (arreglo cuadrado), o None. sum_h pesos(N)[h-1]*filas[h-1] es la capa de
    orden completa cuando h_max es None.
    """
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    H = N//2 if h_max is None else min(int(h_max), N//2)
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    w = pesos(N)
    es_unimodular = np.allclose(np.abs(f), np.abs(f[0]))
    filas = np.zeros(H)
    celdas = np.zeros((guardar_hasta, guardar_hasta)) if guardar_hasta else None
    for h in range(1, H + 1):
        g = f*np.conj(np.roll(f, -h))
        ac = np.fft.ifft(np.abs(np.fft.fft(g))**2)
        if es_unimodular:
            resta = np.full(N, float(N)*np.abs(f[0])**4*np.abs(f[0])**4)
        else:
            gg = np.abs(g)**2
            resta = np.fft.ifft(np.abs(np.fft.fft(gg))**2).real
        v = (np.abs(ac)**2 - resta)/norma
        v[0] = 0.0                                                          # segundo paso nulo: es de la capa de composición
        filas[h - 1] = v.sum()
        if guardar_hasta and h <= guardar_hasta:
            celdas[h - 1] = v[1:guardar_hasta + 1]
    return filas, celdas


def capa_desde_filas(filas, N):
    return float(np.sum(pesos(N)[:len(filas)]*filas))


def mapa_completo(f, H):
    """V(h, c) para h = 1..H y todo c = 1..N//2 (filas cortas: arreglo H x N//2), para buscar casillas calientes."""
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    es_unimodular = np.allclose(np.abs(f), np.abs(f[0]))
    M = np.zeros((H, N//2))
    for h in range(1, H + 1):
        g = f*np.conj(np.roll(f, -h))
        ac = np.fft.ifft(np.abs(np.fft.fft(g))**2)
        if es_unimodular:
            resta = np.full(N, float(N)*np.abs(f[0])**8)
        else:
            gg = np.abs(g)**2
            resta = np.fft.ifft(np.abs(np.fft.fft(gg))**2).real
        M[h - 1] = ((np.abs(ac)**2 - resta)/norma)[1:N//2 + 1]
    return M


def perfil_ritmos(f, h_max=None):
    """Aporte de cada ritmo xi a U^3: suma sobre h != 0 de |transformada de Delta_h f en xi|^4, normalizada como la capa.

    Incluye los términos con pasos nulos en c y x = y (son un fondo que se cancela al comparar contra controles con la misma
    composición). xi = 0 es la autocorrelación a distancia h (lo que Fourier ya ve); xi = 1/3 es el ritmo de los codones.
    """
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    H = N//2 if h_max is None else min(int(h_max), N//2)
    norma = float(N)**5*np.mean(np.abs(f)**2)**4
    w = pesos(N)
    Q = np.zeros(N)
    for h in range(1, H + 1):
        g = f*np.conj(np.roll(f, -h))
        Q += w[h - 1]*np.abs(np.fft.fft(g))**4
    return Q/norma


def corridas_iguales(idx, h, minimo=8, fallas=0):
    """Tramos donde idx[x] == idx[x+h] (genoma circular): lista de (inicio, largo), de mayor a menor largo."""
    idx = np.asarray(idx)
    N = idx.size
    igual = idx == np.roll(idx, -h)
    if igual.all():
        return [(0, N)]
    ini = int(np.flatnonzero(~igual)[0]) + 1
    r = np.roll(igual, -ini)
    out, largo, inicio = [], 0, 0
    for i, v in enumerate(r):
        if v:
            if largo == 0:
                inicio = i
            largo += 1
        else:
            if largo >= minimo:
                out.append(((inicio + ini) % N, largo))
            largo = 0
    if largo >= minimo:
        out.append(((inicio + ini) % N, largo))
    return sorted(out, key=lambda t: -t[1])


def conteo_patrones(idx, h1, h2):
    """Conteo de los 4^4 patrones de letras en las posiciones (x, x+h1, x+h2, x+h1+h2) del círculo. Arreglo de forma (4, 4, 4, 4)."""
    idx = np.asarray(idx, dtype=np.int64)
    a, b, c, d = idx, np.roll(idx, -h1), np.roll(idx, -h2), np.roll(idx, -(h1 + h2))
    return np.bincount(a*64 + b*16 + c*4 + d, minlength=256).reshape(4, 4, 4, 4)
