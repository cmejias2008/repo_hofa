"""Normas de Gowers sobre datos ubicados en un `Dominio` (trozos de recta o ejes circulares).

`hofa.norm.u` calcula la norma en el grupo y para U^3 arma una matriz de tamaño
|Z|^2, lo que con |Z| ~ 10^4 ya no cabe cómodo en memoria. Aquí se usa la misma
recursión de la definición,

    ||g||_{U^k}^{2^k} = E_t ||Δ_t g||_{U^{k-1}}^{2^{k-1}},   Δ_t g(x) = g(x+t) conj(g(x)),

procesando los desplazamientos t por lotes: U^3 cuesta |Z| transformadas de
Fourier y la memoria de un lote.

Sobre un dominio con ejes rectos la norma se normaliza por la del indicador de
los datos, de modo que una serie constante da 1. Con ese relleno y esa
normalización, ||f||_{U^k}^{2^k} es exactamente el promedio, sobre todos los
cubos enteros contenidos en los datos, del producto que define la norma.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import _grupo
from .dominio import Dominio
from ._grupo import desplazados, fftn, procesos_seguros, tam_lote


def _suma_sobre_t(g, k, ts_todos, elementos_max):
    """Σ_t ||Δ_t g||_{U^{k-1}}^{2^{k-1}} sobre los desplazamientos ``ts_todos`` (arreglo ``(T, d)``)."""
    ejes = tuple(range(1, g.ndim + 1))
    B = tam_lote(g.size, elementos_max)
    total = 0.0
    for ini in range(0, len(ts_todos), B):
        ts = ts_todos[ini:ini + B]
        D = desplazados(g, ts)*np.conj(g)[None]
        if k == 3:
            total += float(np.sum(np.abs(fftn(D, ejes))**4))
        else:
            total += sum(u_pow(D[b], k - 1, elementos_max, procesos=1) for b in range(D.shape[0]))
    return total


def _iniciar_trabajador():
    _grupo.NUCLEOS = 1                          # cada proceso usa un núcleo; el paralelismo es entre procesos


def _tarea_suma(args):
    return _suma_sobre_t(*args)


def u_pow(g, k, elementos_max=2**22, procesos=None):
    """``||g||_{U^k}^{2^k}`` exacta en el grupo de forma ``g.shape``, sin normalizar por ningún indicador.

    Para k >= 3 y grupos de más de 4096 elementos, los desplazamientos se reparten
    entre ``procesos`` procesos (por defecto, todos los núcleos).
    """
    g = np.asarray(g, dtype=complex)
    if k <= 1:
        return float(np.abs(g.mean())**2)
    if k == 2:
        return float(np.sum(np.abs(fftn(g, tuple(range(g.ndim))))**4))
    todos = np.stack(np.unravel_index(np.arange(g.size), g.shape), axis=1)
    procesos = procesos or (procesos_seguros() if g.size > 4096 else 1)
    if multiprocessing.parent_process() is not None:      # ya estamos dentro de un trabajador
        procesos = 1
    if procesos == 1:
        return _suma_sobre_t(g, k, todos, elementos_max)/g.size
    trozos = np.array_split(todos, 4*procesos)
    with ProcessPoolExecutor(procesos, initializer=_iniciar_trabajador) as ex:
        total = sum(ex.map(_tarea_suma, [(g, k, ts, elementos_max) for ts in trozos]))
    return total/g.size


def u3_no_degenerada(f):
    """Parte de ``||f||_{U^3}^8`` que viene de los cubos sin pasos nulos, dividida por ``(E|f|^2)^4`` (f en Z/N, 1-D).

    Es la misma cantidad que ``Re<f, D_nd f>/N/(E|f|^2)^4`` con la función dual sin cubos degenerados, pero mucho
    más rápida: a la suma sobre todos los cubos se le resta la de los cubos con algún paso nulo, que tiene forma
    cerrada (inclusión y exclusión, con g = |f|^2): 3 N^3 sum_k |g^(k)|^4 - 3 (sum g^2)^2 + sum g^4.
    """
    f = np.asarray(f, dtype=complex).ravel()
    N = f.size
    g = np.abs(f)**2
    total = u_pow(f, 3)*float(N)**4
    aplastados = 3*float(N)**3*np.sum(np.abs(fftn(g, (0,)))**4) - 3*np.sum(g**2)**2 + np.sum(g**4)
    return float((total - aplastados)/float(N)**4/np.mean(g)**4)


_cache_indicador = {}


def u_pow_indicador(dominio, k):
    """``||1_datos||_{U^k}^{2^k}`` en el grupo del dominio (se guarda para no recalcularla)."""
    clave = (dominio.forma, dominio.ciclico, k)
    if clave not in _cache_indicador:
        _cache_indicador[clave] = u_pow(dominio.indicador(), k)
    return _cache_indicador[clave]


def norma_gowers(datos, k, dominio=None):
    """``||f||_{U^k}`` de los datos ubicados en ``dominio``.

    Por defecto todos los ejes se tratan como trozos de recta (relleno con
    ceros). Si todos los ejes son circulares coincide con ``hofa.norm.u``.
    """
    datos = np.asarray(datos)
    dom = dominio if dominio is not None else Dominio.para(datos)
    potencia = u_pow(dom.embeber(datos), k)/u_pow_indicador(dom, k)
    return max(potencia, 0.0)**(1/2**k)


def norma_gowers_mc(datos, k, dominio=None, muestras=10**6, rng=None, lote=2**16):
    """Estimación por sorteo de ``||f||_{U^k}^{2^k}``, para tamaños donde la exacta es inviable.

    Se sortean cubos (x, h_1, ..., h_k) uniformes entre los que caben enteros en
    los datos: en ejes rectos se descartan los que se salen, en ejes circulares
    se suma módulo n. Es el mismo promedio que calcula la norma exacta.

    Límite a tener presente: con S cubos aceptados el error estándar de la
    potencia es del orden de 1/sqrt(S), así que valores de la norma por debajo de
    ~ (1/sqrt(S))^(1/2^k) no se distinguen de cero.

    :return: ``(potencia, error_estandar, cubos_aceptados)``.
    """
    datos = np.asarray(datos, dtype=complex)
    dom = dominio if dominio is not None else Dominio.para(datos)
    rng = np.random.default_rng(rng)
    omegas = ((np.arange(2**k)[:, None] >> np.arange(k)[None, :]) & 1)       # vértices del cubo
    conjugar = (omegas.sum(axis=1) % 2 == 1)
    suma = suma2 = 0.0
    aceptados = sorteados = 0
    while aceptados < muestras and sorteados < 1000*muestras:
        L = lote
        sorteados += L
        coords = []
        valido = np.ones(L, dtype=bool)
        for n, cic in zip(dom.forma, dom.ciclico):
            x = rng.integers(0, n, L)
            if cic:
                h = rng.integers(0, n, (L, k))
                coords.append((x[:, None] + h @ omegas.T) % n)
            else:
                h = rng.integers(-n + 1, n, (L, k))
                c = x[:, None] + h @ omegas.T
                valido &= np.all((c >= 0) & (c < n), axis=1)
                coords.append(c)
        if not valido.any():
            continue
        vals = datos[tuple(c[valido] for c in coords)]                        # (aceptados, 2^k)
        vals = np.where(conjugar[None, :], np.conj(vals), vals)
        prod = np.real(np.prod(vals, axis=1))
        suma += prod.sum()
        suma2 += (prod**2).sum()
        aceptados += prod.size
    media = suma/aceptados
    var = max(suma2/aceptados - media**2, 0.0)
    return media, np.sqrt(var/aceptados), aceptados
