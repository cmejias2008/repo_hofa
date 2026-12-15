"""Operaciones básicas en un grupo Z/n_1 x ... x Z/n_d representado por la forma de un arreglo."""
import os

import numpy as np
import psutil
import scipy.fft as sfft

NUCLEOS = os.cpu_count() or 1


def limite_memoria(fraccion=0.6):
    """Bytes que una herramienta puede reservar sin riesgo: una fracción de la memoria disponible *ahora*.

    Se mide en el momento porque lo disponible depende de qué más esté abierto en
    el computador; un límite fijo puede llevar al swap, que es lento y desgasta el disco.
    """
    return fraccion*psutil.virtual_memory().available


def procesos_seguros(por_proceso=0.6e9, maximo=None):
    """Cuántos procesos trabajadores abrir sin pasar del límite de memoria (cada uno usa ~``por_proceso`` bytes)."""
    maximo = maximo or NUCLEOS
    return max(1, min(maximo, int(limite_memoria() // por_proceso)))


def fftn(x, ejes):
    """Transformada de Fourier normalizada como en el paper (coeficiente = promedio), en paralelo."""
    return sfft.fftn(x, axes=ejes, norm="forward", workers=NUCLEOS)


def ifftn(x, ejes):
    return sfft.ifftn(x, axes=ejes, norm="forward", workers=NUCLEOS)


def lotes_de_t(forma, tam_lote):
    """Recorre todos los elementos t del grupo, en lotes de arreglos ``(B, d)``."""
    total = int(np.prod(forma))
    for ini in range(0, total, tam_lote):
        idx = np.arange(ini, min(ini + tam_lote, total))
        yield np.stack(np.unravel_index(idx, forma), axis=1)


def desplazados(g, ts):
    """``g(x + t)`` para cada t de un lote ``ts`` de forma ``(B, d)``; devuelve ``(B, *g.shape)``."""
    d = g.ndim
    B = ts.shape[0]
    indices = []
    for eje, n in enumerate(g.shape):
        i = (np.arange(n)[None, :] + ts[:, eje:eje+1]) % n
        forma = [B] + [1]*d
        forma[1 + eje] = n
        indices.append(i.reshape(forma))
    return g[tuple(indices)]


def desplazar_cada(P, ts):
    """``P[b](x + t_b)``: desplaza cada arreglo de la pila ``P`` (forma ``(B, *grupo)``) por su propio t."""
    B, d = ts.shape
    indices = [np.arange(B).reshape([B] + [1]*d)]
    for eje, n in enumerate(P.shape[1:]):
        i = (np.arange(n)[None, :] + ts[:, eje:eje+1]) % n
        forma = [B] + [1]*d
        forma[1 + eje] = n
        indices.append(i.reshape(forma))
    return P[tuple(indices)]


def restar_planos(coords, ts, forma):
    """Índice plano de ``y - t`` para puntos ``y`` dados por coordenadas ``(d, R)`` y un lote ``ts`` ``(B, d)``."""
    c = (coords[None, :, :] - ts[:, :, None]) % np.array(forma)[None, :, None]     # (B, d, R)
    return np.ravel_multi_index(tuple(c[:, a, :] for a in range(len(forma))), forma)


def tam_lote(tam_grupo, elementos_max=2**22):
    """Cuántos desplazamientos procesar a la vez para no pasar de ``elementos_max`` números por lote."""
    return max(1, elementos_max // tam_grupo)
