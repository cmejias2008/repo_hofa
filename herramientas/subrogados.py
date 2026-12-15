"""Series de control (subrogados) y la comparación contra ellas.

Un subrogado es una serie artificial que conserva ciertas propiedades de la serie
real y es azar en todo lo demás. Comparar la serie real contra muchos subrogados
responde la pregunta "¿lo que mido se explica sólo por las propiedades que el
subrogado conserva?". Lo que el subrogado conserva es lo que se da por explicado:

- `fases_aleatorias`: conserva exactamente el espectro de potencia (lo que ve Fourier);
- `iaaft`: conserva exactamente el histograma de valores y casi exactamente el espectro;
- `markov`: para secuencias de símbolos (ADN), conserva en promedio las frecuencias
  de las palabras de largo orden+1;
- `barajar_bloques`: conserva lo que ocurre dentro de cada bloque de largo L y
  destruye el orden entre bloques.
"""
from dataclasses import dataclass

import numpy as np


def fases_aleatorias(x, rng=None):
    """Mismo módulo de la transformada de Fourier que ``x``, fases al azar.

    Si ``x`` es real el resultado es real (las fases salen de la transformada de
    un ruido real, que ya tiene la simetría necesaria).
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(x)
    A = np.abs(np.fft.fftn(x))
    if np.isrealobj(x):
        fase = np.angle(np.fft.fftn(rng.normal(size=x.shape)))
        return np.real(np.fft.ifftn(A*np.exp(1j*fase)))
    return np.fft.ifftn(A*np.exp(2j*np.pi*rng.random(x.shape)))


def iaaft(x, rng=None, iteraciones=100):
    """IAAFT: alterna entre imponer el espectro de ``x`` e imponer su histograma.

    Para datos reales se reordenan los valores; para datos complejos se reordenan
    los módulos y se conserva la fase actual (con |x| = 1 queda una señal unimodular).
    Termina con el histograma exacto y el espectro aproximado.
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(x)
    A = np.abs(np.fft.fftn(x))
    real = np.isrealobj(x)
    valores = np.sort((x if real else np.abs(x)).ravel())
    s = rng.permutation(x.ravel()).reshape(x.shape)
    for _ in range(iteraciones):
        S = np.fft.fftn(s)
        s = np.fft.ifftn(A*np.exp(1j*np.angle(S)))
        if real:
            s = np.real(s)
            rango = np.argsort(np.argsort(s.ravel()))
            s = valores[rango].reshape(x.shape)
        else:
            rango = np.argsort(np.argsort(np.abs(s).ravel()))
            s = valores[rango].reshape(x.shape)*np.exp(1j*np.angle(s))
    return s


def markov(simbolos, orden=2, rng=None, largo=None):
    """Secuencia nueva generada por la cadena de Markov de ese orden ajustada a ``simbolos``.

    :param simbolos: enteros 0..A-1 (p. ej. A, C, G, T -> 0, 1, 2, 3).
    :param orden: largo del contexto; conserva en promedio las frecuencias de las
        palabras de largo ``orden + 1`` (orden 2 = trinucleótidos).
    """
    rng = np.random.default_rng(rng)
    s = np.asarray(simbolos, dtype=np.int64)
    A = int(s.max()) + 1
    n = s.size if largo is None else int(largo)
    if orden == 0:
        p = np.bincount(s, minlength=A)/s.size
        return rng.choice(A, size=n, p=p)
    pot = A**np.arange(orden - 1, -1, -1)
    ctx = np.lib.stride_tricks.sliding_window_view(s, orden) @ pot          # contexto en base A
    cuentas = np.zeros((A**orden, A))
    np.add.at(cuentas, (ctx[:-1], s[orden:]), 1)
    totales = cuentas.sum(axis=1)
    acumuladas = np.cumsum(cuentas, axis=1)/np.where(totales > 0, totales, 1)[:, None]
    vistos = np.nonzero(totales > 0)[0]
    out = np.empty(n, dtype=np.int64)
    c = int(rng.choice(vistos))
    out[:orden] = (c // pot) % A
    u = rng.random(n)
    acum = acumuladas.tolist()
    base = A**(orden - 1)
    for i in range(orden, n):
        if totales[c] == 0:                     # contexto sin continuación (fin de la secuencia original)
            c = int(rng.choice(vistos))
        fila = acum[c]
        b = 0
        while b < A - 1 and fila[b] < u[i]:
            b += 1
        out[i] = b
        c = (c % base)*A + b
    return out


def barajar_bloques(x, L, rng=None, eje=0):
    """Corta ``x`` en bloques de largo ``L`` a lo largo de ``eje`` y los reordena al azar."""
    rng = np.random.default_rng(rng)
    x = np.asarray(x)
    n = x.shape[eje]
    cortes = np.arange(L, n, L)
    bloques = np.split(x, cortes, axis=eje)
    orden = rng.permutation(len(bloques))
    return np.concatenate([bloques[i] for i in orden], axis=eje)


@dataclass
class Comparacion:
    """Resultado de comparar un estadístico de la serie real contra sus subrogados.

    ``p``: fracción de subrogados (contando a la serie real) con valor >= al real.
    Con 99 subrogados, p = 0.01 es lo mínimo posible: la serie real quedó por
    encima de todos. ``z``: distancia al promedio de los subrogados, en desviaciones
    estándar de los subrogados.
    """
    valor: float
    subrogados: np.ndarray
    p: float
    z: float


def comparar(estadistico, serie, generar, n=99, rng=None):
    """Calcula ``estadistico`` en la serie y en ``n`` subrogados ``generar(serie, rng)``."""
    rng = np.random.default_rng(rng)
    v = float(estadistico(serie))
    sur = np.array([float(estadistico(generar(serie, rng))) for _ in range(n)])
    p = (1 + np.sum(sur >= v))/(n + 1)
    sd = sur.std(ddof=1)
    return Comparacion(v, sur, float(p), float((v - sur.mean())/sd) if sd > 0 else float("nan"))
