"""Escalamiento en N: cómo cambian las cantidades de orden superior al alargar la ventana.

La idea (teoría ergódica). Si una serie estacionaria es lo que se observa a lo largo
de la órbita de un sistema dinámico, la norma de Gowers ||f||_{U^k} calculada sobre
una ventana de largo N converge, cuando N crece, a un número fijo: la seminorma de
Host–Kra del observable. Ese número es positivo si el observable tiene una parte que
"vive" en un nilsistema de k-1 pasos (k = 2: rotaciones, es decir, ritmos
cuasi-periódicos; k = 3: sistemas como el producto sesgado (x, y) -> (x + a, y + x),
que generan fases cuadráticas), y es cero si el sistema es débilmente mezclador
(ruido, procesos lineales gaussianos, caos mezclador).

Por eso lo que se mira no es un valor a N fijo sino la *forma* de la curva:

- si U^k(N) decae igual que la de sus subrogados, no hay estructura de orden k-1
  más allá de lo que el subrogado conserva;
- si se estabiliza en un valor positivo mientras la de los subrogados sigue
  bajando, hay estructura que converge: eso es "converger a una estructura conocida";
- si decae, pero más lento que la de los subrogados, hay estructura que se
  diluye al alargar la ventana (transitoria o de varias escalas).

Los subrogados se recalculan en cada ventana, así que conservan las propiedades de
esa ventana (por defecto IAAFT: espectro e histograma).
"""
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import _grupo, normas
from .dominio import Dominio
from ._grupo import procesos_seguros
from .espectro import espectro_orden2
from .lectores import preparar
from .normas import norma_gowers, u_pow_indicador
from .subrogados import iaaft


@dataclass
class Perfil:
    """Resultado de `perfil_escala`.

    ``valor[k]``: U^k de la serie, forma ``(posiciones, tamaños)``.
    ``subrogados[k]``: U^k de los subrogados, forma ``(posiciones, tamaños, n)``.
    ``mu1`` / ``mu1_subrogados``: el mayor autovalor del espectro de orden 2 (sólo
    para los tamaños <= ``espectro_hasta``; ``nan`` en los demás).
    """
    tamanos: np.ndarray
    inicios: np.ndarray
    ordenes: tuple
    valor: dict
    subrogados: dict
    mu1: np.ndarray
    mu1_subrogados: np.ndarray
    segundos: float
    notas: dict = field(default_factory=dict)

    def _par(self, k):
        if k == "mu1":
            return self.mu1, self.mu1_subrogados
        return self.valor[k], self.subrogados[k]

    def exceso(self, k):
        """Serie menos el promedio de sus subrogados, por posición y tamaño."""
        v, s = self._par(k)
        return v - s.mean(axis=-1)

    def cociente(self, k):
        """Serie dividida por el promedio de sus subrogados (1 = nada más allá de lo que el subrogado conserva)."""
        v, s = self._par(k)
        return v/s.mean(axis=-1)

    def p(self, k):
        """Fracción de subrogados (contando la serie) con valor >= al de la serie. Mínimo 1/(n+1)."""
        v, s = self._par(k)
        return (1 + np.sum(s >= v[..., None], axis=-1))/(s.shape[-1] + 1)

    def pendiente(self, k, de="serie", desde=None):
        """Exponente a de U^k ~ N^a (promediando las posiciones en escala logarítmica).

        ``de``: "serie" o "subrogados". Para ruido blanco a = -1/2^k (-0.25 en U^2,
        -0.125 en U^3); a = 0 significa que la cantidad se estabilizó.
        """
        v, s = self._par(k)
        y = v if de == "serie" else s.mean(axis=-1)
        sel = self.tamanos >= (desde or 0)
        ok = np.all(np.isfinite(y[:, sel]), axis=0)
        x = np.log(self.tamanos[sel][ok])
        yy = np.mean(np.log(y[:, sel][:, ok]), axis=0)
        return float(np.polyfit(x, yy, 1)[0]) if len(x) >= 2 else float("nan")

    def tabla(self, k):
        """Texto con la curva de la cantidad k (U^k o "mu1") promediada sobre las posiciones."""
        v, s = self._par(k)
        nombre = "mu1 (espectro orden 2)" if k == "mu1" else f"U^{k}"
        filas = [f"{nombre}: N | serie | subrogados (media ± de) | cociente | p"]
        for j, N in enumerate(self.tamanos):
            if not np.all(np.isfinite(v[:, j])):
                continue
            sm, sd = s[:, j].mean(), s[:, j].std()
            filas.append(f"  {N:>7d} | {v[:, j].mean():.4f} | {sm:.4f} ± {sd:.4f} | "
                         f"{(v[:, j]/s[:, j].mean(axis=-1)).mean():.3f} | {self.p(k)[:, j].max():.3f}")
        return "\n".join(filas)


def _iniciar_trabajador(cache_indicador):
    _grupo.NUCLEOS = 1
    normas._cache_indicador.update(cache_indicador)    # la normalización del intervalo ya viene calculada


def _tarea_normas(args):
    x, ordenes = args
    return [norma_gowers(x, k) for k in ordenes]


def perfil_escala(serie, tamanos, ordenes=(2, 3), n_subrogados=19, generar=iaaft, inicios=None,
                  transformar=preparar, espectro_hasta=0, procesos=None, rng=0, informe=print):
    """Calcula U^k (y opcionalmente el mayor autovalor de orden 2) en ventanas de largo creciente.

    :param serie: la serie completa (números, o enteros si son símbolos).
    :param tamanos: los largos N de ventana, p. ej. ``[1024, 2048, ..., 16384]``.
    :param inicios: dónde empieza cada ventana (por defecto, una sola en 0). Con
        varias posiciones se ve si el límite es el mismo en todo el registro.
    :param generar: ``generar(ventana, rng)`` produce un subrogado de la ventana *cruda*.
    :param transformar: convierte una ventana cruda (o un subrogado) en la función a
        medir; por defecto `preparar` (centrar, escalar, recortar a [-1, 1]). Para ADN,
        una codificación.
    :param espectro_hasta: calcular también el espectro de orden 2 para N <= este valor.
    """
    t0 = time.time()
    serie = np.asarray(serie)
    tamanos = np.array(sorted(tamanos))
    inicios = np.array([0] if inicios is None else inicios)
    if np.any(inicios + tamanos.max() > len(serie)):
        raise ValueError("alguna ventana se sale de la serie: reduzca los tamaños o mueva los inicios")
    rng = np.random.default_rng(rng)
    P, T = len(inicios), len(tamanos)
    tareas, indices = [], []
    for a, s0 in enumerate(inicios):
        for b, N in enumerate(tamanos):
            cruda = serie[s0:s0 + N]
            tareas.append((transformar(cruda), ordenes))
            indices.append((a, b, -1))
            for j in range(n_subrogados):
                tareas.append((transformar(generar(cruda, rng)), ordenes))
                indices.append((a, b, j))
    valor = {k: np.full((P, T), np.nan) for k in ordenes}
    subs = {k: np.full((P, T, n_subrogados), np.nan) for k in ordenes}
    procesos = procesos or procesos_seguros()
    if multiprocessing.parent_process() is not None:
        procesos = 1
    cache = {}
    for N in tamanos:                                   # norma del indicador de [N]: una vez por tamaño
        dom = Dominio((int(N),))
        for k in ordenes:
            u_pow_indicador(dom, k)
            cache[(dom.forma, dom.ciclico, k)] = normas._cache_indicador[(dom.forma, dom.ciclico, k)]
    informe(f"[escala] {len(tareas)} series a medir (U^{ordenes}) en {procesos} procesos...")
    if procesos == 1:
        resultados = map(_tarea_normas, tareas)
        ex = None
    else:
        ex = ProcessPoolExecutor(procesos, initializer=_iniciar_trabajador, initargs=(cache,))
        resultados = ex.map(_tarea_normas, tareas, chunksize=1)
    try:
        for (a, b, j), res in zip(indices, resultados):
            for k, v in zip(ordenes, res):
                if j < 0:
                    valor[k][a, b] = v
                else:
                    subs[k][a, b, j] = v
    finally:
        if ex is not None:
            ex.shutdown()
    informe(f"[escala] normas listas ({time.time() - t0:.0f} s)")
    mu1 = np.full((P, T), np.nan)
    mu1s = np.full((P, T, n_subrogados), np.nan)
    for i, (a, b, j) in enumerate(indices):
        N = tamanos[b]
        if N > espectro_hasta:
            continue
        m = espectro_orden2(tareas[i][0], m=3).mu[0]
        if j < 0:
            mu1[a, b] = m
        else:
            mu1s[a, b, j] = m
    if espectro_hasta:
        informe(f"[escala] espectros listos ({time.time() - t0:.0f} s)")
    return Perfil(tamanos, inicios, tuple(ordenes), valor, subs, mu1, mu1s, time.time() - t0)
