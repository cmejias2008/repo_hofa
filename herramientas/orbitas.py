"""Órbitas bajo transformaciones conocidas: echar a andar la serie y ver a qué converge.

La serie real es el punto de partida, y T es una dinámica que elegimos nosotros,
cuyos puntos fijos son estructuras conocidas. La órbita f, T(f), T(T(f)), ... dice
a qué estructura llega la serie, qué tan rápido y cuánto de ella queda en el límite.
Las T de este módulo:

- `orbita_dual`: T = función dual de Gowers, conservando sólo la fase en cada paso.
  * Orden 1: los coeficientes de Fourier pasan de c a |c|^2 c. La órbita converge
    al ritmo dominante; es el método de la potencia sobre el espectro.
  * Orden 2: la función dual de U^3. Una fase cuadrática pura es un punto fijo, y en
    una mezcla la componente más fuerte se amplifica en cada paso. La órbita
    converge al chirp o nilsecuencia dominante.
  * Con ``restriccion="clase"``, después de cada paso se le devuelven a la serie su
    espectro y sus propios valores: cada iterado es una permutación de los datos con
    el mismo espectro (un miembro de la clase de sus subrogados), y el límite es el
    miembro de esa clase con más estructura. Sin conservar el espectro, el
    reordenamiento "más estructurado" sería el trivial (ordenar los valores en una
    curva suave). Mide cuánto hay que reordenar la serie para que tenga estructura
    de orden 2, sin tocar lo que ve Fourier.
- `componentes_por_orbitas`: la órbita da la componente dominante; se la quita y se
  vuelve a lanzar la órbita para obtener la siguiente.
- `orbita_escala`: T = promediar de a pares (renormalización). Se mira si la
  estructura sobrevive al ver la serie cada vez más gruesa, contra subrogados.
- `comparar_dominios`: cambiar qué significa "avanzar" (tabla con un eje por período
  natural, por ejemplo); en qué geometría la serie tiene más estructura.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import _grupo
from .dominio import Dominio
from .lectores import preparar
from .normas import norma_gowers
from .subrogados import iaaft
from ._grupo import desplazados, desplazar_cada, fftn, ifftn, procesos_seguros, tam_lote


# ───────────────────────────────────────────────────── la función dual

def _sin_degenerados_u2(u, A, ejes):
    """Quita de la función dual de U^2 de ``u`` (ya calculada en ``A``) los términos con b = 0 o c = 0.

    [u](z) = E_{b,c} u(z+b) u(z+c) conj(u(z+b+c)). Con b = 0 (o c = 0) el término es
    u(z)·E|u|^2, con peso 1/n cada uno; con b = c = 0 es |u(z)|^2 u(z), peso 1/n^2.
    """
    n = int(np.prod([u.shape[e] for e in ejes]))
    m2 = np.mean(np.abs(u)**2, axis=ejes, keepdims=True)
    return A - (2/n)*u*m2 + (np.abs(u)**2*u)/n**2


def _dual_u3_parcial(args):
    """Suma, sobre los desplazamientos ``ts``, de la fórmula de la función dual de U^3 (sin dividir por |Z|).

    Con ``no_degenerado`` se excluyen los cubos con algún paso igual a cero (s = 0 o
    b = 0 o c = 0), cuyo producto es la serie misma y no aporta estructura.
    """
    h, ts_todos, elementos_max, no_degenerado = args
    ejes = tuple(range(1, h.ndim + 1))
    out = np.zeros_like(h)
    B = tam_lote(h.size, elementos_max)
    for ini in range(0, len(ts_todos), B):
        ts = ts_todos[ini:ini + B]
        if no_degenerado:
            ts = ts[np.any(ts != 0, axis=1)]                   # fuera s = 0
            if len(ts) == 0:
                continue
        D = desplazados(h, ts)*np.conj(h)[None]
        C = fftn(D, ejes)
        A = ifftn(np.abs(C)**2*C, ejes)
        if no_degenerado:
            A = _sin_degenerados_u2(D, A, ejes)
        out += desplazar_cada(A*h[None], -ts).sum(axis=0)
    return out


def funcion_dual(g, orden, ejecutor=None, elementos_max=2**22, no_degenerado=True):
    """Función dual de Gowers de ``g`` (en el grupo): de U^2 si ``orden=1``, de U^3 si ``orden=2``.

    Con ``no_degenerado`` (por defecto) se promedian sólo los cubos sin pasos nulos:
    los degenerados devuelven la serie misma y, con estructura débil o ruido,
    dominan y dejan la órbita quieta. Para orden 2 con un ``ejecutor`` (grupo de
    procesos), los desplazamientos se reparten entre los procesos.
    """
    g = np.asarray(g, dtype=complex)
    if orden == 1:
        ejes = tuple(range(g.ndim))
        C = fftn(g, ejes)
        A = ifftn(np.abs(C)**2*C, ejes)
        return _sin_degenerados_u2(g, A, ejes) if no_degenerado else A
    if orden != 2:
        raise ValueError("orden 1 o 2")
    todos = np.stack(np.unravel_index(np.arange(g.size), g.shape), axis=1)
    if ejecutor is None:
        return _dual_u3_parcial((g, todos, elementos_max, no_degenerado))/g.size
    trozos = np.array_split(todos, 4*ejecutor._max_workers)
    return sum(ejecutor.map(_dual_u3_parcial, [(g, ts, elementos_max, no_degenerado) for ts in trozos]))/g.size


def _iniciar_trabajador():
    _grupo.NUCLEOS = 1


def _ejecutor(orden, tam, procesos):
    """Un grupo de procesos para toda la órbita (sólo vale la pena en orden 2 con grupos grandes)."""
    if orden != 2 or tam <= 4096 or multiprocessing.parent_process() is not None:
        return None
    procesos = procesos or procesos_seguros()
    return ProcessPoolExecutor(procesos, initializer=_iniciar_trabajador) if procesos > 1 else None


# ───────────────────────────────────────────────────── la órbita dual

@dataclass
class Orbita:
    """Una órbita bajo la T dual.

    ``limite``: el último iterado (sobre los datos, con energía media 1).
    ``pasos``: cuántas veces se aplicó T. ``convergio``: si el cambio relativo entre
    iterados bajó de la tolerancia. ``cambios``: ese cambio en cada paso.
    ``gowers``: ||x_n||_{U^{orden+1}} / ||x_n||_{L^2} de cada iterado (si se midió):
    debería subir a lo largo de la órbita. ``parecido``: |<f, x_n>| / (||f|| ||x_n||),
    cuánto se parece cada iterado a la serie original. ``explicado``: fracción de la
    energía de la serie que se lleva el límite (= parecido final al cuadrado).
    ``movidos``: con restricción "clase", fracción de posiciones cuyo valor cambió.
    """
    limite: np.ndarray
    pasos: int
    convergio: bool
    cambios: np.ndarray
    gowers: np.ndarray
    parecido: np.ndarray
    explicado: float
    movidos: float = float("nan")


def _unitaria(x):
    return x/np.sqrt(np.mean(np.abs(x)**2))


def _parecido(a, b):
    return float(abs(np.vdot(b.ravel(), a.ravel()))/np.sqrt(np.vdot(a, a).real*np.vdot(b, b).real))


def senal_analitica(x):
    """La señal analítica de una serie real, x + i·(transformada de Hilbert de x).

    Es la forma estándar de asignarle a una oscilación real una fase en cada instante:
    cos(φ(t)) pasa a ser (aproximadamente) e^{iφ(t)}.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n//2] = 1
        h[1:n//2] = 2
    else:
        h[1:(n + 1)//2] = 2
    return np.fft.ifft(np.fft.fft(x)*h)


def orbita_dual(datos, orden=2, dominio=None, pasos_max=40, tol=1e-3, restriccion=None,
                medir_gowers=False, procesos=None, ejecutor=None):
    """La órbita de la serie bajo T = función dual de orden ``orden``.

    Sin restricción, después de cada paso se conserva sólo la **fase** del resultado
    (módulo 1 en cada punto). Dos razones: (1) los caracteres de la teoría (fases
    polinomiales, nilsecuencias) son entonces puntos fijos exactos, también sobre un
    intervalo; (2) la función dual es un producto de 7 copias de la serie, así que sin
    esta proyección la zona de la ventana con más amplitud se amplifica a la séptima
    potencia en cada paso y la órbita termina concentrada ahí (una tendencia, un
    borde, un estallido) en vez de en una estructura. Si la serie es real y de una
    dimensión, la órbita parte de su señal analítica.

    :param datos: la serie (ya preparada: centrada y acotada, p. ej. con `preparar`).
    :param restriccion: ``None``, o ``"clase"`` (sólo datos reales): tras cada paso se
        le devuelven a la serie su espectro de potencia y después sus propios valores
        ordenados. Cada iterado es entonces una permutación de los datos con
        (casi) el mismo espectro, es decir, un miembro de la misma clase que sus
        subrogados; la órbita busca el miembro de esa clase con más estructura.
    :param medir_gowers: medir la norma de cada iterado (cuesta tanto como un paso).
    """
    f = np.asarray(datos)
    dom = dominio if dominio is not None else Dominio.para(f)
    real = not (np.iscomplexobj(f) and np.any(np.imag(f)))
    if restriccion == "clase":
        if not real:
            raise ValueError('restriccion="clase" es para datos reales')
        f0 = _unitaria(np.real(f).astype(complex))
        orden_valores = np.sort(np.real(f0).ravel())
        amplitud = np.abs(np.fft.fftn(np.real(f0)))
    elif restriccion is None:
        z = senal_analitica(f) if (real and f.ndim == 1) else f.astype(complex)
        f0 = _unitaria(z)
    else:
        raise ValueError('restriccion debe ser None o "clase"')
    propio = ejecutor is None
    ex = _ejecutor(orden, dom.tamano, procesos) if propio else ejecutor
    x, cambios, gow, par = f0, [], [], []
    convergio = False
    try:
        if restriccion == "clase":
            peso = np.real(dom.restringir(funcion_dual(dom.indicador(), orden, ex)))
        for n in range(pasos_max):
            y = dom.restringir(funcion_dual(dom.embeber(x), orden, ex))
            if not np.any(y):
                break
            if restriccion == "clase":
                F = np.fft.fftn(np.real(y/peso))
                y = np.real(np.fft.ifftn(amplitud*np.exp(1j*np.angle(F))))
                rango = np.argsort(np.argsort(y.ravel()))
                y = _unitaria(orden_valores[rango].reshape(y.shape).astype(complex))
            else:
                modulo = np.abs(y)
                y = np.where(modulo > 0, y/np.where(modulo > 0, modulo, 1), 1)      # sólo la fase
            cambios.append(float(np.sqrt(np.mean(np.abs(y - x)**2))))
            par.append(_parecido(f0, y))
            if medir_gowers:
                gow.append(norma_gowers(y, orden + 1, dom))
            x = y
            if cambios[-1] < tol:
                convergio = True
                break
    finally:
        if propio and ex is not None:
            ex.shutdown()
    movidos = float(np.mean(~np.isclose(x, f0))) if restriccion == "clase" else float("nan")
    return Orbita(x, len(cambios), convergio, np.array(cambios), np.array(gow), np.array(par),
                  _parecido(f0, x)**2, movidos)


def componentes_por_orbitas(datos, orden=2, k=3, dominio=None, **kw):
    """Las ``k`` componentes dominantes: la órbita da la primera; se la quita de la serie y se repite.

    :return: lista de ``(orbita, fraccion_de_energia_de_la_serie)``; las fracciones se
        calculan con las componentes ortogonalizadas, así que suman a lo más 1.
    """
    d = np.asarray(datos)
    real = not (np.iscomplexobj(d) and np.any(np.imag(d)))
    f = _unitaria(senal_analitica(d) if (real and d.ndim == 1) else d.astype(complex))
    dom = dominio if dominio is not None else Dominio.para(f)
    base, salida, resto = [], [], f.copy()
    ex = _ejecutor(orden, dom.tamano, kw.pop("procesos", None))
    try:
        for _ in range(k):
            orb = orbita_dual(resto, orden, dom, ejecutor=ex, **kw)
            v = orb.limite.ravel()
            for b in base:                                  # Gram-Schmidt contra las anteriores
                v = v - np.vdot(b, v)*b
            v = v/np.linalg.norm(v)
            base.append(v)
            salida.append((orb, float(abs(np.vdot(v, f.ravel()))**2/np.vdot(f, f).real)))
            resto = (f.ravel() - sum(np.vdot(b, f.ravel())*b for b in base)).reshape(f.shape)
    finally:
        if ex is not None:
            ex.shutdown()
    return salida


# ───────────────────────────────────────────────────── la T de escala

def promediar_pares(x):
    """Un paso de renormalización: promedia de a pares (el largo queda a la mitad)."""
    x = np.asarray(x)
    n = (len(x)//2)*2
    return (x[0:n:2] + x[1:n:2])/2


@dataclass
class OrbitaEscala:
    """``largos[j]``: largo de la serie tras j promedios. ``valor[k]``: U^k en cada nivel;
    ``subrogados[k]``: lo mismo para subrogados de la serie original promediados igual."""
    largos: np.ndarray
    valor: dict
    subrogados: dict

    def cociente(self, k):
        return self.valor[k]/self.subrogados[k].mean(axis=-1)

    def p(self, k):
        s = self.subrogados[k]
        return (1 + np.sum(s >= self.valor[k][:, None], axis=-1))/(s.shape[-1] + 1)


def orbita_escala(serie, niveles=4, ordenes=(2, 3), n_subrogados=19, generar=iaaft, transformar=preparar, rng=0):
    """U^k a lo largo de la órbita de renormalización, contra subrogados promediados igual.

    Los subrogados se hacen sobre la serie original (escala más fina) y se promedian
    igual, así que el control es "mismo espectro e histograma en la escala fina".
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(serie, dtype=float)
    subs = [generar(x, rng) for _ in range(n_subrogados)]
    largos, val = [], {k: [] for k in ordenes}
    sval = {k: [] for k in ordenes}
    for j in range(niveles + 1):
        largos.append(len(x))
        for k in ordenes:
            val[k].append(norma_gowers(transformar(x), k))
            sval[k].append([norma_gowers(transformar(s), k) for s in subs])
        x = promediar_pares(x)
        subs = [promediar_pares(s) for s in subs]
    return OrbitaEscala(np.array(largos), {k: np.array(v) for k, v in val.items()},
                        {k: np.array(v) for k, v in sval.items()})


# ───────────────────────────────────────────────────── la T del dominio

def comparar_dominios(serie, formas, orden=3, n_subrogados=19, generar=iaaft, transformar=preparar, rng=0):
    """U^orden de la misma serie leída en distintas geometrías, contra subrogados leídos igual.

    :param formas: lista de ``(forma, ciclico)``; p. ej. ``[((N,), False), ((365, Y), (True, False))]``.
        La serie se recorta al producto de la forma y se escribe como tabla fila por fila.
    :return: lista de ``(forma, ciclico, valor, media_subrogados, p)``.
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(serie)
    salida = []
    for forma, ciclico in formas:
        n = int(np.prod(forma))
        base = x[:n]
        dom = Dominio(forma, ciclico)
        v = norma_gowers(transformar(base).reshape(forma), orden, dom)
        s = np.array([norma_gowers(transformar(generar(base, rng)).reshape(forma), orden, dom)
                      for _ in range(n_subrogados)])
        salida.append((forma, ciclico, v, float(s.mean()), float((1 + np.sum(s >= v))/(n_subrogados + 1))))
    return salida
