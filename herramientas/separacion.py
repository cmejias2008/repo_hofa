"""Separar la parte estructurada de orden 2 en piezas (reemplazo de `hofa.char.spechoft`).

Por qué hace falta: con datos reales, un mismo componente no periódico (un chirp
cuya frecuencia no cae exacta en la grilla de Fourier) no aparece como un solo
autovalor. Aparece como un autovalor principal más "ecos": autovectores que son
el mismo componente multiplicado por una envolvente lenta. `spechoft` cuenta esos
ecos como piezas aparte o no logra separarlas.

El criterio de "eco": u y w son la misma pieza con distinta envolvente si su
producto u·conj(w) varía lentamente, es decir, si concentra su energía en las
frecuencias más bajas (calibrado: con las 16 más bajas, la misma pieza da >= 0.68
y piezas distintas <= 0.11 para N >= 1024).

El procedimiento (`separar`):

1. Espectro de orden 2 de f; subespacio S de los autovectores con autovalor sobre un umbral.
2. Desempate (idea del Algoritmo 2 del paper): si dos piezas tienen casi la misma
   energía, sus autovectores salen mezclados. Se toma h = combinación al azar de
   la base de S y se diagonaliza el operador de h restringido a S. La nueva base
   genera el mismo S (no se pierde energía) pero ordenada por pieza.
3. Extracción por semillas: la dirección más fuerte es la semilla; se extrae de S
   todo lo que es "semilla × envolvente lenta" (un problema de autovalores chico).
   Como un autovector se concentra en el centro de la ventana, la semilla se
   reemplaza luego por la pieza tal como aparece en f y se repite hasta estabilizar.
   Esa es una pieza; se la quita de S y se sigue con la siguiente semilla.
4. Cada pieza es la proyección de f sobre su subespacio. Las de muy poca energía
   (direcciones de ruido que quedaron sobre el umbral) van a un resto.

Prueba (verificar.py y 10 realizaciones de ruido por caso, N = 1024): un chirp,
dos chirps de energías distintas, dos de igual energía y ruido puro salen bien
en 40 de 40 corridas; `spechoft` parte un chirp en dos o pierde una de dos piezas iguales.
"""
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from .dominio import Dominio
from .espectro import Espectro, espectro_orden2, matriz_orden2, _multiplicar
from ._grupo import limite_memoria
from .normas import norma_gowers
from .subrogados import iaaft


@dataclass
class Pieza:
    """Una pieza de orden 2: ``senal`` leída sobre los datos, ``energia`` como fracción de la de f,
    ``dimension`` del subespacio que la forma (la dirección principal más sus ecos) y ``base``
    de ese subespacio (en el grupo, con E|v|^2 = 1)."""
    senal: np.ndarray
    energia: float
    dimension: int
    base: np.ndarray
    u3_relativa: float = float("nan")


@dataclass
class Separacion:
    """Resultado de `separar`. ``captura``: fracción de la energía de la parte estructurada de f
    (proyección sobre los autovectores significativos) que quedó en las piezas; el resto
    (direcciones de muy poca energía, típicamente ruido sobre el umbral) queda en ``resto``."""
    piezas: list
    espectro: Espectro
    umbral: float
    captura: float
    resto: np.ndarray

    def reconstruccion(self):
        if not self.piezas:
            return np.zeros(self.espectro.dominio.forma, dtype=complex)
        return sum(p.senal for p in self.piezas)

    def residuo(self):
        return self.espectro.dominio.restringir(self.espectro.f) - self.reconstruccion()

    def componentes_reales(self, umbral=0.8):
        """Para datos reales: junta las piezas que son conjugadas entre sí (e(q) y e(-q)).

        Devuelve una lista de ``(senal_real, indices_de_piezas)``.
        """
        libres = list(range(len(self.piezas)))
        out = []
        while libres:
            i = libres.pop(0)
            si = self.piezas[i].senal
            mejor, j_mejor = 0.0, None
            for j in libres:
                sj = self.piezas[j].senal
                c = abs(np.vdot(np.conj(sj).ravel(), si.ravel()))/np.sqrt(np.vdot(si, si).real*np.vdot(sj, sj).real)
                if c > mejor:
                    mejor, j_mejor = c, j
            if j_mejor is not None and mejor >= umbral:
                libres.remove(j_mejor)
                out.append((np.real(si + self.piezas[j_mejor].senal), [i, j_mejor]))
            else:
                out.append((np.real(si), [i]))
        return out


def puntaje_eco(v, w, K=16):
    """Fracción de la energía de v·conj(w) en las frecuencias |k| <= K (en cada eje). Entre 0 y 1."""
    p = v*np.conj(w)
    P = np.abs(np.fft.fftn(p))**2
    mascara = np.ones(p.shape, dtype=bool)
    for eje, n in enumerate(p.shape):
        k = np.minimum(np.arange(n), n - np.arange(n))
        forma = [1]*p.ndim
        forma[eje] = n
        mascara &= (k <= K).reshape(forma)
    total = P.sum()
    return float(P[mascara].sum()/total) if total > 0 else 0.0


def umbral_por_subrogados(datos, dominio=None, generar=iaaft, n=19, rng=0, **kw_espectro):
    """El mayor autovalor de orden 2 que aparece en ``n`` subrogados de los datos.

    Un autovalor de la serie real por encima de todos los de los subrogados no se
    explica por lo que el subrogado conserva (por defecto, espectro e histograma).
    Con n = 19 eso es una prueba al 5 %; con n = 99, al 1 %. Cuesta n espectros.

    :return: ``(umbral, autovalores_mayores_de_cada_subrogado)``.
    """
    rng = np.random.default_rng(rng)
    datos = np.asarray(datos)
    kw = dict(kw_espectro)
    kw.setdefault("m", 5)
    tops = np.array([espectro_orden2(generar(datos, rng), dominio, **kw).mu[0] for _ in range(n)])
    return float(tops.max()), tops


def _ortonormal(A, tol=1e-6):
    """Base ortonormal (columnas) del espacio generado por las columnas de A, descartando direcciones casi nulas."""
    if A.shape[1] == 0:
        return A
    U, sv, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, sv > tol*max(1.0, sv[0])]


def _parte_coherente(R, d, dom, K, tau):
    """Dentro del subespacio de columnas ortonormales R (tam x r), la parte formada por "d × envolvente lenta".

    Se maximiza, sobre u en el subespacio, la fracción de energía de baja frecuencia
    (|k| <= K en cada eje, sobre los datos) de u·conj(d). Es un problema de
    autovalores generalizado r x r; se devuelven los coeficientes (r x q) de las
    direcciones con fracción >= tau.
    """
    forma = dom.forma
    W = dom.restringir(R.reshape(*dom.grupo, -1))
    Z = W*np.conj(dom.restringir(d.reshape(dom.grupo)))[..., None]
    F = np.fft.fftn(Z, axes=tuple(range(len(forma))))
    mascara = np.ones(forma, dtype=bool)
    for eje, n in enumerate(forma):
        k = np.minimum(np.arange(n), n - np.arange(n))
        f = [1]*len(forma)
        f[eje] = n
        mascara &= (k <= K).reshape(f)
    L = F[mascara]                                     # (frecuencias bajas, r)
    Zp = Z.reshape(-1, Z.shape[-1])
    G = L.conj().T @ L
    H = (Zp.conj().T @ Zp)*Zp.shape[0]                 # Parseval: energía total del producto
    H += 1e-12*np.trace(H).real/len(H)*np.eye(len(H))
    w, U = sla.eigh((G + G.conj().T)/2, (H + H.conj().T)/2)
    return U[:, w >= tau], w


def separar(datos, dominio=None, peso="relu", eps=None, param=1.2, umbral="hofa", m=40,
            desempatar=True, rng=0, K=16, coherencia=0.5, energia_minima=0.02, medir_u3=False,
            **kw_espectro):
    """Separa la parte estructurada de orden 2 de los datos en piezas, juntando cada pieza con sus ecos.

    Procedimiento: (1) espectro de orden 2 y subespacio de los autovectores sobre
    el umbral; (2) si ``desempatar``, se rota la base con la combinación al azar
    (idea del Algoritmo 2) para ordenar las direcciones por pieza; (3) se toma como
    semilla la dirección más fuerte y se extrae del subespacio todo lo que es
    "semilla × envolvente lenta" (fracción de baja frecuencia >= ``coherencia``);
    eso es una pieza, se la quita del subespacio y se repite; (4) las piezas con
    menos de ``energia_minima`` de la energía de f van a un resto.

    :param umbral: ``"hofa"`` (el ρ heurístico de la librería) o un número
        (p. ej. el de `umbral_por_subrogados`).
    :param m: cuántos autovalores calcular como máximo.
    :param medir_u3: calcular ||pieza||_{U^3}/||pieza||_{L^2} de cada pieza (cerca de 1 para
        una fase cuadrática con envolvente suave; cerca del piso del azar si no es estructura).
    """
    datos = np.asarray(datos)
    dom = dominio if dominio is not None else Dominio.para(datos)
    E = espectro_orden2(datos, dom, peso=peso, eps=eps, param=param, m=m, **kw_espectro)
    thr = E.rho if umbral == "hofa" else float(umbral)
    sig = np.nonzero(E.mu >= thr)[0]
    if len(sig) == 0:
        return Separacion([], E, thr, 0.0, np.zeros(dom.forma, dtype=complex))
    tam = dom.tamano
    f = E.f.reshape(-1)
    energia_f = float(np.mean(np.abs(datos)**2))
    base = E.V[..., sig]
    if desempatar and len(sig) > 1:
        base = _desempatar(base, dom, peso, eps, param, rng, kw_espectro)
    candidatos = base.reshape(tam, -1)/np.sqrt(tam)    # ortonormales en el producto interno usual
    R = _ortonormal(candidatos)
    estructurada = float(np.mean(np.abs(dom.restringir((R @ (R.conj().T @ f)).reshape(dom.grupo)))**2))
    bases = []
    while R.shape[1] > 0:
        proy = np.linalg.norm(R.conj().T @ candidatos, axis=0)
        j = int(np.argmax(proy >= 0.5)) if np.any(proy >= 0.5) else int(np.argmax(proy))
        d = R @ (R.conj().T @ candidatos[:, j])
        P = d[:, None]/np.linalg.norm(d)
        for _ in range(4):
            # La semilla inicial (un autovector) suele concentrarse en el centro de la
            # ventana y deja fuera ecos que viven cerca de los bordes. Por eso, tras la
            # primera extracción, la semilla pasa a ser la pieza tal como aparece en f
            # (su proyección), que cubre toda la ventana, y se repite hasta estabilizar.
            U, _ = _parte_coherente(R, d/np.linalg.norm(d), dom, K, coherencia)
            nueva = _ortonormal(R @ U) if U.shape[1] else P
            estable = nueva.shape[1] == P.shape[1] and np.allclose(
                np.linalg.svd(P.conj().T @ nueva, compute_uv=False), 1, atol=1e-6)
            P = nueva
            proyeccion = P @ (P.conj().T @ f)
            if estable or np.linalg.norm(proyeccion) < 1e-12:
                break
            d = proyeccion
        bases.append(P)
        R = _ortonormal(R - P @ (P.conj().T @ R))
    piezas, resto = [], np.zeros(dom.forma, dtype=complex)
    for P in bases:
        s = dom.restringir((P @ (P.conj().T @ f)).reshape(dom.grupo))
        e = float(np.mean(np.abs(s)**2))/energia_f
        if e < energia_minima:
            resto = resto + s
            continue
        p = Pieza(s, e, P.shape[1], (P*np.sqrt(tam)).reshape(*dom.grupo, -1))
        if medir_u3:
            p.u3_relativa = norma_gowers(s, 3, dom)/np.sqrt(np.mean(np.abs(s)**2))
        piezas.append(p)
    piezas.sort(key=lambda p: -p.energia)
    captura = sum(p.energia for p in piezas)*energia_f/estructurada if estructurada > 0 else 0.0
    return Separacion(piezas, E, thr, float(captura), resto)


def _desempatar(V, dom, peso, eps, param, rng, kw_espectro):
    """Rota la base V (autovectores significativos, en el grupo) para separar piezas de energía parecida.

    h = combinación al azar de las columnas de V. Se arma la matriz de orden 2 de h
    y se la diagonaliza restringida al subespacio generado por V (Rayleigh–Ritz):
    la nueva base genera exactamente el mismo subespacio, así que no se pierde
    energía; sólo cambia el orden de las direcciones (la primera es la más fuerte de h).

    h es compleja aunque los datos sean reales (así se separan e(q) de e(-q)), de
    modo que su matriz pesa el doble que la de datos reales: se controla la memoria.
    """
    forma, s = V.shape[:-1], V.shape[-1]
    tam = int(np.prod(forma))
    g = np.random.default_rng(rng)
    c = g.normal(size=s) + 1j*g.normal(size=s)
    c /= np.linalg.norm(c)
    Vp = V.reshape(tam, s)
    gh = dom.embeber(dom.restringir(V @ c))
    precision = kw_espectro.get("precision") or ("simple" if tam > 8192 else "doble")
    peso_bytes = tam**2*(8 if precision == "simple" else 16)
    memoria_max = kw_espectro.get("memoria_max") or limite_memoria()
    if peso_bytes > memoria_max and kw_espectro.get("en_disco") is None:
        raise ValueError(f"la matriz del desempate (compleja) pesa {peso_bytes/1e9:.1f} GB "
                         f"(> memoria_max = {memoria_max/1e9:.1f} GB): pase en_disco='ruta/archivo.npy'")
    Mh = matriz_orden2(gh, peso=peso, eps=eps if isinstance(eps, str) else None, param=param,
                       precision=precision, en_disco=kw_espectro.get("en_disco"))
    A = Vp.conj().T @ _multiplicar(Mh, Vp.astype(complex))/tam**2
    del Mh
    th, Rot = np.linalg.eigh((A + A.conj().T)/2)
    orden = np.argsort(th)[::-1]
    return (Vp @ Rot[:, orden]).reshape(*forma, s)
