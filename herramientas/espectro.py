"""El espectro de orden 2 (Algoritmo 1 del paper) y el operador dual, sobre un `Dominio`.

La matriz es la de `hofa.rgz.regularize`: se toma g = f ubicada en el grupo, se
arma g ⊗ conj(g) y cada Z-diagonal t, que es la derivada Δ_t g, se reemplaza
por K(Δ_t g). Las opciones para K:

- ``"relu"``   : K_ε del paper (resta ε al módulo de cada coeficiente de Fourier);
- ``"cutoff"`` : conserva los coeficientes con módulo >= ε y anula el resto;
- ``"dual"``   : multiplica cada coeficiente por su módulo al cuadrado. No usa
  ningún parámetro y cumple  Σ_i μ_i |<f, v_i>|^2 = ||f||_{U^3}^8  (Obs. 2.46).

Hofa cruzado (``datos2``). Con dos observaciones independientes f1 = s + n1 y
f2 = s + n2 del mismo fenómeno se usa la parte autoadjunta de f1 ⊗ conj(f2),
(f1 ⊗ conj f2 + f2 ⊗ conj f1)/2: su Z-diagonal t es
(f1(x+t)·conj f2(x) + f2(x+t)·conj f1(x))/2. El término ruido por ruido tiene
promedio cero (los ruidos no se correlacionan), en cambio en f ⊗ conj(f) aporta
la covarianza del ruido. A cambio, su fluctuación es el doble que la de
f̄ ⊗ conj(f̄) con f̄ = (f1 + f2)/2. La matriz no es positiva: con ruido puro sus
autovalores son simétricos en torno a cero.

Diferencias con hofa, todas para poder ir a tamaños grandes:

- la matriz se llena por bloques de filas, con transformadas de Fourier en
  paralelo; si los datos son reales la matriz es real (la mitad de memoria);
- si la matriz no cabe en memoria se guarda en disco y se lee por bloques;
- los autovalores mayores se calculan con un método de Krylov por bloques: la
  matriz se multiplica por ~40 vectores a la vez y se recorre sólo ``pasadas``
  veces (en vez de cientos, como ARPACK).

Con los mismos parámetros, los autovalores coinciden con los de hofa (ver
verificar.py). La normalización es la del paper: autovalores divididos por |Z| y
autovectores con E_x |v(x)|^2 = 1.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import _grupo
from .dominio import Dominio
from .normas import u_pow_indicador
from ._grupo import (desplazados, desplazar_cada, fftn, ifftn, limite_memoria, lotes_de_t,
                     procesos_seguros, restar_planos, tam_lote)


def _pesos(c, peso, eps):
    a = np.abs(c)
    if peso == "relu":
        return np.maximum(a - eps, 0)/np.where(a > 0, a, 1)
    if peso == "cutoff":
        return (a >= eps).astype(a.dtype)
    if peso == "dual":
        return a**2
    raise ValueError(f"peso desconocido: {peso}")


def umbrales_hofa(g, param=1.2):
    """Los ε por defecto de ``hofa.rgz.regularize(f, 2)`` (modo 'dynamic-original').

    :return: ``(ε de la capa interna, ρ de la capa final)``, con ρ = ε_final^2.
    """
    tam = g.size
    s2 = float(np.mean(np.abs(g - g.mean())**2))
    escala = np.sqrt(np.log(tam)/tam)
    return param*s2*escala, (param*np.sqrt(s2)*escala)**2


def tipo_matriz(g, precision):
    """Tipo de número de la matriz: real si los datos son reales, simple o doble precisión."""
    real = not np.any(np.imag(g))
    if real:
        return np.float32 if precision == "simple" else np.float64
    return np.complex64 if precision == "simple" else np.complex128


def _llenar_filas(g, r0, r1, peso, eps, param, tipo, elementos_max, g2=None):
    """Filas ``[r0, r1)`` (índices planos) de la matriz K(g ⊗ conj g), o de la cruzada si se da ``g2``.

    La entrada (y, x) con y = x + t es K(Δ_t g)(x). Para llenar unas filas hacen
    falta todas las diagonales, así que cada llamada recorre los |Z| desplazamientos.
    """
    tam, forma = g.size, g.shape
    ejes = tuple(range(1, g.ndim + 1))
    simple = np.dtype(tipo) in (np.dtype(np.float32), np.dtype(np.complex64))
    escala = np.sqrt(np.log(tam)/tam)
    R = r1 - r0
    bloque = np.empty((R, tam), dtype=tipo)
    coords = np.array(np.unravel_index(np.arange(r0, r1), forma))
    filas = np.arange(R)[None, :]
    for ts in lotes_de_t(forma, tam_lote(tam, elementos_max)):
        if g2 is None:
            D = desplazados(g, ts)*np.conj(g)[None]
        else:                                                      # parte autoadjunta de g ⊗ conj(g2)
            D = (desplazados(g, ts)*np.conj(g2)[None] + desplazados(g2, ts)*np.conj(g)[None])/2
        if simple:
            D = D.astype(np.complex64)
        C = fftn(D, ejes)
        if isinstance(eps, str):
            s = np.sqrt(np.mean(np.abs(D - D.mean(axis=ejes, keepdims=True))**2, axis=ejes, keepdims=True))
            e = np.maximum(param*s*escala, 1e-12)
        else:
            e = eps
        Kd = ifftn(C*_pesos(C, peso, e), ejes).reshape(len(ts), tam)
        x = restar_planos(coords, ts, forma)                       # índice plano de y - t
        vals = np.take_along_axis(Kd, x, axis=1)
        bloque[filas, x] = vals.real if np.dtype(tipo).kind == "f" else vals
    return bloque


def matriz_orden2(g, peso="relu", eps=None, param=1.2, precision="doble", en_disco=None,
                  ram_bloque=5e9, elementos_max=2**22, g2=None):
    """La matriz K(g ⊗ conj g): la Z-diagonal t es K(Δ_t g).

    :param eps: número (fijo para todas las diagonales), ``None`` (el de hofa) o
        ``"por_diagonal"`` (ε_t = param·σ_t·sqrt(log|Z|/|Z|), con σ_t la desviación
        de cada diagonal; equivale al modo 'dynamic-strict' de hofa y toma en cuenta
        que con relleno las diagonales tienen soporte distinto).
    :param precision: ``"doble"`` o ``"simple"`` (la mitad de memoria).
    :param en_disco: ruta de un archivo ``.npy``; si se da, la matriz se escribe ahí
        por bloques de ~``ram_bloque`` bytes y se devuelve abierta desde el disco.
        Cada bloque recalcula todas las diagonales, así que el armado cuesta
        (tamaño de la matriz / ram_bloque) recorridos completos.
    :param g2: segunda observación (misma forma que ``g``) para la matriz cruzada.
    """
    g = np.asarray(g, dtype=complex)
    tam = g.size
    if eps is None:
        eps = umbrales_hofa(g, param)[0]
    if g2 is not None:
        g2 = np.asarray(g2, dtype=complex)
    tipo = tipo_matriz(g if g2 is None else np.concatenate([g.ravel(), g2.ravel()]), precision)
    if en_disco is None:
        return _llenar_filas(g, 0, tam, peso, eps, param, tipo, elementos_max, g2)
    M = np.lib.format.open_memmap(en_disco, mode="w+", dtype=tipo, shape=(tam, tam))
    inicio_datos = M.offset                            # sólo para crear el archivo .npy con su encabezado
    del M
    bytes_fila = tam*np.dtype(tipo).itemsize
    R = max(1, int(ram_bloque // bytes_fila))
    with open(en_disco, "r+b") as fh:                  # escritura secuencial, sin mapear el archivo en memoria
        for r0 in range(0, tam, R):
            r1 = min(tam, r0 + R)
            fh.seek(inicio_datos + r0*bytes_fila)
            _llenar_filas(g, r0, r1, peso, eps, param, tipo, elementos_max, g2).tofile(fh)
    return np.load(en_disco, mmap_mode="r")


def _multiplicar(M, Q, ram_bloque=2e9):
    """M @ Q en la precisión de M; si M está en disco, se lee por bloques de filas."""
    real = M.dtype.kind == "f"

    def mul(A, X):
        if real and np.iscomplexobj(X):
            return A @ X.real.astype(A.dtype) + 1j*(A @ X.imag.astype(A.dtype))
        return A @ X.astype(A.dtype)

    if not isinstance(M, np.memmap):
        return mul(M, Q).astype(Q.dtype)
    # En disco: lecturas secuenciales grandes al mismo buffer (leer el archivo
    # mapeado en memoria, página por página, es varias veces más lento).
    n_filas, n_col = M.shape
    R = max(1, int(ram_bloque // (n_col*M.dtype.itemsize)))
    buf = np.empty((min(R, n_filas), n_col), dtype=M.dtype)
    out = np.empty((n_filas, Q.shape[1]), dtype=Q.dtype)
    with open(M.filename, "rb", buffering=0) as fh:
        fh.seek(M.offset)
        for r0 in range(0, n_filas, R):
            b = buf[:min(R, n_filas - r0)]
            mv, leido = memoryview(b).cast("B"), 0
            while leido < len(mv):                     # una lectura puede devolver menos bytes de los pedidos
                n = fh.readinto(mv[leido:leido + 2**30])
                if not n:
                    raise IOError(f"el archivo {M.filename} terminó antes de lo esperado")
                leido += n
            out[r0:r0 + len(b)] = mul(b, Q)
    return out


def krylov_bloques(M, m, pasadas=10, ancho=None, rng=0):
    """Los ``m`` autovalores mayores (y autovectores) de la matriz autoadjunta M, sin normalizar.

    Arma el espacio generado por Q, MQ, M²Q, ... con un bloque Q de ``ancho``
    vectores al azar, y dentro de ese espacio resuelve el problema chico. Cada
    pasada multiplica M por un bloque completo, así que M se lee ``pasadas`` veces.

    :return: ``(autovalores, autovectores, residuos)``; el residuo relativo
        ||Mv - λv|| / |λ| dice qué tan convergido está cada par (sale gratis).
    """
    n = M.shape[0]
    real = M.dtype.kind == "f"
    b = ancho or m + max(10, m//2)
    rng = np.random.default_rng(rng)
    Q = rng.normal(size=(n, b)) if real else rng.normal(size=(n, b)) + 1j*rng.normal(size=(n, b))
    Q = np.linalg.qr(Q)[0]
    Qs, MQs = [], []
    for i in range(pasadas):
        Qs.append(Q)
        Y = _multiplicar(M, Q)
        MQs.append(Y)
        if i < pasadas - 1:
            Z = Y.copy()
            for _ in range(2):                       # Gram-Schmidt por bloques, dos veces
                for Qj in Qs:
                    Z -= Qj @ (Qj.conj().T @ Z)
            Q = np.linalg.qr(Z)[0]
    Qt, MQt = np.hstack(Qs), np.hstack(MQs)
    H = Qt.conj().T @ MQt
    th, S = np.linalg.eigh((H + H.conj().T)/2)
    orden = np.argsort(th)[::-1][:m]
    th, S = th[orden], S[:, orden]
    V = Qt @ S
    res = np.linalg.norm(MQt @ S - V*th, axis=0)/np.maximum(np.abs(th), 1e-300)
    return th, V, res


def autodescomponer(M, m=None, completa_hasta=3000, pasadas=10):
    """Autovalores y autovectores de la parte autoadjunta de M, de mayor a menor, normalizados como en el paper.

    Si |Z| <= ``completa_hasta`` (o no se pide ``m``) se calcula todo con
    ``numpy.linalg.eigh``; si no, sólo los ``m`` mayores con `krylov_bloques`.

    :return: ``(mu, V, residuos)``; ``residuos`` es ``None`` en el cálculo completo.
    """
    tam = M.shape[0]
    if m is None or tam <= completa_hasta:
        A = np.asarray(M)
        mu, V = np.linalg.eigh((A + A.conj().T)/2)
        mu, V, res = mu[::-1], V[:, ::-1], None
        if m is not None:
            mu, V = mu[:m], V[:, :m]
    else:
        mu, V, res = krylov_bloques(M, m, pasadas)
    return np.real(mu)/tam, V*np.sqrt(tam), res


@dataclass
class Espectro:
    """Resultado de un espectro de orden superior sobre un dominio.

    ``mu``: autovalores de mayor a menor. ``V``: autovectores, forma ``(*grupo, m)``.
    ``f``: la función ya ubicada en el grupo. ``orden``: 2 (estructura cuadrática)
    o 3 (cúbica). ``rho``: umbral sugerido para la parte estructurada (``nan`` en
    el operador dual, que no trae umbral). ``residuos``: convergencia de cada par
    cuando se calcularon sólo los mayores (``None`` si se calcularon todos).
    """
    mu: np.ndarray
    V: np.ndarray
    f: np.ndarray
    dominio: Dominio
    orden: int
    peso: str
    rho: float
    residuos: np.ndarray = field(default=None)

    def proyecciones(self):
        """Los coeficientes <f, v_i> = E_x f(x) conj(v_i(x))."""
        ejes = tuple(range(self.f.ndim))
        return np.mean(self.f[..., None]*np.conj(self.V), axis=ejes)

    def parte_estructurada(self, rho=None):
        """Σ_{μ_i >= ρ} <f, v_i> v_i, leída sólo sobre los datos."""
        rho = self.rho if rho is None else rho
        sel = self.mu >= rho
        reg = np.sum(self.proyecciones()[sel]*self.V[..., sel], axis=-1)
        return self.dominio.restringir(reg)

    def derrames(self):
        """Por autovector, la fracción de su energía que cae en la zona de ceros."""
        return self.dominio.derrame(self.V)

    def aportes_gowers(self):
        """Sólo para el operador dual: lo que aporta cada autovector a ||f||_{U^{orden+1}}^{2^{orden+1}}.

        Suman exactamente esa potencia de la norma (si se calcularon todos los
        autovectores), ya normalizada al dominio de los datos.
        """
        if self.peso != "dual":
            raise ValueError("los aportes a la norma sólo tienen ese significado para el operador dual")
        return self.mu*np.abs(self.proyecciones())**2/u_pow_indicador(self.dominio, self.orden + 1)


def _precision_por_defecto(tam):
    return "simple" if tam > 8192 else "doble"


def espectro_orden2(datos, dominio=None, peso="relu", eps=None, param=1.2, m=None, precision=None,
                    en_disco=None, memoria_max=None, pasadas=10, datos2=None):
    """Espectro de orden 2 de los datos ubicados en ``dominio`` (por defecto, ejes rectos con relleno).

    Con ``peso="relu"`` y los valores por defecto reproduce los autovalores de
    ``hofa.rgz.regularize(f, 2)``. Con ``peso="dual"`` no hay ningún parámetro.

    Si la matriz pesa más que ``memoria_max`` bytes hay que dar ``en_disco`` (una
    ruta ``.npy``); el archivo puede borrarse después. Por defecto ``memoria_max``
    es el 60 % de la memoria disponible en el momento de la llamada.

    Con ``datos2`` (otra observación del mismo fenómeno, ya alineada) se usa la matriz
    cruzada (ver el comienzo del módulo; conviene ``eps="por_diagonal"``) y lo que se
    proyecta sobre los autovectores es el promedio (datos + datos2)/2.
    """
    datos = np.asarray(datos)
    dom = dominio if dominio is not None else Dominio.para(datos)
    g = dom.embeber(datos)
    g2 = None if datos2 is None else dom.embeber(np.asarray(datos2))
    precision = precision or _precision_por_defecto(g.size)
    peso_bytes = g.size**2*np.dtype(tipo_matriz(g, precision)).itemsize
    memoria_max = limite_memoria() if memoria_max is None else memoria_max
    if peso_bytes > memoria_max and en_disco is None:
        raise ValueError(f"la matriz pesa {peso_bytes/1e9:.1f} GB (> memoria_max = {memoria_max/1e9:.1f} GB): "
                         "pase en_disco='ruta/archivo.npy' para guardarla en disco")
    eps_int, rho = umbrales_hofa(g, param)
    M = matriz_orden2(g, peso=peso, eps=eps_int if eps is None else eps, param=param,
                      precision=precision, en_disco=en_disco, g2=g2)
    mu, V, res = autodescomponer(M, m, pasadas=pasadas)
    del M
    f = g if g2 is None else (g + g2)/2
    return Espectro(mu, V.reshape(*dom.grupo, -1), f, dom, 2, peso,
                    float("nan") if peso == "dual" else rho, res)


# ───────────────────────────────────────────── operador dual de orden 3

def dual_u3(h, elementos_max=2**22):
    """Función dual de U^3:  [h](y) = E_s [Δ_s h]_{U^2}(y - s) · h(y - s),  con [u]_{U^2} = Σ |û|^2 û χ.

    Es lo que calcula la capa interna de hofa con ``cdf.u2_dual``, pero sin
    armar ni diagonalizar ninguna matriz.
    """
    h = np.asarray(h, dtype=complex)
    ejes = tuple(range(1, h.ndim + 1))
    out = np.zeros_like(h)
    for ts in lotes_de_t(h.shape, tam_lote(h.size, elementos_max)):
        D = desplazados(h, ts)*np.conj(h)[None]
        C = fftn(D, ejes)
        A = ifftn(np.abs(C)**2*C, ejes)
        out += desplazar_cada(A*h[None], -ts).sum(axis=0)
    return out/h.size


def _iniciar_trabajador():
    _grupo.NUCLEOS = 1                          # cada proceso usa un núcleo; el paralelismo es entre procesos


def _tarea_dual3(args):
    g, ts = args
    return np.stack([dual_u3(desplazados(g, t[None])[0]*np.conj(g)) for t in ts])


def matriz_dual_orden3(g, precision="doble", procesos=None, elementos_max=2**22):
    """La matriz del operador dual de U^4: la Z-diagonal t es la función dual de U^3 de Δ_t g.

    Cuesta |Z|^3 log|Z| (hofa con ``u2_dual`` cuesta |Z|^4 porque diagonaliza una
    matriz por cada diagonal). Las diagonales son independientes y se reparten
    entre ``procesos`` procesos (por defecto, todos los núcleos).
    Cumple Σ_i μ_i |<g, v_i>|^2 = ||g||_{U^4}^16.
    """
    g = np.asarray(g, dtype=complex)
    tam, forma = g.size, g.shape
    tipo = tipo_matriz(g, precision)
    peso_bytes = tam**2*np.dtype(tipo).itemsize
    if peso_bytes > limite_memoria():
        raise ValueError(f"la matriz de orden 3 pesaría {peso_bytes/1e9:.1f} GB y hay "
                         f"{limite_memoria(1.0)/1e9:.1f} GB disponibles: use un N menor o precision='simple'")
    M = np.empty((tam, tam), dtype=tipo)
    plano = np.arange(tam).reshape(forma)
    todos = np.stack(np.unravel_index(np.arange(tam), forma), axis=1)
    procesos = procesos or procesos_seguros()
    if multiprocessing.parent_process() is not None:      # ya estamos dentro de un trabajador
        procesos = 1
    trozos = np.array_split(todos, max(1, min(tam, 4*procesos)))

    def colocar(ts, diags):
        filas = desplazados(plano, ts).reshape(len(ts), tam)       # índice plano de x + t
        diags = diags.reshape(len(ts), tam)
        M[filas, np.arange(tam)[None, :]] = diags.real if np.dtype(tipo).kind == "f" else diags

    if procesos == 1:
        for ts in trozos:
            colocar(ts, _tarea_dual3((g, ts)))
    else:
        with ProcessPoolExecutor(procesos, initializer=_iniciar_trabajador) as ex:
            for ts, diags in zip(trozos, ex.map(_tarea_dual3, [(g, ts) for ts in trozos])):
                colocar(ts, diags)
    return M


def espectro_dual_orden3(datos, dominio=None, m=None, precision=None, procesos=None, pasadas=10):
    """Espectro del operador dual de orden 3 (sin parámetros): estructura cúbica."""
    datos = np.asarray(datos)
    dom = dominio if dominio is not None else Dominio.para(datos)
    g = dom.embeber(datos)
    precision = precision or _precision_por_defecto(g.size)
    M = matriz_dual_orden3(g, precision=precision, procesos=procesos)
    mu, V, res = autodescomponer(M, m, pasadas=pasadas)
    del M
    return Espectro(mu, V.reshape(*dom.grupo, -1), g, dom, 3, "dual", float("nan"), res)
