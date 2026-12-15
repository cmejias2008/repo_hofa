"""¿Cuánto hay que modificar una serie para que aparezca estructura?

Cada familia de modificaciones queda definida por los movimientos permitidos y su
costo. La órbita aplica en cada paso los movimientos que más estructura agregan y
se detiene cuando ninguno la aumenta: ese es su atractor. Lo que se lee es la curva
costo–estructura, comparada con la de los subrogados: si la serie real gana
estructura gastando menos que sus subrogados, la estructura estaba "casi ahí".

Para elegir los movimientos no se prueban todos: la función dual de Gowers es el
gradiente de la norma, así que dice en qué posiciones y en qué dirección cambiar
los datos para que la estructura suba más rápido (a primer orden, el cambio en la
estructura al mover el dato y de f_y a v es Re(conj(v - f_y)·D(f)_y)).

Movimientos (`camino_modificacion(..., movimiento=...)`):

- ``"permutar"``: intercambiar dos datos cualesquiera (conserva los valores).
  Costo: fracción de posiciones cuyo dato ya no es el original.
- ``"vecinos"``: intercambiar sólo datos contiguos (un "temblor" temporal).
  Costo: desplazamiento medio de cada dato respecto de su lugar original.
- ``"letras"``: cambiar el valor de una posición por otro del alfabeto (para ADN
  codificado en {1, i, -1, -i}: una mutación). Costo: fracción de posiciones cambiadas.
- ``"borrar"``: poner datos en cero. Costo: fracción borrada. Aquí la estructura se
  mide relativa a la amplitud, S(f)/S(|f|) (entre -1 y 1): borrar al azar o borrar
  los datos pequeños no la cambia. Los datos que quedan muestran dónde vive la estructura.

La estructura se mide sin cubos degenerados: ``estructura2`` es la de orden 2 (la
que mide U^3) y ``estructura1`` la de orden 1 (U^2, ritmos), ambas divididas por la
de una serie constante del mismo largo y la misma energía (así no dependen de la
escala de los datos: son ‖f‖_U^8/‖f‖_2^8 y ‖f‖_U^4/‖f‖_2^4 relativas al intervalo). Si sube la de orden 2 pero no la de orden
1, lo que aparece no es un ritmo sino estructura de orden 2.
"""
from dataclasses import dataclass

import numpy as np

from .dominio import Dominio
from .orbitas import _ejecutor, funcion_dual


@dataclass
class Camino:
    """Un camino de modificaciones: ``costo``, ``estructura2`` y ``estructura1`` en cada paso
    (el paso 0 es la serie original); ``final`` es la serie modificada al terminar;
    ``origen`` (sólo para permutaciones) dice de qué posición original vino cada dato."""
    movimiento: str
    costo: np.ndarray
    estructura2: np.ndarray
    estructura1: np.ndarray
    final: np.ndarray
    origen: np.ndarray = None

    def en_presupuesto(self, c, cual="estructura2"):
        """La estructura alcanzada gastando a lo más ``c`` (interpolando entre pasos)."""
        y = getattr(self, cual)
        if c >= self.costo[-1]:
            return float(y[-1])
        return float(np.interp(c, self.costo, y))


def _medir(dom, f, ex, ref2, ref1, relativa):
    """Estructura de orden 2 y 1 de ``f`` y el vector de ganancia que guía el próximo paso.

    Con ``relativa`` (para "borrar") la estructura se divide por la de |f|:
    S(f)/S(|f|), que está entre -1 y 1 (el promedio de productos sobre cubos no
    supera al de sus módulos). Vale 1 para una fase pura con cualquier amplitud, así
    que no premia borrar los datos pequeños: sólo sube si se borra lo que desordena.
    """
    g = dom.embeber(f)
    D = funcion_dual(g, 2, ex)
    s2 = float(np.real(np.vdot(g, D)))
    s1 = float(np.real(np.vdot(g, funcion_dual(g, 1))))
    if not relativa:
        return s2/ref2, s1/ref1, dom.restringir(D).ravel()
    a = np.abs(g)
    DA = funcion_dual(a, 2, ex)
    a2 = float(np.real(np.vdot(a, DA)))
    a1 = float(np.real(np.vdot(a, funcion_dual(a, 1))))
    # Ganancia (a primer orden, salvo un factor positivo) de borrar y en el cociente S(f)/S(|f|).
    fy = f.ravel()
    gan = -np.real(np.conj(fy)*dom.restringir(D).ravel())*a2 + s2*np.abs(fy)*np.real(dom.restringir(DA).ravel())
    return s2/a2, s1/a1, gan


def camino_modificacion(datos, movimiento="permutar", dominio=None, paso=0.01, costo_max=0.5,
                        pasos_max=400, alfabeto=None, procesos=None, intentos=8):
    """Aplica los movimientos que más estructura de orden 2 agregan, de a ``paso`` (fracción de N) por vez.

    Si un paso hace bajar la estructura (la aproximación de primer orden falló porque
    los movimientos interfieren), se deshace y se reintenta con la mitad de movimientos;
    si ya era uno solo, se prueba el siguiente candidato, hasta ``intentos`` veces. Tras
    cada paso que funciona, el paso vuelve a crecer. Termina al gastar ``costo_max``,
    cuando ningún movimiento ayuda, o tras ``pasos_max``.

    :param datos: la serie ya preparada (reales para "permutar"/"vecinos"/"borrar";
        valores del alfabeto para "letras").
    :param alfabeto: valores permitidos para "letras" (por defecto 1, i, -1, -i).
    """
    if movimiento not in ("permutar", "vecinos", "letras", "borrar"):
        raise ValueError(f"movimiento desconocido: {movimiento}")
    f = np.asarray(datos).astype(complex).copy()
    dom = dominio if dominio is not None else Dominio.para(f)
    forma, n = f.shape, f.size
    f = f.ravel()
    origen = np.arange(n)
    cambiadas = np.zeros(n, dtype=bool)
    alfabeto = np.array([1, 1j, -1, -1j] if alfabeto is None else alfabeto, dtype=complex)
    relativa = movimiento == "borrar"
    ex = _ejecutor(2, dom.tamano, procesos)
    try:
        ind = dom.indicador()
        # Normalización: la de una serie constante con la misma energía que ésta. Permutar,
        # mover y mutar letras no cambian la energía, así que la escala queda fija en el camino.
        energia = float(np.mean(np.abs(f)**2))
        ref2 = float(np.real(np.vdot(ind, funcion_dual(ind, 2, ex))))*energia**4
        ref1 = float(np.real(np.vdot(ind, funcion_dual(ind, 1))))*energia**2
        medir = lambda: _medir(dom, f.reshape(forma), ex, ref2, ref1, relativa)
        e2_act, e1_act, gan = medir()
        costo, e2, e1 = [0.0], [e2_act], [e1_act]
        k0 = k = max(1, int(round(paso*n)))
        saltar = 0
        for _ in range(pasos_max):
            if costo[-1] >= costo_max:
                break
            previo = (f.copy(), origen.copy(), cambiadas.copy())
            if not _aplicar(movimiento, f, gan, origen, cambiadas, alfabeto, k, saltar):
                break
            nuevo = medir()
            if nuevo[0] < e2_act:
                # Empeoró: se deshace. Primero se achica el paso; si ya era un solo movimiento,
                # se prueba el siguiente candidato (hasta ``intentos``) antes de rendirse.
                f[:], origen[:], cambiadas[:] = previo
                if k > 1:
                    k //= 2
                else:
                    saltar += 1
                    if saltar >= intentos:
                        break
                continue
            saltar, k = 0, min(2*k, k0)                   # funcionó: se vuelve a agrandar el paso
            e2_act, e1_act, gan = nuevo
            e2.append(e2_act), e1.append(e1_act)
            if movimiento == "vecinos":
                costo.append(float(np.mean(np.abs(origen - np.arange(n)))))
            elif movimiento == "permutar":
                costo.append(float(np.mean(origen != np.arange(n))))
            else:
                costo.append(float(np.mean(cambiadas)))
    finally:
        if ex is not None:
            ex.shutdown()
    return Camino(movimiento, np.array(costo), np.array(e2), np.array(e1),
                  f.reshape(forma), origen if movimiento in ("permutar", "vecinos") else None)


def _aplicar(movimiento, f, grad, origen, cambiadas, alfabeto, k, saltar=0):
    """Aplica (en el lugar) hasta k movimientos con ganancia prevista positiva, saltándose los
    ``saltar`` mejores (que ya se probaron y fallaron). Devuelve si aplicó alguno."""
    if movimiento == "permutar":
        # Ganancia de intercambiar i y j: (f_j - f_i)(g_i - g_j). Candidatos: las posiciones
        # más "fuera de lugar", las que piden un valor más alto (rango del gradiente muy sobre
        # el rango del valor) y las que piden uno más bajo. Entre ambos grupos se eligen los k
        # pares de mayor ganancia sin repetir posiciones; si ninguno gana, se agrandan los grupos.
        g, fr = np.real(grad), np.real(f)
        desajuste = np.argsort(np.argsort(g)) - np.argsort(np.argsort(fr))
        orden_d = np.argsort(desajuste)
        m = 2*k
        while True:
            m = min(m, len(f)//2)
            suben, bajan = orden_d[::-1][:m], orden_d[:m]
            G = (fr[bajan][None, :] - fr[suben][:, None])*(g[suben][:, None] - g[bajan][None, :])
            if G.max() > 0 or m == len(f)//2:
                break
            m *= 4
        v = G.ravel()
        usadas_s, usadas_b, i, j = set(), set(), [], []
        for t in np.argsort(-v):
            if v[t] <= 0 or len(i) >= saltar + k:
                break
            s, b = divmod(int(t), m)
            if s in usadas_s or b in usadas_b:            # (los dos grupos no se tocan: m <= N/2)
                continue
            usadas_s.add(s), usadas_b.add(b)
            i.append(suben[s]), j.append(bajan[b])
        i, j = np.array(i[saltar:], dtype=int), np.array(j[saltar:], dtype=int)
        if len(i) == 0:
            return False
        f[i], f[j] = f[j].copy(), f[i].copy()
        origen[i], origen[j] = origen[j].copy(), origen[i].copy()
        return True
    if movimiento == "vecinos":
        g = np.real(grad)
        ganancia = (np.real(f[1:]) - np.real(f[:-1]))*(g[:-1] - g[1:])
        orden = np.argsort(-ganancia)
        usadas, elegidos = np.zeros(len(f), dtype=bool), []
        for y in orden:
            if ganancia[y] <= 0 or len(elegidos) >= saltar + k:
                break
            if usadas[y] or usadas[y + 1]:
                continue
            usadas[y] = usadas[y + 1] = True
            elegidos.append(y)
        for y in elegidos[saltar:]:
            f[y], f[y + 1] = f[y + 1], f[y]
            origen[y], origen[y + 1] = origen[y + 1], origen[y]
        return len(elegidos) > saltar
    if movimiento == "letras":
        ganancias = np.real(np.conj(alfabeto[None, :] - f[:, None])*grad[:, None])     # (n, letras)
        mejor = np.argmax(ganancias, axis=1)
        g_mejor = ganancias[np.arange(len(f)), mejor]
        sel = np.argsort(-g_mejor)[saltar:saltar + k]
        sel = sel[g_mejor[sel] > 0]
        if len(sel) == 0:
            return False
        f[sel] = alfabeto[mejor[sel]]
        cambiadas[sel] = True
        return True
    # "borrar": ``grad`` ya es la ganancia de borrar cada posición (ver `_medir`)
    ganancia = np.where(cambiadas, -np.inf, grad)
    sel = np.argsort(-ganancia)[saltar:saltar + k]
    sel = sel[ganancia[sel] > 0]
    if len(sel) == 0:
        return False
    f[sel] = 0
    cambiadas[sel] = True
    return True


def _camino_tarea(args):
    serie, movimiento, costo_max, kw = args
    return camino_modificacion(serie, movimiento, costo_max=costo_max, **kw)


def curva_costo_estructura(datos, movimiento, generar, transformar, n_subrogados=19,
                           presupuestos=(0.02, 0.05, 0.1, 0.2), rng=0, ejecutor=None, **kw):
    """El camino de la serie y de ``n_subrogados`` subrogados, resumido en la estructura alcanzada por presupuesto.

    :param datos: la serie *cruda*: los subrogados se generan sobre ella y luego se
        transforman igual que la serie (``transformar(generar(datos, rng))``).
    :param ejecutor: un grupo de procesos (opcional) para repartir los caminos.
    :return: dict con la estructura de orden 2 y 1 de la serie y de cada subrogado al
        inicio y en cada presupuesto; la ganancia de orden 2 (llegada menos inicio) de la
        serie y la media de los subrogados; y dos valores p por presupuesto: ``p_ganancia2``
        (¿gana más que sus subrogados con el mismo gasto?) y ``p_nivel2`` (¿llega más alto?).
        En ``camino`` queda el camino completo de la serie.
    """
    rng = np.random.default_rng(rng)
    series = [transformar(datos)] + [transformar(generar(datos, rng)) for _ in range(n_subrogados)]
    tareas = [(s, movimiento, max(presupuestos), kw) for s in series]
    caminos = list(ejecutor.map(_camino_tarea, tareas) if ejecutor is not None else map(_camino_tarea, tareas))

    def resumen(c):
        return {"inicio2": float(c.estructura2[0]), "inicio1": float(c.estructura1[0]),
                "e2": [c.en_presupuesto(p) for p in presupuestos],
                "e1": [c.en_presupuesto(p, "estructura1") for p in presupuestos],
                "costo_final": float(c.costo[-1]), "pasos": len(c.costo)}
    r, s = resumen(caminos[0]), [resumen(c) for c in caminos[1:]]
    gan_r = np.array(r["e2"]) - r["inicio2"]
    gan_s = np.array([np.array(x["e2"]) - x["inicio2"] for x in s])
    niv_s = np.array([x["e2"] for x in s])
    p_gan = (1 + np.sum(gan_s >= gan_r, axis=0))/(n_subrogados + 1)
    p_niv = (1 + np.sum(niv_s >= np.array(r["e2"]), axis=0))/(n_subrogados + 1)
    return {"movimiento": movimiento, "presupuestos": list(presupuestos), "serie": r, "subrogados": s,
            "ganancia2": gan_r.tolist(), "ganancia2_subr": gan_s.mean(axis=0).tolist(),
            "p_ganancia2": p_gan.tolist(), "p_nivel2": p_niv.tolist(), "camino": caminos[0]}
