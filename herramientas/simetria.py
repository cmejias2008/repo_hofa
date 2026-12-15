"""Simetría entre hebras (segunda regla de Chargaff) a varios órdenes, usando las casillas del mapa de U^3.

Letras A=0, C=1, G=2, T=3. El complemento inverso de una secuencia es (3 - s) leída al revés.

Para un bloque circular de largo L y una letra b, con f_b = 1{s = b} - p_b (centrada con la composición DEL BLOQUE):
  orden 1:  p_b
  orden 2:  c2_b(h)        = sum_x f(x) f(x+h) / (L E_b),                          h = 1..H
  orden 4:  c4_b(h1, h2)   = sum_x f(x) f(x+h1) f(x+h2) f(x+h1+h2) / (L E_b^2),    1 <= h1 <= h2 <= H
con E_b = p_b (1 - p_b). c4 es la casilla (h1, h2) del mapa de U^3 antes de elevar al cuadrado: el patrón de 4 posiciones con huecos.

Hecho exacto: el complemento inverso de un bloque circular cambia A por T y C por G en cada medida, a la misma distancia
(leer al revés no cambia ninguna casilla). Por eso la asimetría d = (medida de A) - (medida de T), y lo mismo con C y G,
cambia de signo exacto al dar vuelta el bloque. La prueba de signos usa eso: si la orientación de los bloques fuera
intercambiable (ninguna asimetría con dirección constante a esa escala), sum_b d_b se comportaría como sum_b e_b d_b con
signos e_b al azar.
"""
import numpy as np

LETRAS = "ACGT"
PARES = ((0, 3), (1, 2))          # (A, T) y (C, G)
NOMBRE_PAR = ("A-T", "C-G")
_TABLA = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate(LETRAS):
    _TABLA[ord(_c)] = _i
    _TABLA[ord(_c.lower())] = _i


def leer_fasta(ruta):
    """Una secuencia FASTA a enteros 0..3; cualquier otra letra queda como 255."""
    with open(ruta, "rb") as fh:
        lineas = fh.read().split(b"\n")
    sec = b"".join(l.strip() for l in lineas if not l.startswith(b">"))
    return _TABLA[np.frombuffer(sec, dtype=np.uint8)]


def complemento_inverso(s):
    return (3 - np.asarray(s))[::-1].astype(np.uint8)


def celdas(H):
    """(h1, h2) de cada casilla guardada, 1 <= h1 <= h2 <= H, en el orden de las columnas de c4."""
    i, j = np.triu_indices(H)
    return i + 1, j + 1


def medidas_bloque(blk, H, ventana=0, norma="letra"):
    """Medidas de orden 1, 2 y 4 de las 4 letras en un bloque circular. None si falta alguna letra o hay letras raras.

    ventana = 0: centrar con la composición del bloque. ventana = W (impar): centrar con la composición local, promedio móvil
    centrado de W letras (circular); así los cambios de composición a escalas mayores que W no entran como orden.
    norma = "letra": dividir por E_b de cada letra; "par": dividir las dos letras de un par por el mismo (E_a + E_t)/2, para que
    una diferencia de composición entre las letras del par no fabrique asimetría. Ambas opciones conservan el cambio de signo exacto."""
    blk = np.asarray(blk)
    if np.any(blk > 3):
        return None
    L = blk.size
    p = np.bincount(blk, minlength=4)/L
    if np.any(p == 0):
        return None
    E = p*(1 - p)
    if norma == "par":
        E = np.array([(E[0] + E[3])/2, (E[1] + E[2])/2, (E[1] + E[2])/2, (E[0] + E[3])/2])
    desp = (np.arange(L)[None, :] + np.arange(1, H + 1)[:, None]) % L
    i1, i2 = np.triu_indices(H)
    c2 = np.empty((4, H))
    c4 = np.empty((4, i1.size))
    coincide = np.zeros(H)
    for b in range(4):
        ind = (blk == b).astype(np.float64)
        coincide += np.fft.irfft(np.abs(np.fft.rfft(ind))**2, n=L)[1:H + 1]/L
        if ventana:
            from scipy.ndimage import uniform_filter1d
            f = ind - uniform_filter1d(ind, size=ventana, mode="wrap")
        else:
            f = ind - p[b]
        c2[b] = np.fft.irfft(np.abs(np.fft.rfft(f))**2, n=L)[1:H + 1]/(L*E[b])
        G = f[None, :]*f[desp]                                                   # g_h1(x) = f(x) f(x + h1)
        A = np.fft.irfft(np.abs(np.fft.rfft(G, axis=1))**2, n=L, axis=1)[:, 1:H + 1]  # sum_x g(x) g(x + h2)
        c4[b] = A[i1, i2]/(L*E[b]**2)
    return p, c2, c4, float(coincide.max())                                       # coincide: fracción de x con s(x) = s(x+h)


def celdas_fuera(H):
    """(h1, h2) con 1 <= h1 < h2 <= H: patrones de 4 posiciones distintas (sin la diagonal)."""
    i, j = np.triu_indices(H, k=1)
    return i + 1, j + 1


def medidas_cumulante(blk, H, ventana=0, norma="letra"):
    """Cumulante de cuarto orden en las casillas de 4 posiciones distintas (h1 < h2):

        k4(h1, h2) = c4(h1, h2) - [ rho(h1)^2 + rho(h2)^2 + rho(h1 + h2) rho(h2 - h1) ]

    con rho(h) = sum_x f(x) f(x+h) / (L E) y c4 como en medidas_bloque. Para señales de media cero (el centrado lo garantiza en el
    bloque circular) es exactamente la parte del patrón de 4 posiciones que NO se arma con pares: las tres formas de emparejar las
    esquinas x, x+h1, x+h2, x+h1+h2. Conserva el cambio de signo exacto al dar vuelta el bloque.
    Devuelve p, rho (4, H), c4 fuera de la diagonal (4, T'), k4 (4, T'), coincidencia máxima; None si el bloque no sirve."""
    blk = np.asarray(blk)
    if np.any(blk > 3):
        return None
    L = blk.size
    p = np.bincount(blk, minlength=4)/L
    if np.any(p == 0):
        return None
    E = p*(1 - p)
    if norma == "par":
        E = np.array([(E[0] + E[3])/2, (E[1] + E[2])/2, (E[1] + E[2])/2, (E[0] + E[3])/2])
    desp = (np.arange(L)[None, :] + np.arange(1, H + 1)[:, None]) % L
    a1, a2 = celdas_fuera(H)
    rho = np.empty((4, H))
    c4 = np.empty((4, a1.size))
    k4 = np.empty((4, a1.size))
    coincide = np.zeros(H)
    for b in range(4):
        ind = (blk == b).astype(np.float64)
        coincide += np.fft.irfft(np.abs(np.fft.rfft(ind))**2, n=L)[1:H + 1]/L
        if ventana:
            from scipy.ndimage import uniform_filter1d
            f = ind - uniform_filter1d(ind, size=ventana, mode="wrap")
        else:
            f = ind - p[b]
        r = np.fft.irfft(np.abs(np.fft.rfft(f))**2, n=L)[:2*H + 1]/(L*E[b])        # rho(0..2H)
        rho[b] = r[1:H + 1]
        G = f[None, :]*f[desp]
        A = np.fft.irfft(np.abs(np.fft.rfft(G, axis=1))**2, n=L, axis=1)[:, 1:H + 1]
        c4[b] = A[a1 - 1, a2 - 1]/(L*E[b]**2)
        k4[b] = c4[b] - (r[a1]**2 + r[a2]**2 + r[a1 + a2]*r[a2 - a1])
    return p, rho, c4, k4, float(coincide.max())


# ------------------------------------------------------------------ tensor completo: 256 combinaciones de letras por casilla
def _pares_ci(n):
    """Índices de combinaciones de n letras (n = 2 o 4) y su complemento inverso; devuelve (canónicos, compañeros)."""
    import itertools
    combos = list(itertools.product(range(4), repeat=n))
    idx = {c: i for i, c in enumerate(combos)}
    comp = [idx[tuple(3 - x for x in reversed(c))] for c in combos]
    canon = [i for i in range(len(combos)) if i < comp[i]]
    return np.array(canon), np.array([comp[i] for i in canon])


CANON2, COMP2 = _pares_ci(2)      # 6 pares (a,b) ~ (b', a')
CANON4, COMP4 = _pares_ci(4)      # 120 pares (a,b,c,d) ~ (d', c', b', a')


def nombre_combo(i, n=4):
    letras = []
    for _ in range(n):
        letras.append(LETRAS[i % 4])
        i //= 4
    return "".join(reversed(letras))


def celdas_tensor(Hm):
    """(h1, h2) con 1 <= h1 < h2 <= Hm."""
    return celdas_fuera(Hm)


def tensor_bloque(blk, Hm=30, ventana=1001):
    """Asimetrías entre hebras de un bloque circular para TODAS las combinaciones de letras.

    Con f_a = 1{s = a} - (composición local en ventanas de `ventana`), por posición y dividido por E^k (E = promedio de p(1-p) en las
    4 letras, igual para todas: el cambio de signo queda exacto):
      orden 1: p_a;                         asimetría p_A - p_T, p_C - p_G                              (2)
      orden 2: C_ab(h) = <f_a(x) f_b(x+h)>;  asimetría C_ab(h) - C_{b'a'}(h), h = 1..Hm                 (6, Hm)
      orden 4: M_abcd(h1,h2) = <f_a(x) f_b(x+h1) f_c(x+h2) f_d(x+h1+h2)>, la casilla de U^3 con 4 letras (producto interno de Gowers);
               parte de pares  P = C_ab(h1) C_cd(h1) + C_ac(h2) C_bd(h2) + C_ad(h1+h2) C_bc(h2-h1);
               cumulante       K = M - P;
               asimetría X_abcd - X_{d'c'b'a'} para X = M, K, en 120 pares de combinaciones y las casillas h1 < h2 <= Hm  (120, T)
    El complemento inverso del bloque lleva (a,b,c,d) en (h1,h2) a (d',c',b',a') en la misma casilla; por eso cada asimetría
    cambia de signo exacto al dar vuelta el bloque. Devuelve dict o None si el bloque no sirve."""
    blk = np.asarray(blk)
    if np.any(blk > 3):
        return None
    L = blk.size
    p = np.bincount(blk, minlength=4)/L
    if np.any(p == 0):
        return None
    E = float(np.mean(p*(1 - p)))
    ind = np.stack([(blk == a).astype(np.float64) for a in range(4)])
    if ventana:
        from scipy.ndimage import uniform_filter1d
        F = ind - uniform_filter1d(ind, size=ventana, axis=1, mode="wrap")
    else:
        F = ind - p[:, None]
    C = np.stack([F @ np.roll(F, -h, axis=1).T/L for h in range(2*Hm + 1)])/E      # C[h, a, b]
    h1s, h2s = celdas_tensor(Hm)
    M = np.empty((h1s.size, 256))
    P = np.empty((h1s.size, 256))
    k = 0
    for h1 in range(1, Hm):
        G = (F[:, None, :]*np.roll(F, -h1, axis=1)[None, :, :]).reshape(16, L)      # g_ab(x) = f_a(x) f_b(x+h1)
        for h2 in range(h1 + 1, Hm + 1):
            M[k] = (G @ np.roll(G, -h2, axis=1).T/L).reshape(256)/E**2             # [ab, cd] -> (a,b,c,d)
            t1 = np.einsum("ab,cd->abcd", C[h1], C[h1])
            t2 = np.einsum("ac,bd->abcd", C[h2], C[h2])
            t3 = np.einsum("ad,bc->abcd", C[h1 + h2], C[h2 - h1])
            P[k] = (t1 + t2 + t3).reshape(256)
            k += 1
    K = M - P
    C2 = C[1:Hm + 1].reshape(Hm, 16)
    return {"d1": np.array([p[0] - p[3], p[1] - p[2]]),
            "d2": (C2[:, CANON2] - C2[:, COMP2]).T.astype(np.float32),                 # (6, Hm)
            "dM": (M[:, CANON4] - M[:, COMP4]).T.astype(np.float32),                   # (120, T)
            "dK": (K[:, CANON4] - K[:, COMP4]).T.astype(np.float32)}


def tensor_ventana(s, Hm=15):
    """Tensor de U^3 con 4 letras en una ventana LINEAL (sin dar la vuelta), centrada con su propia composición.

    C_ab(h)        = promedio sobre x (x+h dentro) de f_a(x) f_b(x+h) / E,                  h = 0..2Hm
    M_abcd(h1,h2)  = promedio sobre x (x+h1+h2 dentro) de f_a(x) f_b(x+h1) f_c(x+h2) f_d(x+h1+h2) / E^2,  1 <= h1 < h2 <= Hm
    K              = M - [C_ab(h1) C_cd(h1) + C_ac(h2) C_bd(h2) + C_ad(h1+h2) C_bc(h2-h1)]   (cumulante: lo que no se arma con pares)
    E = promedio de p(1-p) en las 4 letras. Devuelve p (4,), C (2Hm+1, 16), M y K (T, 256) en float64, o None."""
    s = np.asarray(s)
    n = s.size
    if np.any(s > 3) or n < 2*Hm + 10:
        return None
    p = np.bincount(s, minlength=4)/n
    E = float(np.mean(p*(1 - p)))
    if E == 0:
        return None
    F = np.stack([(s == a) - p[a] for a in range(4)]).astype(np.float64)
    C = np.stack([(F[:, :n - h] @ F[:, h:].T/(n - h)).reshape(16) for h in range(2*Hm + 1)])/E
    C4 = C.reshape(2*Hm + 1, 4, 4)
    h1s, h2s = celdas_fuera(Hm)
    M = np.empty((h1s.size, 256))
    P = np.empty((h1s.size, 256))
    k = 0
    for h1 in range(1, Hm):
        G = (F[:, None, :n - h1]*F[None, :, h1:]).reshape(16, n - h1)                # g_ab(x) = f_a(x) f_b(x+h1)
        for h2 in range(h1 + 1, Hm + 1):
            m = n - h1 - h2
            M[k] = (G[:, :m] @ G[:, h2:h2 + m].T/m).reshape(256)/E**2
            P[k] = (np.einsum("ab,cd->abcd", C4[h1], C4[h1]) + np.einsum("ac,bd->abcd", C4[h2], C4[h2])
                    + np.einsum("ad,bc->abcd", C4[h1 + h2], C4[h2 - h1])).reshape(256)
            k += 1
    return p, C, M, M - P


def asimetrias(med):
    """d1 (2,), d2 (2, H), d4 (2, T) para los pares A-T y C-G."""
    p, c2, c4, _ = med
    d1 = np.array([p[a] - p[b] for a, b in PARES])
    d2 = np.stack([c2[a] - c2[b] for a, b in PARES])
    d4 = np.stack([c4[a] - c4[b] for a, b in PARES])
    return d1, d2, d4


def gram(D, filas, cols, trozo=4096):
    """M = X X^T con X = D[filas][:, cols], por trozos de columnas (D puede estar en disco)."""
    filas = np.asarray(filas)
    cols = np.asarray(cols)
    M = np.zeros((filas.size, filas.size))
    for k in range(0, cols.size, trozo):
        X = np.asarray(D[np.ix_(filas, cols[k:k + trozo])], dtype=np.float64)
        M += X @ X.T
    return M


def prueba_signos(M, n=9999, rng=None):
    """Q = |sum_b d_b|^2 = 1' M 1 frente a signos al azar por bloque. R = Q / E[Q nulo] (= 1 si la orientación es intercambiable).
    p_arriba: asimetría con dirección constante; p_abajo: más compensada que con orientaciones al azar."""
    rng = np.random.default_rng(rng)
    B = M.shape[0]
    q = float(M.sum())
    e = float(np.trace(M))
    S = rng.choice([-1.0, 1.0], size=(n, B))
    qs = np.einsum("ij,ij->i", S @ M, S)
    return {"Q": q, "R": q/e if e > 0 else np.nan, "p_arriba": (1 + np.sum(qs >= q))/(n + 1), "p_abajo": (1 + np.sum(qs <= q))/(n + 1)}


def prueba_max(D, filas, cols, n=1999, rng=None, lote=200):
    """Para señales concentradas en pocas casillas: T = max_casillas |sum_b d_b| / sqrt(sum_b d_b^2), frente a signos al azar
    por bloque (el denominador no cambia con los signos). Devuelve p y la casilla (columna) del máximo con el signo de la suma."""
    rng = np.random.default_rng(rng)
    X = np.asarray(D[np.ix_(np.asarray(filas), np.asarray(cols))], dtype=np.float32)
    sd = np.sqrt((X.astype(np.float64)**2).sum(0))
    sd[sd == 0] = np.inf
    Z = (X/sd).astype(np.float32)
    suma = Z.sum(0)
    j = int(np.argmax(np.abs(suma)))
    t = float(np.abs(suma[j]))
    mayores = 0
    for k in range(0, n, lote):
        m = min(lote, n - k)
        S = rng.choice(np.array([-1.0, 1.0], np.float32), size=(m, Z.shape[0]))
        mayores += int(np.sum(np.abs(S @ Z).max(1) >= t))
    return {"T": t, "p_max": (1 + mayores)/(n + 1), "col": int(np.asarray(cols)[j]), "signo": float(np.sign(suma[j]))}


def coseno_subconjuntos(M, a, b):
    """Coseno entre sum_{a} d y sum_{b} d, con M = Gram de la unión (índices locales a y b)."""
    ua = np.zeros(M.shape[0])
    ub = np.zeros(M.shape[0])
    ua[a] = 1
    ub[b] = 1
    num = ua @ M @ ub
    den = np.sqrt((ua @ M @ ua)*(ub @ M @ ub))
    return float(num/den) if den > 0 else np.nan


def ori_ter(s, ventana=10000):
    """Origen y término de replicación por el sesgo GC acumulado (mínimo = origen, máximo = término)."""
    n = s.size//ventana
    w = s[:n*ventana].reshape(n, ventana)
    g = (w == 2).sum(1)
    c = (w == 1).sum(1)
    acum = np.cumsum((g - c)/np.maximum(g + c, 1))
    return int(np.argmin(acum))*ventana + ventana//2, int(np.argmax(acum))*ventana + ventana//2
