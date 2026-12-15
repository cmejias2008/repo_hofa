"""Funciones copiadas del notebook presentacion_hofa.ipynb (celdas 1, 3, 5, 7, 11, 13, 19, 34 y 36), sin cambios."""
# ---- celda 1 ----
import os
import time
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

DATOS = "datos"
FIGURAS = "figuras"
os.makedirs(FIGURAS, exist_ok=True)

# Estilo de las figuras (los mismos colores de la presentación)
AZUL, NARANJO, GRIS, VERDE, MAGENTA, OCRE = "#1F5FA8", "#D2691E", "#6B7278", "#2A9D8F", "#B0417E", "#A87C00"
TINTA, TINTA2 = "#222222", "#555555"
BASES = {"A": (AZUL, "o"), "C": (NARANJO, "s"), "G": (VERDE, "^"), "T": (MAGENTA, "D")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777",
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
                     "axes.titlesize": 10, "pdf.fonttype": 42, "legend.frameon": False})
NOMBRE = {"Circovirus porcine1": "PCV1", "Circovirus porcine2": "PCV2", "Circovirus porcine3": "PCV3", "Circovirus porcine4": "PCV4",
          "Circovirus duck": "pato", "Circovirus goose": "ganso", "Circovirus canine": "perro", "Circovirus pigeon": "paloma",
          "Circovirus parrot": "loro", "Cyclovirus foca": "foca"}

# ---- celda 3 ----
LETRAS = "ACGT"
COMP = np.array([3, 2, 1, 0])          # complemento: A<->T, C<->G


def leer_fasta(ruta):
    """Diccionario acceso -> texto de la secuencia."""
    seqs, acc = {}, None
    for linea in open(ruta):
        linea = linea.strip()
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            seqs[acc] = []
        elif linea:
            seqs[acc].append(linea.upper())
    return {a: "".join(v) for a, v in seqs.items()}


def leer_tsv(ruta):
    """Lista de diccionarios, uno por fila."""
    lineas = open(ruta, encoding="utf-8").read().splitlines()
    cab = lineas[0].split("\t")
    return [dict(zip(cab, l.split("\t"))) for l in lineas[1:]]


def a_enteros(texto):
    return np.array([LETRAS.index(c) for c in texto], dtype=np.int64)

# ---- celda 5 ----
ESQUEMAS = {"fuerte-debil": [1, 1j, -1j, -1], "purina-pirimidina": [1, 1j, -1, -1j], "amino-ceto": [1, -1, 1j, -1j]}


def senal_base(idx, b):
    """f_b(x) = 1{s_x = b} - p_b (b = 0, 1, 2, 3 para A, C, G, T)."""
    x = (idx == b).astype(float)
    return x - x.mean()


def senal_compleja(idx, esquema):
    return np.array(ESQUEMAS[esquema])[idx]

# ---- celda 7 ----
def u2_cuarta(f):
    """||f||_{U^2}^4."""
    N = f.size
    return float(np.sum(np.abs(np.fft.fft(f)/N)**4))


def u3_octava(f):
    """||f||_{U^3}^8 = (1/N) sum_t ||Delta_t f||_{U^2}^4.

    Fila t de la matriz D: Delta_t f(x) = f(x+t) conj(f(x)). Como ||Delta_{-t} f|| = ||Delta_t f||, basta con
    t = 0..N/2 (las demás cuentan doble). Si f es real, la FFT real (rfft) da la mitad del espectro y la otra
    mitad es su espejo. Es exactamente la definición, sólo que unas 4 veces más rápida.
    """
    f = np.asarray(f)
    N = f.size
    ts = np.arange(N//2 + 1)
    D = np.lib.stride_tricks.sliding_window_view(np.concatenate([f, f]), N)[ts]*np.conj(f)[None, :]
    if np.isrealobj(f):
        P = np.abs(np.fft.rfft(D, axis=1)/N)**4
        w = np.full(P.shape[1], 2.0)
        w[0] = 1
        if N % 2 == 0:
            w[-1] = 1
        fila = P @ w                                                        # ||Delta_t f||_{U^2}^4 para cada t
    else:
        fila = np.sum(np.abs(np.fft.fft(D, axis=1)/N)**4, axis=1)
    peso = np.full(len(ts), 2.0)                                            # t y -t
    peso[0] = 1
    if N % 2 == 0:
        peso[-1] = 1
    return float(fila @ peso/N)


def u2(f):
    return u2_cuarta(f)**0.25


def u3(f):
    return u3_octava(f)**0.125

# ---- celda 11 ----
def parte_orden(f, u3_8=None):
    """O(f): parte de ||f||_{U^3}^8 de los cubos sin pasos nulos, dividida por E^4 = (media |f|^2)^4.
    Si ya se calculó ||f||_{U^3}^8, se puede pasar en u3_8 para no repetir el cálculo."""
    f = np.asarray(f)
    N = f.size
    g = np.abs(f)**2
    total = (u3_octava(f) if u3_8 is None else u3_8)*float(N)**4
    aplastados = 3*float(N)**3*np.sum(np.abs(np.fft.fft(g)/N)**4) - 3*np.sum(g**2)**2 + np.sum(g**4)   # cubos con algún paso nulo
    return float((total - aplastados)/float(N)**4/np.mean(g)**4)


def parte_orden_a_mano(f):
    N = f.size
    total = 0
    for x in range(N):
        for h1 in range(1, N):
            for h2 in range(1, N):
                for h3 in range(1, N):
                    p = 1
                    for w1 in (0, 1):
                        for w2 in (0, 1):
                            for w3 in (0, 1):
                                v = f[(x + w1*h1 + w2*h2 + w3*h3) % N]
                                p *= np.conj(v) if (w1 + w2 + w3) % 2 else v
                    total += p
    return total.real/N**4/np.mean(np.abs(f)**2)**4


# ---- celda 13 ----
def palabras(idx, k):
    cod = np.zeros(len(idx) - k + 1, dtype=np.int64)
    for j in range(k):
        cod = cod*4 + idx[j:len(idx) - k + 1 + j]
    return np.bincount(cod, minlength=4**k)/len(cod)


def markov(s, orden, rng):
    """Secuencia nueva del mismo largo, generada por la cadena de Markov de ese orden ajustada a s."""
    s = np.asarray(s, dtype=np.int64)
    A, n = int(s.max()) + 1, s.size
    pot = A**np.arange(orden - 1, -1, -1)
    ctx = np.lib.stride_tricks.sliding_window_view(s, orden) @ pot          # contexto (las 'orden' letras previas) en base A
    cuentas = np.zeros((A**orden, A))
    np.add.at(cuentas, (ctx[:-1], s[orden:]), 1)
    totales = cuentas.sum(axis=1)
    acumuladas = (np.cumsum(cuentas, axis=1)/np.where(totales > 0, totales, 1)[:, None]).tolist()
    vistos = np.nonzero(totales > 0)[0]
    out = np.empty(n, dtype=np.int64)
    c = int(rng.choice(vistos))                                             # contexto inicial al azar entre los vistos
    out[:orden] = (c // pot) % A
    u = rng.random(n)
    base = A**(orden - 1)
    for i in range(orden, n):
        if totales[c] == 0:                                                 # contexto sin continuación: se vuelve a sortear
            c = int(rng.choice(vistos))
        fila = acumuladas[c]
        b = 0
        while b < A - 1 and fila[b] < u[i]:
            b += 1
        out[i] = b
        c = (c % base)*A + b
    return out


def fases_aleatorias(x, rng):
    """Mismo espectro de Fourier que x (real), fases al azar."""
    A = np.abs(np.fft.fft(x))
    fase = np.angle(np.fft.fft(rng.normal(size=x.shape)))
    return np.real(np.fft.ifft(A*np.exp(1j*fase)))


def estandarizar(X):
    return (X - X.mean(0))/np.where(X.std(0) > 0, X.std(0), 1)

# ---- celda 34 ----
SALTOS = 100
MEDIDAS = ["fila 3", "diagonal 3", "múltiplos de 3", "cerca(25)", "cerca(100)", "casilla (3,7)"]
R3 = (np.arange(1, SALTOS + 1) % 3 == 0)


def mapa_cerca(f):
    """V[h1-1, h2-1] para h1, h2 = 1..100: aporte (normalizado por N^4 E^4) de los cubos con esos dos saltos y h3 != 0."""
    f = np.asarray(f, dtype=complex)
    N = f.size
    norma = float(N)**4*np.mean(np.abs(f)**2)**4
    hs = np.arange(1, SALTOS + 1)
    V = np.zeros((SALTOS, SALTOS), dtype=np.float32)
    for h in hs:
        g = f*np.conj(np.roll(f, -int(h)))                                  # Delta_h f (conjugada; no cambia el resultado)
        ac = np.fft.ifft(np.abs(np.fft.fft(g))**2)                          # autocorrelación de g: sum_x g(x+h2) conj g(x)
        r = np.fft.ifft(np.abs(np.fft.fft(np.abs(g)**2))**2).real[hs]       # el término con h3 = 0, que se resta
        V[h - 1] = 4*(np.abs(ac[hs])**2 - r)/norma                          # 4: h1, h2 y -h1, -h2 (simetrías)
    return V


def medidas(V):
    return np.array([V[2, :].sum(), V[2, 2] + V[5, 5] + V[8, 8], V[np.ix_(R3, R3)].sum(), V[:25, :25].sum(), V.sum(), V[2, 6]])

# ---- celda 36 ----
def genes_en_marco(genes):
    return [g for g in genes if g[3] in ("Rep", "Cap") and (g[1] - g[0]) % 3 == 0]


def mascara_fuera(N, genes):
    m_ = np.ones(N, bool)
    for a, b, _, _ in genes_en_marco(genes):
        m_[a:b] = False
    return m_


def zonas(N, genes):
    """Etiqueta de cada posición: gen Rep, gen Cap, otro gen, dos genes superpuestos o entre genes."""
    cubre = np.zeros(N, int)
    etiqueta = np.full(N, "entre genes", dtype=object)
    for a, b, _, tipo in genes:
        cubre[a:b] += 1
    for a, b, _, tipo in sorted(genes, key=lambda g: g[3] != "otro"):
        etiqueta[a:b] = "gen " + tipo if tipo != "otro" else "otro gen"
    etiqueta[cubre >= 2] = "dos genes superpuestos"
    return etiqueta


def cadena_marco(gen, rng):
    """Cadena de orden 2 con una tabla por posición del codón; 'gen' va en el sentido de lectura."""
    n = len(gen)
    cuentas = np.zeros((3, 16, 4))
    ctx = gen[:-2]*4 + gen[1:-1]
    np.add.at(cuentas, (np.arange(2, n) % 3, ctx, gen[2:]), 1)
    tot = cuentas.sum(2, keepdims=True)
    acum = (np.cumsum(cuentas, 2)/np.where(tot > 0, tot, 1)).tolist()
    tiene = (tot[..., 0] > 0).tolist()
    por_pos = [np.bincount(gen[(np.arange(n) % 3) == p], minlength=4)/np.sum((np.arange(n) % 3) == p) for p in range(3)]
    out = np.empty(n, dtype=np.int64)
    out[:2] = gen[:2]
    u = rng.random(n).tolist()
    c = int(out[0]*4 + out[1])
    for i in range(2, n):
        p = i % 3
        if tiene[p][c]:
            fila = acum[p][c]
            b = 0
            while b < 3 and fila[b] < u[i]:
                b += 1
        else:
            b = int(rng.choice(4, p=por_pos[p]))
        out[i] = b
        c = (c % 4)*4 + b
    return out


def marco(s, genes, rng, fuera_real=False):
    x = s.copy()
    for a, b, h, _ in genes_en_marco(genes):
        seg = s[a:b] if h == 1 else COMP[s[a:b]][::-1]                      # el gen en su sentido de lectura
        nuevo = cadena_marco(seg, rng)
        x[a:b] = nuevo if h == 1 else COMP[nuevo][::-1]
    if not fuera_real:
        fu = mascara_fuera(len(s), genes)
        if fu.sum() >= 12:
            x[fu] = markov(s[fu], 2, rng)
    return x


def m2_por_zona(s, etiquetas, rng):
    out = s.copy()
    for z in np.unique(etiquetas):
        m_ = etiquetas == z
        if m_.sum() >= 12:
            out[m_] = markov(s[m_], 2, rng)
    return out


def revolver_trios(v, rng):
    n = len(v) - len(v) % 3
    t = v[:n].reshape(-1, 3)
    o = rng.random(t.shape).argsort(1)
    out = v.copy()
    out[:n] = np.take_along_axis(t, o, 1).ravel()
    return out


def quitar(s, genes, rng, donde):
    x = s.copy()
    if donde == "genes":
        for a, b, _, _ in genes_en_marco(genes):
            x[a:b] = revolver_trios(s[a:b], rng)
    else:
        fu = np.flatnonzero(mascara_fuera(len(s), genes))
        x[fu] = revolver_trios(s[fu], rng)
    return x


VERSIONES = {"B": 9, "M2": 19, "R": 9, "Marco": 9, "Marco+fuera": 9, "F": 9, "QuitarGenes": 9, "QuitarFuera": 9}


def version(t, s, genes, etiquetas, b, rng):
    """Señal (base b) de una versión fabricada del genoma s."""
    if t == "F":
        return fases_aleatorias(senal_base(s, b), rng)
    nueva = {"B": lambda: rng.permutation(s), "M2": lambda: markov(s, 2, rng), "R": lambda: m2_por_zona(s, etiquetas, rng),
             "Marco": lambda: marco(s, genes, rng), "Marco+fuera": lambda: marco(s, genes, rng, fuera_real=True),
             "QuitarGenes": lambda: quitar(s, genes, rng, "genes"), "QuitarFuera": lambda: quitar(s, genes, rng, "fuera")}[t]()
    return senal_base(nueva, b)


def medir_especie(s, genes, b, semilla):
    rng = np.random.default_rng(semilla)
    et = zonas(len(s), genes)
    d = {"real": medidas(mapa_cerca(senal_base(s, b)))}
    for t, K in VERSIONES.items():
        d[t] = np.array([medidas(mapa_cerca(version(t, s, genes, et, b, rng))) for _ in range(K)])
    return d


# ---- celda 19 (sólo definiciones) ----
K_FRAG, UMBRAL_JACCARD = 15, 0.85


def fragmentos(s):
    """Conjunto de fragmentos de 15 letras del genoma circular, en las dos hebras."""
    def de(sec):
        ext = np.concatenate([sec, sec[:K_FRAG - 1]])
        cod = np.zeros(len(sec), dtype=np.int64)
        for j in range(K_FRAG):
            cod = cod*4 + ext[j:j + len(sec)]
        return set(cod.tolist())
    return de(s) | de(COMP[s][::-1])


def grupos_semejanza(conjuntos):
    """Une (unión-búsqueda) los genomas con Jaccard >= 0,85; devuelve el número de grupo de cada uno."""
    n = len(conjuntos)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if len(conjuntos[i] & conjuntos[j])/len(conjuntos[i] | conjuntos[j]) >= UMBRAL_JACCARD:
                padre[raiz(i)] = raiz(j)
    r = [raiz(i) for i in range(n)]
    mapa = {v: k for k, v in enumerate(dict.fromkeys(r))}
    return np.array([mapa[v] for v in r])


def evaluar_por_grupos(X, y, grupos, clases, rng, repeticiones=20):
    aciertos = []
    for _ in range(repeticiones):
        construir = np.zeros(len(y), bool)
        for c in clases:
            gs = np.unique(grupos[y == c])
            rng.shuffle(gs)
            total, acum = np.sum(y == c), 0
            for g in gs[:-1]:                                               # al menos un grupo queda para evaluar
                if acum >= total/2:
                    break
                m = (y == c) & (grupos == g)
                construir |= m
                acum += m.sum()
        mu, sd = X[construir].mean(0), X[construir].std(0)
        sd[sd == 0] = 1
        Z = (X - mu)/sd
        centros = np.array([Z[construir & (y == c)].mean(0) for c in clases])
        pred = np.argmin(((Z[~construir][:, None, :] - centros[None])**2).sum(-1), axis=1)
        real = np.array([clases.index(c) for c in y[~construir]])
        aciertos.append(np.mean([np.mean(pred[real == j] == j) for j in range(len(clases))]))
    return float(np.mean(aciertos))

