"""Genomas fabricados de E. coli y medida U^3-tallo.

Compara el orden de corto alcance del genoma de E. coli K-12 MG1655 (NC_000913.3) con el de 20 genomas fabricados que conservan el
orden conocido (modelo básico), y mide el exceso por ventana y por categoría de la anotación.

Modelo básico
 - Genes (CDS): se conservan la proteína y los codones de inicio y término. Cada codón se sortea entre sus sinónimos según el
   aminoácido, la letra previa, el aminoácido siguiente, el tercil de GC3 del gen y la hebra adelantada o retrasada. Los codones que
   tocan otro CDS quedan reales.
 - Fuera de los genes: cadena de Markov de orden 5, ajustada por separado para cada replicor.
 - Quedan reales los tramos de baja complejidad fuera de los genes (palabras de 6 letras que reaparecen a distancia <= 5), los solapes
   entre CDS y los CDS que no cumplen las condiciones del modelo.

Medidas
 - cerca: con una señal compleja f y G_{h1,h2}(x) = f(x) conj f(x+h1) conj f(x+h2) f(x+h1+h2),
       cerca_w = sum_{h1,h2 = 1..25} ( |sum_x G_{h1,h2}(x)|^2 - n_x ) / n^2,   en ventanas de 2.000 letras.
 - tallo: el cubo de U^3 leído con indicadoras de letra centradas y emparejamiento complementario anidado (herramientas/tallos.py),
   con pares A-T, C-G y G-T. T_w suma h1 = 1..3 y h2 = 4..50, en ventanas de 500 letras.

Comparación
 z = (real - media de las fabricadas)/(sd sqrt(1 + 1/20)), por ventana (t de Student con 19 grados de libertad y corrección de
 Benjamini-Hochberg) y sumado por categoría. Los intervalos salen de un bootstrap por bloques de 20 kb.

Validación
 - V0: la vía rápida coincide con la suma directa; las versiones fabricadas traducen a las mismas proteínas; la distancia entre el real
   y una fabricada en palabras de 6 letras y en uso de codones no supera 1,5 veces la distancia entre dos fabricadas.
 - V1: una fabricada hace de genoma real contra las otras 19, diez veces: |z| <= 3 en al menos 9 de 10 y, en promedio, a lo más una
   ventana falsa.
 - V2: potencia con horquillas plantadas (tallo de 10 pares, lazo de 5).

Etapas: prueba, validar (genera las 20 fabricadas y valida la medida cerca), validar2 (valida la medida tallo), real2 (genoma real).
Uso:  python analisis/atlas_resto.py <etapa>
Datos: datos/ncbi/NC_000913.3.fasta y datos/ecoli/NC_000913.3_caracteristicas.txt. Las fabricadas se guardan en
analisis/resultados/atlas_resto_cache/ (unos 200 MB).
"""
import os
import re
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from herramientas.codificacion import a_enteros, leer_fasta     # noqa: E402

RES = os.path.join(RAIZ, "analisis", "resultados")
CACHE = os.path.join(RES, "atlas_resto_cache")
FASTA = os.path.join(RAIZ, "datos", "ncbi", "NC_000913.3.fasta")
FT = os.path.join(RAIZ, "datos", "ecoli", "NC_000913.3_caracteristicas.txt")
ORI = 3925743                     # inicio de rep_origin, base 0
NV = 2000                         # largo de ventana
H = 25                            # saltos 1..H
NFAB = 20
SEMILLA = 20261213
# fase k (f = i^k) por señal compleja, letras A, C, G, T = 0, 1, 2, 3
FASES = np.array([[0, 1, 3, 2],     # fuerte/débil: A 1, C i, G -i, T -1
                  [0, 1, 2, 3],     # purina/pirimidina: A 1, C i, G -1, T -i
                  [0, 2, 1, 3]],    # amino/ceto: A 1, C -1, G i, T -i
                 np.int8)
SENALES = ("fuerte/débil", "purina/pirimidina", "amino/ceto")
_TCAG = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
AA_DE = np.zeros(64, np.int16)
AAS = sorted(set(_AAS))
for _i, _a in enumerate(_TCAG):
    for _j, _b in enumerate(_TCAG):
        for _k, _c in enumerate(_TCAG):
            AA_DE["ACGT".index(_a)*16 + "ACGT".index(_b)*4 + "ACGT".index(_c)] = AAS.index(_AAS[_i*16 + _j*4 + _k])
PARADA = AAS.index("*")
NAA = len(AAS)
_log = None


def decir(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    if _log:
        _log.write(t + "\n")
        _log.flush()


def rc(x):
    return (3 - x)[::-1]


# ======================================================================== datos y anotación
def leer_rasgos():
    """Lista de rasgos: dict(tipo, tramos [(ini, fin) base 0 semiabiertos], hebra, gen, nota, pseudo)."""
    rasgos, actual = [], None
    for linea in open(FT).read().split("\n"):
        m = re.match(r"^(\d+)\t(\d+)\t(\w+)\s*$", linea)
        m2 = re.match(r"^(\d+)\t(\d+)\s*$", linea)
        if m or m2:
            a, b = int((m or m2).group(1)), int((m or m2).group(2))
            tramo = (min(a, b) - 1, max(a, b))
            if m:
                actual = {"tipo": m.group(3), "tramos": [tramo], "hebra": 1 if b >= a else -1, "gen": "", "nota": "",
                          "pseudo": False}
                rasgos.append(actual)
            elif actual:
                actual["tramos"].append(tramo)
            continue
        if actual and linea.startswith("\t\t\t"):
            p = linea.strip().split("\t")
            if p[0] == "gene" and len(p) > 1:
                actual["gen"] = p[1]
            elif p[0] in ("note", "mobile_element_type", "product") and len(p) > 1:
                actual["nota"] += p[1] + "; "
            elif p[0] == "pseudo":
                actual["pseudo"] = True
    return rasgos


def cargar():
    s = a_enteros(leer_fasta(FASTA)[0][1]).astype(np.int8)
    N = s.size
    rasgos = leer_rasgos()
    cdscnt = np.zeros(N, np.int8)
    for r in rasgos:
        if r["tipo"] == "CDS":
            for a, b in r["tramos"]:
                cdscnt[a:b] += 1
    # genes del modelo: CDS de un tramo, sin pseudo, largo múltiplo de 3, sin letras raras, sin parada interna
    nombres = {}
    for r in rasgos:
        if r["tipo"] == "gene":
            nombres[r["tramos"][0]] = r["gen"]
    genes = []
    for r in rasgos:
        if r["tipo"] != "CDS" or len(r["tramos"]) != 1 or r["pseudo"]:
            continue
        a, b = r["tramos"][0]
        if (b - a) % 3 or b - a < 30 or np.any(s[a:b] < 0):
            continue
        sen = s[a:b] if r["hebra"] == 1 else rc(s[a:b])
        cod = sen.reshape(-1, 3).astype(np.int16)
        cod = cod[:, 0]*16 + cod[:, 1]*4 + cod[:, 2]
        aa = AA_DE[cod]
        if np.any(aa[1:-1] == PARADA):
            continue
        cc = cdscnt[a:b] if r["hebra"] == 1 else cdscnt[a:b][::-1]
        fijo = (cc.reshape(-1, 3) > 1).any(1)
        fijo[0] = fijo[-1] = True
        centro = (a + b)//2
        derecho = ((centro - ORI) % N) < N//2
        lead = int(derecho == (r["hebra"] == 1))
        gc3 = np.isin(cod % 4, (1, 2)).mean()
        genes.append({"a": a, "b": b, "hebra": r["hebra"], "cod": cod, "aa": aa, "fijo": fijo, "lead": lead, "gc3": gc3,
                      "nombre": nombres.get((a, b), "")})
    q = np.quantile([g["gc3"] for g in genes], [1/3, 2/3])
    for g in genes:
        g["terc"] = int(np.searchsorted(q, g["gc3"]))
    en_modelo = np.zeros(N, bool)
    for g in genes:
        en_modelo[g["a"]:g["b"]] = True
    return s, rasgos, cdscnt, genes, en_modelo


def baja_complejidad(s):
    """Posiciones cubiertas por una palabra de 6 letras que reaparece a distancia d <= 5 (clase corta)."""
    N = s.size
    m = np.zeros(N, bool)
    for d in range(1, 6):
        eq = np.zeros(N, np.int32)
        eq[:N - d] = (s[:N - d] == s[d:]) & (s[:N - d] >= 0)
        c = np.concatenate([[0], np.cumsum(eq)])
        ini = np.flatnonzero(c[6:N - d + 1] - c[:N - d - 5] == 6)       # s[i:i+6] == s[i+d:i+d+6]
        dif = np.zeros(N + 1, np.int32)
        np.add.at(dif, ini, 1)
        np.add.at(dif, np.minimum(ini + d + 6, N), -1)
        m |= np.cumsum(dif[:N]) > 0
    return m


def repeticiones20(s):
    """Palabras de 20 letras que aparecen >= 3 veces en cualquiera de las dos hebras (como en P3)."""
    n, k = s.size, 20
    x = np.where(s < 0, 0, s).astype(np.int64)
    cod = np.zeros(n - k + 1, np.int64)
    for i in range(k):
        cod = cod*4 + x[i:n - k + 1 + i]
    codrc = np.zeros(n - k + 1, np.int64)
    g2 = 3 - x
    for i in range(k - 1, -1, -1):
        codrc = codrc*4 + g2[i:n - k + 1 + i]
    _, inv, cnt = np.unique(np.minimum(cod, codrc), return_inverse=True, return_counts=True)
    dif = np.zeros(n + 1, np.int32)
    ini = np.flatnonzero(cnt[inv] >= 3)
    np.add.at(dif, ini, 1)
    np.add.at(dif, ini + k, -1)
    return np.cumsum(dif[:n]) > 0


# ======================================================================== la medida
def medir(M, mapas=False):
    """M: (nw, n) letras 0..3 (ventanas lineales). Devuelve cerca (nw, 3) y P (nw, 3); con mapas=True también (nw, 3, H, H).
    Aritmética entera exacta: f = i^k, el producto de las cuatro esquinas es i^(k(x) - k(x+h1) - k(x+h2) + k(x+h1+h2))."""
    nw, n = M.shape
    cerca = np.zeros((nw, 3))
    P = np.zeros((nw, 3))
    mp = np.zeros((nw, 3, H, H)) if mapas else None
    for si in range(3):
        K = FASES[si][M]
        for h1 in range(1, H + 1):
            d1 = (K[:, :n - h1] - K[:, h1:]) & 3
            re_ = np.count_nonzero(d1 == 0, 1) - np.count_nonzero(d1 == 2, 1)
            im_ = np.count_nonzero(d1 == 1, 1) - np.count_nonzero(d1 == 3, 1)
            P[:, si] += (re_.astype(float)**2 + im_.astype(float)**2)/n**2
            for h2 in range(1, H + 1):
                m = n - h1 - h2
                ph = (d1[:, :m] - d1[:, h2:h2 + m]) & 3
                re_ = np.count_nonzero(ph == 0, 1) - np.count_nonzero(ph == 2, 1)
                im_ = np.count_nonzero(ph == 1, 1) - np.count_nonzero(ph == 3, 1)
                v = (re_.astype(float)**2 + im_.astype(float)**2 - m)/n**2
                cerca[:, si] += v
                if mapas:
                    mp[:, si, h1 - 1, h2 - 1] = v
    return (cerca, P, mp) if mapas else (cerca, P)


def medir_directo(w):
    """Suma directa sobre los cubos (para V0), con números complejos."""
    n = w.size
    out = np.zeros(3)
    for si in range(3):
        f = (1j)**FASES[si][w].astype(float)
        for h1 in range(1, H + 1):
            for h2 in range(1, H + 1):
                m = n - h1 - h2
                G = f[:m]*np.conj(f[h1:h1 + m])*np.conj(f[h2:h2 + m])*f[h1 + h2:h1 + h2 + m]
                out[si] += (abs(G.sum())**2 - np.sum(abs(G)**2))/n**2
    return out


def ventanas(s, n=NV):
    nw = s.size//n
    return s[:nw*n].reshape(nw, n)


# ======================================================================== el modelo básico
class Modelo:
    def __init__(self, s, cdscnt, genes, en_modelo, orden=5):
        self.s, self.genes, self.orden = s, genes, orden
        N = s.size
        self.N = N
        lc = baja_complejidad(s)
        self.libre = (cdscnt == 0) & ~lc & (s >= 0)
        self.copiado_lc = (cdscnt == 0) & lc
        # tabla de sinónimos: clave (aa, letra previa, aa siguiente, tercil, lead), con respaldo (aa, letra previa,
        # tercil, lead) de peso 5
        cnt = np.zeros((NAA, 4, NAA, 3, 2, 64))
        for g in genes:
            c, f = g["cod"], g["fijo"]
            i = np.flatnonzero(~f)
            i = i[(i >= 1) & (i < c.size - 1)]
            np.add.at(cnt, (g["aa"][i], c[i - 1] % 4, g["aa"][i + 1], g["terc"], g["lead"], c[i]), 1)
        base = cnt.sum(2)
        base = (base + 1e-9)/(base.sum(-1, keepdims=True) + 64e-9)
        pr = cnt + 5*base[:, :, None]
        self.cum = np.cumsum(pr/pr.sum(-1, keepdims=True), -1)
        self.cnt_cod = cnt
        # Markov fuera de los genes, por replicor
        self.rep = (((np.arange(N) - ORI) % N) < N//2).astype(np.int8)
        k = orden
        pot = 4**np.arange(k - 1, -1, -1)
        x = np.where(s < 0, 0, s).astype(np.int64)
        ctx = np.zeros(N, np.int64)
        ctx[k:] = np.lib.stride_tricks.sliding_window_view(x, k)[:-1] @ pot
        T = np.zeros((2, 4**k, 4))
        pos = np.flatnonzero(self.libre)
        pos = pos[pos >= k]
        np.add.at(T, (self.rep[pos], ctx[pos], x[pos]), 1)
        T += 0.25
        self.mcum = np.cumsum(T/T.sum(-1, keepdims=True), -1)
        d = np.diff(np.concatenate([[0], self.libre.astype(np.int8), [0]]))
        self.tramos = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
        # matrices de genes para el sorteo vectorizado
        G = len(genes)
        L = max(g["cod"].size for g in genes)
        self.L = np.array([g["cod"].size for g in genes])
        self.AA = np.zeros((G, L), np.int16)
        self.COD = np.zeros((G, L), np.int16)
        self.FIJO = np.ones((G, L), bool)
        for j, g in enumerate(genes):
            m = g["cod"].size
            self.AA[j, :m], self.COD[j, :m], self.FIJO[j, :m] = g["aa"], g["cod"], g["fijo"]
        self.TER = np.array([g["terc"] for g in genes])
        self.LEAD = np.array([g["lead"] for g in genes])

    def sortear_genes(self, rng):
        out = self.COD.copy()
        G, L = out.shape
        L -= 1
        filas = np.arange(G)
        for t in range(1, L):
            act = (t < self.L - 1) & ~self.FIJO[:, t]
            if not act.any():
                continue
            j = filas[act]
            prev = out[j, t - 1] % 4
            cum = self.cum[self.AA[j, t], prev, self.AA[j, t + 1], self.TER[j], self.LEAD[j]]
            u = rng.random(j.size)[:, None]
            out[j, t] = np.minimum((cum <= u*cum[:, -1:]).sum(1), 63)
        return out

    def fabricar(self, rng, nver=1):
        """nver genomas fabricados (nver, N) int8."""
        F = np.repeat(self.s[None, :], nver, 0)
        F[F < 0] = 0
        for v in range(nver):
            out = self.sortear_genes(rng)
            for j, g in enumerate(self.genes):
                m = g["cod"].size
                c = out[j, :m]
                let = np.stack([c//16, (c//4) % 4, c % 4], 1).ravel().astype(np.int8)
                F[v, g["a"]:g["b"]] = let if g["hebra"] == 1 else rc(let)
        k = self.orden
        pot = 4**np.arange(k - 1, -1, -1)
        filas = np.arange(nver)
        for a, b in self.tramos:
            if a < k:
                a = k
            ctx = F[:, a - k:a].astype(np.int64) @ pot
            u = rng.random((nver, b - a))
            rep = self.rep[a:b]
            for t in range(b - a):
                cum = self.mcum[rep[t], ctx]
                let = (cum <= u[:, t:t + 1]).sum(1).clip(0, 3)
                F[:, a + t] = let
                ctx = (ctx*4 + let) % (4**k)
        del filas
        return F


def traduce_igual(F, genes):
    for g in genes:
        sen = F[g["a"]:g["b"]] if g["hebra"] == 1 else rc(F[g["a"]:g["b"]])
        c = sen.reshape(-1, 3).astype(np.int16)
        if not np.array_equal(AA_DE[c[:, 0]*16 + c[:, 1]*4 + c[:, 2]], g["aa"]):
            return False
    return True


def dvt_palabras(x, y, pos, k=6):
    pot = 4**np.arange(k - 1, -1, -1)
    pos = pos[(pos + k) <= x.size]

    def frec(z):
        c = np.lib.stride_tricks.sliding_window_view(z.astype(np.int64), k)[pos] @ pot
        return np.bincount(c, minlength=4**k)/pos.size
    return 0.5*np.abs(frec(x) - frec(y)).sum()


def dvt_codones(F1, F2, genes):
    def uso(F):
        c = np.zeros(64)
        for g in genes:
            sen = F[g["a"]:g["b"]] if g["hebra"] == 1 else rc(F[g["a"]:g["b"]])
            cc = sen.reshape(-1, 3).astype(np.int64)
            c += np.bincount(cc[:, 0]*16 + cc[:, 1]*4 + cc[:, 2], minlength=64)
        return c/c.sum()
    return 0.5*np.abs(uso(F1) - uso(F2)).sum()


# ======================================================================== estadística
def z_ventanas(real, fab):
    """real (nw, 3), fab (nf, nw, 3) -> z (nw, 3)."""
    return (real - fab.mean(0))/np.maximum(fab.std(0, ddof=1), 1e-300)


def calientes(z):
    """BH q < 0,05 sobre ventanas x señales (p bilateral normal) y |z| > 4."""
    from scipy.stats import norm
    p = 2*norm.sf(np.abs(z)).ravel()
    o = np.argsort(p)
    m = p.size
    ok = p[o] <= 0.05*np.arange(1, m + 1)/m
    corte = np.zeros(m, bool)
    if ok.any():
        corte[o[:np.flatnonzero(ok).max() + 1]] = True
    return corte.reshape(z.shape) & (np.abs(z) > 4)


def z0(real, fab, sel):
    S = real[sel].sum(0)
    Sf = fab[:, sel].sum(1)
    return (S - Sf.mean(0))/Sf.std(0, ddof=1)


# ======================================================================== etapas
def preparar():
    t = time.time()
    s, rasgos, cdscnt, genes, en_modelo = cargar()
    rep20 = repeticiones20(s)
    W = ventanas(s)
    nw = W.shape[0]
    frac_rep = ventanas(rep20).mean(1)
    decir(f"genoma {s.size} letras; {len(genes)} genes en el modelo ({en_modelo.mean():.1%} del genoma); fuera de CDS "
          f"{(cdscnt == 0).mean():.1%}; {nw} ventanas de {NV}; con > 10 % de repeticiones de 20 letras: {(frac_rep > .1).sum()} "
          f"({time.time() - t:.0f} s)")
    return s, rasgos, cdscnt, genes, en_modelo, rep20, nw, frac_rep


def etapa_prueba():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, rep20, nw, frac_rep = preparar()
    t = time.time()
    mod = Modelo(s, cdscnt, genes, en_modelo)
    decir(f"modelo ajustado: {len(mod.tramos)} tramos libres fuera de los genes, {mod.libre.sum()} letras libres, baja complejidad "
          f"copiada {mod.copiado_lc.sum()} ({time.time() - t:.1f} s)")
    rng = np.random.default_rng([SEMILLA, 0])
    t = time.time()
    F = mod.fabricar(rng, 3)
    tf = (time.time() - t)/3
    decir(f"fabricar: {tf:.1f} s por genoma (3 juntos)")
    # V0 (a) medida rápida contra directa, en ventanas de 200 de una fabricada (no se mira el real)
    W200 = ventanas(F[0], 200)[::997][:6]
    rap, _ = medir(W200)
    err = max(np.max(np.abs(rap[i] - medir_directo(W200[i]))/np.maximum(np.abs(medir_directo(W200[i])), 1e-12)) for i in range(6))
    decir(f"V0 rápida contra directa (6 ventanas de 200): error relativo máximo {err:.2e} -> {'pasa' if err < 1e-9 else 'FALLA'}")
    # V0 (b) proteínas
    ok = all(traduce_igual(F[v], genes) for v in range(3))
    decir(f"V0 proteínas idénticas en las 3 fabricadas: {'pasa' if ok else 'FALLA'}")
    # V0 (c) tablas: palabras de 6 fuera de los genes y uso de codones
    pos = np.flatnonzero(mod.libre)
    d_rf = [dvt_palabras(s, F[v], pos) for v in range(3)]
    d_ff = [dvt_palabras(F[0], F[1], pos), dvt_palabras(F[0], F[2], pos), dvt_palabras(F[1], F[2], pos)]
    c_rf = [dvt_codones(s, F[v], genes) for v in range(3)]
    c_ff = [dvt_codones(F[0], F[1], genes), dvt_codones(F[0], F[2], genes), dvt_codones(F[1], F[2], genes)]
    r1, r2 = np.mean(d_rf)/np.mean(d_ff), np.mean(c_rf)/np.mean(c_ff)
    decir(f"V0 palabras de 6 fuera de genes: DVT real-fab {np.mean(d_rf):.4f}, fab-fab {np.mean(d_ff):.4f}, cociente {r1:.2f} -> "
          f"{'pasa' if r1 <= 1.5 else 'FALLA'}")
    decir(f"V0 uso de codones: DVT real-fab {np.mean(c_rf):.5f}, fab-fab {np.mean(c_ff):.5f}, cociente {r2:.2f} -> "
          f"{'pasa' if r2 <= 1.5 else 'FALLA'}")
    # tiempo de la medida
    t = time.time()
    medir(ventanas(F[0])[:100])
    tm = (time.time() - t)/100*nw
    decir(f"medida: {tm:.0f} s por genoma completo (extrapolado de 100 ventanas)")
    tv = NFAB*(tf + tm)
    decir(f"extrapolación: validar ~{tv/60:.0f} min (20 fabricadas + V2); real ~{(tm*11 + 10*tf)/60:.0f} min "
          f"(real + 5 B + 10 de la escalera + mapas)")
    decir(f"tiempo total {time.time() - t0:.0f} s")


def etapa_validar():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, rep20, nw, frac_rep = preparar()
    mod = Modelo(s, cdscnt, genes, en_modelo)
    os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng([SEMILLA, 1])
    fab_c, fab_P = np.zeros((NFAB, nw, 3)), np.zeros((NFAB, nw, 3))
    for lote in range(0, NFAB, 5):
        t = time.time()
        F = mod.fabricar(rng, 5)
        assert all(traduce_igual(F[v], genes) for v in range(5))
        for v in range(5):
            np.save(os.path.join(CACHE, f"fab_{lote + v:02d}.npy"), F[v])
            fab_c[lote + v], fab_P[lote + v] = medir(ventanas(F[v]))
        decir(f"fabricadas {lote}-{lote + 4}: {time.time() - t:.0f} s")
    np.savez(os.path.join(CACHE, "fab_medidas.npz"), cerca=fab_c, P=fab_P)
    sin_rep = frac_rep <= .1
    # V1
    decir("\nV1 (seudo-real = fabricada i contra las otras 19):")
    buenas, ncal = 0, []
    for i in range(10):
        otras = np.delete(fab_c, i, 0)
        z = z0(fab_c[i], otras, sin_rep)
        zt = z0(fab_c[i], otras, np.ones(nw, bool))
        cal = calientes(z_ventanas(fab_c[i], otras))
        ncal.append(int(cal.any(1).sum()))
        buenas += bool(np.all(np.abs(z) <= 3))
        decir(f"  {i}: z0 sin rep {np.round(z, 2)}, con todas {np.round(zt, 2)}; ventanas calientes {ncal[-1]}")
    v1 = buenas >= 9 and np.mean(ncal) <= 1
    decir(f"V1: {buenas}/10 con |z0| <= 3 en las 3 señales; calientes en promedio {np.mean(ncal):.1f} -> {'PASA' if v1 else 'FALLA'}")
    # V2
    decir("\nV2 (potencia; seudo-real = fabricada 0, plantada en 30 ventanas):")
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    otras = fab_c[1:]
    rngp = np.random.default_rng([SEMILLA, 2])
    # (a) horquillas fuera de genes
    huecos = {}
    for a, b in mod.tramos:
        for x in range(a, b - 25 + 1, 25):
            w = x//NV
            if w < nw and (x + 25 - 1)//NV == w:
                huecos.setdefault(w, []).append(x)
    elegibles = [w for w, h in huecos.items() if len(h) >= 4]
    wa = rngp.choice(elegibles, 30, replace=False)
    decir(f"  (a) ventanas con >= 4 huecos de 25 letras fuera de genes: {len(elegibles)}; se plantan 30")
    mejor = 0
    for dosis in (1, 2, 4):
        Fp = F0.copy()
        for w in wa:
            for x in rngp.choice(huecos[w], dosis, replace=False):
                tallo = rngp.integers(0, 4, 10).astype(np.int8)
                Fp[x:x + 25] = np.concatenate([tallo, rngp.integers(0, 4, 5).astype(np.int8), rc(tallo)])
        mejor = max(mejor, informe_plantado(Fp, wa, fab_c[0], otras, sin_rep, f"(a) {dosis} horquilla(s) por ventana"))
    # (b) horquillas sinónimas en genes
    cubre = ventanas(en_modelo.astype(np.int8)).mean(1)
    wb = rngp.choice(np.flatnonzero(cubre >= .6), 30, replace=False)
    sinon = {aa: np.flatnonzero(AA_DE == aa) for aa in range(NAA)}
    for eps in (.5, 1.):
        Fp = F0.copy()
        cambios = 0
        for g in genes:
            if not np.isin(np.arange(g["a"], g["b"]) // NV, wb).any():
                continue
            sen = (Fp[g["a"]:g["b"]] if g["hebra"] == 1 else rc(Fp[g["a"]:g["b"]])).copy()
            ncod = sen.size//3
            j = 1
            while j + 20 + 8 < ncod - 1:
                k = int(rngp.integers(3, 9))
                ini_a, fin_b = 3*j, 3*(j + 20 + k)
                for cb in range(j + 10 + k, j + 20 + k):
                    if g["fijo"][cb] or rngp.random() > eps:
                        continue
                    q = 3*cb + 2
                    pos_gen = g["a"] + q if g["hebra"] == 1 else g["b"] - 1 - q
                    if pos_gen//NV not in wb:
                        continue
                    p = ini_a + fin_b - 1 - q
                    quiero = 3 - sen[p]
                    cands = [c for c in sinon[g["aa"][cb]] if c % 4 == quiero]
                    if cands:
                        c = int(rngp.choice(cands))
                        sen[3*cb:3*cb + 3] = (c//16, (c//4) % 4, c % 4)
                        cambios += 1
                j += 20 + k
            Fp[g["a"]:g["b"]] = sen if g["hebra"] == 1 else rc(sen)
        assert traduce_igual(Fp, genes)
        mejor = max(mejor, informe_plantado(Fp, wb, fab_c[0], otras, sin_rep, f"(b) eps {eps} ({cambios} codones cambiados)"))
    decir(f"V2: mejor fracción detectada {mejor:.0%} -> {'PASA (se puede ir al real)' if mejor >= .5 else 'NO LLEGA: se para antes del real'}")
    decir(f"\nVEREDICTO validación: V1 {'pasa' if v1 else 'FALLA'}, V2 {'pasa' if mejor >= .5 else 'no llega'}. "
          f"Tiempo total {time.time() - t0:.0f} s")


def informe_plantado(Fp, wsel, base, otras, sin_rep, etiqueta):
    real = base.copy()
    real[wsel] = medir(ventanas(Fp)[wsel])[0]
    z = z_ventanas(real, otras)
    cal = calientes(z).any(1)
    frac = cal[wsel].mean()
    decir(f"  {etiqueta}: detectadas {cal[wsel].sum()}/30 ({frac:.0%}); calientes fuera de las plantadas {cal.sum() - cal[wsel].sum()}; "
          f"z0 sin rep {np.round(z0(real, otras, sin_rep), 1)}; z medio en plantadas {np.round(z[wsel].mean(0), 1)}")
    return frac


def categorias(rasgos, cdscnt, rep20, lc, N, nw, n=NV):
    cats = {}

    def marcar(nombre, a, b):
        m = cats.setdefault(nombre, np.zeros(nw, bool))
        if a >= b or a//n >= nw:
            return
        m[a//n:min((b - 1)//n, nw - 1) + 1] = True
    for r in rasgos:
        for a, b in r["tramos"]:
            if r["tipo"] in ("tRNA", "rRNA", "ncRNA", "mobile_element", "rep_origin"):
                marcar(r["tipo"], a, b)
            elif r["tipo"] == "misc_feature":
                marcar("profago" if "prophage" in r["nota"] else "misc_otro", a, b)
        if r["tipo"] == "CDS":
            a, b = r["tramos"][0] if r["hebra"] == 1 else r["tramos"][-1]
            if r["hebra"] == 1:
                marcar("inicio_gen_150", a, min(a + 150, b))
            else:
                marcar("inicio_gen_150", max(b - 150, a), b)
            a2, b2 = r["tramos"][-1] if r["hebra"] == 1 else r["tramos"][0]
            zona = np.arange(b2, min(b2 + 100, N)) if r["hebra"] == 1 else np.arange(max(a2 - 100, 0), a2)
            zona = zona[cdscnt[zona] == 0]
            if zona.size:
                marcar("fin_gen_100", int(zona.min()), int(zona.max()) + 1)
    d = np.diff(np.concatenate([[0], (cdscnt == 0).astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a > 100:
            marcar("intergenico_100", a, b)
    for nombre, m in (("solape_CDS", cdscnt > 1), ("repeticion_20", rep20), ("baja_complejidad", lc & (cdscnt == 0))):
        cats[nombre] = ventanas(m.astype(np.int8), n).any(1)
    return cats


def etapa_real():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, rep20, nw, frac_rep = preparar()
    sin_rep = frac_rep <= .1
    fm = np.load(os.path.join(CACHE, "fab_medidas.npz"))
    fab_c, fab_P = fm["cerca"], fm["P"]
    W = ventanas(s)
    t = time.time()
    real_c, real_P = medir(W)
    decir(f"real medido ({time.time() - t:.0f} s)")
    rng = np.random.default_rng([SEMILLA, 3])
    B = np.zeros((5, nw, 3))
    for i in range(5):
        Wb = np.take_along_axis(W, np.argsort(rng.random(W.shape), 1), 1)
        B[i] = medir(Wb)[0]
    escal = {}
    for orden in (3, 4):
        mod = Modelo(s, cdscnt, genes, en_modelo, orden=orden)
        F = mod.fabricar(rng, 5)
        escal[orden] = np.array([medir(ventanas(F[v]))[0] for v in range(5)])
    decir(f"B y escalera ({time.time() - t:.0f} s)")
    np.savez(os.path.join(RES, "atlas_resto_real.npz"), real_c=real_c, real_P=real_P, B=B, m3=escal[3], m4=escal[4])
    # ---- paso 0
    decir("\nPASO 0 (¿queda orden cercano no básico?):")
    rngb = np.random.default_rng([SEMILLA, 4])
    for nombre, sel in (("SIN ventanas de repeticiones (criterio)", sin_rep), ("con todas las ventanas (descriptivo)", np.ones(nw, bool))):
        z = z0(real_c, fab_c, sel)
        idx = np.flatnonzero(sel)
        num = real_c[idx] - fab_c[:, idx].mean(0)
        den = real_c[idx] - B[:, idx].mean(0)
        F_ = num.sum(0)/den.sum(0)
        nb = idx.size//10
        bl = idx[:nb*10].reshape(nb, 10)
        bs = []
        for _ in range(2000):
            e = bl[rngb.integers(0, nb, nb)].ravel()
            e = np.searchsorted(idx, e)
            bs.append(num[e].sum(0)/den[e].sum(0))
        lo, hi = np.percentile(bs, [5, 95], 0)
        decir(f"  {nombre}, {sel.sum()} ventanas:")
        for si in range(3):
            esc = "; ".join(f"Markov {o}: {(real_c[idx, si].sum() - escal[o][:, idx, si].sum(1).mean())/den[:, si].sum():+.3f}"
                            for o in (3, 4))
            decir(f"    {SENALES[si]:18s} z0 {z[si]:+.1f}; real - B = {den[:, si].sum():.4g}; F (no básico) {F_[si]:+.3f} "
                  f"[{lo[si]:+.3f}, {hi[si]:+.3f}]; escalera (fracción sin explicar): {esc}; Markov 5: {F_[si]:+.3f}")
        if nombre.startswith("SIN"):
            ok = [abs(z[si]) > 3 and (lo[si] > 0 or hi[si] < 0) for si in range(3)]
            decir("  CRITERIO paso 0: " + ("QUEDA orden cercano no básico en " + ", ".join(SENALES[i] for i in range(3) if ok[i])
                                           if any(ok) else "no se ve orden no básico con esta potencia; cota = extremo superior de F"))
    # ---- paso 1
    decir("\nPASO 1 (¿dónde?):")
    z = z_ventanas(real_c, fab_c)
    zP = z_ventanas(real_P, fab_P)
    cal = calientes(z)
    hot = np.flatnonzero(cal.any(1))
    decir(f"  ventanas calientes: {hot.size} de {nw} (por señal: {cal.sum(0).tolist()}); positivas {int((z[cal] > 0).sum())}, "
          f"negativas {int((z[cal] < 0).sum())}")
    lc = baja_complejidad(s)
    cats = categorias(rasgos, cdscnt, rep20, lc, s.size, nw)
    filas = []
    if hot.size:
        fabs = [np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")) for i in range(NFAB)]
        _, _, mreal = medir(W[hot], mapas=True)
        mfab = np.mean([medir(ventanas(F)[hot], mapas=True)[2] for F in fabs], 0)
        sub_r = medir(W[hot].reshape(-1, 200))[0].reshape(hot.size, 10, 3)
        sub_f = np.array([medir(ventanas(F)[hot].reshape(-1, 200))[0].reshape(hot.size, 10, 3) for F in fabs])
        zsub = (sub_r - sub_f.mean(0))/np.maximum(sub_f.std(0, ddof=1), 1e-300)
        np.savez(os.path.join(RES, "atlas_resto_calientes.npz"), hot=hot, mapa_resto=mreal - mfab, zsub=zsub, z=z[hot], zP=zP[hot])
        nombres_gen = [(g["a"], g["b"], g["nombre"]) for g in genes]
        for j, w in enumerate(hot):
            si = int(np.argmax(np.abs(z[w]) * cal[w]))
            pk = int(np.argmax(np.abs(zsub[j, :, si])))
            mr = (mreal - mfab)[j, si]
            h1, h2 = np.unravel_index(np.argmax(np.abs(mr)), mr.shape)
            m3 = sum(mr[a - 1, b - 1] for a in range(3, H + 1, 3) for b in range(3, H + 1, 3))/max(mr.sum(), 1e-300)
            etiq = "visible desde pares" if abs(zP[w, si]) > 3 else "más allá de pares"
            a0 = w*NV + pk*200
            gn = sorted({n for a, b, n in nombres_gen if a < a0 + 200 and b > a0 and n})
            cs = [c for c, m in cats.items() if m[w]]
            filas.append((w, si, z[w, si], etiq, a0, h1 + 1, h2 + 1, m3, gn, cs))
            decir(f"  v{w} [{w*NV}-{(w + 1)*NV}) {SENALES[si]} z {z[w, si]:+.1f} (zP {zP[w, si]:+.1f}, {etiq}); pico en "
                  f"[{a0}-{a0 + 200}) zsub {zsub[j, pk, si]:+.1f}; casilla mayor ({h1 + 1},{h2 + 1}); fracción en múltiplos de 3 "
                  f"{m3:.2f}; genes {','.join(gn[:6]) or '-'}; categorías {','.join(cs) or 'NINGUNA'}")
    # ---- paso 2
    decir("\nPASO 2 (¿qué es? enriquecimiento contra 1000 corrimientos circulares):")
    if hot.size:
        rngc = np.random.default_rng([SEMILLA, 5])
        sh = rngc.integers(1, nw, 1000)
        for c, m in sorted(cats.items()):
            obs = m[hot].mean()
            nul = np.array([m[(hot + k) % nw].mean() for k in sh])
            p = (1 + (nul >= obs).sum())/1001
            decir(f"  {c:18s} calientes {obs:.2f} (fondo {m.mean():.2f}, nulo medio {nul.mean():.2f}); p {p:.3f}")
        nin = [f for f in filas if not f[9]]
        decir(f"  ventanas calientes sin ninguna categoría: {len(nin)}: " + ", ".join(f"v{f[0]}" for f in nin))
    decir(f"\nTiempo total {time.time() - t0:.0f} s")


# ======================================================================== medida tallo, ventanas de 500
NV2 = 500
H2T = 50


def medir_tallo(Wm):
    """T_w = suma de K_tallo(h1, h2), h1 = 1..3, h2 = 4..50 (pareo con wobble), por ventana."""
    from herramientas import tallos
    out = np.zeros(Wm.shape[0])
    for i, w in enumerate(Wm):
        r = tallos.medidas(w, h1max=3, h2max=H2T, pareo=tallos.GU)
        out[i] = np.nansum(r[0]["tallo"][:, 4:H2T + 1]) if r is not None else 0.0
    return out


def z_pred(real, fab):
    nf = fab.shape[0]
    return (real - fab.mean(0))/(np.maximum(fab.std(0, ddof=1), 1e-300)*np.sqrt(1 + 1/nf))


def calientes_t(z, gl):
    from scipy.stats import t as tdist
    p = 2*tdist.sf(np.abs(z), gl).ravel()
    o = np.argsort(p)
    m = p.size
    ok = p[o] <= 0.05*np.arange(1, m + 1)/m
    corte = np.zeros(m, bool)
    if ok.any():
        corte[o[:np.flatnonzero(ok).max() + 1]] = True
    return corte.reshape(z.shape)


def z_suma(real, fab, sel):
    S = real[sel].sum()
    Sf = fab[:, sel].sum(1)
    return (S - Sf.mean())/(Sf.std(ddof=1)*np.sqrt(1 + 1/Sf.size))


def preparar2():
    s, rasgos, cdscnt, genes, en_modelo, rep20, nw, frac_rep = preparar()
    nw2 = s.size//NV2
    rep2 = ventanas(rep20.astype(np.int8), NV2).mean(1)
    lc = baja_complejidad(s)
    cats = categorias(rasgos, cdscnt, rep20, lc, s.size, nw2, NV2)
    decir(f"ventanas de {NV2}: {nw2}; con > 10 % de repeticiones: {(rep2 > .1).sum()}; categorías: "
          + ", ".join(f"{c} {m.sum()}" for c, m in sorted(cats.items())))
    return s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats


def etapa_validar2():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = preparar2()
    mod = Modelo(s, cdscnt, genes, en_modelo)
    t = time.time()
    fabT = np.zeros((NFAB, nw2))
    for i in range(NFAB):
        fabT[i] = medir_tallo(ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV2))
        if i == 0:
            decir(f"medida tallo: {time.time() - t:.0f} s por genoma")
    np.save(os.path.join(CACHE, "fab_tallo.npy"), fabT)
    sin_rep = rep2 <= .1
    decir("\nV1 (seudo-real = fabricada i contra las otras 19):")
    buenas, ncal, ncat = 0, [], 0
    for i in range(10):
        otras = np.delete(fabT, i, 0)
        z = z_suma(fabT[i], otras, sin_rep)
        cal = calientes_t(z_pred(fabT[i], otras), otras.shape[0] - 1)
        zc = {c: z_suma(fabT[i], otras, m) for c, m in cats.items()}
        ncat += sum(abs(v) > 3 for v in zc.values())
        ncal.append(int(cal.sum()))
        buenas += abs(z) <= 3
        decir(f"  {i}: z0 {z:+.2f}; calientes {ncal[-1]}; categorías con |z| > 3: "
              + (", ".join(f"{c} {v:+.1f}" for c, v in zc.items() if abs(v) > 3) or "ninguna"))
    v1 = buenas >= 9 and np.mean(ncal) <= 1
    decir(f"V1: {buenas}/10 con |z0| <= 3; calientes en promedio {np.mean(ncal):.1f}; categorías con |z| > 3: {ncat} de "
          f"{10*len(cats)} -> {'PASA' if v1 else 'FALLA'}" + (" (aviso: más de 1 categoría falsa)" if ncat > 1 else ""))
    decir("\nV2 (seudo-real = fabricada 0):")
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    otras = fabT[1:]
    rngp = np.random.default_rng([SEMILLA, 6])
    huecos = {}
    for a, b in mod.tramos:
        for x in range(a, b - 25 + 1, 25):
            w = x//NV2
            if w < nw2 and (x + 24)//NV2 == w:
                huecos.setdefault(w, []).append(x)

    def plantar_horquillas(F, ws, dosis):
        Fp = F.copy()
        for w in ws:
            for x in rngp.choice(huecos[w], dosis, replace=False):
                tallo = rngp.integers(0, 4, 10).astype(np.int8)
                Fp[x:x + 25] = np.concatenate([tallo, rngp.integers(0, 4, 5).astype(np.int8), rc(tallo)])
        return Fp

    def informe(Fp, ws, etiqueta, nplant):
        real = fabT[0].copy()
        real[ws] = medir_tallo(ventanas(Fp, NV2)[ws])
        cal = calientes_t(z_pred(real, otras), otras.shape[0] - 1)
        sel = np.zeros(nw2, bool)
        sel[ws] = True
        zs = z_suma(real, otras, sel)
        frac = cal[ws].mean()
        decir(f"  {etiqueta}: detectadas {cal[ws].sum()}/{nplant} ({frac:.0%}); calientes fuera {cal.sum() - cal[ws].sum()}; "
              f"z sumado de las plantadas {zs:+.1f}; z0 sin rep {z_suma(real, otras, sin_rep):+.1f}")
        return frac, zs
    eleg2 = [w for w, h in huecos.items() if len(h) >= 2]
    wa = rngp.choice(eleg2, 30, replace=False)
    mejor = 0
    for dosis in (1, 2):
        mejor = max(mejor, informe(plantar_horquillas(F0, wa, dosis), wa, f"(a) {dosis} horquilla(s) por ventana", 30)[0])
    cubre = ventanas(en_modelo.astype(np.int8), NV2).mean(1)
    wb = rngp.choice(np.flatnonzero(cubre >= .9), 30, replace=False)
    sinon = {aa: np.flatnonzero(AA_DE == aa) for aa in range(NAA)}
    for eps in (.5, 1.):
        Fp = F0.copy()
        cambios = 0
        for g in genes:
            if not np.isin(np.arange(g["a"], g["b"]) // NV2, wb).any():
                continue
            sen = (Fp[g["a"]:g["b"]] if g["hebra"] == 1 else rc(Fp[g["a"]:g["b"]])).copy()
            ncod = sen.size//3
            j = 1
            while j + 20 + 8 < ncod - 1:
                k = int(rngp.integers(3, 9))
                ini_a, fin_b = 3*j, 3*(j + 20 + k)
                for cb in range(j + 10 + k, j + 20 + k):
                    if g["fijo"][cb] or rngp.random() > eps:
                        continue
                    q = 3*cb + 2
                    pos_gen = g["a"] + q if g["hebra"] == 1 else g["b"] - 1 - q
                    if pos_gen//NV2 not in wb:
                        continue
                    quiero = 3 - sen[ini_a + fin_b - 1 - q]
                    cands = [c for c in sinon[g["aa"][cb]] if c % 4 == quiero]
                    if cands:
                        c = int(rngp.choice(cands))
                        sen[3*cb:3*cb + 3] = (c//16, (c//4) % 4, c % 4)
                        cambios += 1
                j += 20 + k
            Fp[g["a"]:g["b"]] = sen if g["hebra"] == 1 else rc(sen)
        assert traduce_igual(Fp, genes)
        mejor = max(mejor, informe(Fp, wb, f"(b) eps {eps} ({cambios} codones)", 30)[0])
    wc = rngp.choice(list(huecos), 200, replace=False)
    _, zc = informe(plantar_horquillas(F0, wc, 1), wc, "(c) 1 horquilla en 200 ventanas", 200)
    v2 = mejor >= .5 or zc > 3
    decir(f"V2: mejor fracción por ventana {mejor:.0%}; z sumado (c) {zc:+.1f} -> {'PASA' if v2 else 'NO LLEGA'}")
    decir(f"\nVEREDICTO validación 2: V1 {'pasa' if v1 else 'FALLA'}, V2 {'pasa' if v2 else 'no llega'}. "
          f"Tiempo total {time.time() - t0:.0f} s")


def etapa_prueba2():
    t0 = time.time()
    F = np.load(os.path.join(CACHE, "fab_00.npy"))
    W = ventanas(F, NV2)
    t = time.time()
    medir_tallo(W[:200])
    decir(f"tallo: {(time.time() - t)/200*W.shape[0]:.0f} s por genoma (extrapolado de 200 ventanas); total {time.time() - t0:.0f} s")


def etapa_real2():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = preparar2()
    sin_rep = rep2 <= .1
    fabT = np.load(os.path.join(CACHE, "fab_tallo.npy"))
    W = ventanas(s, NV2)
    t = time.time()
    real = medir_tallo(W)
    decir(f"real medido ({time.time() - t:.0f} s)")
    rng = np.random.default_rng([SEMILLA, 13])
    B = np.zeros((5, nw2))
    for i in range(5):
        B[i] = medir_tallo(np.take_along_axis(W, np.argsort(rng.random(W.shape), 1), 1))
    escal = {}
    for orden in (3, 4):
        mod = Modelo(s, cdscnt, genes, en_modelo, orden=orden)
        F = mod.fabricar(rng, 5)
        escal[orden] = np.array([medir_tallo(ventanas(F[v], NV2)) for v in range(5)])
        del F
    decir(f"B y escalera ({time.time() - t:.0f} s)")
    np.savez(os.path.join(RES, "atlas_resto_real2.npz"), real=real, B=B, m3=escal[3], m4=escal[4])
    # ---- paso 0
    decir("\nPASO 0 (¿queda orden de tallos no básico?):")
    rngb = np.random.default_rng([SEMILLA, 14])
    for nombre, sel in (("SIN ventanas de repeticiones (criterio)", sin_rep), ("con todas las ventanas (descriptivo)",
                                                                             np.ones(nw2, bool))):
        z = z_suma(real, fabT, sel)
        idx = np.flatnonzero(sel)
        num = real[idx] - fabT[:, idx].mean(0)
        den = real[idx] - B[:, idx].mean(0)
        F_ = num.sum()/den.sum()
        nb = idx.size//40
        bl = np.arange(nb*40).reshape(nb, 40)
        bs = [num[e].sum()/den[e].sum() for e in (bl[rngb.integers(0, nb, nb)].ravel() for _ in range(2000))]
        lo, hi = np.percentile(bs, [5, 95])
        esc = "; ".join(f"Markov {o}: {(real[idx].sum() - escal[o][:, idx].sum(1).mean())/den.sum():+.3f}" for o in (3, 4))
        decir(f"  {nombre}, {sel.sum()} ventanas: z0 {z:+.2f}; S real {real[idx].sum():.4g}, fab {fabT[:, idx].sum(1).mean():.4g} "
              f"(sd {fabT[:, idx].sum(1).std(ddof=1):.3g}), B {B[:, idx].sum(1).mean():.4g}; F (no básico) {F_:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]; escalera (fracción sin explicar): {esc}; Markov 5: {F_:+.3f}")
        if nombre.startswith("SIN"):
            ok = abs(z) > 3 and (lo > 0 or hi < 0)
            decir("  CRITERIO paso 0: " + ("QUEDA orden de tallos no básico" if ok else
                                           "no se ve orden de tallos no básico con esta potencia; cota = extremo de F"))
    # ---- paso 1
    decir("\nPASO 1 (¿dónde?):")
    zw = z_pred(real, fabT)
    cal = calientes_t(zw, NFAB - 1)
    hot = np.flatnonzero(cal)
    decir(f"  ventanas calientes: {hot.size} de {nw2}; positivas {int((zw[hot] > 0).sum())}, negativas {int((zw[hot] < 0).sum())}")
    if hot.size:
        fabs = [np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")) for i in range(NFAB)]
        rc_, rp_ = medir(W[hot])
        fc = np.array([medir(ventanas(F, NV2)[hot]) for F in fabs])
        del fabs
        zc = (rc_ - fc[:, 0].mean(0))/np.maximum(fc[:, 0].std(0, ddof=1), 1e-300)
        zp = (rp_ - fc[:, 1].mean(0))/np.maximum(fc[:, 1].std(0, ddof=1), 1e-300)
        nombres_gen = [(g["a"], g["b"], g["nombre"]) for g in genes]
        for j, w in enumerate(hot):
            a0 = w*NV2
            gn = sorted({n for a, b, n in nombres_gen if a < a0 + NV2 and b > a0 and n})
            cs = [c for c, m in cats.items() if m[w]]
            et = ("traslados" if np.abs(zc[j]).max() > 3 else "sin traslados") + ", " + \
                 ("visible desde pares" if np.abs(zp[j]).max() > 3 else "más allá de pares")
            decir(f"  v{w} [{a0}-{a0 + NV2}) z {zw[w]:+.1f}; {et} (z cerca máx {np.abs(zc[j]).max():.1f}, z P máx "
                  f"{np.abs(zp[j]).max():.1f}); genes {','.join(gn[:6]) or '-'}; categorías {','.join(cs) or 'NINGUNA'}")
    # ---- paso 2
    decir("\nPASO 2 (¿qué es?) z sumado por categoría (todas sus ventanas), contra las 20 fabricadas:")
    for c, m in sorted(cats.items()):
        decir(f"  {c:18s} {m.sum():5d} ventanas: z sumado {z_suma(real, fabT, m):+.2f}; resto medio por ventana "
              f"{(real[m] - fabT[:, m].mean(0)).mean():+.3g} (sd fab por ventana {fabT[:, m].std(0, ddof=1).mean():.3g})")
    zf = z_suma(real, fabT, cats["fin_gen_100"])
    decir(f"  CHEQUEO POSITIVO fijado (fin_gen_100 > 3): z {zf:+.2f} -> {'SE CUMPLE' if zf > 3 else 'no se cumple'}")
    ninguna = ~np.any([m for m in cats.values()], 0)
    arn = cats["tRNA"] | cats["rRNA"] | cats["ncRNA"]
    decir(f"  descriptivo: ventanas sin ninguna categoría ({ninguna.sum()}): z sumado {z_suma(real, fabT, ninguna):+.2f}")
    decir(f"  descriptivo: fin_gen_100 sin ARN ({(cats['fin_gen_100'] & ~arn).sum()}): z sumado "
          f"{z_suma(real, fabT, cats['fin_gen_100'] & ~arn):+.2f}; resto del genoma fuera de fin_gen_100 "
          f"({(~cats['fin_gen_100']).sum()}): {z_suma(real, fabT, ~cats['fin_gen_100']):+.2f}")
    if hot.size >= 5:
        decir("  enriquecimiento de calientes contra 1000 corrimientos circulares:")
        rngc = np.random.default_rng([SEMILLA, 15])
        sh = rngc.integers(1, nw2, 1000)
        for c, m in sorted(cats.items()):
            obs = m[hot].mean()
            nul = np.array([m[(hot + k) % nw2].mean() for k in sh])
            decir(f"    {c:18s} calientes {obs:.2f} (fondo {m.mean():.2f}); p {(1 + (nul >= obs).sum())/1001:.3f}")
    decir(f"\nTiempo total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "prueba"
    os.makedirs(RES, exist_ok=True)
    _log = open(os.path.join(RES, f"atlas_resto_{etapa}.log"), "a")
    decir(f"=== atlas_resto {etapa} · {time.strftime('%Y-%m-%d %H:%M')} ===")
    {"prueba": etapa_prueba, "validar": etapa_validar, "real": etapa_real, "prueba2": etapa_prueba2,
     "validar2": etapa_validar2, "real2": etapa_real2}[etapa]()
