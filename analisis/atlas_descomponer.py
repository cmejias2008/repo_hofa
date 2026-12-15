"""Exceso de tallos al final de los genes de E. coli: cuánto corresponde a elementos conocidos (medida U^3-tallo).

Método. Cada capa de elementos conocidos se borra del genoma real: sus letras se reemplazan por las de un genoma fabricado nuevo del
mismo modelo básico (atlas_resto.py). Después se vuelve a medir y se compara con las 20 fabricadas. Capas acumulativas:
 C0   nada borrado;
 C1a  terminadores de RegulonDB (datos/regulondb/TerminatorSet.gff3,
      https://regulondb.ccg.unam.mx/media/raw/gff3/TerminatorSet.gff3);
 C1b  + terminadores hallados por regla: tallo de al menos 6 pares, al menos 5 de ellos G-C, y al menos 4 T en las 8 letras siguientes
      (4 A en las 8 anteriores si está en la hebra -);
 C3   + elementos REP: palabras de 20 letras que aparecen 3 o más veces, fuera de los CDS y dentro de un palíndromo complementario.
      Se excluyen las zonas de más de 300 letras y las que caen sobre todo en ARN anotado o elementos móviles.
La fracción explicada por una capa es la baja del exceso respecto de la capa anterior, dividida por el exceso de C0. Su intervalo al
90 % sale de un bootstrap por bloques de 40 ventanas (20 kb). Cada borrado se repite con las zonas agrandadas en 20 letras por lado.

Criterio: queda exceso sin asignar si en C3 el z sumado (final de gen + intergénico) es > 3 con zonas normales y con zonas agrandadas.

Validación
 V1: en una fabricada, borrar zonas al azar del mismo tamaño cambia el z sumado en a lo más 1,5 en 9 de 10 repeticiones.
 V2: se plantan horquillas con y sin cola de T. Tras borrar por regla, las primeras deben quedar en |z| <= 1,5 y las segundas en
     z >= 2,5. La regla borra también una parte de los tallos sin cola, así que el resto C3 está subestimado.

Etapas: diag, validar, real, lista (ventanas de C3 que más aportan).
Uso:  python analisis/atlas_descomponer.py <etapa>   (requiere las etapas validar, validar2 y real2 de atlas_resto.py)
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np                                                 # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "analisis"))
import atlas_resto as ar                                           # noqa: E402

RES = ar.RES
CACHE = ar.CACHE
NV2 = ar.NV2
NFAB = ar.NFAB
SEMILLA = 20261214
GFF = os.path.join(RAIZ, "datos", "regulondb", "TerminatorSet.gff3")
# regla (B): valores elegidos en la etapa diag
REGLA_B = dict(kmin=6, gcmin=5, tmin=4)
_log = None


def decir(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    if _log:
        _log.write(t + "\n")
        _log.flush()


def bajar_prioridad():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception as e:                                       # noqa: BLE001
        decir(f"(no se pudo bajar la prioridad: {e})")


# ======================================================================== zonas
def mascara(zonas, N, pad=0):
    d = np.zeros(N + 1, np.int32)
    for a, b in zonas:
        a, b = max(a - pad, 0), min(b + pad, N)
        if b > a:
            d[a] += 1
            d[b] -= 1
    return np.cumsum(d[:N]) > 0


def tramos(m):
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def regulondb():
    """[(a, b, tipo, hebra, nombre)] base 0, semiabiertos."""
    out = []
    for linea in open(GFF):
        if linea.startswith("#") or not linea.strip():
            continue
        c = linea.rstrip("\n").split("\t")
        at = dict(x.split("=", 1) for x in c[8].split(";") if "=" in x)
        out.append((int(c[3]) - 1, int(c[4]), at.get("Type", ""), 1 if c[6] == "+" else -1, at.get("name", "")))
    return out


def horquillas(s, kmin, Lmin=3, Lmax=13, K=20, span_max=None):
    """Tallos perfectos (Watson-Crick + G-T) desde el lazo hacia afuera. Devuelve arrays p (último del brazo izquierdo), L (lazo),
    k (pares), gc (pares G-C), con k >= kmin. Brazo izquierdo [p-k+1, p], lazo [p+1, p+L], brazo derecho [p+L+1, p+L+k]."""
    N = s.size
    x = s.astype(np.int16)
    P, LL, KK, GG = [], [], [], []
    for L in range(Lmin, Lmax + 1):
        p = np.arange(K, N - L - 1 - K)
        q = p + L + 1
        vivo = np.ones(p.size, bool)
        k = np.zeros(p.size, np.int16)
        gc = np.zeros(p.size, np.int16)
        for j in range(K):
            if span_max is not None and 2*(j + 1) + L > span_max:
                break
            a, b = x[p - j], x[q + j]
            par = (a + b == 3) | ((a == 2) & (b == 3)) | ((a == 3) & (b == 2))
            vivo &= par
            if not vivo.any():
                break
            k += vivo
            gc += vivo & (((a == 1) & (b == 2)) | ((a == 2) & (b == 1)))
        sel = k >= kmin
        P.append(p[sel]); LL.append(np.full(sel.sum(), L, np.int16)); KK.append(k[sel]); GG.append(gc[sel])
    return np.concatenate(P), np.concatenate(LL), np.concatenate(KK), np.concatenate(GG)


def terminadores_regla(s, kmin, gcmin, tmin, hp=None):
    """Zonas (a, b) de la regla (B): tallo >= kmin pares con >= gcmin G-C, lazo 3-13, cola >= tmin T en 8 (hebra +) o >= tmin A
    en las 8 anteriores (hebra -). La zona incluye la cola."""
    N = s.size
    p, L, k, gc = hp if hp is not None else horquillas(s, kmin)
    ok = (k >= kmin) & (gc >= gcmin)
    p, L, k = p[ok].astype(np.int64), L[ok].astype(np.int64), k[ok].astype(np.int64)
    cT = np.concatenate([[0], np.cumsum(s == 3)])
    cA = np.concatenate([[0], np.cumsum(s == 0)])
    fin = p + L + k + 1                                   # una después del brazo derecho
    ini = p - k + 1
    f2 = np.minimum(fin + 8, N)
    i2 = np.maximum(ini - 8, 0)
    mas = (cT[f2] - cT[fin]) >= tmin
    menos = (cA[ini] - cA[i2]) >= tmin
    zonas = [(int(a), int(b)) for a, b in zip(ini[mas], f2[mas])] + [(int(a), int(b)) for a, b in zip(i2[menos], fin[menos])]
    return zonas


def rep_zonas(s, cdscnt, rep20, hp8=None, excluir=None):
    """REP operativos: tramos de palabras de 20 letras repetidas (>= 3 veces) fuera de CDS que tocan un palíndromo con tallo >= 8
    pares dentro de 40 letras. Devuelve zonas (componentes de la unión tramo + tallos que lo tocan) y el número de tramos."""
    N = s.size
    p, L, k, _ = hp8 if hp8 is not None else horquillas(s, 8, Lmin=3, Lmax=24, span_max=40)
    p, L, k = p.astype(np.int64), L.astype(np.int64), k.astype(np.int64)
    mhp = mascara(zip(p - k + 1, p + L + k + 1), N)
    mrep = rep20 & (cdscnt == 0)
    union = mhp | mrep
    zonas, ncopias = [], 0
    for a, b in tramos(union):
        if b - a > 300 or (excluir is not None and excluir[a:b].mean() > .5):
            continue
        if mrep[a:b].any() and mhp[a:b].any():
            # sólo cuenta si el tallo toca el tramo repetido (están en el mismo componente)
            zonas.append((a, b))
            ncopias += len(tramos(mrep[a:b]))
    return zonas, ncopias


# ======================================================================== medir y comparar
def base():
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = ar.preparar2()
    rep20 = ar.repeticiones20(s)
    fabT = np.load(os.path.join(CACHE, "fab_tallo.npy"))
    real0 = np.load(os.path.join(RES, "atlas_resto_real2.npz"))["real"]
    sel = cats["fin_gen_100"] | cats["intergenico_100"]
    return s, rasgos, cdscnt, genes, en_modelo, nw2, cats, rep20, fabT, real0, sel


def fresca(i, s, cdscnt, genes, en_modelo):
    """Genoma fabricado nuevo i (semillas distintas de las 20 de referencia), en caché."""
    ruta = os.path.join(CACHE, f"desc_fresca_{i:02d}.npy")
    if os.path.exists(ruta):
        return np.load(ruta)
    t = time.time()
    mod = ar.Modelo(s, cdscnt, genes, en_modelo)
    F = mod.fabricar(np.random.default_rng([SEMILLA, 100 + i]), 1)[0]
    assert ar.traduce_igual(F, genes)
    np.save(ruta, F)
    decir(f"  (fabricada fresca {i}: {time.time() - t:.0f} s)")
    return F


def borrar_y_medir(G, Rf, m, medido0):
    """Reemplaza las letras de G en la máscara m por las de Rf y re-mide sólo las ventanas tocadas. Devuelve (medida, G2)."""
    G2 = G.copy()
    G2[m] = Rf[m]
    nw = medido0.size
    tocadas = np.flatnonzero(ar.ventanas(m.astype(np.int8), NV2).any(1))
    tocadas = tocadas[tocadas < nw]
    out = medido0.copy()
    if tocadas.size:
        out[tocadas] = ar.medir_tallo(ar.ventanas(G2, NV2)[tocadas])
    return out, G2


def resumen(medida, fabT, sel):
    exc = medida[sel] - fabT[:, sel].mean(0)
    return exc.sum(), ar.z_suma(medida, fabT, sel)


def bootstrap_fracciones(estados, fabT, sel, rng, B=2000, bloque=40):
    """estados: lista de medidas (C0, C1, ...). Fracción explicada por cada paso con intervalo al 90 % por bloques."""
    nw = sel.size
    nb = nw//bloque
    E = np.array([np.where(sel, m - fabT.mean(0), 0.0)[:nb*bloque].reshape(nb, bloque).sum(1) for m in estados])  # (k, nb)
    frac = (E[:-1].sum(1) - E[1:].sum(1))/E[0].sum()
    bs = []
    for _ in range(B):
        idx = rng.integers(0, nb, nb)
        Eb = E[:, idx].sum(1)
        bs.append((Eb[:-1] - Eb[1:])/Eb[0])
    lo, hi = np.percentile(np.array(bs), [5, 95], axis=0)
    return frac, lo, hi


# ======================================================================== etapas
def etapa_diag():
    """V0 + elección de la regla (B) con una fabricada y la lista (A); tiempos. No mira la medida en el real (salvo V0)."""
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, cats, rep20, fabT, real0, sel = base()
    N = s.size
    # V0: el tallo medido aquí reproduce real2
    rng = np.random.default_rng([SEMILLA, 1])
    w = rng.choice(nw2, 50, replace=False)
    t = time.time()
    r = ar.medir_tallo(ar.ventanas(s, NV2)[w])
    dif = np.max(np.abs(r - real0[w])/np.maximum(np.abs(real0[w]), 1e-12))
    decir(f"V0: tallo de 50 ventanas aquí vs real2: diferencia relativa máx {dif:.2e} -> {'OK' if dif < 1e-9 else 'FALLA'} "
          f"({(time.time() - t)/50*1000:.0f} ms por ventana)")
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    t = time.time()
    Rf = fresca(0, s, cdscnt, genes, en_modelo)
    decir(f"fresca 0 lista ({time.time() - t:.0f} s); difiere de fab_00 en {(Rf != F0).mean():.1%} de las letras")
    # lista (A)
    rdb = regulondb()
    nc = cdscnt == 0
    fuera = np.mean([nc[a:b].mean() > .5 for a, b, *_ in rdb])
    mA = mascara([(a, b) for a, b, *_ in rdb], N)
    decir(f"(A) RegulonDB: {len(rdb)} terminadores; {fuera:.0%} con la mayoría de sus letras fuera de CDS; cubren {mA.sum()} letras "
          f"({mA[nc].mean():.2%} de las letras fuera de CDS); largo mediano {np.median([b - a for a, b, *_ in rdb]):.0f}")
    # regla (B): cobertura en una fabricada (fab_00) y recuperación de la lista (A) en el real
    t = time.time()
    hpF = horquillas(F0, 4)
    hpR = horquillas(s, 4)
    decir(f"horquillas (k >= 4): fab {hpF[0].size}, real {hpR[0].size} ({time.time() - t:.0f} s)")
    rho_ind = [(a, b) for a, b, tipo, *_ in rdb if tipo == "rho-independent"]
    decir("regla (B): kmin gcmin tmin | cobertura fuera de CDS en fab_00 | en real (descriptivo) | RegulonDB independientes "
          "de Rho tocados")
    for kmin in (4, 5, 6, 7):
        for gcmin in (2, 3, 4, 5):
            if gcmin > kmin:
                continue
            for tmin in (3, 4):
                zF = terminadores_regla(F0, kmin, gcmin, tmin, hpF)
                zR = terminadores_regla(s, kmin, gcmin, tmin, hpR)
                mF, mR = mascara(zF, N), mascara(zR, N)
                rec = np.mean([mR[a:b].any() for a, b in rho_ind])
                decir(f"  {kmin} {gcmin} {tmin} | {mF[nc].mean():6.2%} ({len(zF)}) | {mR[nc].mean():6.2%} ({len(zR)}) | "
                      f"{rec:.0%}")
    # REP
    t = time.time()
    zr, ncop = rep_zonas(s, cdscnt, rep20)
    mr = mascara(zr, N)
    zrF, ncopF = rep_zonas(F0, cdscnt, ar.repeticiones20(F0))
    decir(f"REP operativos: real {len(zr)} zonas, {ncop} tramos repetidos, {mr.sum()} letras ({mr[nc].mean():.2%} fuera de CDS); "
          f"en fab_00 {len(zrF)} zonas ({time.time() - t:.0f} s)")
    decir(f"Tiempo total {time.time() - t0:.0f} s")


def anotado_arn_movil(rasgos, N):
    m = np.zeros(N, bool)
    for r in rasgos:
        if r["tipo"] in ("rRNA", "tRNA", "ncRNA", "mobile_element"):
            for a, b in r["tramos"]:
                m[a:b] = True
    return m


_EXCL = {}


def capas(s, cdscnt, rep20, pad=0):
    N = s.size
    if N not in _EXCL:
        _EXCL[N] = anotado_arn_movil(ar.leer_rasgos(), N)
    mA = mascara([(a, b) for a, b, *_ in regulondb()], N, pad)
    mB = mascara(terminadores_regla(s, **REGLA_B), N, pad)
    zr, ncop = rep_zonas(s, cdscnt, rep20, excluir=_EXCL[N])
    mR = mascara(zr, N, pad)
    return mA, mB, mR, ncop


def etapa_validar():
    t0 = time.time()
    assert REGLA_B["kmin"] is not None, "falta fijar la regla (B)"
    s, rasgos, cdscnt, genes, en_modelo, nw2, cats, rep20, fabT, real0, sel = base()
    N = s.size
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    otras = fabT[1:]
    m0 = fabT[0]
    rng = np.random.default_rng([SEMILLA, 2])
    nc = np.flatnonzero(cdscnt == 0)
    # tamaños de las zonas reales C1 + C2 (todas las capas juntas: el caso más exigente)
    mA, mB, mR, _ = capas(s, cdscnt, rep20)
    largos = [b - a for a, b in tramos(mA | mB | mR)]
    decir(f"V1: {len(largos)} zonas, {sum(largos)} letras (las de C1a + C1b + C2 en el real), puestas al azar fuera de CDS")
    z_antes = ar.z_suma(m0, otras, sel)
    buenas = 0
    for rep in range(10):
        Rf = fresca(1 + rep % 3, s, cdscnt, genes, en_modelo)
        ini = rng.choice(nc, len(largos))
        m = mascara(zip(ini, ini + np.array(largos)), N)
        med, _ = borrar_y_medir(F0, Rf, m, m0)
        dz = ar.z_suma(med, otras, sel) - z_antes
        buenas += abs(dz) <= 1.5
        decir(f"  {rep}: dz {dz:+.2f}")
    v1 = buenas >= 9
    decir(f"V1: {buenas}/10 con |dz| <= 1,5 -> {'PASA' if v1 else 'FALLA'}")
    # V2
    decir("\nV2: 300 horquillas con cola de T al final de genes + 400 sin cola en lo intergénico (en fab_00)")
    rngp = np.random.default_rng([SEMILLA, 3])
    ends = []
    for g in genes:
        if g["hebra"] == 1:
            a = g["b"] + 5
            if a + 31 <= N and (cdscnt[a:a + 31] == 0).all():
                ends.append((a, 1))
        else:
            b = g["a"] - 5
            if b - 31 >= 0 and (cdscnt[b - 31:b] == 0).all():
                ends.append((b - 31, -1))
    inter = [x for a, b in tramos(cdscnt == 0) if b - a > 100 for x in range(a + 40, b - 40 - 31, 60)]

    def construir(cola):
        tallo = np.where(rngp.random(10) < .7, rngp.choice([1, 2], 10), rngp.choice([0, 3], 10)).astype(np.int8)
        lazo = rngp.integers(0, 4, 5).astype(np.int8)
        c = np.full(6, 3, np.int8) if cola else rngp.choice([0, 1, 2], 6).astype(np.int8)
        return np.concatenate([tallo, lazo, ar.rc(tallo), c])
    Fp = F0.copy()
    usadas = set()
    wT, wU = [], []
    for x, h in (ends[i] for i in rngp.permutation(len(ends))):
        w = x//NV2
        if w in usadas or (x + 30)//NV2 != w or len(wT) >= 300:
            continue
        hp = construir(True)
        Fp[x:x + 31] = hp if h == 1 else ar.rc(hp)
        usadas.add(w); wT.append(w)
    for x in (inter[i] for i in rngp.permutation(len(inter))):
        w = x//NV2
        if w in usadas or (x + 30)//NV2 != w or len(wU) >= 400:
            continue
        Fp[x:x + 31] = construir(False)
        usadas.add(w); wU.append(w)
    tocadas = np.array(sorted(usadas))
    medP = m0.copy()
    medP[tocadas] = ar.medir_tallo(ar.ventanas(Fp, NV2)[tocadas])
    sT, sU = np.zeros(nw2, bool), np.zeros(nw2, bool)
    sT[wT] = True
    sU[wU] = True
    decir(f"  plantadas: con cola {len(wT)}, sin cola {len(wU)}; ANTES de borrar: z con cola {ar.z_suma(medP, otras, sT):+.2f}, "
          f"sin cola {ar.z_suma(medP, otras, sU):+.2f}")
    mB = mascara(terminadores_regla(Fp, **REGLA_B), N)
    Rf = fresca(0, s, cdscnt, genes, en_modelo)
    med2, _ = borrar_y_medir(Fp, Rf, mB, medP)
    zT, zU = ar.z_suma(med2, otras, sT), ar.z_suma(med2, otras, sU)
    v2 = abs(zT) <= 1.5 and zU >= 2.5
    decir(f"  DESPUÉS de borrar con la regla (B) ({mB.sum()} letras borradas): z con cola {zT:+.2f} (pide |z| <= 1,5), sin cola "
          f"{zU:+.2f} (pide >= 2,5) -> {'PASA' if v2 else 'FALLA'}")
    decir(f"\nVEREDICTO validación: V1 {'pasa' if v1 else 'FALLA'}, V2 {'pasa' if v2 else 'FALLA'}. Tiempo {time.time() - t0:.0f} s")


def etapa_real():
    t0 = time.time()
    assert REGLA_B["kmin"] is not None
    s, rasgos, cdscnt, genes, en_modelo, nw2, cats, rep20, fabT, real0, sel = base()
    N = s.size
    Rf = fresca(0, s, cdscnt, genes, en_modelo)
    nc = cdscnt == 0
    resultados = {}
    for pad in (0, 20):
        mA, mB, mR, ncop = capas(s, cdscnt, rep20, pad)
        decir(f"\n=== zonas {'normales' if pad == 0 else 'agrandadas en ±20 letras'} ===")
        decir(f"  letras: (A) {mA.sum()}, (B) {mB.sum()} ({(mB & ~mA).sum()} fuera de (A)), REP {mR.sum()} ({ncop} tramos repetidos); "
              f"fracción de las letras fuera de CDS borradas al final: {(mA | mB | mR)[nc].mean():.1%}")
        orden = [("C0 nada", np.zeros(N, bool)), ("C1a RegulonDB", mA), ("C1b + regla (B)", mA | mB),
                 ("C2 + REP = C3 resto", mA | mB | mR)]
        estados = []
        for nombre, m in orden:
            med, _ = borrar_y_medir(s, Rf, m, real0)
            estados.append(med)
            e, z = resumen(med, fabT, sel)
            decir(f"  {nombre:22s} exceso {e:+8.1f}  z sumado {z:+.2f}   (fin_gen {ar.z_suma(med, fabT, cats['fin_gen_100']):+.2f}, "
                  f"intergénico {ar.z_suma(med, fabT, cats['intergenico_100']):+.2f}, fuera {ar.z_suma(med, fabT, ~sel):+.2f})")
        fr, lo, hi = bootstrap_fracciones(estados, fabT, sel, np.random.default_rng([SEMILLA, 4 + pad]))
        for (nombre, _), f, a, b in zip(orden[1:], fr, lo, hi):
            decir(f"  fracción explicada por {nombre:22s} {f:+.2f} [{a:+.2f}, {b:+.2f}]")
        resultados[pad] = (estados, ar.z_suma(estados[-1], fabT, sel))
        medC3p, _ = borrar_y_medir(s, Rf, mA | mR, real0)
        decir(f"  descriptivo, C3' = RegulonDB + REP, sin la regla (B): exceso {resumen(medC3p, fabT, sel)[0]:+8.1f}  "
              f"z sumado {ar.z_suma(medC3p, fabT, sel):+.2f}")
        # orden inverso (descriptivo)
        inv = [("REP primero", mR), ("+ regla (B)", mR | mB), ("+ RegulonDB", mR | mB | mA)]
        txt = []
        for nombre, m in inv:
            med, _ = borrar_y_medir(s, Rf, m, real0)
            txt.append(f"{nombre} z {ar.z_suma(med, fabT, sel):+.2f}")
        decir("  orden inverso (descriptivo): " + "; ".join(txt))
        # (A) después de (B) contra (B) solo
        medB, _ = borrar_y_medir(s, Rf, mB, real0)
        decir(f"  sólo regla (B): z {ar.z_suma(medB, fabT, sel):+.2f}; sólo RegulonDB: "
              f"{ar.z_suma(borrar_y_medir(s, Rf, mA, real0)[0], fabT, sel):+.2f}")
    arn = cats["tRNA"] | cats["rRNA"] | cats["ncRNA"]
    for pad in (0, 20):
        decir(f"  descriptivo, C3 sin ventanas de ARN anotado, zonas {'normales' if pad == 0 else '±20'}: z "
              f"{ar.z_suma(resultados[pad][0][-1], fabT, sel & ~arn):+.2f} ({(sel & ~arn).sum()} ventanas)")
    z3, z3g = resultados[0][1], resultados[20][1]
    ok = z3 > 3 and z3g > 3
    decir(f"\nCRITERIO: z sumado de C3 {z3:+.2f} (normales), {z3g:+.2f} (agrandadas) -> "
          + ("QUEDA ORDEN DE ESPEJOS SIN NOMBRE" if ok else "no se ve orden de espejos sin nombre con esta potencia"))
    estados = resultados[0][0]
    np.savez(os.path.join(RES, "atlas_descomponer_real.npz"), *estados)
    # ---- lista de las 20 ventanas de C3 que más aportan
    C3 = estados[-1]
    zw = ar.z_pred(C3, fabT)
    cand = np.flatnonzero(sel)
    top = cand[np.argsort(-zw[cand])][:20]
    mA, mB, mR, _ = capas(s, cdscnt, rep20)
    G3 = s.copy()
    G3[mA | mB | mR] = Rf[mA | mB | mR]
    rdb = regulondb()
    nombres = sorted((g["a"], g["b"], g["nombre"], g["hebra"]) for g in genes)
    decir("\nLAS 20 VENTANAS DE C3 QUE MÁS APORTAN (z por ventana, t de 19 gl; tallos más largos que quedan, en el real):")
    letras = np.array(list("ACGT"))
    for w in top:
        a0, b0 = w*NV2, (w + 1)*NV2
        gn = [f"{n}({'+' if h == 1 else '-'})" for a, b, n, h in nombres if a < b0 + 300 and b > a0 - 300 and n]
        cs = [c for c, m in cats.items() if m[w]]
        sub = s[a0 - 20:b0 + 20]
        p, L, k, gc = horquillas(sub, 6, Lmin=3, Lmax=30, span_max=70)
        o = np.argsort(-k)[:2]
        hs = []
        for i in o:
            ini, fin = p[i] - k[i] + 1, p[i] + L[i] + k[i] + 1
            seq = "".join(letras[sub[max(ini - 4, 0):fin + 8]])
            hs.append(f"k{k[i]} gc{gc[i]} lazo{L[i]} @{a0 - 20 + ini}: {seq}")
        borr = (mA | mB | mR)[a0:b0].mean()
        rdb_cerca = [n for a, b, t, h, n in rdb if a < b0 + 200 and b > a0 - 200]
        decir(f"  v{w} [{a0}-{b0}) z {zw[w]:+.1f}; borrado {borr:.0%}; genes {', '.join(gn[:6]) or '-'}; "
              f"categorías {','.join(cs)}; RegulonDB a <200: {','.join(rdb_cerca)[:60] or '-'}")
        for h in hs:
            decir(f"      {h}")
    decir(f"\nTiempo total {time.time() - t0:.0f} s")


def etapa_lista():
    """Lista corregida: tallos buscados en la secuencia DESPUÉS de borrar (sólo letras reales no borradas)."""
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, cats, rep20, fabT, real0, sel = base()
    C3 = np.load(os.path.join(RES, "atlas_descomponer_real.npz"))["arr_3"]
    mA, mB, mR, _ = capas(s, cdscnt, rep20)
    borr = mA | mB | mR
    zw = ar.z_pred(C3, fabT)
    cand = np.flatnonzero(sel)
    top = cand[np.argsort(-zw[cand])][:20]
    rdb = regulondb()
    nombres = sorted((g["a"], g["b"], g["nombre"], g["hebra"]) for g in genes)
    letras = np.array(list("ACGT"))
    arn = cats["tRNA"] | cats["rRNA"] | cats["ncRNA"]
    decir("LAS 20 VENTANAS DE C3 QUE MÁS APORTAN; tallos >= 7 pares en letras reales NO borradas (cola: T en las 8 después / A en"
          " las 8 antes):")
    for w in top:
        a0, b0 = w*NV2, (w + 1)*NV2
        gn = [f"{n}({'+' if h == 1 else '-'})" for a, b, n, h in nombres if a < b0 + 300 and b > a0 - 300 and n]
        cs = [c for c, m in cats.items() if m[w]]
        o0 = a0 - 30
        sub = s[o0:b0 + 30]
        p, L, k, gc = horquillas(sub, 7, Lmin=3, Lmax=30, span_max=70)
        ini, fin = p - k + 1, p + L + k + 1
        libre = np.array([not borr[o0 + i:o0 + f].any() for i, f in zip(ini, fin)])
        dentro = (o0 + ini < b0) & (o0 + fin > a0)
        idx = np.flatnonzero(libre & dentro)
        idx = idx[np.argsort(-(k[idx]*10 + gc[idx]))]
        vistos, hs = [], []
        for i in idx:
            if any(abs(int(p[i]) - v) < 15 for v in vistos):
                continue
            vistos.append(int(p[i]))
            a, b = int(ini[i]), int(fin[i])
            colaT = int((sub[b:b + 8] == 3).sum())
            colaA = int((sub[max(a - 8, 0):a] == 0).sum())
            seq = "".join(letras[sub[max(a - 8, 0):a]]).lower() + "".join(letras[sub[a:b]]) + "".join(letras[sub[b:b + 8]]).lower()
            hs.append(f"k{k[i]} gc{gc[i]} lazo{L[i]} @{o0 + a} colaT {colaT} colaA {colaA}: {seq}")
            if len(hs) == 3:
                break
        rdb_cerca = [f"{n}{'(borrado)' if borr[a:b].all() else ''}" for a, b, tt, h, n in rdb if a < b0 + 200 and b > a0 - 200]
        decir(f"  v{w} [{a0}-{b0}) z {zw[w]:+.1f}; borrado {borr[a0:b0].mean():.0%}; {'ARN ANOTADO; ' if arn[w] else ''}genes "
              f"{', '.join(gn[:6]) or '-'}; categorías {','.join(cs)}; RegulonDB a <200: {','.join(rdb_cerca)[:80] or '-'}")
        for h in hs or ["(ningún tallo >= 7 pares en letras no borradas)"]:
            decir(f"      {h}")
    decir(f"Tiempo {time.time() - t0:.0f} s")


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "diag"
    os.makedirs(RES, exist_ok=True)
    _log = open(os.path.join(RES, f"atlas_descomponer_{etapa}.log"), "a", encoding="utf-8")
    ar._log = _log
    bajar_prioridad()
    decir(f"=== atlas_descomponer {etapa} · {time.strftime('%Y-%m-%d %H:%M')} ===")
    {"diag": etapa_diag, "validar": etapa_validar, "real": etapa_real, "lista": etapa_lista}[etapa]()
