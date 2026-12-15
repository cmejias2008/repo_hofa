"""U3-espejo: variante de la norma U^3 que detecta espejos (tallos de horquilla) en el ADN.

Codificación. A = e^{i pi/4}, T = e^{-i pi/4}, C = e^{3i pi/4}, G = e^{-3i pi/4}: el complemento de una letra es su conjugado. Leer la otra
hebra equivale a cambiar f(x) por conj f(-x), que no altera el valor de la medida.

Definición. Con Delta_h f(x) = f(x+h) conj f(x),
     U3-espejo:  ||f||_E^8    = E_h E_s | E_x Delta_h f(x) conj Delta_h f(s - x) |^2
     U^3:        ||f||_{U3}^8 = E_h E_t | E_x Delta_h f(x + t) conj Delta_h f(x) |^2
La suma interior recorre los pares con x + y = s fijo (un centro de espejo) en vez de un traslado fijo. En un tallo perfecto de k pares
los k - h sumandos valen 1.

Versión local. En ventanas de 500 letras, con h = 1..8 y separación 1 <= y - x <= 50:
     S_h(s) = sum_{x<y, x+y=s} Delta_h f(x) conj Delta_h f(y),      n_h(s) = número de sumandos,
     energía:   E_w = sum_h sum_s ( |S_h(s)|^2 - n_h(s) ),
     con fase:  R(S) = sum_h Re S_h(S - h),   Z(S) = R(S) / sqrt( sum_h n_h(S - h)/2 ),   Zmax_w = max_S Z(S).
Los resultados en E. coli usan Zmax. La posición del máximo está en coordenadas dobles (índice = 2 x centro). Como control se aplica la
misma medida con la señal fuerte/débil, donde el complemento no es la conjugación y los espejos no se detectan.

Comparación. z = (real - media de los fabricados)/(sd sqrt(1 + 1/20)), con 20 genomas fabricados y en las mismas ventanas.

Etapas
 v0         cuentas: vía rápida contra suma directa, tallo perfecto contra su valor teórico, igualdad entre las dos hebras.
 validar    versión de energía: falsos positivos (una fabricada contra las otras 19, diez veces), copias directas plantadas y horquillas
            plantadas, comparadas con la medida U^3-tallo.
 fase       la misma validación para Zmax. Criterios: |z sumado| <= 3 en 9 de 10; falsas alarmas por ventana <= 1 %; |z| <= 2 con copias
            directas y con la señal de control; z sumado de 200 horquillas de 10 pares al menos el doble que el del U^3-tallo.
 real       E. coli: exceso inicial y tras borrar terminadores (RegulonDB y regla) y elementos REP, como en atlas_descomponer.py. Queda
            exceso sin asignar si z > 3 con zonas normales y agrandadas en 20 letras.
 c4         borra además los sitios de unión de factores de transcripción (datos/regulondb_tfbs/RISet.gff3, RegulonDB). Placebo: los
            mismos tramos en posiciones al azar fuera de los CDS, 5 veces. Una capa explica parte del exceso si su fracción supera la media
            del placebo más 2 sd.
 origen     exceso entre genes según la orientación de los genes vecinos y la separación de los brazos, contra fabricados con Markov de
            orden 5 y de orden 7.
 gt, gt2    pares G-T frente a A-C dentro de tallos, en el sentido de la transcripción. El control positivo no alcanzó el umbral, así que
            la prueba no distingue entre estructura de ARN y de ADN.
 huellas    tallos de 4 pares contados por separación, número de pares G-C y posición respecto del gen más cercano.
 local      repite la cascada contra un nulo que conserva la composición local: las letras entre genes se regeneran con un Markov de orden 5
            por clase (7 posiciones respecto del gen más cercano x 4 niveles de G+C en 50 letras a cada lado), con suavizado.
 termseq    borra las ventanas de los finales 3' de ARN medidos por Term-seq (Adams y otros 2021, eLife 10:e62438, archivo suplementario 1;
            datos/termseq_adams2021/supp1.xlsx), con placebo.
 plegado    espejos dentro de los genes contra el modelo básico (misma proteína, sinónimos según el contexto), por zona del gen y nivel de
            expresión estimado con el índice de adaptación de codones.
 plegado2   lo mismo contra 20 versiones con los codones sinónimos permutados dentro de cada gen (proteína y uso de codones exactos).

Límites: ventanas de 500 letras, h <= 8 y separación <= 50 son valores fijos; sólo se cuentan pares Watson-Crick; una horquilla aislada de
10 pares no se detecta en una ventana, sólo en conjunto.

Uso:  python analisis/u3_espejo.py <etapa>   (requiere los genomas fabricados de atlas_resto.py)
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np                                                 # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "analisis"))
import atlas_resto as ar                                           # noqa: E402

RES, CACHE = ar.RES, ar.CACHE
NV = 500
HMAX = 8
DMAX = 50
SEMILLA = 20261215
ESPEJO = np.exp(1j*np.pi*np.array([1/4, 3/4, -3/4, -1/4]))       # A, C, G, T: complemento = conjugación
FUERTE_DEBIL = np.array([1, 1j, -1j, -1])                               # fuerte/débil: complemento = -f
_log = None


def decir(*a):
    t = " ".join(str(x) for x in a)
    print(t, flush=True)
    if _log:
        _log.write(t + "\n")
        _log.flush()


# ======================================================================== la medida
_CNT = {}


def conteos(m):
    if m not in _CNT:
        c = np.zeros(2*m)
        for d in range(1, DMAX + 1):
            if d < m:
                c[d:d + 2*(m - d):2] += 1
        _CNT[m] = c
    return _CNT[m]


def espejo(M, cod=ESPEJO, bloque=400, perfil=False):
    """M (nw, n) letras 0..3 -> E_w (nw,); con perfil=True devuelve (E_w, Pmax_w, argmax)."""
    nw, n = M.shape
    out = np.zeros(nw)
    pmax = np.zeros(nw)
    pos = np.zeros(nw, np.int64)
    for i0 in range(0, nw, bloque):
        F = cod[M[i0:i0 + bloque]].astype(np.complex128)
        tot = np.zeros(F.shape[0])
        P = np.zeros((F.shape[0], 2*n + 2))
        for h in range(1, HMAX + 1):
            g = F[:, h:]*np.conj(F[:, :-h])
            m = g.shape[1]
            S = np.zeros((F.shape[0], 2*m), np.complex128)
            for d in range(1, DMAX + 1):
                if d >= m:
                    break
                S[:, d:d + 2*(m - d):2] += g[:, :m - d]*np.conj(g[:, d:])
            v = np.abs(S)**2 - conteos(m)
            tot += v.sum(1)
            if perfil:
                P[:, h:h + 2*m] += v
        out[i0:i0 + bloque] = tot
        if perfil:
            pmax[i0:i0 + bloque] = P.max(1)
            pos[i0:i0 + bloque] = P.argmax(1)
    return (out, pmax, pos) if perfil else out


def espejo_fase(M, cod=ESPEJO, bloque=400):
    """M (nw, n) -> (suma de Z, Zmax, posición del máximo)."""
    nw, n = M.shape
    zs, zmax, pos = np.zeros(nw), np.zeros(nw), np.zeros(nw, np.int64)
    for i0 in range(0, nw, bloque):
        F = cod[M[i0:i0 + bloque]].astype(np.complex128)
        R = np.zeros((F.shape[0], 2*n + 2))
        C = np.zeros(2*n + 2)
        for h in range(1, HMAX + 1):
            g = F[:, h:]*np.conj(F[:, :-h])
            m = g.shape[1]
            S = np.zeros((F.shape[0], 2*m))
            for d in range(1, DMAX + 1):
                if d >= m:
                    break
                S[:, d:d + 2*(m - d):2] += (g[:, :m - d]*np.conj(g[:, d:])).real
            R[:, h:h + 2*m] += S
            C[h:h + 2*m] += conteos(m)
        Z = np.where(C > 0, R/np.sqrt(np.maximum(C, 1)/2), 0.0)
        zs[i0:i0 + bloque] = Z.sum(1)
        zmax[i0:i0 + bloque] = Z.max(1)
        pos[i0:i0 + bloque] = Z.argmax(1)
    return zs, zmax, pos


def etapa_fase():
    t0 = time.time()
    rng = np.random.default_rng([SEMILLA, 10])
    decir("V0' (fondos al azar de 500 letras, 200 por caso):")
    _, z0, _ = espejo_fase(rng.integers(0, 4, (400, NV)).astype(np.int8))
    p99 = np.percentile(z0, 99)
    decir(f"  fondo: Zmax medio {z0.mean():.2f} (sd {z0.std():.2f}), percentil 99 {p99:.2f}")
    for k in (8, 10, 12, 15):
        W = rng.integers(0, 4, (200, NV)).astype(np.int8)
        for w in W:
            hq = horquilla(rng, k)
            w[200:200 + hq.size] = hq
        _, zk, pk = espejo_fase(W)
        centro = 200 + (2*k + 5 - 1)
        decir(f"  k={k:2d}: Zmax medio {zk.mean():.2f} -> señal/ruido {(zk.mean() - z0.mean())/z0.std():.1f}; sobre el p99 del "
              f"fondo {(zk > p99).mean():.0%}; máximo en el centro de la horquilla (±2) {(np.abs(pk - centro) <= 2).mean():.0%}")
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    nw = s.size//NV
    sin_rep = ar.ventanas(ar.repeticiones20(s).astype(np.int8), NV).mean(1) <= .1
    ruta = os.path.join(CACHE, "fab_espejo_fase.npy")
    t = time.time()
    if os.path.exists(ruta):
        fZ = np.load(ruta)
    else:
        fZ = np.array([espejo_fase(ar.ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV))[1] for i in range(ar.NFAB)])
        np.save(ruta, fZ)
    fC = np.array([espejo_fase(ar.ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV), FUERTE_DEBIL)[1]
                   for i in range(ar.NFAB)]) if False else None
    decir(f"Zmax en las 20 fabricadas: {time.time() - t:.0f} s")
    fT = np.load(os.path.join(CACHE, "fab_tallo.npy"))
    decir("\nV1':")
    buenas, fa = 0, []
    for i in range(10):
        otras = np.delete(fZ, i, 0)
        z = z_suma(fZ[i], otras, sin_rep)
        fa.append((z_pred(fZ[i], otras) > 3.5).mean())
        buenas += abs(z) <= 3
        decir(f"  {i}: z sumado {z:+.2f}; falsas alarmas {fa[-1]:.4f}")
    v1 = buenas >= 9 and np.mean(fa) <= .01
    decir(f"V1': {buenas}/10; falsas alarmas {np.mean(fa):.4f} -> {'PASA' if v1 else 'FALLA'}")
    huecos = {}
    for a, b in ar.Modelo(s, cdscnt, genes, en_modelo).tramos:
        for x in range(a, b - 40 + 1, 40):
            w = x//NV
            if w < nw and (x + 39)//NV == w:
                huecos.setdefault(w, []).append(x)
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    oZ, oT = fZ[1:], fT[1:]
    rngp = np.random.default_rng([SEMILLA, 11])

    def plantar(ws, hacer):
        Fp = F0.copy()
        for w in ws:
            x = int(rngp.choice(huecos[w]))
            seg = hacer()
            Fp[x:x + seg.size] = seg
        return Fp

    def zz(Fp, ws, con_tallo=False, cod=ESPEJO):
        Wp = ar.ventanas(Fp, NV)[ws]
        sel = np.zeros(nw, bool); sel[ws] = True
        r = fZ[0].copy(); r[ws] = espejo_fase(Wp, cod)[1]
        out = [z_suma(r, oZ, sel), z_pred(r, oZ)]
        if con_tallo:
            r2 = fT[0].copy(); r2[ws] = ar.medir_tallo(Wp)
            out += [z_suma(r2, oT, sel), z_pred(r2, oT)]
        return out
    wc = rngp.choice(list(huecos), 200, replace=False)

    def copia():
        t_ = rngp.integers(0, 4, 10).astype(np.int8)
        return np.concatenate([t_, rngp.integers(0, 4, 5).astype(np.int8), t_])
    zc = zz(plantar(wc, copia), wc)[0]
    decir(f"V1' copias directas: z sumado {zc:+.2f} -> {'PASA' if abs(zc) <= 2 else 'FALLA'}")
    decir("\nV2':")
    wa = rngp.choice(list(huecos), 200, replace=False)
    Fa = plantar(wa, lambda: horquilla(rngp, 10))
    zs_f, zw_f, zs_t, zw_t = zz(Fa, wa, True)
    decir(f"  (a) 200 ventanas, 1 horquilla de 10: z sumado FASE {zs_f:+.2f}; tallo {zs_t:+.2f} -> "
          f"{'mejor (>= 2 x tallo)' if zs_f >= 2*zs_t and zs_f > 0 else 'no >= 2 x tallo'}; detectadas por ventana fase "
          f"{(zw_f[wa] > 3.5).mean():.0%}, tallo {(zw_t[wa] > 3.5).mean():.0%}")
    otras_w = np.setdiff1d(np.arange(nw), wa)
    faw = (z_pred(fZ[0], oZ)[otras_w] > 3.5).mean()
    v2 = False
    for k in (8, 10, 12, 15):
        wb = rngp.choice(list(huecos), 60, replace=False)
        _, zw = zz(plantar(wb, lambda: horquilla(rngp, k)), wb)
        det = (zw[wb] > 3.5).mean()
        if k == 10:
            v2 = det >= .5 and faw <= .01
        decir(f"  (b) k={k:2d}: detectadas {det:4.0%} (z medio {zw[wb].mean():+.1f}); falsas alarmas {faw:.2%}")
    # control fuerte/débil sólo en las ventanas plantadas, contra las fabricadas medidas con la misma señal en esas ventanas
    fCa = np.array([espejo_fase(ar.ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV)[wa], FUERTE_DEBIL)[1]
                    for i in range(ar.NFAB)])
    rC = espejo_fase(ar.ventanas(Fa, NV)[wa], FUERTE_DEBIL)[1]
    zC = (rC.sum() - fCa[1:].sum(1).mean())/(fCa[1:].sum(1).std(ddof=1)*np.sqrt(1 + 1/19))
    decir(f"  (c) control fuerte/débil: z sumado {zC:+.2f} -> {'PASA' if abs(zC) <= 2 else 'FALLA'}")
    decir(f"\nCRITERIO fase: V1' {'pasa' if v1 else 'falla'}; k = 10 >= 50 % con falsas alarmas <= 1 %: "
          f"{'SE CUMPLE' if v2 else 'no se cumple'}. Tiempo {time.time() - t0:.0f} s")


def R_bloque(F):
    """F (B, n) complejos -> R (B, 2n+2): suma de Re por centro doble (índice = 2 x centro de letras)."""
    B, n = F.shape
    R = np.zeros((B, 2*n + 2))
    for h in range(1, HMAX + 1):
        g = F[:, h:]*np.conj(F[:, :-h])
        m = g.shape[1]
        S = np.zeros((B, 2*m))
        for d in range(1, DMAX + 1):
            if d >= m:
                break
            S[:, d:d + 2*(m - d):2] += (g[:, :m - d]*np.conj(g[:, d:])).real
        R[:, h:h + 2*m] += S
    return R


def R_por_zona(seq, lab, nlab, bloque=300):
    """Suma de R sobre los centros de cada zona (lab por letra, -1 = ninguna)."""
    W = ar.ventanas(seq, NV)
    nw = W.shape[0]
    out = np.zeros(nlab)
    idx = np.minimum(np.arange(2*NV + 2)//2, NV - 1)
    for i0 in range(0, nw, bloque):
        R = R_bloque(ESPEJO[W[i0:i0 + bloque]].astype(np.complex128))
        L = lab[(np.arange(i0, i0 + R.shape[0])*NV)[:, None] + idx[None, :]]
        ok = L >= 0
        out += np.bincount(L[ok], weights=R[ok], minlength=nlab)
    return out


def cai_terciles(genes):
    from collections import Counter
    ref = [g for g in genes if g["nombre"][:3] in ("rps", "rpl", "rpm")]
    cnt = Counter()
    for g in ref:
        cnt.update(g["cod"][1:-1].tolist())
    w = np.zeros(64)
    for a in np.unique(ar.AA_DE):
        cs = np.flatnonzero(ar.AA_DE == a)
        f = np.array([cnt[c] + .5 for c in cs])
        w[cs] = f/f.max()
    multi = np.array([np.sum(ar.AA_DE == ar.AA_DE[c]) > 1 for c in range(64)])
    cai = np.array([np.exp(np.mean(np.log(w[c[multi[c]]]))) for c in (g["cod"][1:-1] for g in genes)])
    q = np.quantile(cai, [1/3, 2/3])
    return np.searchsorted(q, cai), len(ref)


ZONAS = ["inicio_150", "cuerpo_CAI_bajo", "cuerpo_CAI_medio", "cuerpo_CAI_alto", "final_50", "intergenico"]


def etapa_plegado():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    terc, nref = cai_terciles(genes)
    lab = np.full(N, -1, np.int64)
    lab[cdscnt == 0] = 5
    for g, tc in zip(genes, terc):
        a, b = g["a"], g["b"]
        pos = np.arange(a, b) if g["hebra"] == 1 else np.arange(b - 1, a - 1, -1)   # en el sentido del gen
        z = np.full(b - a, 1 + tc)
        z[:150] = 0
        z[-50:] = 4
        uno = cdscnt[pos] == 1
        lab[pos[uno]] = z[uno]
    decir(f"genes del modelo {len(genes)}; referencia CAI {nref} proteínas ribosomales; letras por zona: "
          + ", ".join(f"{n} {(lab == i).sum()}" for i, n in enumerate(ZONAS)))
    ruta = os.path.join(CACHE, "fab_espejo_zonas.npy")
    if os.path.exists(ruta):
        fab = np.load(ruta)
    else:
        fab = np.array([R_por_zona(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), lab, len(ZONAS)) for i in range(ar.NFAB)])
        np.save(ruta, fab)
    decir(f"20 fabricadas: {time.time() - t0:.0f} s")
    # potencia: aporte de una horquilla de 10 pares a R
    rng = np.random.default_rng([SEMILLA, 20])
    W0 = rng.integers(0, 4, (200, NV)).astype(np.int8)
    W1 = W0.copy()
    for w in W1:
        hq = horquilla(rng, 10)
        w[200:200 + hq.size] = hq
    un10 = (R_bloque(ESPEJO[W1]).sum(1) - R_bloque(ESPEJO[W0]).sum(1)).mean()
    decir(f"aporte medio de una horquilla de 10 pares a R: {un10:.1f}")
    decir("\nV1 (fabricada i contra las otras 19):")
    malas = np.zeros(len(ZONAS), int)
    for i in range(10):
        o = np.delete(fab, i, 0)
        z = (fab[i] - o.mean(0))/(o.std(0, ddof=1)*np.sqrt(1 + 1/19))
        malas += np.abs(z) > 3
        decir(f"  {i}: " + " ".join(f"{v:+.2f}" for v in z))
    v1 = bool(np.all(malas <= 1))
    decir(f"V1: zonas con |z| > 3 por zona {malas.tolist()} -> {'PASA' if v1 else 'FALLA'}")
    real = R_por_zona(s, lab, len(ZONAS))
    sd = fab.std(0, ddof=1)
    z = (real - fab.mean(0))/(sd*np.sqrt(1 + 1/ar.NFAB))
    decir("\nREAL (R real - media de las fabricadas; en 'horquillas de 10 pares'; z):")
    for i, n in enumerate(ZONAS):
        decir(f"  {n:18s} exceso {real[i] - fab[:, i].mean():+9.1f} = {(real[i] - fab[:, i].mean())/un10:+7.1f} horquillas; "
              f"1 sd = {sd[i]/un10:5.1f} horquillas; z {z[i]:+.2f}")
    cuerpo = slice(1, 4)
    rc_, fc = real[cuerpo].sum(), fab[:, cuerpo].sum(1)
    zc = (rc_ - fc.mean())/(fc.std(ddof=1)*np.sqrt(1 + 1/ar.NFAB))
    veredicto = ("LOS GENES EVITAN ESPEJOS más allá de proteína y codones" if zc <= -3 else
                 "LOS GENES FAVORECEN ESPEJOS más allá de proteína y codones" if zc >= 3 else
                 f"no se ve con esta potencia (1 sd ~ {fc.std(ddof=1)/un10:.0f} horquillas de 10)")
    decir(f"\nCRITERIO A: cuerpo de los genes z {zc:+.2f} (exceso {(rc_ - fc.mean())/un10:+.0f} horquillas de 10) -> {veredicto}"
          f"{'' if v1 else ' [V1 FALLA: leer con cuidado]'}. Tiempo {time.time() - t0:.0f} s")


def barajar_en_gen(s, genes, rng):
    G = s.copy()
    for g in genes:
        cod = g["cod"].copy()
        libre = ~g["fijo"]
        for a in np.unique(g["aa"][libre]):
            i = np.flatnonzero(libre & (g["aa"] == a))
            if i.size > 1:
                cod[i] = cod[rng.permutation(i)]
        let = np.stack([cod//16, (cod//4) % 4, cod % 4], 1).ravel().astype(np.int8)
        G[g["a"]:g["b"]] = let if g["hebra"] == 1 else ar.rc(let)
    return G


def etapa_plegado2():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    # comprobación: barajar con la identidad reproduce el real
    assert np.array_equal(barajar_en_gen(s, genes, type("I", (), {"permutation": staticmethod(lambda i: i)})()), s)
    terc, _ = cai_terciles(genes)
    lab = np.full(N, -1, np.int64)
    lab[cdscnt == 0] = 5
    for g, tc in zip(genes, terc):
        a, b = g["a"], g["b"]
        pos = np.arange(a, b) if g["hebra"] == 1 else np.arange(b - 1, a - 1, -1)
        z = np.full(b - a, 1 + tc); z[:150] = 0; z[-50:] = 4
        uno = cdscnt[pos] == 1
        lab[pos[uno]] = z[uno]
    ruta = os.path.join(CACHE, "fab_espejo_zonas_gen.npy")
    if os.path.exists(ruta):
        fab = np.load(ruta)
    else:
        fab = []
        for i in range(ar.NFAB):
            G = barajar_en_gen(s, genes, np.random.default_rng([SEMILLA, 40 + i]))
            assert ar.traduce_igual(G, genes)
            fab.append(R_por_zona(G, lab, len(ZONAS)))
        fab = np.array(fab)
        np.save(ruta, fab)
    decir(f"20 barajadas dentro de cada gen: {time.time() - t0:.0f} s")
    malas = np.zeros(len(ZONAS), int)
    for i in range(10):
        o = np.delete(fab, i, 0)
        malas += np.abs((fab[i] - o.mean(0))/(np.maximum(o.std(0, ddof=1), 1e-9)*np.sqrt(1 + 1/19))) > 3
    v1 = bool(np.all(malas[:5] <= 1))
    decir(f"V1: zonas con |z| > 3 {malas.tolist()} -> {'PASA' if v1 else 'FALLA'}")
    real = R_por_zona(s, lab, len(ZONAS))
    sd = fab.std(0, ddof=1)
    un10 = 40.2
    decir("REAL contra barajado dentro del gen:")
    for i, n in enumerate(ZONAS[:5]):
        decir(f"  {n:18s} exceso {(real[i] - fab[:, i].mean())/un10:+7.1f} horquillas de 10; 1 sd = {sd[i]/un10:5.1f}; "
              f"z {(real[i] - fab[:, i].mean())/(sd[i]*np.sqrt(1 + 1/20)):+.2f}")
    rc_, fc = real[1:4].sum(), fab[:, 1:4].sum(1)
    zc = (rc_ - fc.mean())/(fc.std(ddof=1)*np.sqrt(1 + 1/20))
    decir(f"CRITERIO A1: cuerpo z {zc:+.2f} -> " + ("LOS GENES EVITAN ESPEJOS" if zc <= -3 else "LOS GENES FAVORECEN ESPEJOS"
          if zc >= 3 else "no se ve con esta potencia") + f" (contra proteína y uso de codones de cada gen). {time.time() - t0:.0f} s")


def sitios_tf(N, pad=0):
    ruta = os.path.join(RAIZ, "datos", "regulondb_tfbs", "RISet.gff3")
    zon = []
    for l in open(ruta, encoding="utf-8"):
        if l.startswith("#"):
            continue
        c = l.rstrip("\n").split("\t")
        if len(c) < 9 or "riType=tf-" not in c[8]:
            continue
        zon.append((int(c[3]) - 1, int(c[4])))
    zon = sorted(set(zon))
    m = np.zeros(N, bool)
    for a, b in zon:
        m[max(a - pad, 0):min(b + pad, N)] = True
    return m, zon


def etapa_c4():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = ar.preparar2()
    rep20 = ar.repeticiones20(s)
    N = s.size
    fZ = np.load(os.path.join(CACHE, "fab_espejo_fase.npy"))
    sel = cats["fin_gen_100"] | cats["intergenico_100"]
    W = ar.ventanas(s, NV)
    _, real0, _ = espejo_fase(W)
    Rf = ad.fresca(0, s, cdscnt, genes, en_modelo)

    def borrar(m):
        G2 = s.copy(); G2[m] = Rf[m]
        toc = np.flatnonzero(ar.ventanas(m.astype(np.int8), NV).any(1))
        toc = toc[toc < real0.size]
        out = real0.copy()
        if toc.size:
            out[toc] = espejo_fase(ar.ventanas(G2, NV)[toc])[1]
        return out
    rng = np.random.default_rng([SEMILLA, 50])
    ok = []
    for pad in (0, 20):
        mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, pad)
        m3 = mA | mB | mR
        mT, zon = sitios_tf(N, pad)
        decir(f"\n=== zonas {'normales' if pad == 0 else '±20'} === sitios de TF: {len(zon)} tramos distintos, {mT.sum()} letras "
              f"({(mT & ~m3).sum()} nuevas fuera de C3; {(mT & (cdscnt > 0)).mean():.0%} de ellas dentro de CDS)")
        C3 = borrar(m3)
        C4 = borrar(m3 | mT)
        e0 = (real0[sel] - fZ[:, sel].mean(0)).sum()
        e3 = (C3[sel] - fZ[:, sel].mean(0)).sum()
        e4 = (C4[sel] - fZ[:, sel].mean(0)).sum()
        decir(f"  C0 z {z_suma(real0, fZ, sel):+.2f}; C3 z {z_suma(C3, fZ, sel):+.2f}; C4 = C3 + sitios de TF z {z_suma(C4, fZ, sel):+.2f}")
        f4 = (e3 - e4)/e0
        fr, lo, hi = ad.bootstrap_fracciones([real0, C3, C4], fZ, sel, np.random.default_rng([SEMILLA, 51 + pad]))
        decir(f"  fracción del exceso original explicada por los sitios de TF: {f4:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
        # placebo
        libres = np.flatnonzero((cdscnt == 0) & ~m3 & ~mT)
        largos = np.array([min(b + pad, N) - max(a - pad, 0) for a, b in zon])
        fp = []
        for r in range(5):
            mp = np.zeros(N, bool)
            for L in largos:
                x = int(rng.choice(libres))
                mp[x:x + L] = True
            Cp = borrar(m3 | mp)
            fp.append((e3 - (Cp[sel] - fZ[:, sel].mean(0)).sum())/e0)
        fp = np.array(fp)
        decir(f"  PLACEBO (mismos tramos al azar fuera de CDS): fracción {fp.mean():+.3f} (sd {fp.std(ddof=1):.3f}; "
              f"{', '.join(f'{v:+.3f}' for v in fp)})")
        ok.append(f4 > fp.mean() + 2*fp.std(ddof=1))
        decir(f"  sitios de TF sobre placebo: {'SÍ' if ok[-1] else 'no'}")
        if pad == 0:
            z4 = z_suma(C4, fZ, sel)
            zw = z_pred(C3, fZ); zw4 = z_pred(C4, fZ)
            cand = np.flatnonzero(sel)
            top = cand[np.argsort(-zw[cand])][:20]
            decir(f"  de las 20 ventanas top de C3, con sitio de TF: {sum(mT[w*NV:(w + 1)*NV].any() for w in top)}; "
                  f"z medio de esas 20: C3 {zw[top].mean():+.1f} -> C4 {zw4[top].mean():+.1f}")
    decir(f"\nCRITERIO C4: {'LOS SITIOS DE REGULADORES EXPLICAN PARTE DEL RESTO' if all(ok) else 'no se distingue del placebo con esta potencia'}"
          f"; C4 z {z4:+.2f} -> " + ("queda orden de espejos sin nombre incluso tras los sitios de reguladores" if z4 > 3 else
                                     "ya no se ve orden sin nombre con esta potencia") + f". Tiempo {time.time() - t0:.0f} s")


DBINS = [(1, 5), (6, 10), (11, 20), (21, 35), (36, 50)]


def R_bloque_d(F):
    """Como R_bloque, separado por tramos de d: (len(DBINS), B, 2n+2)."""
    B, n = F.shape
    R = np.zeros((len(DBINS), B, 2*n + 2))
    for h in range(1, HMAX + 1):
        g = F[:, h:]*np.conj(F[:, :-h])
        m = g.shape[1]
        for j, (d0, d1) in enumerate(DBINS):
            S = np.zeros((B, 2*m))
            for d in range(d0, d1 + 1):
                if d >= m:
                    break
                S[:, d:d + 2*(m - d):2] += (g[:, :m - d]*np.conj(g[:, d:])).real
            R[j, :, h:h + 2*m] += S
    return R


def R_zona_d(seq, lab, nlab, bloque=200):
    W = ar.ventanas(seq, NV)
    nw = W.shape[0]
    out = np.zeros((len(DBINS), nlab))
    idx = np.minimum(np.arange(2*NV + 2)//2, NV - 1)
    for i0 in range(0, nw, bloque):
        R = R_bloque_d(ESPEJO[W[i0:i0 + bloque]].astype(np.complex128))
        L = lab[(np.arange(i0, i0 + R.shape[1])*NV)[:, None] + idx[None, :]]
        ok = L >= 0
        for j in range(len(DBINS)):
            out[j] += np.bincount(L[ok], weights=R[j][ok], minlength=nlab)
    return out


CLASES = ["convergente", "divergente", "tandem"]


def etapa_origen():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    rep20 = ar.repeticiones20(s)
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    cds = sorted((a, b, r["hebra"]) for r in rasgos if r["tipo"] == "CDS" for a, b in [(r["tramos"][0][0], r["tramos"][-1][1])])
    lab = np.full(N, -1, np.int64)
    for (a0, b0, h0), (a1, b1, h1) in zip(cds[:-1], cds[1:]):
        if a1 <= b0:
            continue
        c = 0 if (h0 == 1 and h1 == -1) else 1 if (h0 == -1 and h1 == 1) else 2
        lab[b0:a1] = c
    lab[(cdscnt > 0) | excl] = -1
    decir("letras entre genes que quedan (sin elementos conocidos ±20): "
          + ", ".join(f"{n} {(lab == i).sum()}" for i, n in enumerate(CLASES)))
    fab = {}
    for orden in (5, 7):
        ruta = os.path.join(CACHE, f"fab_espejo_origen_o{orden}.npy")
        if os.path.exists(ruta):
            fab[orden] = np.load(ruta)
            continue
        out = []
        mod = None
        for i in range(ar.NFAB):
            if orden == 5:
                F = np.load(os.path.join(CACHE, f"fab_{i:02d}.npy"))
            else:
                rf = os.path.join(CACHE, f"fab7_{i:02d}.npy")
                if os.path.exists(rf):
                    F = np.load(rf)
                else:
                    if mod is None:
                        mod = ar.Modelo(s, cdscnt, genes, en_modelo, orden=7)
                    F = mod.fabricar(np.random.default_rng([SEMILLA, 700 + i]), 1)[0]
                    assert ar.traduce_igual(F, genes)
                    np.save(rf, F)
            out.append(R_zona_d(F, lab, 3))
            if i == 0:
                decir(f"  orden {orden}: primer fabricado {time.time() - t0:.0f} s")
        fab[orden] = np.array(out)
        np.save(ruta, fab[orden])
    decir(f"fabricados medidos: {time.time() - t0:.0f} s")
    real = R_zona_d(s, lab, 3)

    def z(r, f):
        return (r - f.mean(0))/(f.std(0, ddof=1)*np.sqrt(1 + 1/f.shape[0]))
    for orden in (5, 7):
        f = fab[orden]
        malas, tot = 0, 0
        for i in range(10):
            zz = z(f[i], np.delete(f, i, 0))
            malas += (np.abs(zz) > 3).sum(); tot += zz.size
        decir(f"\nV1 orden {orden}: celdas con |z| > 3: {malas} de {tot}")
        Z = z(real, f)
        decir(f"REAL contra orden {orden} (z; exceso en horquillas de 10 pares = 40 unidades de R):")
        decir("  d       " + "".join(f"{n:>24s}" for n in CLASES) + "        total")
        for j, (d0, d1) in enumerate(DBINS):
            decir(f"  {d0:2d}-{d1:2d}   " + "".join(f"{Z[j, c]:+8.2f} ({(real[j, c] - f[:, j, c].mean())/40:+7.0f})      "
                                               for c in range(3))
                  + f"{z(real[j].sum(), f[:, j].sum(1)):+8.2f}")
        tc = [z(real[:, c].sum(), f[:, :, c].sum(1)) for c in range(3)]
        decir("  todas d " + "".join(f"{v:+8.2f}                " for v in tc)
              + f"{z(real.sum(), f.sum((1, 2))):+8.2f}")
        # por letra
        nl = np.array([(lab == c).sum() for c in range(3)])
        decir("  exceso por cada 1.000 letras (horquillas de 10): " + ", ".join(
            f"{n} {(real[:, c].sum() - f[:, :, c].sum(1).mean())/40/nl[c]*1000:+.1f}" for c, n in enumerate(CLASES)))
    decir(f"\nTiempo {time.time() - t0:.0f} s")


def tipos_par(s, d):
    """Tipo del par (x, x+d): 1 Watson-Crick, 2 G·T (G-T o T-G), 3 A·C (A-C o C-A), 0 otro. Largo N - d."""
    a, b = s[:-d], s[d:]
    wc = (a + b) == 3                                             # A0+T3, C1+G2
    gt = ((a == 2) & (b == 3)) | ((a == 3) & (b == 2))
    ac = ((a == 0) & (b == 1)) | ((a == 1) & (b == 0))
    return np.where(wc, 1, np.where(gt, 2, np.where(ac, 3, 0))).astype(np.int8)


def conteo_gt(s, lab, nlab, dmin=9, dmax=51):
    """(nlab, 4): GT flanqueado, AC flanqueado, GT sin aparear, AC sin aparear; zona por la letra del centro."""
    N = s.size
    out = np.zeros((nlab, 4))
    T = {d: tipos_par(s, d) for d in range(dmin - 2, dmax + 3)}
    for d in range(dmin, dmax + 1):
        n = N - d - 2
        x = np.arange(1, n + 1)
        mid = T[d][x]
        fo, fi = T[d + 2][x - 1], T[d - 2][x + 1]
        fl = (fo == 1) & (fi == 1)
        sa = (fo == 0) & (fi == 0)
        z = lab[x + d//2]
        for k, m in enumerate([fl & (mid == 2), fl & (mid == 3), sa & (mid == 2), sa & (mid == 3)]):
            sel = m & (z >= 0)
            out[:, k] += np.bincount(z[sel], minlength=nlab)
    return out


def conteo_gt2(s, lab, nlab, dmin=9, dmax=51):
    """(nlab, 6): GT y AC con 2 pares WC a cada lado; GT y AC con 1 par a cada lado; GT y AC sin aparear."""
    N = s.size
    out = np.zeros((nlab, 6))
    T = {d: tipos_par(s, d) for d in range(dmin - 4, dmax + 5)}
    for d in range(dmin, dmax + 1):
        n = N - d - 4
        x = np.arange(2, n + 1)
        mid = T[d][x]
        o1, i1 = T[d + 2][x - 1] == 1, T[d - 2][x + 1] == 1
        o2, i2 = T[d + 4][x - 2] == 1, T[d - 4][x + 2] == 1
        f1 = o1 & i1
        f2 = f1 & o2 & i2
        sa = (T[d + 2][x - 1] == 0) & (T[d - 2][x + 1] == 0)
        z = lab[x + d//2]
        for k, m in enumerate([f2 & (mid == 2), f2 & (mid == 3), f1 & (mid == 2), f1 & (mid == 3), sa & (mid == 2), sa & (mid == 3)]):
            sel = m & (z >= 0)
            out[:, k] += np.bincount(z[sel], minlength=nlab)
    return out


def etapa_gt2():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    rep20 = ar.repeticiones20(s)
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    cds = sorted((a, b, r["hebra"]) for r in rasgos if r["tipo"] == "CDS" for a, b in [(r["tramos"][0][0], r["tramos"][-1][1])])
    lab = np.full(N, -1, np.int64)
    for (a0, b0, h0), (a1, b1, h1) in zip(cds[:-1], cds[1:]):
        if a1 <= b0:
            continue
        lab[b0:a1] = (0 if h0 == 1 else 1) if h0 == h1 else 4
    lab[(cdscnt > 0) | excl] = -1
    for g in genes:
        a, b = g["a"], g["b"]
        if b - a < 300:
            continue
        pos = np.arange(a + 150, b - 50) if g["hebra"] == 1 else np.arange(a + 50, b - 150)
        pos = pos[cdscnt[pos] == 1]
        lab[pos] = 2 if g["hebra"] == 1 else 3
    sw = lambda v: v[[1, 0, 3, 2, 5, 4]]

    def zonas(c):
        return {"I": c[0] + sw(c[1]), "P": c[2] + sw(c[3]), "S": c[4]}

    def L(v, k):                                                  # k = 0: dos pares por lado; 1: uno
        return np.log((v[2*k] + .5)/(v[2*k + 1] + .5)) - np.log((v[4] + .5)/(v[5] + .5))
    r7 = os.path.join(CACHE, "fab_espejo_gt2_o7.npy")
    if os.path.exists(r7):
        f7 = np.load(r7)
    else:
        f7 = np.array([conteo_gt2(np.load(os.path.join(CACHE, f"fab7_{i:02d}.npy")), lab, 5) for i in range(ar.NFAB)])
        np.save(r7, f7)
    decir(f"orden 7: {time.time() - t0:.0f} s")
    rb = os.path.join(CACHE, "fab_espejo_gt2_barajado.npy")
    if os.path.exists(rb):
        fb = np.load(rb)
    else:
        fb = []
        for i in range(ar.NFAB):
            G = barajar_en_gen(s, genes, np.random.default_rng([SEMILLA, 900 + i]))
            assert ar.traduce_igual(G, genes)
            fb.append(conteo_gt2(G, lab, 5))
        fb = np.array(fb)
        np.save(rb, fb)
    decir(f"barajados: {time.time() - t0:.0f} s")
    real = zonas(conteo_gt2(s, lab, 5))
    casos = [("I tándem, sentido", "I", f7), ("P genes, sentido", "P", fb), ("S conv/div, hebra +", "S", f7),
             ("P genes contra orden 7 (como GT)", "P", f7)]
    zz = {}
    for k, nombre_k in ((0, "DOS pares por lado"), (1, "un par por lado")):
        decir(f"\n=== {nombre_k} ===")
        for nombre, zn, fab in casos:
            Lf = np.array([L(zonas(f)[zn], k) for f in fab])
            malas = sum(abs((Lf[i] - np.delete(Lf, i).mean())/(np.delete(Lf, i).std(ddof=1)*np.sqrt(1 + 1/19))) > 3
                        for i in range(10))
            v = real[zn]
            lr = L(v, k)
            z = (lr - Lf.mean())/(Lf.std(ddof=1)*np.sqrt(1 + 1/20))
            zz[(k, zn, nombre)] = z
            decir(f"  {nombre:34s} GT/AC en tallo {v[2*k]:.0f}/{v[2*k + 1]:.0f} (sin aparear {v[4]:.0f}/{v[5]:.0f}); "
                  f"L real {lr:+.3f}, nulo {Lf.mean():+.3f} (sd {Lf.std(ddof=1):.3f}); z {z:+.2f}  [V1: {malas}/10 con |z|>3]")
    zP, zI = zz[(0, "P", casos[1][0])], zz[(0, "I", casos[0][0])]
    if zP > 3:
        v = ("LOS ESPEJOS SIN NOMBRE LLEVAN LA FIRMA DEL ARN" if zI > 3 else
             "sin firma de ARN: compatible con un orden del ADN" if abs(zI) <= 2 else
             "MENOS G·T QUE LO ESPERADO: firma contraria al ARN" if zI < -2 else "intermedio: no se decide")
    else:
        v = "sin potencia (el control positivo no pasa)"
    decir(f"\nCRITERIO GT2: control positivo z {zP:+.2f}; zona entre genes z {zI:+.2f} -> {v}. Tiempo {time.time() - t0:.0f} s")


def conteo_tallos(s, lab, nlab, dmax=60, k=4, modo="espejo"):
    """C[lab, d, gc]: tallos de k pares WC apilados con el par interior a distancia d (2..dmax), gc = pares G-C del tallo."""
    N = s.size
    C = np.zeros((nlab, dmax + 1, k + 1))
    for d in range(2, dmax + 1):
        n = N - d - 2*(k - 1)
        if n <= 0:
            continue
        x = np.arange(k - 1, k - 1 + n)
        ok = np.ones(n, bool)
        gc = np.zeros(n, np.int8)
        for j in range(k):
            a, b = s[x - j], s[x + d + j]
            ok &= ((a + b) == 3) if modo == "espejo" else (a == b)
            gc += ((a == 1) | (a == 2)).astype(np.int8)
        z = lab[x + d//2]
        sel = ok & (z >= 0)
        C[:, d, :] += np.bincount(z[sel]*(k + 1) + gc[sel], minlength=nlab*(k + 1)).reshape(nlab, k + 1)
    return C


POS = ["antes de inicio 0-60", "antes de inicio 60-150", "antes de inicio 150-400",
       "después de final 0-60", "después de final 60-150", "después de final 150-400", "más lejos"]


def etapa_huellas():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    rep20 = ar.repeticiones20(s)
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    libre = (cdscnt == 0) & ~excl
    # distancia al inicio más cercano río arriba y al final más cercano río abajo
    INF = 10**9
    d_ini = np.full(N, INF); d_fin = np.full(N, INF)
    for r in rasgos:
        if r["tipo"] != "CDS":
            continue
        a, b = r["tramos"][0][0], r["tramos"][-1][1]
        if r["hebra"] == 1:
            lo = max(a - 400, 0); d_ini[lo:a] = np.minimum(d_ini[lo:a], a - np.arange(lo, a))
            hi = min(b + 400, N); d_fin[b:hi] = np.minimum(d_fin[b:hi], np.arange(b, hi) - b + 1)
        else:
            hi = min(b + 400, N); d_ini[b:hi] = np.minimum(d_ini[b:hi], np.arange(b, hi) - b + 1)
            lo = max(a - 400, 0); d_fin[lo:a] = np.minimum(d_fin[lo:a], a - np.arange(lo, a))
    lab = np.full(N, 6, np.int64)
    usa_ini = d_ini <= d_fin
    for j, (u0, u1) in enumerate([(0, 60), (60, 150), (150, 400)]):
        lab[usa_ini & (d_ini > u0) & (d_ini <= u1)] = j
        lab[~usa_ini & (d_fin > u0) & (d_fin <= u1)] = 3 + j
    lab[~libre] = -1
    nl = np.array([(lab == i).sum() for i in range(7)])
    decir("letras por posición: " + ", ".join(f"{n} {v}" for n, v in zip(POS, nl)))
    ruta = os.path.join(CACHE, "fab_espejo_huellas_o7.npy")
    if os.path.exists(ruta):
        fab = np.load(ruta)
    else:
        fab = np.array([conteo_tallos(np.load(os.path.join(CACHE, f"fab7_{i:02d}.npy")), lab, 7) for i in range(ar.NFAB)])
        np.save(ruta, fab)
    real = conteo_tallos(s, lab, 7)
    decir(f"conteos: {time.time() - t0:.0f} s")
    # ---- H1 hélice
    ds = np.arange(6, 51)

    def amp(ex, per):
        X = np.stack([np.ones(ds.size), np.cos(2*np.pi*ds/per), np.sin(2*np.pi*ds/per)], 1)
        c = np.linalg.lstsq(X, ex, rcond=None)[0]
        return np.hypot(c[1], c[2]), np.degrees(np.arctan2(c[2], c[1]))
    exr = (real.sum((0, 2)) - fab.sum((1, 3)).mean(0))[ds]
    decir("\nH1 exceso por separación d (tallos de 4 pares, todas las posiciones; z):")
    sdd = fab.sum((1, 3)).std(0, ddof=1)[ds]
    decir("  " + " ".join(f"{d}:{e/s_:+.1f}" for d, e, s_ in zip(ds, exr, sdd)))
    for per in (10.5, 8.0, 13.0):
        A, fase = amp(exr, per)
        nul = []
        for i in range(ar.NFAB):
            o = np.delete(fab, i, 0)
            nul.append(amp((fab[i].sum((0, 2)) - o.sum((1, 3)).mean(0))[ds], per)[0])
        nul = np.array(nul)
        decir(f"  período {per:4.1f}: amplitud real {A:.1f} (fase {fase:+.0f}°), nulo media {nul.mean():.1f}, p95 {np.percentile(nul, 95):.1f}, "
              f"máx {nul.max():.1f} -> {'DESTACA' if A > np.percentile(nul, 95) else 'no destaca'}")
    # ---- H2 composición
    decir("\nH2 exceso por pares G-C del tallo (d = 6..50; real / fabricados; z):")
    rg = real[:, 6:51, :].sum((0, 1)); fg = fab[:, :, 6:51, :].sum((1, 2))
    for g in range(5):
        decir(f"  {g} pares G-C: real {rg[g]:.0f}, fabricados {fg[:, g].mean():.0f} -> razón {rg[g]/fg[:, g].mean():.3f}; "
              f"z {(rg[g] - fg[:, g].mean())/(fg[:, g].std(ddof=1)*np.sqrt(1 + 1/20)):+.2f}")
    # ---- H3 posición
    decir("\nH3 exceso por posición (d = 6..50; tallos de exceso por 1.000 letras; z):")
    rp = real[:, 6:51, :].sum((1, 2)); fp = fab[:, :, 6:51, :].sum((2, 3))
    for i, n in enumerate(POS):
        decir(f"  {n:26s} {nl[i]:7d} letras: exceso {(rp[i] - fp[:, i].mean())/nl[i]*1000:+6.2f} por 1.000 "
              f"(razón {rp[i]/fp[:, i].mean():.3f}); z {(rp[i] - fp[:, i].mean())/(fp[:, i].std(ddof=1)*np.sqrt(1 + 1/20)):+.2f}")
    # H2 x H3 (descriptivo, añadido después de ver H2 y H3): composición del tallo por posición
    decir("\nH2 x H3 (descriptivo): razón real/fabricados por posición, tallos ricos en A-T (0-1 G-C) y en G-C (3-4 G-C):")
    for i, n in enumerate(POS):
        r_at, f_at = real[i, 6:51, :2].sum(), fab[:, i, 6:51, :2].sum((1, 2))
        r_gc, f_gc = real[i, 6:51, 3:].sum(), fab[:, i, 6:51, 3:].sum((1, 2))
        zf = lambda r, f: (r - f.mean())/(f.std(ddof=1)*np.sqrt(1 + 1/20))
        decir(f"  {n:26s} A-T {r_at/f_at.mean():.3f} (z {zf(r_at, f_at):+.1f}; {(r_at - f_at.mean())/nl[i]*1000:+.1f} por 1.000)   "
              f"G-C {r_gc/f_gc.mean():.3f} (z {zf(r_gc, f_gc):+.1f}; {(r_gc - f_gc.mean())/nl[i]*1000:+.1f} por 1.000)")
    # CONTROL DE COMPOSICIÓN (añadido después de ver H2 x H3; descriptivo): "tallos iguales" (la misma letra en (x-j, y+j)),
    # con la misma composición que los espejos pero sin complementariedad. Razón doble = (espejo real/fab) / (igual real/fab).
    ri = os.path.join(CACHE, "fab_espejo_huellas_igual_o7.npy")
    if os.path.exists(ri):
        fabi = np.load(ri)
    else:
        fabi = np.array([conteo_tallos(np.load(os.path.join(CACHE, f"fab7_{i:02d}.npy")), lab, 7, modo="igual")
                         for i in range(ar.NFAB)])
        np.save(ri, fabi)
    reali = conteo_tallos(s, lab, 7, modo="igual")
    decir("\nCONTROL DE COMPOSICIÓN: razón real/fabricados de tallos IGUALES y razón doble espejo/igual "
          "(A-T = 0-1 de 4 posiciones con C o G; G-C = 3-4):")
    for i, n in enumerate(POS):
        out = []
        for nombre, sl in (("A-T", slice(0, 2)), ("G-C", slice(3, 5))):
            re_, fe = real[i, 6:51, sl].sum(), fab[:, i, 6:51, sl].sum((1, 2))
            ri_, fi = reali[i, 6:51, sl].sum(), fabi[:, i, 6:51, sl].sum((1, 2))
            dob = (re_/fe)/(ri_/fi)                               # por fabricado
            dob_r = (re_/fe.mean())/(ri_/fi.mean())
            out.append(f"{nombre}: igual {ri_/fi.mean():.3f}, doble {dob_r:.3f} [nulo {np.percentile(dob, 5):.3f}-{np.percentile(dob, 95):.3f}]")
        decir(f"  {n:26s} " + "   ".join(out))
    # V1 rápido: total por fabricado contra los otros
    tot = fab[:, :, 6:51, :].sum((1, 2, 3))
    zv = [(tot[i] - np.delete(tot, i).mean())/(np.delete(tot, i).std(ddof=1)*np.sqrt(1 + 1/19)) for i in range(10)]
    decir(f"\nV1 total: {sum(abs(v) > 3 for v in zv)}/10 con |z| > 3; real total z "
          f"{(real[:, 6:51].sum() - tot.mean())/(tot.std(ddof=1)*np.sqrt(1 + 1/20)):+.2f}. Tiempo {time.time() - t0:.0f} s")


def clases_locales(s, rasgos, cdscnt):
    """Posición (0..6, como POS) x cuartil de G+C en ±50 (0..3) -> clase 0..27 por letra (-1 en CDS)."""
    N = s.size
    INF = 10**9
    d_ini = np.full(N, INF); d_fin = np.full(N, INF)
    for r in rasgos:
        if r["tipo"] != "CDS":
            continue
        a, b = r["tramos"][0][0], r["tramos"][-1][1]
        if r["hebra"] == 1:
            lo = max(a - 400, 0); d_ini[lo:a] = np.minimum(d_ini[lo:a], a - np.arange(lo, a))
            hi = min(b + 400, N); d_fin[b:hi] = np.minimum(d_fin[b:hi], np.arange(b, hi) - b + 1)
        else:
            hi = min(b + 400, N); d_ini[b:hi] = np.minimum(d_ini[b:hi], np.arange(b, hi) - b + 1)
            lo = max(a - 400, 0); d_fin[lo:a] = np.minimum(d_fin[lo:a], a - np.arange(lo, a))
    pos = np.full(N, 6, np.int64)
    usa_ini = d_ini <= d_fin
    for j, (u0, u1) in enumerate([(0, 60), (60, 150), (150, 400)]):
        pos[usa_ini & (d_ini > u0) & (d_ini <= u1)] = j
        pos[~usa_ini & (d_fin > u0) & (d_fin <= u1)] = 3 + j
    gc = ((s == 1) | (s == 2)).astype(np.float64)
    c = np.concatenate([[0], np.cumsum(gc)])
    i = np.arange(N)
    lo, hi = np.maximum(i - 50, 0), np.minimum(i + 51, N)
    loc = (c[hi] - c[lo])/(hi - lo)
    nc = cdscnt == 0
    q = np.quantile(loc[nc], [.25, .5, .75])
    cl = pos*4 + np.searchsorted(q, loc)
    cl[~nc] = -1
    return cl, pos


class ModeloLocal:
    """Markov de orden 5 por clase local, suavizado hacia la tabla común, para las letras libres entre genes."""
    def __init__(self, s, cl, libre, k=5, alfa=20.0):
        self.k, self.cl, self.libre = k, cl, libre
        N = s.size
        x = np.flatnonzero(libre & (np.arange(N) >= k))
        ctx = np.zeros(x.size, np.int64)
        for j in range(k):
            ctx = ctx*4 + s[x - k + j]
        nctx = 4**k
        # suavizado jerárquico DENTRO de la clase: orden 5 -> orden 2 de la clase -> orden 2 común
        ctx2 = ctx % 16
        g2 = np.zeros((16, 4)); np.add.at(g2, (ctx2, s[x]), 1)
        pg2 = (g2 + .25)/(g2.sum(1, keepdims=True) + 1)
        c2 = np.zeros((28, 16, 4)); np.add.at(c2, (cl[x], ctx2, s[x]), 1)
        p2 = (c2 + alfa*pg2[None])/(c2.sum(2, keepdims=True) + alfa)
        cnt = np.zeros((28, nctx, 4)); np.add.at(cnt, (cl[x], ctx, s[x]), 1)
        P = (cnt + 4.0*p2[:, np.arange(nctx) % 16])/(cnt.sum(2, keepdims=True) + 4.0)
        self.cum = np.cumsum(P, 2)

    def fabricar(self, base, rng):
        G = base.copy()
        k = self.k
        x = np.flatnonzero(self.libre & (np.arange(G.size) >= k))
        u = rng.random(x.size)
        cum, cl = self.cum, self.cl
        Gl = G.tolist()
        for n, i in enumerate(x.tolist()):
            c = 0
            for j in range(i - k, i):
                c = c*4 + Gl[j]
            fila = cum[cl[i], c]
            v = u[n]
            Gl[i] = 0 if v < fila[0] else 1 if v < fila[1] else 2 if v < fila[2] else 3
        return np.array(Gl, np.int8)


def etapa_local():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = ar.preparar2()
    N = s.size
    rep20 = ar.repeticiones20(s)
    lc = ar.baja_complejidad(s)
    libre = (cdscnt == 0) & ~lc & (s >= 0)
    cl, pos = clases_locales(s, rasgos, cdscnt)
    ml = ModeloLocal(s, cl, libre)
    decir(f"tablas por clase: {time.time() - t0:.0f} s")
    fabs = []
    for i in range(ar.NFAB + 1):
        ruta = os.path.join(CACHE, f"fabL_{i:02d}.npy")
        if os.path.exists(ruta):
            F = np.load(ruta)
        else:
            base = np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")) if i < ar.NFAB else ad.fresca(1, s, cdscnt, genes, en_modelo)
            F = ml.fabricar(base, np.random.default_rng([SEMILLA, 1000 + i]))
            assert ar.traduce_igual(F, genes)
            np.save(ruta, F)
            if i == 0:
                decir(f"  primer fabricado local: {time.time() - t0:.0f} s")
        fabs.append(F)
    gcr = lambda G, m: ((G[m] == 1) | (G[m] == 2)).mean()
    decir("(a) G+C real vs fabricado local vs Modelo (orden 5), por posición:")
    F5 = np.load(os.path.join(CACHE, "fab_00.npy"))
    for j, n in enumerate(POS):
        m = libre & (pos == j)
        decir(f"  {n:26s} real {gcr(s, m):.3f}  local {np.mean([gcr(F, m) for F in fabs[:5]]):.3f}  Modelo {gcr(F5, m):.3f}")
    ruta = os.path.join(CACHE, "fabL_zmax.npy")
    if os.path.exists(ruta):
        fZ = np.load(ruta)
    else:
        fZ = np.array([espejo_fase(ar.ventanas(F, NV))[1] for F in fabs[:ar.NFAB]])
        np.save(ruta, fZ)
    decir(f"Zmax de los fabricados locales: {time.time() - t0:.0f} s")
    sin_rep = ar.ventanas(rep20.astype(np.int8), NV).mean(1) <= .1
    decir("(b) V1:")
    buenas, fa = 0, []
    for i in range(10):
        o = np.delete(fZ, i, 0)
        z = z_suma(fZ[i], o, sin_rep); fa.append((z_pred(fZ[i], o) > 3.5).mean()); buenas += abs(z) <= 3
        decir(f"  {i}: z sumado {z:+.2f}; falsas alarmas {fa[-1]:.4f}")
    decir(f"  V1: {buenas}/10; falsas alarmas {np.mean(fa):.4f} -> {'PASA' if buenas >= 9 and np.mean(fa) <= .012 else 'FALLA'}")
    sel = cats["fin_gen_100"] | cats["intergenico_100"]
    _, real0, _ = espejo_fase(ar.ventanas(s, NV))
    Rf = fabs[ar.NFAB]
    decir("\nPor categoría contra el nulo local (descriptivo):")
    for c in ("fin_gen_100", "intergenico_100", "inicio_gen_150", "baja_complejidad", "repeticion_20"):
        decir(f"  {c:18s} z {z_suma(real0, fZ, cats[c]):+.2f}")
    ning = ~np.any(np.array(list(cats.values())), 0)
    decir(f"  {'sin categoría':18s} z {z_suma(real0, fZ, ning):+.2f}")

    def borrar(m):
        G2 = s.copy(); G2[m] = Rf[m]
        toc = np.flatnonzero(ar.ventanas(m.astype(np.int8), NV).any(1)); toc = toc[toc < real0.size]
        out = real0.copy()
        if toc.size:
            out[toc] = espejo_fase(ar.ventanas(G2, NV)[toc])[1]
        return out
    rng = np.random.default_rng([SEMILLA, 1100])
    zs = {}
    for pad in (0, 20):
        mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, pad)
        mT, zon = sitios_tf(N, pad)
        decir(f"\n=== cascada contra el nulo local, zonas {'normales' if pad == 0 else '±20'} ===")
        orden = [("C0 nada", np.zeros(N, bool)), ("C1a RegulonDB", mA), ("C1b + regla (B)", mA | mB),
                 ("C2 + REP = C3", mA | mB | mR), ("C4 + sitios de TF", mA | mB | mR | mT)]
        est = []
        for nombre, m in orden:
            med = borrar(m); est.append(med)
            decir(f"  {nombre:18s} exceso {(med[sel] - fZ[:, sel].mean(0)).sum():+8.1f}  z sumado {z_suma(med, fZ, sel):+.2f}  "
                  f"(fin_gen {z_suma(med, fZ, cats['fin_gen_100']):+.2f}, intergénico {z_suma(med, fZ, cats['intergenico_100']):+.2f})")
        fr, lo, hi = ad.bootstrap_fracciones(est, fZ, sel, np.random.default_rng([SEMILLA, 1101 + pad]))
        for (nombre, _), f, a, b in zip(orden[1:], fr, lo, hi):
            decir(f"  fracción explicada por {nombre:18s} {f:+.2f} [{a:+.2f}, {b:+.2f}]")
        e0 = (real0[sel] - fZ[:, sel].mean(0)).sum(); e3 = (est[3][sel] - fZ[:, sel].mean(0)).sum()
        m3 = mA | mB | mR
        libres = np.flatnonzero((cdscnt == 0) & ~m3 & ~mT)
        fp = []
        for r in range(5):
            mp = np.zeros(N, bool)
            for a, b in zon:
                L = min(b + pad, N) - max(a - pad, 0); x = int(rng.choice(libres)); mp[x:x + L] = True
            Cp = borrar(m3 | mp); fp.append((e3 - (Cp[sel] - fZ[:, sel].mean(0)).sum())/e0)
        decir(f"  placebo en lugar de C4: fracción {np.mean(fp):+.3f} (sd {np.std(fp, ddof=1):.3f})")
        zs[pad] = (z_suma(est[3], fZ, sel), z_suma(est[4], fZ, sel))
    decir(f"\nCRITERIO (nulo local): C3 {zs[0][0]:+.2f} (normales), {zs[20][0]:+.2f} (±20) -> "
          + ("QUEDA ORDEN DE ESPEJOS SIN NOMBRE" if zs[0][0] > 3 and zs[20][0] > 3 else "no se ve orden de espejos sin nombre con esta potencia")
          + f"; C4 {zs[0][1]:+.2f} / {zs[20][1]:+.2f}  [con el Modelo: C3 +7,79 / +7,08; C4 +6,63 / +5,47]")
    # descriptivo: tallos por posición y composición contra el nulo local
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    lab = pos.copy(); lab[(cdscnt > 0) | excl] = -1
    ruta = os.path.join(CACHE, "fabL_tallos.npy")
    if os.path.exists(ruta):
        ft = np.load(ruta)
    else:
        ft = np.array([conteo_tallos(F, lab, 7) for F in fabs[:ar.NFAB]]); np.save(ruta, ft)
    rt = conteo_tallos(s, lab, 7)
    nl = np.array([(lab == i).sum() for i in range(7)])
    decir("\nTallos de 4 pares (d 6-50) sin elementos conocidos ±20, contra el nulo local: razón real/fabricado (z)")
    zf = lambda r, f: (r - f.mean())/(f.std(ddof=1)*np.sqrt(1 + 1/20))
    for i, n in enumerate(POS):
        r_at, f_at = rt[i, 6:51, :2].sum(), ft[:, i, 6:51, :2].sum((1, 2))
        r_gc, f_gc = rt[i, 6:51, 3:].sum(), ft[:, i, 6:51, 3:].sum((1, 2))
        r_t, f_t = rt[i, 6:51].sum(), ft[:, i, 6:51].sum((1, 2))
        decir(f"  {n:26s} todos {r_t/f_t.mean():.3f} ({zf(r_t, f_t):+.1f})  A-T {r_at/f_at.mean():.3f} ({zf(r_at, f_at):+.1f})  "
              f"G-C {r_gc/f_gc.mean():.3f} ({zf(r_gc, f_gc):+.1f})  [{nl[i]} letras]")
    tot_r, tot_f = rt[:, 6:51].sum(), ft[:, :, 6:51].sum((1, 2, 3))
    decir(f"  total: razón {tot_r/tot_f.mean():.3f}, z {zf(tot_r, tot_f):+.2f}  [contra orden 7 global: z +35]")
    decir(f"\nTiempo {time.time() - t0:.0f} s")


def termseq(N):
    """Finales 3' de Term-seq (Adams 2021), unidos entre condiciones. Devuelve lista (pos0, hebra)."""
    import pandas as pd
    x = pd.read_excel(os.path.join(RAIZ, "datos", "termseq_adams2021", "supp1.xlsx"), sheet_name=None, header=None)
    fin = set()
    for v in x.values():
        v = v.iloc[2:]
        for pos, h in zip(v[0], v[1]):
            if str(h).strip() in "+-" and str(pos).strip().isdigit():
                fin.add((int(pos) - 1, 1 if str(h).strip() == "+" else -1))
    out = []
    for h in (1, -1):
        ps = sorted(p for p, hh in fin if hh == h)
        for p in ps:
            if not out or out[-1][1] != h or p - out[-1][0] > 10:
                out.append((p, h))
    return out


def etapa_termseq():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = ar.preparar2()
    N = s.size
    rep20 = ar.repeticiones20(s)
    fins = termseq(N)
    zts = [(max(p - 60, 0), min(p + 11, N)) if h == 1 else (max(p - 10, 0), min(p + 61, N)) for p, h in fins]
    mTS = ad.mascara(zts, N)
    decir(f"Term-seq: {len(fins)} finales distintos ({sum(h == 1 for _, h in fins)} en +); máscara {mTS.sum()} letras, "
          f"{(mTS & (cdscnt == 0)).sum()} fuera de CDS")
    _, pos = clases_locales(s, rasgos, cdscnt)
    fZ = np.load(os.path.join(CACHE, "fabL_zmax.npy"))
    fabs = [np.load(os.path.join(CACHE, f"fabL_{i:02d}.npy")) for i in range(ar.NFAB + 1)]
    Rf = fabs[ar.NFAB]
    sel = cats["fin_gen_100"] | cats["intergenico_100"]
    _, real0, _ = espejo_fase(ar.ventanas(s, NV))

    def borrar(m):
        G2 = s.copy(); G2[m] = Rf[m]
        toc = np.flatnonzero(ar.ventanas(m.astype(np.int8), NV).any(1)); toc = toc[toc < real0.size]
        out = real0.copy()
        if toc.size:
            out[toc] = espejo_fase(ar.ventanas(G2, NV)[toc])[1]
        return out
    rng = np.random.default_rng([SEMILLA, 1200])
    ver = {}
    for pad in (0, 20):
        mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, pad)
        m3 = mA | mB | mR
        mT, _ = sitios_tf(N, pad)
        nuevas = mTS & ~m3
        decir(f"\n=== zonas {'normales' if pad == 0 else '±20'} === TS fuera de C3: {nuevas.sum()} letras "
              f"({(nuevas & (cdscnt == 0)).sum()} fuera de CDS); TS que ya estaba en C3: {(mTS & m3).sum()}")
        C3 = borrar(m3); C5 = borrar(m3 | mTS)
        e0 = (real0[sel] - fZ[:, sel].mean(0)).sum()
        e3 = (C3[sel] - fZ[:, sel].mean(0)).sum(); e5 = (C5[sel] - fZ[:, sel].mean(0)).sum()
        decir(f"  C3 z {z_suma(C3, fZ, sel):+.2f} (exceso {e3:+.1f}); C5 = C3 + Term-seq z {z_suma(C5, fZ, sel):+.2f} (exceso {e5:+.1f})"
              f"  (fin_gen {z_suma(C5, fZ, cats['fin_gen_100']):+.2f}, intergénico {z_suma(C5, fZ, cats['intergenico_100']):+.2f})")
        fr, lo, hi = ad.bootstrap_fracciones([real0, C3, C5], fZ, sel, np.random.default_rng([SEMILLA, 1201 + pad]))
        decir(f"  fracción explicada por Term-seq {fr[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]  (de lo que quedaba en C3: {(e3 - e5)/e3:.0%})")
        libres = np.flatnonzero((cdscnt == 0) & ~m3 & ~mTS)
        fp = []
        for r in range(5):
            mp = np.zeros(N, bool)
            for a, b in zts:
                L = b - a; x = int(rng.choice(libres)); mp[x:x + L] = True
            mp &= ~m3
            mp_n = mp.sum()
            Cp = borrar(m3 | mp); fp.append((e3 - (Cp[sel] - fZ[:, sel].mean(0)).sum())/e0)
        fp = np.array(fp)
        decir(f"  placebo (mismas longitudes al azar entre genes, {mp_n} letras nuevas en la última réplica): fracción "
              f"{fp.mean():+.3f} (sd {fp.std(ddof=1):.3f})")
        ver[pad] = (fr[1], fp.mean() + 2*fp.std(ddof=1), z_suma(C5, fZ, sel))
    def lee(f, umb, z5):
        if f <= umb:
            return "no se ve que esté en finales medidos con esta potencia"
        return ("lo que quedaba sin nombre está, en lo principal, en finales de ARN medidos" if z5 <= 2 else
                "una parte está en finales medidos y otra parte sigue sin nombre" if z5 > 3 else "intermedio (C5 entre 2 y 3)")
    decir("\nCRITERIO TERMSEQ: " + "; ".join(f"{'normales' if p == 0 else '±20'}: fracción {v[0]:+.3f} vs placebo+2sd {v[1]:+.3f}, "
          f"C5 {v[2]:+.2f} -> {lee(*v)}" for p, v in ver.items()))
    # (2) tallos dentro y fuera de TS
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    lab = pos*2 + mTS.astype(np.int64); lab[(cdscnt > 0) | excl] = -1
    ruta = os.path.join(CACHE, "fabL_tallos_ts.npy")
    if os.path.exists(ruta):
        ft = np.load(ruta)
    else:
        ft = np.array([conteo_tallos(F, lab, 14) for F in fabs[:ar.NFAB]]); np.save(ruta, ft)
    rt = conteo_tallos(s, lab, 14)
    zf = lambda r, f: (r - f.mean())/(f.std(ddof=1)*np.sqrt(1 + 1/20))
    decir("\nTallos de 4 pares (d 6-50), sin elementos conocidos ±20, contra el nulo local: DENTRO / FUERA de ventanas Term-seq")
    tot = {0: [0, 0], 1: [0, 0]}
    for i, n in enumerate(POS):
        partes = []
        for k, nom in ((1, "dentro"), (0, "fuera")):
            j = 2*i + k
            r_, f_ = rt[j, 6:51].sum(), ft[:, j, 6:51].sum((1, 2))
            r_gc, f_gc = rt[j, 6:51, 3:].sum(), ft[:, j, 6:51, 3:].sum((1, 2))
            nl = (lab == j).sum()
            tot[k][0] += r_ - f_.mean(); tot[k][1] += nl
            partes.append(f"{nom} {nl:6d} letras: razón {r_/f_.mean():.3f} (z {zf(r_, f_):+.1f}), G-C {r_gc/f_gc.mean():.3f}, "
                          f"exceso {r_ - f_.mean():+6.0f}")
        decir(f"  {n:26s} " + " | ".join(partes))
    decir(f"  TOTAL exceso dentro {tot[1][0]:+.0f} en {tot[1][1]} letras ({tot[1][0]/tot[1][1]*1000:+.1f} por 1.000); "
          f"fuera {tot[0][0]:+.0f} en {tot[0][1]} letras ({tot[0][0]/tot[0][1]*1000:+.1f} por 1.000)")
    decir(f"\nTiempo {time.time() - t0:.0f} s")


def etapa_gt():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    rep20 = ar.repeticiones20(s)
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 20)
    mT, _ = sitios_tf(N, 20)
    excl = mA | mB | mR | mT | ad.mascara([(max(a - 20, 0), min(b + 20, N)) for a, b in ad.tramos(ad.anotado_arn_movil(rasgos, N))], N)
    cds = sorted((a, b, r["hebra"]) for r in rasgos if r["tipo"] == "CDS" for a, b in [(r["tramos"][0][0], r["tramos"][-1][1])])
    # 0 tándem +, 1 tándem -, 2 genes +, 3 genes -, 4 convergente/divergente (hebra +)
    lab = np.full(N, -1, np.int64)
    for (a0, b0, h0), (a1, b1, h1) in zip(cds[:-1], cds[1:]):
        if a1 <= b0:
            continue
        lab[b0:a1] = (0 if h0 == 1 else 1) if h0 == h1 else 4
    lab[(cdscnt > 0) | excl] = -1
    for g in genes:
        a, b = g["a"], g["b"]
        if b - a < 300:
            continue
        pos = np.arange(a + 150, b - 50) if g["hebra"] == 1 else np.arange(a + 50, b - 150)
        pos = pos[cdscnt[pos] == 1]
        lab[pos] = 2 if g["hebra"] == 1 else 3
    decir("letras por zona: " + ", ".join(f"{n} {(lab == i).sum()}" for i, n in
                                         enumerate(["tándem+", "tándem-", "genes+", "genes-", "conv/div"])))

    def zonas(c):
        """c (5, 4) -> dict zona -> (GTf, ACf, GTs, ACs) en el sentido de la copia."""
        sw = lambda v: v[[1, 0, 3, 2]]
        return {"I tándem (sentido)": c[0] + sw(c[1]), "P genes (sentido)": c[2] + sw(c[3]), "S conv/div (hebra +)": c[4]}

    def L(v):
        return np.log((v[0] + .5)/(v[1] + .5)) - np.log((v[2] + .5)/(v[3] + .5))
    ruta = os.path.join(CACHE, "fab_espejo_gt_o7.npy")
    if os.path.exists(ruta):
        fab = np.load(ruta)
    else:
        fab = np.array([conteo_gt(np.load(os.path.join(CACHE, f"fab7_{i:02d}.npy")), lab, 5) for i in range(ar.NFAB)])
        np.save(ruta, fab)
    real = conteo_gt(s, lab, 5)
    decir(f"conteos: {time.time() - t0:.0f} s")
    Zr = zonas(real)
    Zf = [zonas(f) for f in fab]
    nombres = list(Zr)
    Lf = np.array([[L(z[n]) for n in nombres] for z in Zf])
    malas = 0
    for i in range(10):
        o = np.delete(Lf, i, 0)
        malas += (np.abs((Lf[i] - o.mean(0))/(o.std(0, ddof=1)*np.sqrt(1 + 1/19))) > 3).sum()
    decir(f"V1: {malas} de 30 con |z| > 3")
    res = {}
    for j, n in enumerate(nombres):
        v = Zr[n]
        lr = L(v)
        z = (lr - Lf[:, j].mean())/(Lf[:, j].std(ddof=1)*np.sqrt(1 + 1/20))
        res[n] = z
        decir(f"  {n:22s} GT/AC en tallo {v[0]:.0f}/{v[1]:.0f}, sin aparear {v[2]:.0f}/{v[3]:.0f}; L real {lr:+.3f}, "
              f"fabricados {Lf[:, j].mean():+.3f} (sd {Lf[:, j].std(ddof=1):.3f}); z {z:+.2f}")
    zP, zI = res[nombres[1]], res[nombres[0]]
    if zP > 3:
        v = ("LOS ESPEJOS SIN NOMBRE LLEVAN LA FIRMA DEL ARN" if zI > 3 else
             "sin firma de ARN: compatible con un orden del ADN" if abs(zI) <= 2 else "intermedio: no se decide")
    else:
        v = "la prueba no tiene potencia (el control positivo no pasa); no se concluye nada de la zona entre genes"
    decir(f"\nCRITERIO GT: control positivo z {zP:+.2f}; zona entre genes z {zI:+.2f} -> {v}. Tiempo {time.time() - t0:.0f} s")


def etapa_real():
    import atlas_descomponer as ad
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo, nw2, rep2, cats = ar.preparar2()
    rep20 = ar.repeticiones20(s)
    fZ = np.load(os.path.join(CACHE, "fab_espejo_fase.npy"))
    sel = cats["fin_gen_100"] | cats["intergenico_100"]
    N = s.size
    W = ar.ventanas(s, NV)
    _, real0, pos0 = espejo_fase(W)
    decir(f"real medido: {time.time() - t0:.0f} s")
    decir("Por categoría (z sumado contra las 20; descriptivo):")
    for c, m in sorted(cats.items()):
        if m.sum() >= 20:
            decir(f"  {c:18s} {m.sum():5d} ventanas  z {z_suma(real0, fZ, m):+.2f}")
    ning = ~np.any(np.array(list(cats.values())), 0)
    decir(f"  {'sin categoría':18s} {ning.sum():5d} ventanas  z {z_suma(real0, fZ, ning):+.2f}  (casi todo interior de genes)")
    Rf = ad.fresca(0, s, cdscnt, genes, en_modelo)

    def borrar(m):
        G2 = s.copy(); G2[m] = Rf[m]
        toc = np.flatnonzero(ar.ventanas(m.astype(np.int8), NV).any(1))
        toc = toc[toc < real0.size]
        out = real0.copy()
        if toc.size:
            out[toc] = espejo_fase(ar.ventanas(G2, NV)[toc])[1]
        return out
    res = {}
    for pad in (0, 20):
        mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, pad)
        decir(f"\n=== zonas {'normales' if pad == 0 else 'agrandadas ±20'} ===")
        orden = [("C0 nada", np.zeros(N, bool)), ("C1a RegulonDB", mA), ("C1b + regla (B)", mA | mB), ("C2 + REP = C3", mA | mB | mR)]
        est = []
        for nombre, m in orden:
            med = borrar(m)
            est.append(med)
            decir(f"  {nombre:18s} exceso {(med[sel] - fZ[:, sel].mean(0)).sum():+8.1f}  z sumado {z_suma(med, fZ, sel):+.2f}  "
                  f"(fin_gen {z_suma(med, fZ, cats['fin_gen_100']):+.2f}, intergénico {z_suma(med, fZ, cats['intergenico_100']):+.2f}, "
                  f"fuera {z_suma(med, fZ, ~sel):+.2f})")
        fr, lo, hi = ad.bootstrap_fracciones(est, fZ, sel, np.random.default_rng([SEMILLA, 30 + pad]))
        for (nombre, _), f, a, b in zip(orden[1:], fr, lo, hi):
            decir(f"  fracción explicada por {nombre:18s} {f:+.2f} [{a:+.2f}, {b:+.2f}]")
        res[pad] = est
    arn = cats["tRNA"] | cats["rRNA"] | cats["ncRNA"]
    z3, z3g = z_suma(res[0][-1], fZ, sel), z_suma(res[20][-1], fZ, sel)
    decir(f"  descriptivo: C3 sin ventanas de ARN anotado: {z_suma(res[0][-1], fZ, sel & ~arn):+.2f} (normales), "
          f"{z_suma(res[20][-1], fZ, sel & ~arn):+.2f} (±20)")
    decir(f"\nCRITERIO: C3 {z3:+.2f} (normales), {z3g:+.2f} (±20) -> "
          + ("QUEDA ORDEN DE ESPEJOS SIN NOMBRE" if z3 > 3 and z3g > 3 else "no se ve orden de espejos sin nombre con esta potencia")
          + "  [tallo: C0 +7,95, C3 +4,22]")
    C3 = res[0][-1]
    zw = z_pred(C3, fZ)
    cand = np.flatnonzero(sel)
    top = cand[np.argsort(-zw[cand])][:20]
    nombres = sorted((g["a"], g["b"], g["nombre"], g["hebra"]) for g in genes)
    letras = np.array(list("ACGT"))
    mA, mB, mR, _ = ad.capas(s, cdscnt, rep20, 0)
    G3 = s.copy(); G3[mA | mB | mR] = Rf[mA | mB | mR]
    _, _, p3 = espejo_fase(ar.ventanas(G3, NV)[top])
    decir("\nLAS 20 VENTANAS DE C3 CON MÁS ESPEJOS (centro del mejor espejo y 30 letras a cada lado, en la secuencia borrada):")
    for w, pc in zip(top, p3):
        a0, b0 = w*NV, (w + 1)*NV
        c = a0 + pc//2
        gn = [f"{n}({'+' if h == 1 else '-'})" for a, b, n, h in nombres if a < b0 + 300 and b > a0 - 300 and n]
        decir(f"  v{w} z {zw[w]:+.1f} centro {c}; borrado {(mA | mB | mR)[a0:b0].mean():.0%}; genes {', '.join(gn[:6]) or '-'}")
        decir(f"      {''.join(letras[G3[max(c - 30, 0):c + 31]])}")
    np.savez(os.path.join(RES, "u3_espejo_real.npz"), *res[0])
    decir(f"\nTiempo {time.time() - t0:.0f} s")


def espejo_directo(w, cod=ESPEJO):
    f = cod[w]
    n = w.size
    tot = 0.0
    for h in range(1, HMAX + 1):
        g = f[h:]*np.conj(f[:-h])
        m = g.size
        S, c = {}, {}
        for x in range(m):
            for y in range(x + 1, min(x + DMAX, m - 1) + 1):
                s = x + y
                S[s] = S.get(s, 0) + g[x]*np.conj(g[y])
                c[s] = c.get(s, 0) + 1
        tot += sum(abs(v)**2 - c[s] for s, v in S.items())
    return tot


def z_pred(real, fab):
    nf = fab.shape[0]
    return (real - fab.mean(0))/(np.maximum(fab.std(0, ddof=1), 1e-300)*np.sqrt(1 + 1/nf))


def z_suma(real, fab, sel):
    S = real[sel].sum()
    Sf = fab[:, sel].sum(1)
    return (S - Sf.mean())/(Sf.std(ddof=1)*np.sqrt(1 + 1/Sf.size))


def horquilla(rng, k, lazo=5):
    t = rng.integers(0, 4, k).astype(np.int8)
    return np.concatenate([t, rng.integers(0, 4, lazo).astype(np.int8), ar.rc(t)])


# ======================================================================== etapas
def etapa_v0():
    t0 = time.time()
    rng = np.random.default_rng([SEMILLA, 0])
    W = rng.integers(0, 4, (20, 140)).astype(np.int8)
    r, d = espejo(W), np.array([espejo_directo(w) for w in W])
    err = np.max(np.abs(r - d)/np.maximum(np.abs(d), 1))
    decir(f"V0a rápida vs directa (20 ventanas de 140): dif. relativa máx {err:.1e} -> {'OK' if err < 1e-9 else 'FALLA'}")
    ok_b = True
    for k in (10, 15):
        W = rng.integers(0, 4, (200, NV)).astype(np.int8)
        base = espejo(W)
        for w in W:
            w[200:200 + 2*k + 5] = horquilla(rng, k)
        con = espejo(W)
        pred = sum((k - h)**2 - (k - h) for h in range(1, HMAX + 1) if k > h)
        # V0b': vecinos que no se aparean (la letra antes del tallo no es complemento de la letra después)
        W2 = rng.integers(0, 4, (200, NV)).astype(np.int8)
        b2, _, _ = espejo(W2, perfil=True)
        for w in W2:
            hq = horquilla(rng, k)
            w[200:200 + hq.size] = hq
            w[199] = w[200 + hq.size]                                        # A con A: nunca complementarias
        c2, pm2, _ = espejo(W2, perfil=True)
        _, pm0, _ = espejo(rng.integers(0, 4, (200, NV)).astype(np.int8), perfil=True)
        decir(f"V0b' k={k} con vecinos que no se aparean: razón {(c2 - b2).mean()/pred:.3f}; PERFIL: Pmax con horquilla "
              f"{pm2.mean():.0f} vs sin horquilla {pm0.mean():.0f} (sd {pm0.std():.0f}) -> señal/ruido {(pm2.mean() - pm0.mean())/pm0.std():.1f}; "
              f"fracción sobre el percentil 99 del fondo: {(pm2 > np.percentile(pm0, 99)).mean():.0%}")
        exc = (con - base).mean()
        ok = abs(exc/pred - 1) < .15
        ok_b &= ok
        decir(f"V0b tallo k={k}: exceso medio {exc:.1f} (sd del fondo por ventana {base.std():.1f}); predicción {pred}; "
              f"razón {exc/pred:.3f} -> {'OK' if ok else 'FUERA'}; señal/ruido de UNA horquilla {exc/base.std():.2f}")
    W = rng.integers(0, 4, (20, NV)).astype(np.int8)
    Wrc = np.array([ar.rc(w) for w in W])
    a, b = espejo(W), espejo(Wrc)
    err = np.max(np.abs(a - b)/np.maximum(np.abs(a), 1))
    decir(f"V0c otra hebra: dif. relativa máx {err:.1e} -> {'OK' if err < 1e-9 else 'FALLA'}")
    t = time.time()
    espejo(ar.ventanas(np.load(os.path.join(CACHE, "fab_00.npy")), NV)[:1000])
    decir(f"tiempo: {(time.time() - t)*9.283:.0f} s por genoma (extrapolado de 1.000 ventanas). Total {time.time() - t0:.0f} s")


def fab_espejo(cod, nombre):
    ruta = os.path.join(CACHE, f"fab_{nombre}.npy")
    if os.path.exists(ruta):
        return np.load(ruta)
    if nombre in ("espejo", "espejo_pmax"):                      # se calculan juntos
        E, Pm = [], []
        for i in range(ar.NFAB):
            W = ar.ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV)
            e, pm, _ = espejo(W, cod, perfil=True)
            E.append(e); Pm.append(pm)
        np.save(os.path.join(CACHE, "fab_espejo.npy"), np.array(E))
        np.save(os.path.join(CACHE, "fab_espejo_pmax.npy"), np.array(Pm))
        return np.load(ruta)
    out = np.array([espejo(ar.ventanas(np.load(os.path.join(CACHE, f"fab_{i:02d}.npy")), NV), cod) for i in range(ar.NFAB)])
    np.save(ruta, out)
    return out


def etapa_validar():
    t0 = time.time()
    s, rasgos, cdscnt, genes, en_modelo = ar.cargar()
    N = s.size
    nw = N//NV
    rep2 = ar.ventanas(ar.repeticiones20(s).astype(np.int8), NV).mean(1)
    sin_rep = rep2 <= .1
    t = time.time()
    fE = fab_espejo(ESPEJO, "espejo")
    fP = fab_espejo(ESPEJO, "espejo_pmax")
    decir(f"U3-espejo en las 20 fabricadas: {time.time() - t:.0f} s")
    fC = fab_espejo(FUERTE_DEBIL, "espejo_fuerte_debil")
    fT = np.load(os.path.join(CACHE, "fab_tallo.npy"))
    # ---- V1
    decir("\nV1 (seudo-real = fabricada i contra las otras 19):")
    buenas, fr = 0, []
    buenasP, frP = 0, []
    for i in range(10):
        otras = np.delete(fE, i, 0)
        z = z_suma(fE[i], otras, sin_rep)
        zw = z_pred(fE[i], otras)
        fr.append((zw > 3.5).mean())
        buenas += abs(z) <= 3
        zp = z_pred(fP[i], np.delete(fP, i, 0))
        frP.append((zp > 3.5).mean())
        buenasP += abs(z_suma(fP[i], np.delete(fP, i, 0), sin_rep)) <= 3
        decir(f"  {i}: z sumado {z:+.2f}; ventanas con z > 3,5: {fr[-1]:.4f}; Pmax: falsas alarmas {frP[-1]:.4f}")
    from scipy.stats import t as tdist
    decir(f"V1: {buenas}/10 con |z| <= 3 -> {'PASA' if buenas >= 9 else 'FALLA'}; ventanas con z > 3,5 en promedio "
          f"{np.mean(fr):.4f} (t con 18 gl daría {tdist.sf(3.5, 18):.4f})")
    v1P = buenasP >= 9 and np.mean(frP) <= .01
    decir(f"V1 Pmax: {buenasP}/10 con |z sumado| <= 3; falsas alarmas {np.mean(frP):.4f} -> {'PASA' if v1P else 'FALLA'}")
    # huecos fuera de genes (como validar2 del atlas)
    mod_tramos = [(a, b) for a, b in ar.Modelo(s, cdscnt, genes, en_modelo).tramos]
    huecos = {}
    for a, b in mod_tramos:
        for x in range(a, b - 40 + 1, 40):
            w = x//NV
            if w < nw and (x + 39)//NV == w:
                huecos.setdefault(w, []).append(x)
    F0 = np.load(os.path.join(CACHE, "fab_00.npy"))
    oE, oC, oT = fE[1:], fC[1:], fT[1:]
    rng = np.random.default_rng([SEMILLA, 1])

    def plantar(ws, hacer):
        Fp = F0.copy()
        for w in ws:
            x = int(rng.choice(huecos[w]))
            seg = hacer()
            Fp[x:x + seg.size] = seg
        return Fp

    def medir(Fp, ws, cual):
        out = {}
        Wp = ar.ventanas(Fp, NV)[ws]
        sel = np.zeros(nw, bool)
        sel[ws] = True
        if "P" in cual:
            r = fP[0].copy(); r[ws] = espejo(Wp, perfil=True)[1]; out["pmax"] = (z_suma(r, fP[1:], sel), z_pred(r, fP[1:]))
        if "E" in cual:
            r = fE[0].copy(); r[ws] = espejo(Wp); out["espejo"] = (z_suma(r, oE, sel), z_pred(r, oE))
        if "C" in cual:
            r = fC[0].copy(); r[ws] = espejo(Wp, FUERTE_DEBIL); out["fuerte_debil"] = (z_suma(r, oC, sel), z_pred(r, oC))
        if "T" in cual:
            r = fT[0].copy(); r[ws] = ar.medir_tallo(Wp); out["tallo"] = (z_suma(r, oT, sel), z_pred(r, oT))
        return out
    # ceguera a copias
    wc = rng.choice(list(huecos), 200, replace=False)

    def copia():
        t_ = rng.integers(0, 4, 10).astype(np.int8)
        return np.concatenate([t_, rng.integers(0, 4, 5).astype(np.int8), t_])
    Fp = plantar(wc, copia)
    m = medir(Fp, wc, "E")
    zc_e = m["espejo"][0]
    cer = ar.medir(ar.ventanas(Fp, NV)[wc])[0][:, 0]
    cer0 = ar.medir(ar.ventanas(F0, NV)[wc])[0][:, 0]
    decir(f"\nV1 copias directas (200 ventanas, tramo de 10): U3-espejo z sumado {zc_e:+.2f} (pide |z| <= 2 -> "
          f"{'PASA' if abs(zc_e) <= 2 else 'FALLA'}); contraste U^3 cerca (fuerte/débil): cambio medio por ventana "
          f"{(cer - cer0).mean():+.3g} vs {cer0.std():.3g} de dispersión entre ventanas (descriptivo)")
    # ---- V2
    decir("\nV2 (horquillas plantadas en fab_00, contra las otras 19):")
    wa = rng.choice(list(huecos), 200, replace=False)
    Fp = plantar(wa, lambda: horquilla(rng, 10))
    m = medir(Fp, wa, "ECTP")
    zE, zC, zT = m["espejo"][0], m["fuerte_debil"][0], m["tallo"][0]
    decir(f"  (a) 1 horquilla k=10 en 200 ventanas: z sumado U3-espejo {zE:+.2f}; U^3-tallo {zT:+.2f}; control fuerte/débil {zC:+.2f}")
    decir(f"      detección por ventana (z > 3,5): espejo {(m['espejo'][1][wa] > 3.5).mean():.0%}, perfil Pmax "
          f"{(m['pmax'][1][wa] > 3.5).mean():.0%}, tallo {(m['tallo'][1][wa] > 3.5).mean():.0%}; z sumado Pmax {m['pmax'][0]:+.2f}")
    ok_c = abs(zC) <= 2
    otras_w = np.setdiff1d(np.arange(nw), wa)
    decir(f"  (b) ventanas sueltas, 1 horquilla por ventana en 60 ventanas (falsas alarmas en ventanas sin plantar entre "
          f"paréntesis):")
    for k in (8, 10, 12, 15):
        wb = rng.choice(list(huecos), 60, replace=False)
        mm = medir(plantar(wb, lambda: horquilla(rng, k)), wb, "ETP")
        fa = (z_pred(fE[0], oE)[otras_w] > 3.5).mean()
        faP = (z_pred(fP[0], fP[1:])[otras_w] > 3.5).mean()
        detP = (mm['pmax'][1][wb] > 3.5).mean()
        if k == 10:
            v2P = detP >= .5 and faP <= .01
        decir(f"      k={k:2d}: PERFIL Pmax {detP:4.0%} (falsas alarmas {faP:.2%}; z medio {mm['pmax'][1][wb].mean():+.1f})")
        decir(f"      k={k:2d}: espejo {(mm['espejo'][1][wb] > 3.5).mean():4.0%} (z medio {mm['espejo'][1][wb].mean():+.1f}); "
              f"tallo {(mm['tallo'][1][wb] > 3.5).mean():4.0%} (z medio {mm['tallo'][1][wb].mean():+.1f})  ({fa:.2%})")
    decir(f"  (c) control fuerte/débil |z| <= 2: {'PASA' if ok_c else 'FALLA'}")
    decir(f"CRITERIO perfil: V1 Pmax {'pasa' if v1P else 'falla'}; k=10 detectadas >= 50 % con falsas alarmas <= 1 %: "
          f"{'SE CUMPLE' if v2P else 'no se cumple'}")
    mejor = zE >= 2*zT and zE > 0
    decir(f"\nCRITERIO: U3-espejo {zE:+.2f} vs 2 x tallo {2*zT:+.2f} -> "
          + ("LA U3-ESPEJO ES MEJOR QUE EL U3-TALLO" if mejor else "no se muestra que sea mejor") + f". Tiempo {time.time() - t0:.0f} s")


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "v0"
    os.makedirs(RES, exist_ok=True)
    _log = open(os.path.join(RES, f"u3_espejo_{etapa}.log"), "a", encoding="utf-8")
    ar._log = _log
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:                                            # noqa: BLE001
        pass
    decir(f"=== u3_espejo {etapa} · {time.strftime('%Y-%m-%d %H:%M')} ===")
    {"v0": etapa_v0, "validar": etapa_validar, "fase": etapa_fase, "real": etapa_real, "plegado": etapa_plegado, "plegado2": etapa_plegado2, "c4": etapa_c4, "origen": etapa_origen, "gt": etapa_gt, "gt2": etapa_gt2, "huellas": etapa_huellas, "local": etapa_local, "termseq": etapa_termseq}[etapa]()
