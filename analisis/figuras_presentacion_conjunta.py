"""Figuras de la presentación, con la notación: f_b, "bases desordenadas", nombres
en castellano. Lee resultados ya guardados; sólo calcula de nuevo los mapas de dos genomas y los t-SNE.

Uso (menos de 2 min): python analisis/figuras_presentacion_conjunta.py
Escribe informes/presentacion_conjunta/figs/*.pdf.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas import markov                                             # noqa: E402
from herramientas.mapa_u3 import mapa_completo                              # noqa: E402
import capa_orden as co                                                     # noqa: E402
import mapa_cerca_lejos as m                                                # noqa: E402
import mitos_vuelo as mv                                                    # noqa: E402
import clasificar_especies as pc                                                    # noqa: E402
from sklearn.manifold import TSNE                                           # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(RAIZ, "informes", "presentacion_conjunta", "figs")
RES = co.SALIDA
TINTA, TINTA2 = "#222222", "#555555"
PROFUNDO, AZUL, NARANJO, GRIS, CLARO = "#0A2D5A", "#1F5FA8", "#D2691E", "#6B7278", "#9FB6D6"
VERDE, MAGENTA, OCRE = "#2A9D8F", "#B0417E", "#A87C00"
BASES = {"A": (AZUL, "o"), "C": (NARANJO, "s"), "G": (VERDE, "^"), "T": (MAGENTA, "D")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777",
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
                     "axes.titlesize": 10, "pdf.fonttype": 42, "legend.frameon": False})
NOMBRE = {"Circovirus porcine1": "PCV1", "Circovirus porcine2": "PCV2", "Circovirus porcine3": "PCV3", "Circovirus porcine4": "PCV4",
          "Circovirus duck": "pato", "Circovirus goose": "ganso", "Circovirus canine": "perro", "Circovirus pigeon": "paloma",
          "Circovirus parrot": "loro", "Cyclovirus foca": "foca"}
SEN = {m.PP: "compleja"}


def nombre(e, s):
    return f"{NOMBRE.get(e, e)} {SEN.get(s, s)}"


def diagonal(ax, x, y):
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8, zorder=1)


def nubes(guardar, X, Y, tit_izq, tit_der, et_x, et_y):
    fig, ejes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for ax, (x, y), t in zip(ejes, (X, Y), (tit_izq, tit_der)):
        for j, b in enumerate("ACGT"):
            c, mk = BASES[b]
            ax.scatter(x[:, j], y[:, j], s=9, color=c, marker=mk, alpha=0.75, lw=0, label=b, zorder=2)
        diagonal(ax, x.ravel(), y.ravel())
        ax.set_title(t)
        ax.set_xlabel(et_x)
        ax.set_ylabel(et_y)
        ax.locator_params(nbins=5)
    ejes[0].legend(title="base", fontsize=8, title_fontsize=8, loc="upper left", markerscale=1.4, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, guardar))
    plt.close(fig)


def fig_plan():
    filas = list(csv.DictReader(open(os.path.join(pc.SALIDA, "clasificar_especies.tsv"), encoding="utf-8"), delimiter="\t"))
    especies, todos, muestra, idx = pc.genomas()
    orden = dict(muestra)
    filas = [r for r in filas if r["acceso"] in orden]
    col = lambda p: np.array([[float(r[f"{p}_{b}"]) for b in "ACGT"] for r in filas])
    u2, u3, u2b, u3b = col("U2"), col("U3"), col("U2bar"), col("U3bar")
    cu3, cu2 = np.corrcoef(u3.ravel(), u3b.ravel())[0, 1], np.corrcoef(u2.ravel(), u2b.ravel())[0, 1]
    nubes("desordenar.pdf", (u3, u3b), (u2, u2b), rf"$\|f_b\|_{{U^3}}$: correlación {cu3:.3f}", rf"$\|f_b\|_{{U^2}}$: correlación {cu2:.3f}",
          "genoma real", "mismo genoma,\nbases desordenadas")
    # fórmula con sólo proporciones y largo
    P = np.array([[np.mean(idx[r["acceso"]] == j) for j in range(4)] for r in filas])
    N = np.array([len(idx[r["acceso"]]) for r in filas], float)[:, None]
    f3 = (3/N)**(1/8)*np.sqrt(P*(1 - P))
    f2 = (2/N)**(1/4)*np.sqrt(P*(1 - P))
    e3 = 100*np.median(np.abs(f3 - u3)/u3)
    e2 = 100*np.median(np.abs(f2 - u2)/u2)
    print(f"fórmula: error mediano U3 {e3:.3f} %, U2 {e2:.2f} %")
    nubes("formula.pdf", (f3, u3), (f2, u2), rf"$U^3$: $(3/N)^{{1/8}}\sqrt{{p_b(1-p_b)}}$, error mediano {e3:.2f} %",
          rf"$U^2$: $(2/N)^{{1/4}}\sqrt{{p_b(1-p_b)}}$, error mediano {e2:.1f} %", "fórmula (sólo $p_b$ y $N$)", "valor calculado")
    # t-SNE: cinco tonos por dos marcas: identidad doble, sin inventar más tonos
    y = np.array([r["especie"] for r in filas])
    largos = np.array([int(r["largo"]) for r in filas])
    ocho = np.hstack([u2, u3])
    orden_c = np.array([[float(r[c]) for c in pc.COLUMNAS if c.startswith("U3nd_")] for r in filas])
    tonos = [AZUL, NARANJO, VERDE, MAGENTA, OCRE]
    esc = lambda X: (X - X.mean(0))/np.where(X.std(0) > 0, X.std(0), 1)
    fig, ejes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for k, (ax, X, t) in enumerate(zip(ejes, (ocho, orden_c), ("Ocho normas: una isla por especie", "Sólo la parte de orden de $U^3$ (7 señales)"))):
        Pt = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(esc(X))
        for j, e in enumerate(especies):
            s = y == e
            ax.scatter(Pt[s, 0], Pt[s, 1], s=16 if j < 5 else 20, color=tonos[j % 5], marker="o" if j < 5 else "^", lw=0, label=NOMBRE[e], alpha=0.9)
            if k == 0:
                c = np.median(Pt[s], 0)
                ax.annotate(NOMBRE[e], c, xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=TINTA2)
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        for lado in ax.spines.values():
            lado.set_visible(False)
    ejes[1].legend(fontsize=7, ncol=2, loc="lower right", handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "tsne.pdf"))
    plt.close(fig)


def fig_escalera():
    K = 4
    u3 = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(RES, "capa_orden.tsv"), encoding="utf-8"), delimiter="\t"):
        u3[(r["especie"], r["senal"])][r["acceso"]] = np.array([float(r[c]) for c in ["real"] + [f"{f}{i}" for f in ("B", "M1", "M2", "F") for i in range(K)]])

    def frac(caso, fam):
        M = np.array(list(u3[caso].values()))
        j = {"B": 0, "M1": 1, "M2": 2, "F": 3}[fam]
        return np.mean(M[:, 0] > M[:, 1 + j*K:1 + (j + 1)*K].max(1))
    p = "Circovirus porcine"
    casos = [(p + "2", m.PP), (p + "3", "A"), (p + "3", "T"), (p + "4", "C"), (p + "4", "G"), (p + "1", m.PP),
             ("Circovirus goose", "T"), ("Circovirus duck", "A"), ("Circovirus duck", "G")]
    fams = [("B", "bases desordenadas", GRIS), ("M1", "conserva pares", CLARO), ("M2", "conserva tripletes", AZUL), ("F", "conserva Fourier", PROFUNDO)]
    fig, ax = plt.subplots(figsize=(8.8, 3.25))
    x = np.arange(len(casos))
    for i, (fam, et, c) in enumerate(fams):
        ax.bar(x + (i - 1.5)*0.2, [frac(k, fam) for k in casos], 0.18, color=c, label=et)
    ax.axhline(0.2, color=NARANJO, ls="--", lw=1.2)
    ax.text(len(casos) - 0.47, 0.225, "azar", color=TINTA2, fontsize=9, ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([nombre(*k) for k in casos], rotation=18, ha="right")
    ax.set_ylabel("genomas que superan\na sus 4 versiones")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.6, len(casos) - 0.05)
    ax.legend(ncol=4, fontsize=8, loc="upper center", columnspacing=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "escalera.pdf"))
    plt.close(fig)

    bies = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(RES, "biespectro.tsv"), encoding="utf-8"), delimiter="\t"):
        if r["L"] == "64":
            bies[r["senal"]][r["acceso"]] = np.array([float(r["real"])] + [float(r[f"M2{i}"]) for i in range(K)])
    especie_de = {a: e for (e, s), d in u3.items() for a in d}
    casos2 = [(p + "2", m.PP), (p + "3", "A"), (p + "3", "T"), (p + "4", "G"), ("Circovirus goose", "T"), (p + "1", m.PP),
              ("Circovirus canine", m.PP), ("Circovirus duck", "T"), ("Circovirus duck", m.PP)]
    fu, fb = [], []
    for e, s in casos2:
        fu.append(frac((e, s), "M2"))
        M = np.array([v for a, v in bies[s].items() if especie_de.get(a) == e])
        fb.append(np.mean(M[:, 0] > M[:, 1:].max(1)))
    fig, ax = plt.subplots(figsize=(8.8, 2.9))
    x = np.arange(len(casos2))
    ax.bar(x - 0.2, fu, 0.37, color=AZUL, label="$U^3$ (parte de orden)")
    ax.bar(x + 0.2, fb, 0.37, color=NARANJO, label="biespectro")
    ax.axhline(0.2, color=GRIS, ls="--", lw=1.2)
    ax.text(len(casos2) - 0.47, 0.225, "azar", color=TINTA2, fontsize=9, ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([nombre(*k) for k in casos2], rotation=18, ha="right")
    ax.set_ylabel("genomas sobre sus\n4 versiones con tripletes")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, len(casos2) - 0.05)
    ax.legend(fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "biespectro.pdf"))
    plt.close(fig)


def z_mapa(idx, sen, H=150, K=19, semilla=5):
    rng = np.random.default_rng(semilla)
    real = mapa_completo(m.senal(idx, sen), H)[:, :H]
    ctrl = np.array([mapa_completo(m.senal(markov(idx, 2, rng), sen), H)[:, :H] for _ in range(K)])
    return (real - ctrl.mean(0))/ctrl.std(0, ddof=1)


def fig_mapa():
    elegidos, idx, _ = m.cargar_todo()
    a_pato, a_pcv = "DQ100076.1", sorted(a for a, e in elegidos if e == m.PCV2)[0]
    cmap = LinearSegmentedColormap.from_list("excede", [AZUL, "#EDEDED", NARANJO])
    fig, ejes = plt.subplots(1, 2, figsize=(7.6, 3.3), constrained_layout=True)
    for ax, (a, sen, t) in zip(ejes, ((a_pato, "G", "Un genoma con rayas"), (a_pcv, m.PP, "Un genoma sin rayas"))):
        Z = z_mapa(idx[a], sen)
        print(a, "z de casilla: máx", round(float(Z.max()), 1), "fila 44 media", round(float(Z[43].mean()), 2))
        im = ax.imshow(Z, origin="lower", extent=(0.5, 150.5, 0.5, 150.5), cmap=cmap, vmin=-6, vmax=6, interpolation="nearest")
        ax.set_title(t)
        ax.set_xlabel("salto $h_2$")
        ax.set_ylabel("salto $h_1$")
        ax.set_xticks([1, 50, 100, 150])
        ax.set_yticks([1, 50, 100, 150])
    fig.colorbar(im, ax=ejes, shrink=0.8, label="casilla: desviaciones\nsobre sus controles")
    fig.savefig(os.path.join(FIGS, "mapa.pdf"))
    plt.close(fig)
    # perfil por fila del pato
    d = np.load(m.ruta(a_pato, "G"))
    F, C = d["real_filas"], d["M2_filas"]
    z = (F - C.mean(0))/C.std(0, ddof=1)
    tope = max(((C[i] - np.delete(C, i, 0).mean(0))/np.delete(C, i, 0).std(0, ddof=1)).max() for i in range(C.shape[0]))
    h = np.arange(1, len(z) + 1)
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    ax.plot(h, z, color=NARANJO, lw=1.6)
    ax.axhline(tope, color=GRIS, ls="--", lw=1)
    ax.text(150, tope + 0.9, "máximo de los controles", color=TINTA2, fontsize=8, ha="right")
    ax.annotate("$h=44$", (44, z[43]), xytext=(5, -2), textcoords="offset points", fontsize=9, color=TINTA)
    ax.annotate("$h=88$", (88, z[87]), xytext=(0, 9), textcoords="offset points", fontsize=9, color=TINTA, ha="center")
    ax.set_xlabel("salto $h$ (letras)")
    ax.set_ylabel("z de la fila")
    ax.set_xlim(1, 150)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "tandem_fila.pdf"))
    plt.close(fig)


def fig_corte():
    elegidos, _, _ = m.cargar_todo()
    casos = [(m.PATO, "G", "pato G", NARANJO, "o"), (m.PCV2, m.PP, "PCV2 compleja", AZUL, "s"), (m.GANSO, "T", "ganso T", VERDE, "^")]
    etiquetas = [str(w) for w in m.WS] + ["mixto", "lejos", "capa\ncompleta"]
    posicion = {"pato G": (3.0, 1.035), "PCV2 compleja": (3.55, 0.71), "ganso T": (3.0, 0.085)}
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for e, s, et, c, mk in casos:
        D = [dict(np.load(m.ruta(a, s))) for a, ee in elegidos if ee == e]
        real, ctl = np.array([d["real_T"] for d in D]), np.array([d["M2_T"] for d in D])
        ys = [np.mean(m.cerca(real, int(w)) > m.cerca(ctl, int(w)).max(1)) for w in m.WS]
        cr, cc = m.cerca(real, 150), m.cerca(ctl, 150)
        mr, mc = 2*np.array([d["real_mixto"] for d in D]), 2*np.array([d["M2_mixto"] for d in D])
        tr, tc = np.array([d["real_capa"] for d in D]), np.array([d["M2_capa"] for d in D])
        lr, lc = tr - cr - mr, tc - cc - mc
        otros = [np.mean(mr > mc.max(1)), np.mean(lr > lc.max(1)), np.mean(tr > tc.max(1))]
        print(et, np.round(ys, 2), np.round(otros, 2))
        ax.plot(range(5), ys, color=c, marker=mk, ms=6, lw=1.8, label=et)
        ax.plot([5.3, 6.3, 7.3], otros, color=c, marker=mk, ms=6, lw=0)
        ax.annotate(et, (posicion[et][0], posicion[et][1]), fontsize=8.5, color=TINTA, ha="center")
    ax.axhline(0.05, color=GRIS, ls="--", lw=1)
    ax.text(5.82, 0.075, "azar 0.05", color=TINTA2, fontsize=8, ha="center")
    ax.axvline(4.65, color="#BBBBBB", lw=0.8)
    ax.text(1.0, 1.06, "cerca: ambos saltos $\\leq w$", fontsize=9, ha="center", color=TINTA2)
    ax.set_xticks([0, 1, 2, 3, 4, 5.3, 6.3, 7.3])
    ax.set_xticklabels(etiquetas)
    ax.set_ylabel("genomas que superan\na sus 19 controles")
    ax.set_ylim(-0.03, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.68))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "corte.pdf"))
    plt.close(fig)


def fig_genotipos():
    lineas = [("composición", [0.01]), ("ocho normas", [0.04]), ("palabras de 3 bases (64 números)", [0.47]), ("palabras, resumidas en 3 números", [0.57, 0.60]),
              ("$U^3$, parte de orden (3 números)", [0.484])]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.axvline(0.484, color=AZUL, lw=1, ls=":")
    for i, (t, v) in enumerate(reversed(lineas)):
        real = "parte de orden" in t
        perm = "sin orden" in t
        c = AZUL if real else NARANJO if (perm or "mismas palabras" in t) else GRIS
        if len(v) > 1:
            ax.plot([min(v), max(v)], [i, i], color=c, lw=2, solid_capstyle="round", alpha=0.45)
        ax.scatter(v, [i]*len(v), s=34, color=c, zorder=3, lw=0)
        ax.text(max(v) + 0.018, i, f"{v[0]:.2f}" if len(v) == 1 else f"{min(v):.2f}–{max(v):.2f}", va="center", fontsize=8.5, color=TINTA2)
    ax.set_yticks(range(len(lineas)))
    ax.set_yticklabels([t for t, _ in reversed(lineas)])
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Rand ajustado con los genotipos (0 = azar)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "genotipos.pdf"))
    plt.close(fig)


def fig_mito():
    grupos = {}
    for g in mv.GRUPOS:
        for acc, seq, reg, lin, org in mv.fichas(os.path.join(mv.DATOS, g + ".gb")):
            grupos.setdefault(acc, g)
    filas = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RES, "mitos_vuelo.tsv"), encoding="utf-8"), delimiter="\t"):
        filas[r["acceso"]].append([float(r[c]) for c in mv.COLUMNAS])
    por = defaultdict(lambda: defaultdict(list))
    for a, F in filas.items():
        M = np.array(F)
        Fc, Bc, Mc = M[:, 1:1 + mv.KF], M[:, 1 + mv.KF:1 + mv.KF + mv.KB], M[:, 1 + mv.KF + mv.KB:]
        g = grupos[a]
        por[g]["F"].append(np.mean(M[:, 0] > Fc.max(1)))
        por[g]["B"].append(np.mean(M[:, 0] > Bc.max(1)))
        por[g]["M"].append(np.mean(M[:, 0] > Mc.max(1)))
    nombres = {"murcielagos": "murciélagos", "otros_mamiferos": "otros mamíferos", "aves_voladoras": "aves voladoras", "aves_no_voladoras": "aves no voladoras",
               "insectos_alados": "insectos alados", "insectos_sin_alas": "insectos sin alas"}
    vuela = {"murcielagos", "aves_voladoras", "insectos_alados"}
    paneles = [("B", "sobre bases desordenadas", 0.20), ("M", "sobre mismos tripletes", 0.20), ("F", "sobre mismo espectro", 1/7)]
    fig, ejes = plt.subplots(1, 3, figsize=(8.8, 2.75), sharey=True)
    y = np.arange(len(mv.GRUPOS))[::-1]
    for ax, (k, t, azar) in zip(ejes, paneles):
        v = [np.mean(por[g][k]) for g in mv.GRUPOS]
        print(t, dict(zip(mv.GRUPOS, np.round(v, 2))))
        ax.barh(y, v, 0.72, color=[AZUL if g in vuela else GRIS for g in mv.GRUPOS])
        for yy, vv in zip(y, v):
            ax.text(vv + 0.015, yy, f"{vv:.2f}", va="center", fontsize=8, color=TINTA2)
        ax.axvline(azar, color=NARANJO, ls="--", lw=1.1)
        ax.text(azar + 0.012, -0.95, f"azar {azar:.2f}", fontsize=7.5, color=TINTA2)
        ax.set_title(t)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.1, 5.6)
        ax.set_xticks([0, 0.5, 1])
    ejes[0].set_yticks(y)
    ejes[0].set_yticklabels([nombres[g] for g in mv.GRUPOS])
    ejes[1].set_xlabel("fracción de genes que superan a sus controles (promedio por especie)")
    h = [plt.Rectangle((0, 0), 1, 1, color=AZUL), plt.Rectangle((0, 0), 1, 1, color=GRIS)]
    ejes[2].legend(h, ["vuela", "no vuela"], fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "mitocondrias.pdf"))
    plt.close(fig)


def fig_formula_u3():
    filas = list(csv.DictReader(open(os.path.join(pc.SALIDA, "clasificar_especies.tsv"), encoding="utf-8"), delimiter="\t"))
    especies, todos, muestra, idx = pc.genomas()
    orden = dict(muestra)
    filas = [r for r in filas if r["acceso"] in orden]
    u3 = np.array([[float(r[f"U3_{b}"]) for b in "ACGT"] for r in filas])
    P = np.array([[np.mean(idx[r["acceso"]] == j) for j in range(4)] for r in filas])
    N = np.array([len(idx[r["acceso"]]) for r in filas], float)[:, None]
    f3 = (3/N)**(1/8)*np.sqrt(P*(1 - P))
    fig, ax = plt.subplots(figsize=(4.0, 2.75))
    for j, b in enumerate("ACGT"):
        c, mk = BASES[b]
        ax.scatter(f3[:, j], u3[:, j], s=9, color=c, marker=mk, alpha=0.8, lw=0, label=b, zorder=2)
    diagonal(ax, f3.ravel(), u3.ravel())
    ax.set_xlabel("fórmula con sólo $p_b$ y $N$")
    ax.set_ylabel("$\\|f_b\\|_{U^3}$ calculada")
    ax.locator_params(nbins=4)
    ax.legend(title="base", fontsize=7.5, title_fontsize=7.5, loc="upper left", markerscale=1.3, handletextpad=0.1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "formula_u3.pdf"))
    plt.close(fig)


def fig_ruido():
    K = 4
    filas = list(csv.DictReader(open(os.path.join(RES, "capa_orden.tsv"), encoding="utf-8"), delimiter="\t"))
    sen = ["A", "C", "G", "T", m.PP]
    nombre_s = {"A": "base A", "C": "base C", "G": "base G", "T": "base T", m.PP: "señal compleja"}
    frac = {}
    for s in sen:
        F = [r for r in filas if r["senal"] == s]
        frac[s] = np.mean([float(r["real"]) > max(float(r[f"M2{i}"]) for i in range(K)) for r in F])
    print("sobre sus 4 versiones con tripletes:", {k: round(float(v), 2) for k, v in frac.items()}, "genomas", len(F))
    # ejemplo: el genoma mediano entre los que quedan sobre sus versiones, señal compleja
    F = [r for r in filas if r["senal"] == m.PP]
    z = np.array([(float(r["real"]) - np.mean([float(r[f"M2{i}"]) for i in range(K)]))/np.std([float(r[f"M2{i}"]) for i in range(K)], ddof=1) for r in F])
    ok = [i for i, r in enumerate(F) if float(r["real"]) > max(float(r[f"M2{i2}"]) for i2 in range(K))]
    ej = F[sorted(ok, key=lambda i: z[i])[len(ok)//2]]
    print("ejemplo", ej["acceso"], ej["especie"], "z", round(float(z[[i for i, r in enumerate(F) if r is ej][0]]), 2))
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    ctrl = [float(ej[f"M2{i}"])*1e6 for i in range(K)]
    real = float(ej["real"])*1e6
    ax.axhline(0, color="#BBBBBB", lw=1, zorder=1)
    ax.scatter(ctrl, [0]*K, s=70, color=GRIS, zorder=3, lw=0, label="versiones fabricadas")
    ax.scatter([real], [0], s=110, color=NARANJO, marker="D", zorder=4, lw=0, label="genoma real")
    ax.annotate("genoma real", (real, 0), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=TINTA)
    ax.annotate("versiones fabricadas", (np.mean(ctrl), 0), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=9, color=TINTA2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("valor de la parte de orden (millonésimas)")
    ax.set_title("Un genoma: ¿queda primero?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ruido.pdf"))
    plt.close(fig)


def fig_termometro():
    K = 4
    v = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RES, "capa_orden.tsv"), encoding="utf-8"), delimiter="\t"):
        real = float(r["real"])
        v[(r["especie"], r["senal"])].append(real > max(float(r[f"M2{i}"]) for i in range(K)))
    f = np.sort([np.mean(x) for x in v.values()])[::-1]
    n_alto = int(np.sum(f >= 0.5))
    print("termómetro:", len(f), "combinaciones;", n_alto, "con al menos la mitad de los genomas")
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    ax.bar(np.arange(len(f)), f, 0.76, color=[AZUL if x >= 0.5 else GRIS for x in f])
    ax.axhline(0.2, color=NARANJO, ls="--", lw=1.2)
    ax.text(len(f) - 0.4, 0.225, "lo esperable por azar", color=TINTA2, fontsize=8.5, ha="right")
    ax.set_xlim(-0.8, len(f) - 0.2)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel("cada barra: una especie vista con una señal (ordenadas de mayor a menor)")
    ax.set_ylabel("genomas sobre sus versiones\ncon los mismos tripletes")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "termometro.pdf"))
    plt.close(fig)


def fig_corte_especies():
    import mapa_especies as me
    esp = me.elegir()
    principal = [k for k, v in esp.items() if me.tramo_mas_largo(v[2])[0] < 20]
    D = [dict(np.load(os.path.join(me.SALIDA, esp[k][0] + ".npz"))) for k in principal]
    xs = [0, 1, 2, 3, 4, 5.3, 6.3]
    fig, ax = plt.subplots(figsize=(6.8, 2.75))
    for s in ("A", "T", m.PP, "RY", "G", "C"):
        y = [me.prueba(D, s, i)[0]/len(D) for i in range(len(me.PARTES))]
        print(s, np.round(y, 2))
        c, lw, et = {"C": (NARANJO, 2, "base C"), "G": (AZUL, 2, "base G")}.get(s, ("#AAAAAA", 1.1, None))
        ax.plot(xs[:5], y[:5], color=c, lw=lw, marker="o", ms=5 if et else 3, label=et, zorder=3 if et else 2)
        ax.plot(xs[5:], y[5:], color=c, lw=0, marker="o", ms=5 if et else 3, zorder=3 if et else 2)
    ax.plot([], [], color="#AAAAAA", lw=1.1, marker="o", ms=3, label="otras señales")
    ax.axhline(0.05, color=GRIS, ls="--", lw=1)
    ax.text(5.8, 0.056, "azar", color=TINTA2, fontsize=8.5, ha="center")
    ax.axvline(4.65, color="#BBBBBB", lw=0.8)
    ax.text(2, 0.285, "de cerca: distancias hasta...", fontsize=9, ha="center", color=TINTA2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["10", "25", "50", "100", "150", "mixto", "de lejos"])
    ax.set_ylabel("especies sobre sus\ncontroles")
    ax.set_ylim(0, 0.31)
    ax.set_xlim(-0.3, 6.8)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "corte.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    for f in (fig_plan, fig_formula_u3, fig_ruido, fig_mapa, fig_corte_especies, fig_genotipos):
        f()
        print("listo", f.__name__, flush=True)
