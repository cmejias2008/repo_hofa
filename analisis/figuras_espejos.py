"""Figuras de la parte de espejos (informe final y presentación final), con el estilo de figuras_presentacion_conjunta.py.

Esquemas de ADN dibujados desde cero (sin imágenes externas) y gráficos de resultados. Los números de los gráficos se copian de
las salidas guardadas en analisis/resultados/ (se indica cuál en cada función); no se recalcula nada.

Uso (segundos): python -I analisis/figuras_espejos.py
Escribe figuras/*.pdf (informe) e informes/presentacion_final/figuras/*.pdf (beamer).
"""
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrow, Circle           # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINOS = [os.path.join(RAIZ, "figuras"), os.path.join(RAIZ, "informes", "presentacion_final", "figuras")]
TINTA, TINTA2 = "#222222", "#555555"
PROFUNDO, AZUL, NARANJO, GRIS, CLARO = "#0A2D5A", "#1F5FA8", "#D2691E", "#6B7278", "#9FB6D6"
VERDE, MAGENTA = "#2A9D8F", "#B0417E"
COLOR = {"A": AZUL, "T": MAGENTA, "C": NARANJO, "G": VERDE, "U": MAGENTA}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777",
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
                     "axes.titlesize": 10, "pdf.fonttype": 42, "legend.frameon": False})


def guardar(fig, nombre):
    os.makedirs(DESTINOS[0], exist_ok=True)
    ruta = os.path.join(DESTINOS[0], nombre)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    for d in DESTINOS[1:]:
        os.makedirs(d, exist_ok=True)
        shutil.copy(ruta, os.path.join(d, nombre))
    print("escrita", nombre)


def letra(ax, x, y, b, tam=11):
    ax.text(x, y, b, ha="center", va="center", fontsize=tam, fontweight="bold", color="white", family="monospace",
            bbox=dict(boxstyle="round,pad=0.25", fc=COLOR[b], ec="none"))


# ------------------------------------------------------------------------------------------------ esquemas de ADN
def adn_hebras():
    """Dos hebras complementarias; un espejo (GAATTC) se lee igual en las dos hebras."""
    arriba = "TACGAATTCAGT"
    abajo = "".join(COMP[b] for b in arriba)
    n = len(arriba)
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    xs = np.arange(n)
    t = np.linspace(-0.6, n - 0.4, 400)
    ax.plot(t, 1.0 + 0.08*np.sin(t*1.3), color=GRIS, lw=2, zorder=0)
    ax.plot(t, 0.0 - 0.08*np.sin(t*1.3), color=GRIS, lw=2, zorder=0)
    i0, i1 = 3, 8
    ax.add_patch(FancyBboxPatch((i0 - 0.45, -0.35), i1 - i0 + 0.9, 1.7, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#FFF3E6", ec=NARANJO, lw=1.4, zorder=0))
    for x, a, b in zip(xs, arriba, abajo):
        ax.plot([x, x], [0.22, 0.78], color="#BBBBBB", lw=1.2, ls=(0, (2, 2)), zorder=1)
        letra(ax, x, 1.0, a)
        letra(ax, x, 0.0, b)
    ax.annotate("", xy=(n - 0.2, 1.42), xytext=(-0.2, 1.42), arrowprops=dict(arrowstyle="-|>", color=TINTA2, lw=1))
    ax.annotate("", xy=(-0.2, -0.42), xytext=(n - 0.2, -0.42), arrowprops=dict(arrowstyle="-|>", color=TINTA2, lw=1))
    ax.text(-0.9, 1.0, "5'", ha="right", va="center", color=TINTA2); ax.text(n - 0.1, 1.0, "3'", ha="left", va="center", color=TINTA2)
    ax.text(-0.9, 0.0, "3'", ha="right", va="center", color=TINTA2); ax.text(n - 0.1, 0.0, "5'", ha="left", va="center", color=TINTA2)
    ax.text(n/2 - 0.5, 1.62, "hebra de arriba, se lee de izquierda a derecha", ha="center", fontsize=9, color=TINTA2)
    ax.text(n/2 - 0.5, -0.66, "hebra de abajo (complementaria), se lee de derecha a izquierda", ha="center", fontsize=9, color=TINTA2)
    ax.text(n + 0.6, 0.5, "A con T\nC con G", ha="left", va="center", fontsize=9, color=TINTA2)
    ax.text((i0 + i1)/2, -1.05, "Espejo: GAATTC se lee igual en las dos hebras", ha="center", fontsize=10, color=NARANJO,
            fontweight="bold")
    ax.set_xlim(-1.4, n + 2.4); ax.set_ylim(-1.3, 1.85); ax.axis("off")
    guardar(fig, "adn_hebras.pdf")


def horquilla():
    """Un espejo en una sola hebra de ARN se pliega sobre sí mismo: tallo y lazo (terminador típico)."""
    tallo = "GCCCGC"
    lazo = "CUAAUG"
    brazo2 = "".join({"A": "U", "C": "G", "G": "C", "U": "A"}[b] for b in tallo[::-1])
    cola = "UUUUUU"
    sec = tallo + lazo + brazo2 + cola
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    # izquierda: la hebra estirada con arcos entre bases que se aparean
    n = len(sec)
    for i, b in enumerate(sec):
        letra(a1, i, 0, b, tam=9)
    k = len(tallo)
    for j in range(k):
        x0, x1 = j, k + len(lazo) + k - 1 - j
        c, r = (x0 + x1)/2, (x1 - x0)/2
        th = np.linspace(0, np.pi, 60)
        a1.plot(c + r*np.cos(th), 0.35 + 0.42*r*np.sin(th)/max(k, 1)*1.6, color=NARANJO, lw=1.2)
    a1.text(k/2 - 0.5, -0.8, "brazo 1", ha="center", fontsize=9, color=TINTA2)
    a1.text(k + len(lazo) + k/2 - 0.5, -0.8, "brazo 2", ha="center", fontsize=9, color=TINTA2)
    a1.text(k + len(lazo)/2 - 0.5, -1.45, "lazo", ha="center", fontsize=9, color=TINTA2)
    a1.text(n - 3.5, -1.45, "cola de U", ha="center", fontsize=9, color=TINTA2)
    a1.text(n/2, 3.7, "el brazo 2 es el espejo complementario del brazo 1", ha="center", fontsize=8.5, color=NARANJO)
    a1.set_xlim(-1, n); a1.set_ylim(-1.8, 4.2); a1.axis("off")
    a1.set_title("ARN de una hebra: los arcos unen bases que se aparean", fontsize=9.5)
    # derecha: la misma hebra plegada
    dy = 0.62
    for j in range(k):
        y = j*dy
        letra(a2, 0, y, tallo[j], tam=9)
        letra(a2, 1.0, y, brazo2[k - 1 - j], tam=9)
        a2.plot([0.2, 0.8], [y, y], color=NARANJO, lw=2)
    cy, R = (k - 1)*dy + 1.05, 0.8
    angs = np.linspace(np.pi*1.2, -0.2*np.pi, len(lazo))
    for b, an in zip(lazo, angs):
        letra(a2, 0.5 + R*np.cos(an), cy + R*np.sin(an), b, tam=9)
    for j, b in enumerate(cola):
        letra(a2, 1.0 + 0.45*(j + 1), -0.55 - 0.18*j, b, tam=9)
    a2.text(-0.55, (k - 1)*dy/2, "tallo", ha="right", va="center", fontsize=9, color=TINTA2)
    a2.text(0.5, cy + R + 0.45, "lazo", ha="center", fontsize=9, color=TINTA2)
    a2.set_xlim(-1.4, 4.3); a2.set_ylim(-2.0, cy + R + 0.8); a2.axis("off"); a2.set_aspect("equal")
    a2.set_title("la misma hebra plegada: una horquilla", fontsize=9.5)
    guardar(fig, "horquilla.pdf")


def genes_esquema():
    """Dónde está cada cosa en un genoma bacteriano: genes, zona entre genes, inicio y final, terminador."""
    fig, ax = plt.subplots(figsize=(8.2, 2.3))
    ax.plot([0, 20], [0, 0], color=GRIS, lw=2, zorder=0)
    for a, b, txt in ((1.2, 7.4, "gen 1"), (11.2, 18.4, "gen 2")):
        ax.add_patch(FancyArrow(a, 0, b - a, 0, width=0.55, head_width=0.85, head_length=0.7, length_includes_head=True,
                                fc=CLARO, ec=AZUL, lw=1.2))
        ax.text((a + b)/2 - 0.3, 0, txt, ha="center", va="center", fontsize=10, color=PROFUNDO)
    ax.add_patch(FancyBboxPatch((7.6, -0.75), 3.4, 1.5, boxstyle="round,pad=0.02", fc="#FFF3E6", ec="none", zorder=-1))
    ax.text(9.3, -1.15, "zona entre genes", ha="center", fontsize=9, color=NARANJO)
    # terminador: horquillita después del final del gen 1
    x0 = 8.2
    ax.plot([x0, x0, x0 + 0.5, x0 + 0.5], [0.3, 1.2, 1.2, 0.3], color=NARANJO, lw=2)
    ax.add_patch(Circle((x0 + 0.25, 1.45), 0.3, fc="none", ec=NARANJO, lw=2))
    for yy in (0.5, 0.75, 1.0):
        ax.plot([x0, x0 + 0.5], [yy, yy], color=NARANJO, lw=1)
    ax.annotate("terminador del gen 1\n(horquilla: aquí termina el ARN)", xy=(x0 - 0.05, 1.3), xytext=(4.3, 1.75), fontsize=9,
                color=TINTA2, arrowprops=dict(arrowstyle="-", color="#999999"), va="center", ha="center")
    ax.plot([10.5, 10.5, 11.0], [0.3, 0.9, 0.9], color=AZUL, lw=1.8)
    ax.annotate("", xy=(11.25, 0.9), xytext=(10.9, 0.9), arrowprops=dict(arrowstyle="-|>", color=AZUL, lw=1.5))
    ax.annotate("promotor del gen 2\n(aquí empieza el ARN)", xy=(10.6, 1.0), xytext=(14.5, 1.75), fontsize=9,
                color=TINTA2, arrowprops=dict(arrowstyle="-", color="#999999"), va="center", ha="center")
    ax.text(7.4, -0.85, "final", ha="center", fontsize=8.5, color=TINTA2)
    ax.text(11.2, -0.85, "inicio", ha="center", fontsize=8.5, color=TINTA2)
    ax.set_xlim(0, 20); ax.set_ylim(-1.5, 2.4); ax.axis("off")
    guardar(fig, "genes_esquema.pdf")


def cubo_espejo():
    """Qué compara U3 y qué compara U3-espejo: traslación (copia) frente a reflexión con complemento (espejo)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 2.4))
    for ax, titulo, sec2, flechas, color in (
            (a1, "$U^3$: un tramo y su copia trasladada", "CGTAA", "paralelas", AZUL),
            (a2, "$U^3$-espejo: un tramo y su reflejo complementario", "TTACG", "cruzadas", NARANJO)):
        s1 = "CGTAA"
        for i, b in enumerate(s1):
            letra(ax, i, 1, b, tam=9)
        for i, b in enumerate(sec2):
            letra(ax, 8 + i, 1, b, tam=9)
        for i in range(5):
            j = 8 + i if flechas == "paralelas" else 8 + 4 - i
            th = np.linspace(0, np.pi, 40)
            c, r = (i + j)/2, (j - i)/2
            ax.plot(c + r*np.cos(th), 1.35 + 0.18*r*np.sin(th), color=color, lw=1)
        ax.text(2, 0.35, "x", ha="center", fontsize=10, color=TINTA2)
        ax.text(10, 0.35, "x + h" if flechas == "paralelas" else "σ − x", ha="center", fontsize=10, color=TINTA2)
        ax.set_title(titulo, fontsize=9.5)
        ax.set_xlim(-0.8, 12.8); ax.set_ylim(0, 3.4); ax.axis("off")
    guardar(fig, "copia_espejo.pdf")


# ------------------------------------------------------------------------------------------------ resultados
def barras_h(ax, etiquetas, valores, colores, umbral=None, fmt="{:+.1f}"):
    y = np.arange(len(etiquetas))[::-1]
    ax.barh(y, valores, color=colores, height=0.62)
    for yy, v in zip(y, valores):
        ax.text(v + (0.3 if v >= 0 else -0.3), yy, fmt.format(v).replace(".", ","), va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=TINTA)
    ax.set_yticks(y); ax.set_yticklabels(etiquetas)
    ax.axvline(0, color="#999999", lw=0.8)
    if umbral is not None:
        ax.axvline(umbral, color=GRIS, lw=0.8, ls="--")


def validacion():
    """u3_espejo_fase.out y u3_espejo_validar.out (tabla de validación del informe)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 2.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    et = ["$U^3$-espejo con fase", "$U^3$-tallo (extensión previa)", "$U^3$-espejo sin fase", "señal fuerte/débil",
          "copias trasladadas (control)"]
    barras_h(a1, et, [10.32, 1.38, -0.71, -0.15, 0.69], [NARANJO, CLARO, CLARO, GRIS, GRIS], umbral=3)
    a1.set_xlabel("z de 200 horquillas plantadas de 10 pares"); a1.set_xlim(-2.5, 13)
    k = [8, 10, 12, 15]; det = [0, 2, 15, 62]
    a2.bar([str(x) for x in k], det, color=[CLARO, CLARO, AZUL, NARANJO], width=0.6)
    for i, v in enumerate(det):
        a2.text(i, v + 2, f"{v} %", ha="center", fontsize=9)
    a2.set_xlabel("pares de la horquilla"); a2.set_ylabel("detectada sola en su ventana"); a2.set_ylim(0, 75)
    fig.tight_layout()
    guardar(fig, "validacion_espejo.pdf")


def ecoli_categorias():
    """u3_espejo_real.out: z por categoría de ventana, contra 20 fabricados."""
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    et = ["zona entre genes", "final de gen (100 bases)", "inicio de gen (150 bases)", "ARN de transferencia",
          "ARN ribosomal", "sin anotación (interior de genes)"]
    v = [17.22, 13.97, 9.71, 0.97, -0.76, 0.38]
    barras_h(ax, et, v, [NARANJO, NARANJO, AZUL, GRIS, GRIS, GRIS], umbral=3)
    ax.set_xlabel("exceso de espejos (z contra 20 genomas fabricados)"); ax.set_xlim(-3, 20.5)
    guardar(fig, "ecoli_categorias.pdf")


def cascada():
    """u3_espejo_real.out y u3_espejo_c4.out (fabricados) y u3_espejo_local.out (composición local); zonas normales."""
    capas = ["nada", "terminadores\nRegulonDB", "+ terminadores\nde la regla", "+ repeticiones\nREP", "+ sitios de\nreguladores",
             "+ finales Term-seq\n(sobre REP)"]
    glob = [14.66, 12.99, 9.10, 7.79, 6.63, np.nan]
    loc = [11.33, 9.90, 6.18, 5.01, 4.43, np.nan]
    # Term-seq se borró sobre C3 (no sobre C4): se dibuja aparte como punto
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(len(capas))
    ax.plot(x[:5], glob[:5], "-o", color=CLARO, lw=2, label="contra fabricados")
    ax.plot(x[:5], loc[:5], "-o", color=NARANJO, lw=2, label="contra fabricados con composición local")
    ax.plot([3, 5], [5.01, 4.28], ":", color=NARANJO, lw=1.5)
    ax.plot([5], [4.28], "s", color=NARANJO)
    for xi, v in zip(x[:5], loc[:5]):
        ax.text(xi, v - 1.3, f"{v:+.1f}".replace(".", ","), ha="center", fontsize=8.5, color=NARANJO)
    ax.text(5, 4.28 + 0.6, "+4,3", ha="center", fontsize=8.5, color=NARANJO)
    ax.axhline(3, color=GRIS, ls="--", lw=0.8); ax.text(-0.2, 2.3, "criterio fijado: z = 3", fontsize=8, color=GRIS, ha="left")
    ax.set_xticks(x); ax.set_xticklabels(capas, fontsize=8.5)
    ax.set_ylabel("exceso de espejos (z)"); ax.set_ylim(0, 16.5); ax.legend(fontsize=8.5, loc="upper right")
    guardar(fig, "cascada_espejos.pdf")


def genes_espejos():
    """u3_espejo_plegado.out (fabricados) y u3_espejo_plegado2.out (sinónimos barajados)."""
    zonas = ["primeras 150", "cuerpo, expresión baja", "cuerpo, expresión media", "cuerpo, expresión alta", "últimas 50"]
    fab = [0.66, 5.21, 5.56, 10.86, 2.51]
    bar = [4.41, 12.54, 11.71, 12.82, 2.18]
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    y = np.arange(len(zonas))[::-1]
    ax.barh(y + 0.18, fab, height=0.34, color=CLARO, label="contra fabricados (z cuerpo +15,4)")
    ax.barh(y - 0.18, bar, height=0.34, color=NARANJO, label="contra sinónimos barajados en el gen (z cuerpo +22,1)")
    ax.set_yticks(y); ax.set_yticklabels(zonas); ax.axvline(3, color=GRIS, ls="--", lw=0.8)
    ax.set_xlabel("exceso de espejos dentro de los genes (z)"); ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    guardar(fig, "genes_espejos.pdf")


def donde():
    """u3_espejo_local.out (tallos por posición) y u3_espejo_termseq.out (dentro/fuera de finales Term-seq)."""
    pos = ["antes\n150–400", "antes\n60–150", "antes\n0–60", "después\n0–60", "después\n60–150", "después\n150–400", "lejos"]
    todos = [1.035, 1.051, 1.017, 1.145, 1.076, 1.072, 1.020]
    gc = [1.131, 1.054, 0.963, 1.281, 1.127, 1.149, 1.072]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw=dict(width_ratios=[2.2, 1]))
    x = np.arange(len(pos))
    a1.bar(x - 0.2, (np.array(todos) - 1)*100, width=0.38, color=CLARO, label="todos los tallos")
    a1.bar(x + 0.2, (np.array(gc) - 1)*100, width=0.38, color=NARANJO, label="tallos ricos en G–C")
    a1.axhline(0, color="#999999", lw=0.8)
    a1.set_xticks(x); a1.set_xticklabels(pos, fontsize=7.8)
    a1.set_xlabel("bases antes del inicio o después del final de un gen", fontsize=8.5)
    a1.set_ylabel("tallos de más (%)"); a1.legend(fontsize=8, loc="upper left")
    a1.set_title("exceso de tallos según su posición", fontsize=9.5)
    a2.bar(["en finales\nmedidos", "fuera de\nellos"], [477, 4514], color=[AZUL, NARANJO], width=0.55)
    for i, v in enumerate([477, 4514]):
        a2.text(i, v + 80, f"{v:,}".replace(",", "."), ha="center", fontsize=9)
    a2.set_ylabel("tallos de más"); a2.set_ylim(0, 5200)
    a2.set_title("exceso de tallos según los\nfinales de ARN (Term-seq)", fontsize=9.5)
    fig.tight_layout()
    guardar(fig, "donde_espejos.pdf")


if __name__ == "__main__":
    adn_hebras(); horquilla(); genes_esquema(); cubo_espejo()
    validacion(); ecoli_categorias(); cascada(); genes_espejos(); donde()
