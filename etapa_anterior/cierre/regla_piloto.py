"""Regla del respaldo del piloto. Escalas, medias y centroides se ajustan con construcción."""
import numpy as np


def matriz(tabla, columnas):
    x = tabla.loc[:, columnas].to_numpy(dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Hay filas vacías o valores ausentes/infinitos en las coordenadas.")
    return x


def escala(x):
    media, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    activas = sd > 1e-12 * np.maximum(1., np.max(np.abs(x), axis=0))
    if not activas.any():
        raise ValueError("Todas las coordenadas son constantes a la precisión elegida.")
    return media[activas], sd[activas], activas


def centroides(ajuste, consultas, columnas):
    x = matriz(ajuste, columnas)
    media, sd, activas = escala(x)
    z = (x[:,activas]-media)/sd
    clases = np.sort(ajuste.especie.unique())
    centros = np.stack([z[ajuste.especie.to_numpy() == c].mean(axis=0) for c in clases])
    test = (matriz(consultas, columnas)[:,activas]-media)/sd
    dist = np.sum((test[:,None,:]-centros[None,:,:])**2, axis=2)
    empate = np.isclose(dist, dist.min(axis=1)[:,None], atol=1e-12, rtol=1e-12)
    return clases[empate.argmax(axis=1)]
