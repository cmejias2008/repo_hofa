"""Leer los datos reales del proyecto y prepararlos para las herramientas.

- `leer_edf`: registros EEG en formato EDF (CHB-MIT), sin dependencias externas.
- `crisis_chbmit`: los intervalos de crisis anotados en el archivo ``chbXX-summary.txt``.
- `leer_gwosc`: la deformación (strain) de un archivo HDF5 de GWOSC (requiere ``h5py``).
- `ventanas`: cortar una serie en ventanas de largo fijo.
- `preparar`: la higiene del Acto 0 — centrar, escalar y recortar valores extremos,
  para que la serie quede acotada por 1 como pide la teoría.
"""
import re
from dataclasses import dataclass

import numpy as np


@dataclass
class RegistroEDF:
    """``senales``: arreglo ``(canales, muestras)`` en unidades físicas; ``fs``: muestras por segundo."""
    senales: np.ndarray
    fs: float
    etiquetas: list
    unidades: list
    inicio: str

    def canal(self, etiqueta):
        return self.senales[self.etiquetas.index(etiqueta)]


def leer_edf(ruta, canales=None):
    """Lee un archivo EDF completo.

    :param canales: lista de etiquetas o índices a conservar (por defecto, todos).
        Todos los canales conservados deben tener la misma frecuencia de muestreo.
    """
    with open(ruta, "rb") as fh:
        cab = fh.read(256).decode("ascii", errors="replace")
        n_bytes_cab = int(cab[184:192])
        n_registros = int(cab[236:244])
        duracion = float(cab[244:252])
        ns = int(cab[252:256])
        inicio = f"{cab[168:176].strip()} {cab[176:184].strip()}"
        campos = fh.read(ns*256).decode("ascii", errors="replace")

        def campo(desde, ancho):
            base = desde*ns
            return [campos[base + i*ancho: base + (i + 1)*ancho].strip() for i in range(ns)]

        etiquetas = campo(0, 16)
        unidades = campo(16 + 80, 8)
        o = 16 + 80 + 8
        fmin = np.array(campo(o, 8), float)
        fmax = np.array(campo(o + 8, 8), float)
        dmin = np.array(campo(o + 16, 8), float)
        dmax = np.array(campo(o + 24, 8), float)
        por_registro = np.array(campo(o + 32 + 80, 8), int)
        fh.seek(n_bytes_cab)
        crudo = np.fromfile(fh, dtype="<i2", count=n_registros*por_registro.sum())
    crudo = crudo.reshape(n_registros, por_registro.sum())
    if canales is None:
        idx = list(range(ns))
    else:
        idx = [etiquetas.index(c) if isinstance(c, str) else int(c) for c in canales]
    if len({por_registro[i] for i in idx}) != 1:
        raise ValueError("los canales pedidos tienen distinta frecuencia de muestreo")
    desde = np.concatenate([[0], np.cumsum(por_registro)])
    senales = []
    for i in idx:
        d = crudo[:, desde[i]:desde[i + 1]].ravel().astype(float)
        senales.append((d - dmin[i])*(fmax[i] - fmin[i])/(dmax[i] - dmin[i]) + fmin[i])
    return RegistroEDF(np.array(senales), por_registro[idx[0]]/duracion,
                       [etiquetas[i] for i in idx], [unidades[i] for i in idx], inicio)


def crisis_chbmit(ruta_resumen):
    """Intervalos de crisis por archivo: ``{"chb01_03.edf": [(2996, 3036)], ...}`` en segundos."""
    crisis, actual, inicio = {}, None, None
    with open(ruta_resumen) as fh:
        for linea in fh:
            m = re.match(r"File Name:\s*(\S+)", linea)
            if m:
                actual = m.group(1)
                crisis[actual] = []
                continue
            m = re.match(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", linea)
            if m:
                inicio = int(m.group(1))
                continue
            m = re.match(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", linea)
            if m and actual is not None:
                crisis[actual].append((inicio, int(m.group(1))))
    return crisis


@dataclass
class SerieGWOSC:
    """``strain``: la deformación medida; ``fs``: muestras por segundo; ``t0``: tiempo GPS de la primera muestra."""
    strain: np.ndarray
    fs: float
    t0: float
    detector: str

    def tiempos(self):
        return self.t0 + np.arange(self.strain.size)/self.fs


def leer_gwosc(ruta):
    """Lee un archivo HDF5 de GWOSC (p. ej. ``H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5``)."""
    import h5py
    with h5py.File(ruta, "r") as f:
        d = f["strain/Strain"]
        det = f["meta/Detector"][()]
        return SerieGWOSC(d[()], 1/float(d.attrs["Xspacing"]), float(d.attrs["Xstart"]),
                          det.decode() if isinstance(det, bytes) else str(det))


def ventanas(serie, largo, paso=None):
    """Ventanas de ``largo`` muestras cada ``paso`` (por defecto sin solapamiento).

    :return: ``(inicios, arreglo (n_ventanas, largo))``.
    """
    serie = np.asarray(serie)
    paso = paso or largo
    inicios = np.arange(0, serie.size - largo + 1, paso)
    return inicios, np.stack([serie[i:i + largo] for i in inicios]) if len(inicios) else np.empty((0, largo))


def sin_tendencia(x, ventana):
    """Resta a la serie su promedio móvil centrado de ``ventana`` muestras (quita la deriva lenta).

    Las pruebas con subrogados confunden una deriva lenta (no estacionariedad) con
    estructura, porque los subrogados la destruyen; conviene quitarla antes.
    """
    x = np.asarray(x, dtype=float)
    nucleo = np.ones(ventana)/ventana
    relleno = np.pad(x, (ventana//2, ventana - 1 - ventana//2), mode="reflect")
    return x - np.convolve(relleno, nucleo, mode="valid")


def preparar(x, recorte=3.0):
    """Centra en la mediana, escala por una desviación robusta y recorta a ±``recorte``; divide por ``recorte``.

    El resultado queda en [-1, 1]. La desviación robusta (1.4826 × mediana de
    |x - mediana|) no se deja dominar por los valores extremos, y el recorte evita
    que un solo valor atípico se lea como estructura (Acto 0).
    """
    x = np.asarray(x, dtype=float)
    centro = np.median(x)
    escala = 1.4826*np.median(np.abs(x - centro))
    if escala == 0:
        escala = np.std(x) or 1.0
    return np.clip((x - centro)/escala, -recorte, recorte)/recorte


# ───────────────────────────────────────────── PhysioNet (WFDB) y SILSO

_LATIDOS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 31, 34, 35, 38}   # códigos de latido de WFDB


def leer_anotaciones_wfdb(ruta):
    """Lee un archivo de anotaciones WFDB (formato MIT): ``(muestras, codigos)``.

    Cada anotación ocupa una palabra de 16 bits: 6 bits de código y 10 de
    incremento de tiempo; los códigos 59 a 63 son especiales (saltos largos de
    tiempo y datos auxiliares).
    """
    datos = np.fromfile(ruta, dtype="<u2")
    muestras, codigos = [], []
    t, i = 0, 0
    while i < len(datos):
        w = int(datos[i])
        codigo, incremento = w >> 10, w & 0x3FF
        i += 1
        if codigo == 0 and incremento == 0:
            break
        if codigo == 59:                                   # SKIP: los dos palabras siguientes son un salto de 32 bits
            salto = (int(datos[i]) << 16) | int(datos[i + 1])
            if salto >= 2**31:
                salto -= 2**32
            t += salto
            i += 2
        elif codigo == 63:                                 # AUX: incremento = bytes de datos auxiliares
            i += (incremento + 1)//2
        elif codigo in (60, 61, 62):                       # NUM, SUB, CHN: no avanzan el tiempo
            pass
        else:
            t += incremento
            muestras.append(t)
            codigos.append(codigo)
    return np.array(muestras), np.array(codigos)


def intervalos_rr(ruta_registro, fs=None, solo_normales=True, filtrar=True):
    """Intervalos entre latidos (en segundos) de un registro WFDB, p. ej. ``.../nsr001``.

    :param solo_normales: quedarse sólo con intervalos entre dos latidos normales (código 1).
    :param filtrar: descartar intervalos fuera de [0.3, 2.0] s o que se alejan más de un
        20 % de la mediana de los 11 vecinos (latidos mal detectados o ectópicos).
    """
    if fs is None:
        with open(str(ruta_registro) + ".hea") as fh:
            fs = float(fh.readline().split()[2])
    t, c = leer_anotaciones_wfdb(str(ruta_registro) + ".ecg")
    sel = np.isin(c, list(_LATIDOS))
    t, c = t[sel], c[sel]
    rr = np.diff(t)/fs
    ok = np.ones(len(rr), dtype=bool)
    if solo_normales:
        ok &= (c[:-1] == 1) & (c[1:] == 1)
    if filtrar:
        ok &= (rr > 0.3) & (rr < 2.0)
        med = np.array([np.median(rr[max(0, k - 5):k + 6]) for k in range(len(rr))])
        ok &= np.abs(rr - med) <= 0.2*med
    return rr[ok]


def leer_silso_diario(ruta, desde=None):
    """Manchas solares diarias de SILSO: ``(año_decimal, valor)``; los días sin dato quedan en nan."""
    tabla = np.genfromtxt(ruta, delimiter=";")
    anio, valor = tabla[:, 3], tabla[:, 4].astype(float)
    valor[valor < 0] = np.nan
    if desde is not None:
        sel = anio >= desde
        anio, valor = anio[sel], valor[sel]
    return anio, valor
