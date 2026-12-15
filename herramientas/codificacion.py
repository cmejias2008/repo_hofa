"""Convertir secuencias de ADN en funciones que hofa pueda analizar.

Una secuencia de letras no es una función numérica: hay que elegir cómo
convertirla, y la elección cambia lo que se mide (igual que la elección del grupo).

Codificaciones en los cuatro valores 1, i, -1, -i. Hay 24 formas de asignar las
cuatro bases a esos valores, pero multiplicar todo por i o conjugar no cambia
ninguna norma de Gowers, así que en el fondo hay sólo 3 codificaciones distintas.
Cada una queda determinada por qué pares de bases quedan opuestos, y su cuadrado
es una clasificación binaria clásica de las bases (+1 / -1):

- ``"fuerte-debil"``     : A=1, T=-1, C=i, G=-i. Opuestos los pares que se aparean;
  el cuadrado separa A,T (enlace débil) de C,G (enlace fuerte), o sea el contenido GC.
- ``"purina-pirimidina"``: A=1, G=-1, C=i, T=-i. El cuadrado separa purinas (A,G)
  de pirimidinas (C,T).
- ``"amino-ceto"``       : A=1, C=-1, G=i, T=-i. El cuadrado separa A,C (amino) de G,T (ceto).

Las bases desconocidas (N y otras) quedan en 0.
"""
import numpy as np

BASES = "ACGT"

ESQUEMAS = {
    "fuerte-debil":      {"A": 1, "T": -1, "C": 1j, "G": -1j},
    "purina-pirimidina": {"A": 1, "G": -1, "C": 1j, "T": -1j},
    "amino-ceto":        {"A": 1, "C": -1, "G": 1j, "T": -1j},
}


def leer_fasta(ruta):
    """Lee un archivo FASTA y devuelve una lista de ``(nombre, secuencia)`` en mayúsculas."""
    registros, nombre, partes = [], None, []
    with open(ruta) as fh:
        for linea in fh:
            linea = linea.strip()
            if not linea:
                continue
            if linea.startswith(">"):
                if nombre is not None:
                    registros.append((nombre, "".join(partes).upper()))
                nombre, partes = linea[1:], []
            else:
                partes.append(linea)
    if nombre is not None:
        registros.append((nombre, "".join(partes).upper()))
    return registros


def a_enteros(secuencia):
    """A, C, G, T -> 0, 1, 2, 3; cualquier otra letra -> -1."""
    tabla = np.full(256, -1, dtype=np.int8)
    for i, b in enumerate(BASES):
        tabla[ord(b)] = i
    return tabla[np.frombuffer(secuencia.upper().encode("ascii"), dtype=np.uint8)]


def codificar(secuencia, esquema="fuerte-debil"):
    """La secuencia como función con valores en {1, i, -1, -i} (0 en bases desconocidas)."""
    valores = np.zeros(5, dtype=complex)                 # índice 4 = desconocida
    for i, b in enumerate(BASES):
        valores[i] = ESQUEMAS[esquema][b]
    idx = a_enteros(secuencia).astype(np.int64)
    idx[idx < 0] = 4
    return valores[idx]


def indicadoras(secuencia):
    """Las cuatro secuencias 0/1 "aquí hay una A", "aquí hay una C", ... (forma ``(4, n)``)."""
    idx = a_enteros(secuencia)
    return np.stack([(idx == i).astype(float) for i in range(4)])


def codificar_enteros(idx, esquema="purina-pirimidina"):
    """Como `codificar`, pero desde enteros 0..3 (A, C, G, T); útil con los subrogados de `markov`."""
    valores = np.zeros(5, dtype=complex)
    for i, b in enumerate(BASES):
        valores[i] = ESQUEMAS[esquema][b]
    idx = np.asarray(idx, dtype=np.int64).copy()
    idx[(idx < 0) | (idx > 3)] = 4
    return valores[idx]
