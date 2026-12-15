"""Herramientas para llevar hofa a series reales (fases 1 y 2).

- `dominio`     : ubicar los datos en un grupo finito (ejes circulares o rectos con relleno).
- `normas`      : normas de Gowers exactas por lotes y estimadas por sorteo.
- `espectro`    : espectro de orden 2 (Algoritmo 1) y operadores duales de orden 2 y 3,
                  en memoria o en disco.
- `escalamiento`: la idea ergódica, U^k en ventanas de largo creciente contra subrogados.
- `orbitas`     : órbitas de la serie bajo T conocidas (dual de Gowers, escala, dominio).
- `modificaciones`: cuánto hay que modificar la serie (permutar, mover, mutar, borrar) para
                  que aparezca estructura, contra subrogados.
- `alcance`     : U^3 con pasos de largo a lo más w (perfil de distancia del orden 2).
- `separacion`  : separar la parte estructurada en piezas agrupando ecos (reemplaza a spechoft).
- `subrogados`  : series de control y comparación contra ellas.
- `codificacion`: ADN a funciones numéricas.
- `lectores`    : EEG (EDF), anotaciones CHB-MIT, GWOSC (HDF5), ventanas y preparación.

Ver LEEME.md.
"""
from .dominio import Dominio
from .normas import norma_gowers, norma_gowers_mc, u_pow
from .espectro import Espectro, espectro_orden2, espectro_dual_orden3
from .escalamiento import Perfil, perfil_escala
from .orbitas import Orbita, orbita_dual, componentes_por_orbitas, orbita_escala, comparar_dominios
from .modificaciones import Camino, camino_modificacion, curva_costo_estructura
from .alcance import u3_por_alcance
from .separacion import Separacion, separar, umbral_por_subrogados
from .subrogados import fases_aleatorias, iaaft, markov, barajar_bloques, comparar
from .codificacion import codificar, indicadoras, a_enteros, leer_fasta
from .lectores import (leer_edf, crisis_chbmit, leer_gwosc, ventanas, preparar, sin_tendencia,
                       intervalos_rr, leer_silso_diario)
