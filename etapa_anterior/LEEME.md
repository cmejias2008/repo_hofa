# Etapa anterior del proyecto HoFa (agosto–diciembre 2026)

Estos son los notebooks anteriores a los experimentos de diciembre (`../01_herencia.ipynb`, `../02_donde_queda.ipynb` y `../03_figuras_slides.ipynb`). Se subieron con sus salidas de texto y tablas, pero sin las imágenes, para que pesen poco. Las versiones completas, con imágenes, datos y carpetas de resultados, están en el respaldo `notebooks.zip` de Carlos.

## Instalación

```
pip install "hofa==0.1.1" numpy scipy pandas matplotlib biopython scikit-learn jupyterlab
```

- `hofa` es el paquete de análisis de Fourier de orden superior (https://hofa.es). Su tutorial oficial es `Tutorial_First_encounter`.
- La versión 0.1.1 no define `hofa.__version__`. Para ver la versión instalada se usa `importlib.metadata.version("hofa")`.

## 1. Señales de prueba (agosto–septiembre)

| Notebook | Pregunta | Resultado principal |
|---|---|---|
| `01_jerarquia_gowers` | Primeros pasos con `hofa.norm`: fases polinómicas de grado 1, 2 y 3. | Con $N=512$, una fase lineal da $U^2=U^3=1$ y una fase cuadrática da $U^2=0{,}25$ y $U^3=1$. Con $N=509$, una fase cúbica da $U^4=1$. |
| `02_thue_morse` | ¿Tiene Thue–Morse estructura de orden superior? Usa `norm`, `rgz` (regularización) y `char.spechoft`. | Con $N=509$: Thue–Morse $(U^2,U^3)=(0{,}3885;\,0{,}6184)$ y fases aleatorias $(0{,}2544;\,0{,}5266)$. El $U^3$ de las fases aleatorias baja con $N$ ($0{,}4068$ con $N=4001$). |
| `03_rudin_shapiro` | Lo mismo para Rudin–Shapiro. | Con $N=509$: $(U^2,U^3)=(0{,}2262;\,0{,}5772)$. `rgz` recupera la sucesión (correlación $0{,}999$). `spechoft` la recupera en un 93,5 % con $N=509$, pero falla (ArpackError) desde $N=1009$. |
| `04_genomica` | Genoma mitocondrial humano NC_012920.1: indicadores de Voss por ventanas, comparados con permutaciones. | Base del 05 y el 06. |
| `05_ND1_fourier_calibracion` | ¿Qué frecuencias explican el exceso de $U^2$ del canal T en ND1? ¿Qué amplitud cuadrática detecta HoFa? | El exceso de $U^2$ viene de la periodicidad 3, y se calibra la detección cuadrática. |
| `06_ND1_mas_alla_periodicidad3` | ¿Queda estructura después de controlar la composición por posición módulo 3? Usa 199 controles. | Ninguna de las 8 pruebas sobrevive a Bonferroni (el menor p ajustado es 0,44): en ND1, más allá de la periodicidad 3, no aparece exceso. |
| `07_rotacion_irracional_desorden` | Rotación irracional ($\rho=(\sqrt5-1)/2$, $\beta=0{,}137$, $N=509$) y desorden parcial. | 314 unos. $U^2=0{,}2802$ y $U^3=0{,}3507$, frente a $0{,}1216$ y $0{,}2558$ en promedio en 199 permutaciones. Son los valores de la introducción del informe. |
| `08_rotacion_estabilidad_recortes` | ¿Dependen esos resultados del largo (377 a 1009) o del punto de inicio del recorte? | 18 casos con 99 controles cada uno. |

## 2. Piloto con *Circoviridae* (octubre–noviembre)

Tres especies: *Circovirus canine*, *pigeon* y *porcine3*. Son 33 genomas: 24 de construcción y 9 de evaluación, separados por grupos de semejanza (15-palabras compartidas $\ge 0{,}85$).

| Notebook | Qué hace | Resultado principal |
|---|---|---|
| `semana_1/Christian_Circoviridae_normas_y_tiempos` | Valida las normas y mide tiempos con 3 y 6 genomas. | Los cálculos están validados y medidos. |
| `semana_2/Semana2_Carlos_revision_semejanzas` | Calcula la semejanza entre los 30 genomas iniciales (435 pares). | Grupos de semejanza. |
| `semana_2/Semana2_Carlos_reserva_porcine3` y `..._ampliacion_porcine3` | Buscan registros de *porcine3* que puedan reservarse para evaluación. | Se agregan 3 genomas y quedan 33. |
| `semana_2/Semana2_Carlos_particion_33` | Fija la partición 24 + 9 sin grupos compartidos. | `particion_33.csv`. |
| `semana_2/Semana2_Christian_normas_y_clasificacion_33` | Ocho normas y clasificación por el centroide más cercano. | **9/9** con $U^2$, $U^3$, las ocho normas, la longitud y la composición. Los rangos de longitud de las tres especies son disjuntos. |
| `semana_3/Semana3_01_piloto_orden_y_permutaciones` | 6 genomas, cada uno con 20 permutaciones que conservan la composición. | La predicción se conserva en 104/120 permutaciones con $U^2$ y en 120/120 con $U^3$. |
| `semana_3/Semana3_02_referencias_y_sensibilidad_por_grupos` | Tres escenarios de construcción. | Siempre 9/9: este conteo no permite distinguir las representaciones. |
| `semana_3/Semana3_03_agrupacion_sin_etiquetas` | $k$-medias con $k=2,3,4$ sobre los 24 de construcción. | Estabilidad de la agrupación. |

## 3. Material de cierre (diciembre)

| Notebook | Qué hace | Necesita |
|---|---|---|
| `cierre/04_orden_y_composicion` | **Ejemplo exacto en $\mathbb{Z}/12$:** $A=\{0,1,2,4,7\}$ y $B=\{0,1,3,5,6\}$ tienen la misma autocorrelación y el mismo $U^2$ ($0{,}281927$), pero distinto $U^3$ ($0{,}428531$ y $0{,}440709$; calculados con fracciones exactas). Además, la aproximación de $U^3$ con sólo $N$ y $p_b$ reproduce las 9/9 decisiones del piloto, con un error mediano de 0,01078 %. | `regla_piloto.py` y `datos/` (están en esta carpeta). |
| `respaldo_christian/01`–`03` | Reconstrucción de las láminas 9–14 de una versión **anterior** del Beamer (6 de noviembre, 17 páginas). | Los módulos `analisis.py`, `cuaderno.py`, `gowers.py`, `controles_canal.py` y la carpeta `datos/` de `Respaldo_HoFa_Christian` (no subidos). **Histórico:** las cifras finales salen de `presentacion_hofa.ipynb`, auditado en diciembre. |

## Verificación (11 de diciembre de 2026)

Se corrieron todos los notebooks en un entorno limpio con `hofa` 0.1.1, Python 3.13, numpy 2.5 y scipy 1.18:

- **Reproducen sus resultados guardados:** 07, 08, las semanas 1–3 (salvo tiempos y diferencias del orden de $10^{-17}$), `cierre/04` y `respaldo_christian/01`–`03`. Los de las semanas 1–3 traen sus datos dentro del notebook y corren solos.
- **01_jerarquia_gowers:** falla en dos celdas. Una llama a `hofa.__version__`, que no existe; la otra guarda una figura en `../results/` sin crear la carpeta. Las demás celdas corren.
- **04–06:** descargan NC_012920.1 desde NCBI la primera vez, así que necesitan internet. Después leen la copia `data/NC_012920.1.gb`.
- **02, 03 y el tutorial:** no se terminaron de correr en esta verificación. El 02 pasó más de 20 minutos en las celdas que aplican `rgz.regularize` con $N$ de hasta 8009, que se repiten en tres celdas. Las salidas guardadas son las de la corrida original.
- **03:** el ArpackError que aparece en sus salidas guardadas es esperable. El propio notebook lo documenta: `spechoft` no converge desde $N=1009$.
- **`cierre/04`:** corre solo con `regla_piloto.py` y `datos/`, que están subidos junto a él.
