# HoFa · Composición y orden en genomas, y simetría de espejo en *E. coli*

Código, datos y resultados del proyecto **«Aplicaciones de normas de regularidad
de Gowers para la detección de patrones en series temporales»** (MA5500,
Universidad de Chile).

Carlos Mejías y Christian Pulgar. Supervisor: Alejandro Maass (CMM).

## De qué se trata

Un genoma circular de largo $N$ es una función sobre $\mathbb{Z}/N\mathbb{Z}$.
Las normas de Gowers $U^2$ y $U^3$ miden estructura en una señal así sin tener
que alinear posiciones. La pregunta del proyecto es **cuánto de la separación
entre especies explica el orden de las bases y cuánto su longitud y su
composición**.

La respuesta corta: $\lVert f\rVert_{U^3}^8$ se parte de forma exacta en
$D + R$, donde $D$ depende casi por completo del largo y la composición y $R$,
la *parte de orden*, es unas mil veces menor. $R$ no es ruido —reconoce especies
y genotipos, y se parece entre genomas emparentados—, pero genoma por genoma no
supera al de una secuencia artificial con la misma composición.

La segunda parte del proyecto cambia la pregunta de *cuánto* orden ve $U^3$ a
*qué* orden puede ver. $U^3$ suma sobre traslaciones, y con estas codificaciones
es ciega a los **espejos**: tramos que leídos al revés en la otra hebra son la
misma secuencia, que es la forma de las horquillas del ARN y de muchos sitios de
unión de proteínas. Codificando las bases de modo que la hebra complementaria
sea la conjugación compleja, y sumando por centros de simetría en vez de por
traslaciones, se obtiene la **$U^3$-espejo**. En *E. coli* encuentra sola el
exceso de espejos al final de los genes.

## Estructura

```
.
├── 01_herencia.ipynb            ¿el orden se hereda?
├── 02_donde_queda.ipynb         ¿dónde vive lo que queda del orden cercano?
├── 03_figuras_slides.ipynb      figuras de la presentación
├── 04_iterones.ipynb            ¿iterones o tramos de baja complejidad?
├── presentacion_hofa.ipynb      el cálculo detrás de la presentación de noviembre
├── hofa_funciones.py            normas, parte de orden, señales, modelos nulos
├── analisis/                    scripts de la segunda parte (espejos, E. coli, otras pruebas)
│   └── resultados/              sus salidas: las cifras que cita el informe
├── herramientas/                la biblioteca que importan los scripts de analisis/
├── utilidades/                  verificar_datos.py, listar_accesos.py
├── datos/                       derivados y descargas crudas (ver datos/LEEME.md)
├── etapa_anterior/              notebooks de agosto a noviembre de 2026
├── informe/                     informe.tex, referencias.bib, figuras/
├── presentacion/                las láminas de la defensa (ver presentacion/LEEME.md)
└── resultados_publicados/       las tablas chicas que respaldan el informe
```

Los notebooks van en la raíz a propósito: buscan los datos en `datos/`, así que
se corren desde aquí sin configurar nada.

## Cómo correrlo

```
python3 -m venv .venv && source .venv/bin/activate     # opcional
pip install -r requirements.txt
python3 utilidades/verificar_datos.py                # comprueba los datos
jupyter lab
```

En Jupyter Lab, abrir cada notebook y *Run → Run All Cells*. Se pueden correr en
cualquier orden. Cada uno guarda sus tablas y figuras en `resultados/`, que está
fuera del repositorio: para recalcular desde cero basta con borrar esa carpeta.

| Notebook | Primera vez | Después (con caché) |
|---|---|---|
| `01_herencia` | ~12 min | ~2 min |
| `02_donde_queda` | ~35–45 min | ~3 min |
| `03_figuras_slides` | ~15–20 min | ~2 min |
| `04_iterones` | ~20–25 min | ~1 min |

Para `etapa_anterior/` hace falta además `pip install -r
requirements-etapa-anterior.txt`, que fija `hofa==0.1.1`.

## Los scripts de `analisis/`

Los notebooks de la raíz cubren la primera parte del informe. La segunda está en
`analisis/`, en scripts sueltos y no en notebooks, porque son corridas largas
que se dejan trabajando. Se corren desde la raíz del repositorio:

```
python3 analisis/u3_espejo.py <etapa>
```

Cada script lleva en su encabezado la pregunta que responde, los controles y los
criterios fijados antes de correr; varios traen además su línea de uso exacta,
porque algunos esperan los genomas fabricados que deja otro. Sus salidas están
versionadas en `analisis/resultados/`, así que las cifras del informe se pueden
comprobar sin correr nada.

| Script | Qué hace |
|---|---|
| `u3_espejo.py` | la $U^3$-espejo: validación con horquillas plantadas, *E. coli* y genes |
| `atlas_resto.py` | genomas fabricados de *E. coli* y el $U^3$-tallo |
| `atlas_descomponer.py` | borrado por capas y listas de RegulonDB |
| `superposicion_compacta.py` | virus con genes superpuestos |
| `deleciones_mito.py` | deleciones del ADN mitocondrial humano |
| `clasificar_especies.py` | la selección de las 10 especies y los 300 genomas |
| `preparar_datos_notebook.py` | escribe los archivos de `datos/` que usan los notebooks |

Importan el paquete `herramientas/`, que trae las normas, los modelos nulos y la
maquinaria de los mapas. `hofa_funciones.py`, en cambio, es la copia
autocontenida que usan los notebooks de la raíz.

## Qué debería salir

Todas las semillas están fijas, así que los números se reproducen exactamente.

**01 · El orden se hereda.** La distancia entre partes de orden está
correlacionada con la distancia genética de Mash (prueba de Mantel, 3 señales
complejas): $r = +0{,}68$ en los 466 genomas de PCV2, $+0{,}61$ dentro de cada
genotipo y $+0{,}63$ dentro de cada especie de los 300; $p = 0{,}001$, el mínimo
posible con 999 permutaciones. En los controles (letras desordenadas y Markov-2)
la correlación es $\approx 0$ y ningún $p$ baja de $0{,}18$.

**02 · Dónde vive lo que queda.** Con `cerca(25)` y las señales C y G, sobre las
88 especies: tripletes 7–19 %, diferencias entre zonas ~25 %, ritmo de los
codones ~0 %, y queda sin explicar 56–68 %. De eso, el 76 % viene de la zona
entre genes y el 24 % de los genes, en saltos múltiplos de 3. El tallo-bucle del
origen de replicación no lo explica (−5 %); las repeticiones directas cortas sí
(185 % del aporte de la zona).

**03 · Figuras.** Termómetro de genotipos de PCV2: la parte de orden de las 3
señales complejas llega a un Rand ajustado de $0{,}484$, frente a $0{,}269$ de
la longitud y $0{,}001$ del control desordenado.

**04 · Qué clase de repetición.** Las posiciones repetidas se parten en dos
clases disjuntas según la menor distancia $d$ del par que las cubre. El aporte
lo llevan los **tramos de baja complejidad** ($d \le 5$): devuelven el 120 %
[86, 172] del aporte de la zona cubriendo sólo el 4 % de ella, frente al 32 %
[14, 60] de los de tipo iterón ($d \ge 6$), que cubren el 17 %. Quitar la clase
corta deja la zona en 13 % [−8, 34]. En *Circovirus* la dirección se invierte,
con intervalos muy anchos.

## Reproducibilidad

- **Datos versionados.** Tanto los archivos derivados que usan los notebooks
  como las descargas crudas que leen los scripts están en el repositorio, con
  sus huellas SHA-256 en `datos/SHA256SUMS`, y `utilidades/verificar_datos.py`
  comprueba integridad y coherencia. La procedencia y los criterios de selección
  están en `datos/LEEME.md`, junto con las listas de números de acceso para
  volver a bajarlos de NCBI.
- **Semillas fijas.** Todo lo aleatorio (modelos nulos, bootstrap,
  permutaciones, $k$-medias) usa semillas explícitas.
- **Resultados publicados.** Las tablas de `resultados_publicados/` permiten
  comprobar las cifras del informe sin correr nada.
- **Versiones.** `requirements.txt` da las mínimas y, entre comentarios, las
  exactas con las que se obtuvieron los resultados.

## El informe

`informe/informe.tex` se compila con `pdflatex` y `bibtex`:

```
cd informe
pdflatex informe && bibtex informe && pdflatex informe && pdflatex informe
```

Necesita el español de babel (`texlive-lang-spanish` en Debian o Ubuntu); en
Overleaf funciona sin instalar nada.

**Falta un archivo.** El informe cita `referencias,referencias_nuevas`, y aquí
sólo está `referencias.bib`. Sin `referencias_nuevas.bib`, bibtex avisa que no
puede abrir la base y tres citas salen como `[?]`: `katzburge2003`,
`kudla2009` y `regulondb2024`. El PDF se genera igual, con esas tres marcas.

## La presentación

`presentacion/presentacion_final.tex` son las láminas de la defensa. Se compila
con dos pasadas de pdfLaTeX. Nueve de sus doce figuras no están versionadas
porque las dibuja `analisis/figuras_espejos.py`; el detalle está en
`presentacion/LEEME.md`, que además explica por qué hay dos versiones de la
figura de genotipos y cuál es la buena.
