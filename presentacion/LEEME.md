# Presentación final

`presentacion_final.tex` son las láminas de la defensa. Se compila con pdfLaTeX,
dos pasadas:

```
cd presentacion
pdflatex presentacion_final && pdflatex presentacion_final
```

Carlos presenta las láminas 1 a 7 y Christian las 8 a 15. Cada sección ocupa una
línea de la barra superior del tema Copenhagen, así que no conviene pasar de
tres secciones.

## Figuras

De las doce que usa, tres están versionadas aquí y nueve se regeneran:

| Figura | De dónde sale |
|---|---|
| `formula_u3.pdf`, `tsne.pdf` | están aquí; las mismas del informe |
| `genotipos_v2.pdf` | está aquí; la produce `03_figuras_slides.ipynb` |
| las otras nueve | `python3 analisis/figuras_espejos.py`, desde la raíz |

Las nueve que faltan son `adn_hebras`, `cascada_espejos`, `copia_espejo`,
`donde_espejos`, `ecoli_categorias`, `genes_espejos`, `genes_esquema`,
`horquilla` y `validacion_espejo`. `figuras_espejos.py` las dibuja todas.

## Ojo con `genotipos`

Hay dos versiones de esta figura y no son intercambiables.

`analisis/figuras_presentacion_conjunta.py` produce `genotipos.pdf`, que es la
de la presentación de noviembre: tiene cinco filas y **le faltan el largo
(0,27) y el control con letras desordenadas (0,00)**. Sin esas dos filas, la
figura atribuye a la parte de orden un mérito que en parte es de la longitud.

La corregida es `genotipos_v2.pdf`, de siete filas, que produce
`03_figuras_slides.ipynb`. Es la que usan el informe y estas láminas. Si
regeneras las figuras con `figuras_presentacion_conjunta.py`, no sobrescribas la
versión corregida con la vieja.
