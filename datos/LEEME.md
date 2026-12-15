# Datos

Dos cosas distintas conviven aquí: los **archivos derivados** que leen los
notebooks de la raíz, y las **descargas crudas** (las subcarpetas) que leen los
scripts de `analisis/`. De las segundas salen los primeros. Son los mismos datos
con los que se calcularon todos los resultados del informe.

| Archivo | Qué es | Lo usan |
|---|---|---|
| `diez_especies_300.tsv`, `.fasta` | 300 genomas, 30 por cada una de 10 especies de *Circoviridae* | `01` |
| `pcv2_genotipos.tsv`, `.fasta` | 466 genomas de PCV2 con su genotipo (a, b, d) | `01`, `03` |
| `especies_88.tsv`, `.fasta` | un genoma de referencia por especie, 88 en total | `02`, `03`, `04` |
| `especies_88_genes.tsv` | genes Rep y Cap (y algún otro) de esos 88 genomas | `02`, `04` |
| `marco_resultados_guardados.tsv` | medidas ya calculadas de los 88 genomas, para no esperar 20 min | `presentacion` |
| `accesos_*.txt` | sólo los números de acceso, uno por línea | para rebajarlos de NCBI |
| `SHA256SUMS` | huellas de los siete archivos | `verificar_datos.py` |

Las tablas traen el número de acceso de cada genoma, así que los datos se pueden
rastrear uno por uno hasta NCBI.

## Procedencia

Todos los genomas vienen de **NCBI Virus**, familia *Circoviridae*. Son genomas
completos y sin letras ambiguas (sólo A, C, G y T). Los criterios de cada
conjunto, según las notas del código de la presentación:

- **Diez especies.** Las especies oficiales (ICTV) con al menos 20 genomas
  distintos, sin contar las copias exactas ni las secuencias con letras
  ambiguas; exactamente diez lo cumplen. De cada una se sortean hasta 30 con
  semilla fija. Las diez superan ese tope con holgura —de 56 a 3894 genomas
  distintos—, así que todas aportan 30: el umbral de 20 decide **qué especies
  entran** y el tope de 30, **cuántos genomas se toman de cada una**. El
  criterio está en `analisis/clasificar_especies.py` (`MINIMO = 20`,
  `POR_ESPECIE = 30`), y correr su función `genomas()` sobre los datos crudos
  reproduce los 300 accesos exactos de `diez_especies_300.tsv`. Nueve especies
  son del género *Circovirus* (PCV1 a PCV4 y los de perro, pato, ganso, loro y
  paloma) y la décima es *Cyclovirus foca*. Como en PCV2, las copias se buscaron
  sin rotar, así que una rotación del mismo genoma circular cuenta aquí como un
  genoma distinto.
- **PCV2.** Genomas de PCV2 cuyo registro de GenBank declara un solo genotipo,
  leído del texto del registro (definición, aislado, cepa, genotipo o nota). Se
  quitaron las copias exactas y los genotipos con menos de 15 genomas.
- **88 especies.** El genoma de referencia del ICTV de cada especie sin tramos
  repetidos largos y con Rep y Cap anotados en su marco de lectura: 47
  *Cyclovirus*, 38 *Circovirus* y 3 sin género asignado.

## Las descargas crudas

Las subcarpetas son las descargas originales, tal como se bajaron. Pesan 89 MB,
casi todo en dos archivos: `ncbi_virus/circoviridae_genbank.gb` (49 MB) y
`ncbi_virus/circoviridae_genomas.fasta` (19 MB). Están versionadas a propósito:
sin ellas `clasificar_especies.py` no corre y la selección de las diez especies
no se puede rehacer desde cero.

| Carpeta | Qué trae | La leen |
|---|---|---|
| `ncbi_virus/` | los genomas de *Circoviridae* de NCBI Virus, su tabla de metadatos y los registros GenBank | `clasificar_especies`, `mapa_especies`, `que_detecta_u3`, `genotipos_pcv2_u3` y 6 más |
| `ncbi/` | *E. coli* K-12 MG1655 (NC_000913.3) y el ADN mitocondrial humano (NC_012920.1) | `atlas_resto`, `ecoli_genes_indice`, `deleciones_mito`, `prueba1_exceso_fourier` |
| `ecoli/` | la tabla de características del genoma de *E. coli* | `atlas_resto`, `ecoli_genes_indice` |
| `regulondb/` | los terminadores conocidos (`TerminatorSet.gff3`) | `atlas_descomponer` |
| `regulondb_tfbs/` | los sitios de unión de factores de transcripción (`RISet.gff3`) | `u3_espejo` |
| `termseq_adams2021/` | el suplemento de Term-seq de Adams et al. (2021) | `u3_espejo` |
| `mitocondrias/` | genomas mitocondriales de referencia | `familias_y_mito` |
| `mitobreak/` | las deleciones de MitoBreak | `deleciones_mito` |
| `virus_pequenos/` | familias de virus pequeños de referencia | `familias_y_mito`, `superposicion_compacta`, `superposicion_u3` |
| `virus_superpuestos/` | familias con genes superpuestos | `superposicion_compacta` |

## Un error conocido en las etiquetas de PCV2

`KY940534.1` y `KP867050.1` son **la misma secuencia**: una es una rotación de
la otra. Están etiquetadas con genotipos distintos (d y b). Las copias se
buscaron sin rotar, y por eso este par no se detectó. Está dicho en el informe,
en las secciones de Datos y del termómetro de genotipos.

## Comprobar que los datos están bien

```
python3 utilidades/verificar_datos.py
```

Comprueba el SHA-256 de los siete archivos, que cada tabla y su FASTA tengan los
mismos accesos, que las secuencias sólo tengan ACGT y que su largo coincida con
la columna `largo`, y que los 88 genomas tengan Rep y Cap anotados.

## Volver a bajarlos de NCBI

Las listas `accesos_*.txt` (las rehace `utilidades/listar_accesos.py`) se
pueden pegar en **NCBI Batch Entrez**, base *Nucleotide*, y bajar en formato
FASTA. Ojo con dos cosas al comparar con los archivos de aquí:

- el **origen**: un genoma circular se puede guardar empezando en cualquier
  base, y NCBI puede cambiarlo entre versiones del registro;
- la **hebra**: la secuencia puede estar guardada en la hebra complementaria.

Las normas de Gowers no dependen del origen, y las tres señales complejas
tampoco de la hebra, así que los resultados no cambian; pero el SHA-256 del
archivo sí. Para comparar, conviene hacerlo genoma por genoma salvo rotación y
hebra, no por la huella del archivo.
