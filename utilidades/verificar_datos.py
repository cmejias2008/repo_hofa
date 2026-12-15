#!/usr/bin/env python3
"""Comprueba que los datos de datos/ están completos, íntegros y coherentes.

Uso:  python3 utilidades/verificar_datos.py [carpeta_de_datos]

Hace tres cosas:
  1. compara el SHA-256 de cada archivo con datos/SHA256SUMS;
  2. comprueba que cada tabla y su FASTA tienen los mismos números de acceso;
  3. comprueba que las secuencias sólo tienen A, C, G y T y que su largo
     coincide con la columna `largo` de la tabla.

Devuelve 0 si todo está bien y 1 si algo falla.
"""
import csv
import hashlib
import sys
from pathlib import Path

CONJUNTOS = [
    ("diez_especies_300", "diez_especies_300.tsv", "diez_especies_300.fasta", 300),
    ("pcv2_genotipos", "pcv2_genotipos.tsv", "pcv2_genotipos.fasta", 466),
    ("especies_88", "especies_88.tsv", "especies_88.fasta", 88),
]
fallos = []


def aviso(ok, texto):
    print(f"  [{'ok ' if ok else 'MAL'}] {texto}")
    if not ok:
        fallos.append(texto)


def leer_fasta(ruta):
    seqs, acc = {}, None
    for linea in ruta.read_text().splitlines():
        linea = linea.strip()
        if linea.startswith(">"):
            acc = linea[1:].split()[0]
            seqs[acc] = []
        elif linea and acc:
            seqs[acc].append(linea.upper())
    return {a: "".join(v) for a, v in seqs.items()}


def main(carpeta):
    carpeta = Path(carpeta)
    print(f"Comprobando los datos de {carpeta}\n")

    print("1. Integridad (SHA-256)")
    sumas = carpeta / "SHA256SUMS"
    if not sumas.exists():
        aviso(False, "falta datos/SHA256SUMS")
    else:
        for linea in sumas.read_text().splitlines():
            if not linea.strip() or linea.startswith("#"):
                continue
            esperado, nombre = linea.split(None, 1)
            archivo = carpeta / nombre.strip()
            if not archivo.exists():
                aviso(False, f"falta {nombre.strip()}")
                continue
            real = hashlib.sha256(archivo.read_bytes()).hexdigest()
            aviso(real == esperado, f"{nombre.strip()}")

    print("\n2. Coherencia entre cada tabla y su FASTA")
    for nombre, tsv, fasta, n_esperado in CONJUNTOS:
        t, f = carpeta / tsv, carpeta / fasta
        if not (t.exists() and f.exists()):
            aviso(False, f"{nombre}: falta la tabla o el FASTA")
            continue
        filas = list(csv.DictReader(t.open(encoding="utf-8"), delimiter="\t"))
        seqs = leer_fasta(f)
        accs_t = [r["acceso"] for r in filas]
        aviso(len(filas) == n_esperado, f"{nombre}: {len(filas)} genomas (se esperaban {n_esperado})")
        aviso(len(set(accs_t)) == len(accs_t), f"{nombre}: sin números de acceso repetidos en la tabla")
        aviso(set(accs_t) == set(seqs), f"{nombre}: la tabla y el FASTA tienen los mismos accesos")

    print("\n3. Secuencias (sólo ACGT, y el largo que dice la tabla)")
    for nombre, tsv, fasta, _ in CONJUNTOS:
        t, f = carpeta / tsv, carpeta / fasta
        if not (t.exists() and f.exists()):
            continue
        filas = list(csv.DictReader(t.open(encoding="utf-8"), delimiter="\t"))
        seqs = leer_fasta(f)
        raras = [a for a, s in seqs.items() if set(s) - set("ACGT")]
        aviso(not raras, f"{nombre}: sin letras ambiguas" + (f" (fallan {raras[:3]})" if raras else ""))
        malos = [r["acceso"] for r in filas
                 if r["acceso"] in seqs and len(seqs[r["acceso"]]) != int(r["largo"])]
        aviso(not malos, f"{nombre}: el largo coincide con la tabla" + (f" (fallan {malos[:3]})" if malos else ""))

    print("\n4. Genes anotados de las 88 especies")
    g, t88 = carpeta / "especies_88_genes.tsv", carpeta / "especies_88.tsv"
    if g.exists() and t88.exists():
        genes = list(csv.DictReader(g.open(encoding="utf-8"), delimiter="\t"))
        accs88 = {r["acceso"] for r in csv.DictReader(t88.open(encoding="utf-8"), delimiter="\t")}
        con_rep = {r["acceso"] for r in genes if r["tipo"] == "Rep"}
        con_cap = {r["acceso"] for r in genes if r["tipo"] == "Cap"}
        aviso({r["acceso"] for r in genes} <= accs88, "todos los genes pertenecen a un genoma de la tabla")
        aviso(con_rep == accs88, f"los 88 genomas tienen Rep anotado ({len(con_rep)})")
        aviso(con_cap == accs88, f"los 88 genomas tienen Cap anotado ({len(con_cap)})")
    else:
        aviso(False, "falta especies_88_genes.tsv o especies_88.tsv")

    print()
    if fallos:
        print(f"FALLÓ: {len(fallos)} comprobación(es).")
        return 1
    print("Todo bien: los datos están completos y son los mismos con los que se hicieron los resultados.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "datos"))
