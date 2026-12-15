"""Correr un cálculo largo vigilando la memoria: si se acerca al límite, se detiene a tiempo.

Uso (desde la carpeta del proyecto):

    python -m herramientas.vigilar -- python -m herramientas.ejemplo_eeg

Cada ``--cada`` segundos mide la memoria disponible del computador y cuánto creció
el swap desde el inicio. Si la memoria disponible baja de ``--minimo-gb`` o el swap
crece más de ``--swap-extra-gb``, detiene el comando y todos sus procesos hijos
(el swap hace todo lento y desgasta el disco). Al terminar informa la memoria
máxima que usaron el comando y sus hijos.
"""
import argparse
import subprocess
import sys
import time

import psutil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minimo-gb", type=float, default=1.5, help="memoria disponible mínima (GB)")
    ap.add_argument("--swap-extra-gb", type=float, default=2.0, help="crecimiento máximo del swap (GB)")
    ap.add_argument("--cada", type=float, default=2.0, help="segundos entre mediciones")
    ap.add_argument("comando", nargs=argparse.REMAINDER, help="el comando a correr, después de --")
    a = ap.parse_args()
    cmd = a.comando[1:] if a.comando[:1] == ["--"] else a.comando
    if not cmd:
        ap.error("falta el comando (después de --)")
    swap_inicial = psutil.swap_memory().used
    p = subprocess.Popen(cmd)
    raiz = psutil.Process(p.pid)
    pico = 0
    inicio = time.time()
    while p.poll() is None:
        disponible = psutil.virtual_memory().available
        swap_extra = psutil.swap_memory().used - swap_inicial
        try:
            familia = [raiz] + raiz.children(recursive=True)
            pico = max(pico, sum(q.memory_info().rss for q in familia))
        except psutil.Error:
            familia = []
        motivo = None
        if disponible < a.minimo_gb*1e9:
            motivo = f"memoria disponible {disponible/1e9:.1f} GB < {a.minimo_gb} GB"
        elif swap_extra > a.swap_extra_gb*1e9:
            motivo = f"el swap creció {swap_extra/1e9:.1f} GB > {a.swap_extra_gb} GB"
        if motivo:
            for q in reversed(familia):
                try:
                    q.kill()
                except psutil.Error:
                    pass
            print(f"[vigilar] DETENIDO: {motivo}. Memoria máxima usada: {pico/1e9:.1f} GB", file=sys.stderr)
            sys.exit(137)
        time.sleep(min(a.cada, 0.2) if time.time() - inicio < 5 else a.cada)   # más seguido al principio
    print(f"[vigilar] terminó (código {p.returncode}); memoria máxima del comando y sus hijos: {pico/1e9:.1f} GB",
          file=sys.stderr)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
