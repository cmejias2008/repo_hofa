"""Ubicar datos dentro de un grupo abeliano finito.

hofa sólo trabaja con grupos finitos Z/n_1 x ... x Z/n_d, y en todo grupo finito
desplazar muchas veces devuelve al punto de partida. Una serie temporal o un
cromosoma lineal no se comportan así: son un trozo de recta.

Este módulo decide, eje por eje, cómo tratar cada eje de los datos:

- eje circular: se usa tal cual, como Z/n (un genoma bacteriano completo, el
  ciclo de los días del año);
- eje recto: se rellena con ceros hasta el doble de su largo. Así ninguna
  configuración de puntos puede "dar la vuelta" sin pasar por un cero, y todo
  lo que se calcula sobre el grupo coincide con lo que se calcularía sobre el
  trozo de recta.
"""
import numpy as np


class Dominio:
    """Cómo se ubican unos datos de forma `forma` dentro de un grupo finito.

    :param forma: tamaño de los datos en cada eje, p. ej. ``(N,)`` o ``(365, Y)``.
    :param ciclico: un booleano por eje (o uno solo para todos). ``True`` = el eje
        es genuinamente circular; ``False`` = el eje es un trozo de recta y se
        rellena con ceros hasta el doble.
    """

    def __init__(self, forma, ciclico=False):
        self.forma = tuple(int(n) for n in np.atleast_1d(forma))
        c = np.broadcast_to(np.asarray(ciclico, dtype=bool), (len(self.forma),))
        self.ciclico = tuple(bool(v) for v in c)
        self.grupo = tuple(n if cic else 2*n for n, cic in zip(self.forma, self.ciclico))
        self.region = tuple(slice(0, n) for n in self.forma)

    @classmethod
    def para(cls, datos, ciclico=False):
        return cls(np.shape(datos), ciclico)

    @property
    def tamano(self):
        """Cardinal del grupo |Z| (incluye la zona de ceros)."""
        return int(np.prod(self.grupo))

    def embeber(self, datos):
        """Pone los datos en el grupo: en los ejes rectos, la otra mitad queda en cero."""
        datos = np.asarray(datos)
        if datos.shape != self.forma:
            raise ValueError(f"los datos tienen forma {datos.shape}, el dominio espera {self.forma}")
        g = np.zeros(self.grupo, dtype=complex)
        g[self.region] = datos
        return g

    def indicador(self):
        """La función que vale 1 sobre los datos y 0 en la zona de ceros."""
        return self.embeber(np.ones(self.forma))

    def restringir(self, g):
        """Lee un arreglo del grupo sólo sobre la zona de los datos.

        Acepta también una pila de arreglos en el último eje, como los
        autovectores de forma ``(*grupo, m)``.
        """
        return np.asarray(g)[self.region]

    def derrame(self, g):
        """Fracción de la energía de ``g`` que cae fuera de los datos, en la zona de ceros.

        Con una pila ``(*grupo, m)`` devuelve un valor por columna.
        """
        g = np.asarray(g)
        ejes = tuple(range(len(self.grupo)))
        total = np.sum(np.abs(g)**2, axis=ejes)
        dentro = np.sum(np.abs(self.restringir(g))**2, axis=ejes)
        return 1 - dentro/np.where(total > 0, total, 1)

    def __repr__(self):
        ejes = " x ".join(f"Z/{n}" if c else f"[{m}] en Z/{n}"
                          for n, m, c in zip(self.grupo, self.forma, self.ciclico))
        return f"Dominio({ejes})"
