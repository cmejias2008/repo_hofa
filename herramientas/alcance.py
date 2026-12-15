"""U^3 con alcance limitado: sólo cubos cuyos pasos miden a lo más w posiciones.

La U^3 completa (cubos no degenerados) suma sobre todos los pasos del grupo, desde 1 hasta el largo
de la secuencia: une letras de extremos opuestos del círculo. Limitar los pasos a |h_i| <= w deja una
medida de orden 2 "a distancia w": un borrado sólo cambia los cubos que pasan por el punto borrado, y
el perfil en w dice a qué distancia aparece la estructura.

Para f en Z/N y w <= (N-1)/2, con pasos h_i en {-w..-1, 1..w},

    E_w(f) = (1/(N (2w)^3)) sum_x sum_{h} prod_{omega} C^{|omega|} f(x + omega.h) / (E|f|^2)^4 .

Cambiar el signo de un paso conjuga el término, así que la suma es 8 Re de la suma con pasos
positivos. Para cada a se forma G_b(x) = g_a(x) conj g_a(x+b), con g_a(x) = f(x) conj f(x+a), y la
suma en x y c es la autocorrelación de G_b (por FFT). Costo: w transformadas de w filas de largo N.
Con w = (N-1)/2 los pasos cubren todo Z/N sin el 0 y E_w es el promedio sobre todos los cubos no
degenerados (verificado contra la función dual en herramientas/verificar.py).
"""
import numpy as np


def u3_por_alcance(f, w_max):
    """E_w para w = 1..w_max (arreglo de largo w_max + 1; la posición 0 queda en 0).

    Devuelve el promedio normalizado sobre los cubos no degenerados con pasos de largo a lo más w,
    para todos los w a la vez (cada término se suma en la casilla del mayor de sus tres pasos).
    """
    f = np.asarray(f, dtype=complex)
    N = len(f)
    w = min(int(w_max), (N - 1)//2)
    pasos = np.arange(1, w + 1)
    desplazado = (np.arange(N)[None, :] + pasos[:, None]) % N
    mayor_bc = np.maximum(pasos[:, None], pasos[None, :])
    casillas = np.zeros(w + 1)
    for a in pasos:
        ga = f*np.conj(np.roll(f, -a))
        G = ga[None, :]*np.conj(ga[desplazado])
        F = np.fft.fft(G, axis=1)
        R = np.fft.ifft(F*np.conj(F), axis=1).real[:, 1:w + 1]          # R[b-1, c-1] = Re sum_x G_b(x) conj G_b(x+c)
        casillas += np.bincount(np.maximum(mayor_bc, a).ravel(), weights=R.ravel(), minlength=w + 1)
    suma = 8*np.cumsum(casillas)
    E = np.zeros(int(w_max) + 1)
    ws = np.arange(1, w + 1)
    E[1:w + 1] = suma[1:]/(N*(2.0*ws)**3)/np.mean(np.abs(f)**2)**4
    E[w + 1:] = np.nan
    return E
