"""Transformada de Hough para rectas."""

import numpy as np

from psi_lab.lab2.morfologia import como_binaria


def hough(mascara, n_angulos=180):
    """Acumulador de Hough de una mascara booleana 2D.

    Cada pixel True vota, para cada theta en [0, pi), por la recta
    rho = x*cos(theta) + y*sin(theta). theta es el angulo de la normal a la recta
    (desde +x hacia +y, que apunta hacia abajo) y rho va en pixeles.

    Devuelve (acumulador, rhos, angulos): rhos son los bordes de los bins en
    [-d, d], con d la diagonal de la mascara; angulos en radianes; acumulador
    tiene forma (len(rhos) - 1, n_angulos).
    """
    m = como_binaria(mascara, "mascara")
    if not isinstance(n_angulos, int | np.integer) or n_angulos < 1:
        raise ValueError("n_angulos debe ser un entero positivo")

    d = np.hypot(*m.shape)
    # bins de rho de un poco menos de 1 pixel
    rhos = np.linspace(-d, d, 2 * int(np.ceil(d)) + 1)
    angulos = np.arange(n_angulos) * np.pi / n_angulos

    y, x = np.nonzero(m)
    acumulador = np.zeros((rhos.size - 1, n_angulos), dtype=np.int64)
    for k, theta in enumerate(angulos):
        rho = x * np.cos(theta) + y * np.sin(theta)
        acumulador[:, k] = np.histogram(rho, bins=rhos)[0]
    return acumulador, rhos, angulos


def recta_principal(acumulador, rhos, angulos):
    """(rho, theta) de la recta mas votada; rho es el centro de su bin.

    Si varias celdas empatan, se elige el angulo en que los votos estan mas
    concentrados, que es el mas cercano a la direccion real de la recta.
    """
    if acumulador.max() <= 0:
        raise ValueError("el acumulador no tiene votos")
    filas, columnas = np.nonzero(acumulador == acumulador.max())
    concentracion = np.sum(acumulador.astype(np.float64) ** 2, axis=0)
    mejor = np.argmax(concentracion[columnas])
    fila, columna = filas[mejor], columnas[mejor]
    return float((rhos[fila] + rhos[fila + 1]) / 2), float(angulos[columna])
