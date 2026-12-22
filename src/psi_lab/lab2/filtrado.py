"""Filtrado espacial: convolucion 2D, nucleos y filtro de mediana."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _imagen_2d(img):
    x = np.asarray(img, dtype=np.float64)
    if x.ndim != 2 or x.size == 0:
        raise ValueError("img debe ser un arreglo 2D no vacio")
    return x


def _validar_lado(n):
    if not isinstance(n, int | np.integer) or n < 1 or n % 2 == 0:
        raise ValueError("el tamano debe ser un entero impar positivo")


def convolucion(img, kernel):
    """Convolucion lineal 2D de `img` con `kernel`, con borde reflejado.

    kernel: arreglo 2D de lados impares, con el origen en su centro.
    Devuelve un arreglo float64 con la forma de `img`.
    """
    x = _imagen_2d(img)
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError("kernel debe ser 2D y de lados impares")

    alto, ancho = x.shape
    cy, cx = k.shape[0] // 2, k.shape[1] // 2
    # el reflejo no repite el pixel del borde
    extendida = np.pad(x, ((cy, cy), (cx, cx)), mode="reflect")
    # convolucion = correlacion con el nucleo invertido
    invertido = k[::-1, ::-1]
    salida = np.zeros_like(x)
    # se suma una copia desplazada de la imagen por cada peso del nucleo
    for i, j in zip(*np.nonzero(invertido), strict=True):
        salida += invertido[i, j] * extendida[i : i + alto, j : j + ancho]
    return salida


def kernel_gaussiano(sigma, n):
    """Nucleo gaussiano n x n (n impar) con desviacion `sigma` en pixeles; suma 1."""
    _validar_lado(n)
    if not sigma > 0:
        raise ValueError("sigma debe ser positivo")
    eje = np.arange(n) - n // 2
    perfil = np.exp(-(eje**2) / (2.0 * sigma**2))
    # la gaussiana 2D es el producto de dos perfiles 1D
    nucleo = np.outer(perfil, perfil)
    return nucleo / nucleo.sum()


def kernel_promedio(n):
    """Nucleo de promedio n x n (n impar); suma 1."""
    _validar_lado(n)
    return np.full((n, n), 1.0 / n**2)


def mediana(img, n):
    """Filtro de mediana con ventana n x n (n impar) y borde reflejado.

    Devuelve un arreglo float64 con la forma de `img`.
    """
    x = _imagen_2d(img)
    _validar_lado(n)
    ventanas = sliding_window_view(np.pad(x, n // 2, mode="reflect"), (n, n))
    salida = np.empty_like(x)
    # fila por fila, para no copiar todas las ventanas a la vez
    for fila in range(x.shape[0]):
        salida[fila] = np.median(ventanas[fila], axis=(-2, -1))
    return salida
