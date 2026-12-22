"""Estiramientos de contraste para mostrar una imagen."""

import numpy as np

MODOS = ("lineal", "gamma", "log", "ecualizacion")
BINS = 256


def estiramiento(img, modo, gamma=1.0):
    """Estira el contraste de `img` para visualizarla.

    modo: 'lineal', 'gamma', 'log' o 'ecualizacion' (histograma de 256 bins).
    gamma: exponente positivo, solo se usa en el modo 'gamma'.
    Devuelve un arreglo float64 en [0, 1] con la forma de `img`. Una imagen
    constante devuelve ceros.

    El resultado no es fotometrico: en general ningun modo conserva los cocientes
    de flujo, porque todos restan el minimo y varios son no lineales. No debe
    usarse para medir.
    """
    if modo not in MODOS:
        raise ValueError(f"modo desconocido: {modo!r}; opciones: {', '.join(MODOS)}")
    if modo == "gamma" and not gamma > 0:
        raise ValueError("gamma debe ser positivo")
    x = np.asarray(img, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("img debe tener al menos un valor y todos finitos")

    minimo, maximo = x.min(), x.max()
    if maximo == minimo:
        return np.zeros_like(x)

    if modo == "log":
        # al restar el minimo, el argumento nunca es negativo
        return np.log1p(x - minimo) / np.log1p(maximo - minimo)

    lineal = (x - minimo) / (maximo - minimo)
    if modo == "lineal":
        return lineal
    if modo == "gamma":
        return lineal**gamma

    # ecualizacion: cada pixel toma la fraccion acumulada de pixeles hasta su bin
    indices = np.minimum((lineal * BINS).astype(np.intp), BINS - 1)
    acumulado = np.cumsum(np.bincount(indices.ravel(), minlength=BINS)) / x.size
    return acumulado[indices]
