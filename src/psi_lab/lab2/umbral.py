"""Ruido robusto y umbralizacion."""

import numpy as np

# 1 / cuantil 0.75 de la normal: deja el MAD en la escala de sigma
FACTOR_MAD = 1.4826
BINS = 256


def _finitos(valores):
    x = np.asarray(valores, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("se necesita al menos un valor y todos finitos")
    return x


def sigma_mad(img, mascara=None):
    """Desviacion robusta: 1.4826 * mediana(|x - mediana(x)|).

    mascara: arreglo booleano con la forma de `img`; solo entran los pixeles True.
    Devuelve un float en las unidades de `img`.
    """
    x = np.asarray(img)
    if mascara is not None:
        mascara = np.asarray(mascara)
        if mascara.dtype != bool or mascara.shape != x.shape:
            raise ValueError("mascara debe ser booleana y con la forma de img")
        x = x[mascara]
    x = _finitos(x)
    return float(FACTOR_MAD * np.median(np.abs(x - np.median(x))))


def umbral_otsu(img):
    """Umbral de Otsu: maximiza la varianza entre clases (histograma de 256 bins).

    Devuelve un float en las unidades de `img`, pensado para usarse con
    `binarizar`. Si la imagen es constante devuelve ese valor.
    """
    x = _finitos(img)
    minimo, maximo = x.min(), x.max()
    if maximo == minimo:
        return float(minimo)

    cuentas, bordes = np.histogram(x, bins=BINS, range=(minimo, maximo))
    p = cuentas / x.size
    centros = (bordes[:-1] + bordes[1:]) / 2
    # cortar despues del bin k: peso y media acumulada de la clase baja
    peso = np.cumsum(p)[:-1]
    media = np.cumsum(p * centros)[:-1]
    media_total = np.sum(p * centros)
    # el primer y el ultimo bin nunca estan vacios, asi que 0 < peso < 1
    entre = (media_total * peso - media) ** 2 / (peso * (1 - peso))
    # con bins vacios hay varios cortes equivalentes: se toma el del medio
    mejores = np.flatnonzero(entre >= entre.max() * (1 - 1e-12))
    return float(bordes[mejores + 1].mean())


def binarizar(img, umbral):
    """Devuelve el arreglo booleano img >= umbral."""
    return np.asarray(img) >= umbral
