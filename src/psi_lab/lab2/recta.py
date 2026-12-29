"""Artefacto lineal: se localiza con Hough y se resta su perfil transversal."""

import numpy as np

from psi_lab.lab2.hough import hough, recta_principal
from psi_lab.lab2.morfologia import apertura, elemento_disco

# umbral de la mascara donde se busca la recta, en sigmas
UMBRAL_MASCARA = 3.0
# altura minima del nucleo de la recta sobre sus flancos para aceptar que hay una recta, en sigmas
CONTRASTE_MINIMO = 1.5
# ancho en pixeles de cada tramo del perfil transversal
PASO_PERFIL = 0.1
# largo minimo de la recta dentro de la imagen, en FWHM (puede cruzar solo una esquina)
LARGO_MINIMO = 4.0
# margen en pixeles a cada lado del perfil que se marca como franja de la recta
MARGEN_FRANJA = 0.25
# sin ruido, los umbrales no bajan de esta fraccion del pico
PISO_RELATIVO = 1e-3


def _distancia(forma, rho, theta):
    """Distancia con signo de cada pixel a la recta (rho, theta)."""
    y, x = np.indices(forma)
    return x * np.cos(theta) + y * np.sin(theta) - rho


def _afinar(mascara, rho, theta):
    """Ajuste por minimos cuadrados totales a los pixeles cercanos a la recta."""
    y, x = np.nonzero(mascara)
    puntos = np.column_stack([x, y]).astype(np.float64)
    for radio in (2.0, 1.5):
        cerca = np.abs(puntos @ [np.cos(theta), np.sin(theta)] - rho) <= radio
        if cerca.sum() < 2:
            break
        centro = puntos[cerca].mean(axis=0)
        normal = np.linalg.svd(puntos[cerca] - centro, full_matrices=False)[2][1]
        theta = float(np.arctan2(normal[1], normal[0]) % np.pi)
        rho = float(centro @ [np.cos(theta), np.sin(theta)])
    return rho, theta


def estructuras_delgadas(imagen, fwhm, sigma):
    """Pixeles sobre el umbral que una apertura del tamano del haz elimina."""
    img = np.asarray(imagen, dtype=np.float64)
    piso = PISO_RELATIVO * max(img.max(), 0.0)
    mascara = img > max(UMBRAL_MASCARA * sigma, piso)
    return mascara & ~apertura(mascara, elemento_disco(max(1, round(fwhm / 2))))


def quitar_recta(imagen, fwhm, sigma):
    """Resta de `imagen` una recta mas angosta que el haz, si la hay.

    La recta se busca con Hough en la parte delgada de la mascara (lo que una
    apertura del tamano del haz elimina). Su perfil transversal es la mediana a lo
    largo de ella, que no cambia por las fuentes que la cruzan.
    fwhm: ancho del haz en pixeles; sigma: ruido de la imagen.

    Devuelve (imagen_sin_recta, franja, (rho, theta)): franja marca los pixeles
    que la recta toca, cuyo valor restado es menos confiable. Si no hay recta,
    devuelve (copia, franja vacia, None).
    """
    img = np.array(imagen, dtype=np.float64)
    piso = PISO_RELATIVO * max(img.max(), 0.0)
    delgada = estructuras_delgadas(img, fwhm, sigma)
    franja = np.zeros(img.shape, bool)
    if not delgada.any():
        return img, franja, None
    rho, theta = _afinar(delgada, *recta_principal(*hough(delgada)))

    d = _distancia(img.shape, rho, theta)
    flancos = (np.abs(d) >= fwhm / 2) & (np.abs(d) <= fwhm)
    nucleo = np.abs(d) <= 0.5
    if np.count_nonzero(nucleo) < LARGO_MINIMO * fwhm or not flancos.any():
        return img, franja, None
    fondo = np.median(img[flancos])
    # hay recta si todo su nucleo sobresale de los flancos, no solo un trozo
    if np.median(img[nucleo]) - fondo < max(CONTRASTE_MINIMO * sigma, piso):
        return img, franja, None

    tramo = np.rint(d / PASO_PERFIL).astype(int)
    perfil = np.zeros_like(img)
    semiancho = 0.0
    for t in np.unique(tramo[np.abs(d) < fwhm / 2]):
        dentro = tramo == t
        if dentro.sum() < 5:
            continue
        valor = np.median(img[dentro]) - fondo
        if valor > max(0.5 * sigma, piso):
            perfil[dentro] = valor
            semiancho = max(semiancho, abs(t * PASO_PERFIL))
    franja = np.abs(d) <= semiancho + MARGEN_FRANJA
    return img - perfil, franja, (rho, theta)
