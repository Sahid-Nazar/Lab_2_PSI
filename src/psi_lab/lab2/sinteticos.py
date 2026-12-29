"""Campos de radio sinteticos para ejecutar el comando sin los datos."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from psi_lab.lab2.catalogo import inyectar
from psi_lab.lab2.datos import NOMBRES
from psi_lab.lab2.evaluacion import ruido_correlacionado
from psi_lab.lab2.geometria import desplazar

# desplazamiento (dy, dx) entre las dos epocas sinteticas
CORRIMIENTO_SINTETICO = (0.3, -0.4)

FWHM = 5.0
# lobulos secundarios del haz: radio en pixeles, amplitud y giro en radianes
LOBULOS = (14.0, 0.1, 0.5)

# posiciones como fraccion del lado, para que sirvan con cualquier tamano
ESCENAS = {
    "campo_a": {
        "fuentes": [(0.50, 0.50, 60.0), (0.22, 0.30, 16.0), (0.78, 0.22, 13.0)],
        "disco": (0.72, 0.74),
        # la recta pasa por la segunda fuente, con esta direccion normal en grados
        "recta": (1, 100.0),
    },
    "campo_b": {
        "fuentes": [(0.28, 0.45, 18.0), (0.45, 0.25, 15.0), (0.50, 0.62, 13.0), (0.68, 0.40, 12.0)],
        "disco": (0.74, 0.70),
        "recta": (3, 62.0),
    },
}


def _haz(lado):
    """Lobulo principal de pico 1 y cuatro lobulos secundarios, centrado."""
    y, x = np.indices((lado, lado)) - lado // 2
    ancho = FWHM / np.sqrt(8 * np.log(2))
    radio, amplitud, giro = LOBULOS

    def gauss(cy, cx):
        return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * ancho**2))

    haz = gauss(0.0, 0.0)
    for k in range(4):
        angulo = giro + k * np.pi / 2
        haz = haz + amplitud * gauss(radio * np.sin(angulo), radio * np.cos(angulo))
    return haz / haz.max()


def _disco(lado, cy, cx, radio, brillo):
    """Disco uniforme suavizado por el lobulo principal."""
    y, x = np.indices((lado, lado))
    cielo = np.where(np.hypot(y - cy, x - cx) <= radio, brillo, 0.0)
    ancho = FWHM / np.sqrt(8 * np.log(2))
    fy = np.fft.fftfreq(lado)[:, None]
    fx = np.fft.fftfreq(lado)[None, :]
    filtro = np.exp(-2 * np.pi**2 * ancho**2 * (fy**2 + fx**2))
    return np.real(np.fft.ifft2(np.fft.fft2(cielo) * filtro))


def _cielo(escena, haz, primario):
    """Fuentes, disco y recta de una escena, sin ruido."""
    lado = haz.shape[0]
    cielo = _disco(lado, *(f * lado for f in escena["disco"]), lado / 13, 12.0)
    for fy, fx, pico in escena["fuentes"]:
        y, x = round(fy * lado), round(fx * lado)
        cielo = inyectar(cielo, haz, primario, y, x, pico / primario[y, x])

    indice, grados = escena["recta"]
    fy, fx, _ = escena["fuentes"][indice]
    theta = np.deg2rad(grados)
    y, x = np.indices((lado, lado))
    d = (x - fx * lado) * np.cos(theta) + (y - fy * lado) * np.sin(theta)
    return cielo + np.where(np.abs(d) <= 0.75, 6.0, 0.0)


def escribir_sinteticos(carpeta, lado=128, semilla=0):
    """Escribe seis FITS de lado x lado pixeles con la forma de los reales.

    Cada campo tiene puntuales, un disco, una recta y ruido de sigma 1 con la
    correlacion del haz. La segunda epoca es el mismo cielo desplazado en
    CORRIMIENTO_SINTETICO, con otro ruido.
    """
    rng = np.random.default_rng(semilla)
    haz = _haz(lado)
    y, x = np.indices((lado, lado)) - lado // 2
    primario = np.exp(-(x**2 + y**2) / (2 * (0.45 * lado) ** 2))
    datos = {"haz": haz, "haz_primario": primario}
    for nombre, escena in ESCENAS.items():
        cielo = _cielo(escena, haz, primario)
        movido = desplazar(cielo, *CORRIMIENTO_SINTETICO, "bilineal")
        for clave, imagen in ((nombre, cielo), (f"{nombre}_ep2", movido)):
            datos[clave] = imagen + ruido_correlacionado(imagen.shape, FWHM, 1.0, rng)
    for nombre in NOMBRES:
        ruta = Path(carpeta) / f"{nombre}.fits"
        fits.writeto(ruta, datos[nombre].astype(np.float32), overwrite=True)
