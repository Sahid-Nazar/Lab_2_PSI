"""Lectura de los FITS del laboratorio."""

from pathlib import Path

import numpy as np
from astropy.io import fits

NOMBRES = ("campo_a", "campo_a_ep2", "campo_b", "campo_b_ep2", "haz", "haz_primario")


def cargar(directorio):
    """Lee los seis FITS de `directorio`.

    Devuelve un diccionario nombre -> arreglo 2D float32. Los campos estan en
    Jy/beam; el haz y el haz primario no tienen unidad.
    """
    carpeta = Path(directorio)
    faltan = [f"{n}.fits" for n in NOMBRES if not (carpeta / f"{n}.fits").is_file()]
    if faltan:
        raise FileNotFoundError(f"Faltan archivos en {carpeta}: {', '.join(faltan)}")

    arreglos = {}
    for nombre in NOMBRES:
        ruta = carpeta / f"{nombre}.fits"
        with fits.open(ruta, memmap=False) as hdus:
            # la imagen va en el HDU primario
            datos = hdus[0].data
            if datos is None or datos.ndim != 2:
                raise ValueError(f"{ruta.name}: el HDU primario no contiene una imagen 2D")
            arreglos[nombre] = np.array(datos, dtype=np.float32)
    return arreglos
