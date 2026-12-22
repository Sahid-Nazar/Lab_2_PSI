"""Comando psi-lab2: regenera las figuras y tablas del informe."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from psi_lab.lab2.datos import NOMBRES, cargar


def escribir_sinteticos(carpeta, lado=64, semilla=0):
    """Escribe seis FITS pequenos (ruido, haz y haz primario) para probar sin datos."""
    rng = np.random.default_rng(semilla)
    y, x = np.indices((lado, lado)) - lado // 2
    r2 = x**2 + y**2
    for nombre in NOMBRES:
        if nombre == "haz":
            # gaussiana con pico 1 en el centro
            datos = np.exp(-r2 / (2 * 2.0**2))
        elif nombre == "haz_primario":
            datos = np.exp(-r2 / (2 * (lado / 3) ** 2))
        else:
            datos = rng.standard_normal((lado, lado))
        fits.writeto(Path(carpeta) / f"{nombre}.fits", datos.astype(np.float32), overwrite=True)


def escribir_tabla_datos(datos, ruta):
    """Escribe un CSV con la forma, el minimo y el maximo de cada arreglo."""
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(["nombre", "filas", "columnas", "minimo", "maximo"])
        for nombre, arreglo in datos.items():
            escritor.writerow(
                [nombre, *arreglo.shape, f"{arreglo.min():.6g}", f"{arreglo.max():.6g}"]
            )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="psi-lab2", description=__doc__)
    parser.add_argument("--datos", default="data", help="carpeta con los seis FITS")
    parser.add_argument("--salida", default="resultados", help="carpeta de salida")
    parser.add_argument("--sintetico", action="store_true", help="usa datos generados")
    args = parser.parse_args(argv)

    try:
        if args.sintetico:
            with tempfile.TemporaryDirectory() as temporal:
                escribir_sinteticos(temporal)
                datos = cargar(temporal)
        else:
            datos = cargar(args.datos)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    tablas = Path(args.salida) / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    escribir_tabla_datos(datos, tablas / "datos.csv")
    print("Tabla guardada en", tablas / "datos.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
