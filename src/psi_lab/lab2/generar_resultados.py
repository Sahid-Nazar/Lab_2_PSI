"""Comando psi-lab2: regenera las figuras y tablas del informe."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from psi_lab.lab2.datos import NOMBRES, cargar
from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano, kernel_promedio, mediana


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


def medir_filtros(anchos=(3, 7), fwhm=5.0, pico=10.0, lado=65):
    """Pico y suma de una gaussiana sintetica antes y despues de cada filtro.

    fwhm: ancho en pixeles, del orden del haz. El nucleo gaussiano usa sigma = n / 4,
    para que la ventana cubra dos sigma a cada lado.
    """
    y, x = np.indices((lado, lado)) - lado // 2
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    fuente = pico * np.exp(-(x**2 + y**2) / (2 * sigma**2))
    filas = [("original", 1, fuente)]
    for n in anchos:
        filas.append(("gaussiano", n, convolucion(fuente, kernel_gaussiano(n / 4, n))))
        filas.append(("promedio", n, convolucion(fuente, kernel_promedio(n))))
        filas.append(("mediana", n, mediana(fuente, n)))
    return [
        {
            "filtro": nombre,
            "ancho": n,
            "pico": salida.max(),
            "suma": salida.sum(),
            "pico_relativo": salida.max() / fuente.max(),
            "suma_relativa": salida.sum() / fuente.sum(),
        }
        for nombre, n, salida in filas
    ]


def escribir_tabla_filtros(ruta):
    """Escribe en CSV la tabla de medir_filtros."""
    filas = medir_filtros()
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]), lineterminator="\n")
        escritor.writeheader()
        for fila in filas:
            escritor.writerow(
                {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in fila.items()}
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
    escribir_tabla_filtros(tablas / "T3_filtros.csv")
    print("Tablas guardadas en", tablas)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
