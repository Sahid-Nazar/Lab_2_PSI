"""Comando psi-lab2: regenera las figuras y tablas del informe."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from psi_lab.lab2.datos import NOMBRES, cargar
from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano, kernel_promedio, mediana
from psi_lab.lab2.geometria import desplazar, estimar_desplazamiento

# desplazamiento (dy, dx) entre las dos epocas sinteticas
CORRIMIENTO_SINTETICO = (0.3, -0.4)


def gaussiana_centrada(lado, sigma, pico=1.0):
    """Fuente gaussiana en el centro de una imagen de lado x lado."""
    y, x = np.indices((lado, lado)) - lado // 2
    return pico * np.exp(-(x**2 + y**2) / (2 * sigma**2))


def escribir_sinteticos(carpeta, lado=64, semilla=0):
    """Escribe seis FITS pequenos para probar sin datos.

    Cada campo tiene ruido y una fuente central; en la segunda epoca la fuente
    esta desplazada en CORRIMIENTO_SINTETICO.
    """
    rng = np.random.default_rng(semilla)
    fuente = gaussiana_centrada(lado, 2.0, pico=30.0)
    for nombre in NOMBRES:
        if nombre == "haz":
            datos = gaussiana_centrada(lado, 2.0)
        elif nombre == "haz_primario":
            datos = gaussiana_centrada(lado, lado / 3)
        else:
            cielo = fuente
            if nombre.endswith("_ep2"):
                cielo = desplazar(fuente, *CORRIMIENTO_SINTETICO, "bilineal")
            datos = cielo + rng.standard_normal((lado, lado))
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


FWHM_POR_SIGMA = 2 * np.sqrt(2 * np.log(2))


def medir_filtros(anchos=(3, 7), fwhm=5.0, pico=10.0, lado=65):
    """Pico y suma de una gaussiana sintetica antes y despues de cada filtro.

    fwhm: ancho en pixeles, del orden del haz. El nucleo gaussiano usa sigma = n / 4,
    para que la ventana cubra dos sigma a cada lado.
    """
    fuente = gaussiana_centrada(lado, fwhm / FWHM_POR_SIGMA, pico)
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


def medir_medio_pixel(fwhm=5.0, pico=10.0, lado=33):
    """Pico y suma de una fuente puntual antes y despues de moverla medio pixel."""
    fuente = gaussiana_centrada(lado, fwhm / FWHM_POR_SIGMA, pico)
    filas = []
    for dy, dx in ((0.0, 0.5), (0.5, 0.5)):
        for metodo in ("vecino", "bilineal"):
            movida = desplazar(fuente, dy, dx, metodo)
            filas.append(
                {
                    "metodo": metodo,
                    "dy": dy,
                    "dx": dx,
                    "pico_relativo": movida.max() / fuente.max(),
                    "suma_relativa": movida.sum() / fuente.sum(),
                }
            )
    return filas


def medir_epocas(datos):
    """Desplazamiento entre las dos epocas del campo A, el de la fuente dominante."""
    dy, dx = estimar_desplazamiento(datos["campo_a"], datos["campo_a_ep2"])
    return [{"campo": "campo_a", "dy": dy, "dx": dx}]


def escribir_csv(filas, ruta):
    """Escribe una lista de diccionarios como CSV; los reales con 4 decimales."""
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
    escribir_csv(medir_filtros(), tablas / "T3_filtros.csv")
    escribir_csv(medir_epocas(datos), tablas / "T4_desplazamiento.csv")
    escribir_csv(medir_medio_pixel(), tablas / "T5_medio_pixel.csv")
    print("Tablas guardadas en", tablas)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
