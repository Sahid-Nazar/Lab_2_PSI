"""Comando psi-lab2: regenera las figuras y tablas del informe."""

import argparse
import csv
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from psi_lab.lab2 import figuras
from psi_lab.lab2.catalogo import RAZON_AREA, UMBRAL_SIGMA, catalogo, medir_haz, medir_regiones
from psi_lab.lab2.contraste import estiramiento
from psi_lab.lab2.datos import cargar
from psi_lab.lab2.evaluacion import (
    comparar_metodos,
    curva_inyeccion,
    emparejar,
    filas_en_ruido,
    inyeccion_sobre_recta,
    maximos_locales,
    zona_libre,
)
from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano, kernel_promedio, mediana
from psi_lab.lab2.geometria import desplazar, estimar_desplazamiento
from psi_lab.lab2.hough import hough, recta_principal
from psi_lab.lab2.morfologia import dilatacion, elemento_disco, sobel
from psi_lab.lab2.recta import estructuras_delgadas, quitar_recta
from psi_lab.lab2.sinteticos import escribir_sinteticos
from psi_lab.lab2.umbral import binarizar, sigma_mad, umbral_otsu

FWHM_POR_SIGMA = 2 * np.sqrt(2 * np.log(2))
CAMPOS = ("campo_a", "campo_b")


@dataclass(frozen=True)
class Ensayos:
    """Tamano de los experimentos al azar."""

    picos: tuple = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0)
    inyecciones: int = 100
    umbrales: tuple = (4.0, 5.0, 6.0)
    umbrales_ruido: tuple = (3.0, 3.5, 4.0, 4.5, 5.0, 6.0)
    imagenes_ruido: int = 100
    sobre_recta: int = 50
    escenas: int = 100
    procesos: int | None = None  # None: uno por nucleo


# con datos sinteticos basta comprobar que todo se ejecuta
RAPIDOS = Ensayos((3.0, 8.0), 10, (4.0, 5.0), (3.0, 5.0), 3, 4, 3, 1)


def gaussiana_centrada(lado, sigma, pico=1.0):
    """Fuente gaussiana en el centro de una imagen de lado x lado."""
    y, x = np.indices((lado, lado)) - lado // 2
    return pico * np.exp(-(x**2 + y**2) / (2 * sigma**2))


def escribir_csv(filas, ruta):
    """Escribe una lista de diccionarios como CSV; los reales con 4 decimales."""
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]), lineterminator="\n")
        escritor.writeheader()
        for fila in filas:
            escritor.writerow(
                {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in fila.items()}
            )


def tabla_datos(datos):
    """Forma, minimo y maximo de cada arreglo."""
    return [
        {
            "nombre": nombre,
            "filas": arreglo.shape[0],
            "columnas": arreglo.shape[1],
            "minimo": f"{arreglo.min():.6g}",
            "maximo": f"{arreglo.max():.6g}",
        }
        for nombre, arreglo in datos.items()
    ]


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
            "pico": float(salida.max()),
            "suma": float(salida.sum()),
            "pico_relativo": float(salida.max() / fuente.max()),
            "suma_relativa": float(salida.sum() / fuente.sum()),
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
                    "pico_relativo": float(movida.max() / fuente.max()),
                    "suma_relativa": float(movida.sum() / fuente.sum()),
                }
            )
    return filas


def medir_epocas(datos):
    """Desplazamiento entre las dos epocas del campo A, el de la fuente dominante."""
    dy, dx = estimar_desplazamiento(datos["campo_a"], datos["campo_a_ep2"])
    return [{"campo": "campo_a", "dy": float(dy), "dx": float(dx)}]


def analizar_campo(imagen, haz, primario):
    """Todo lo que las figuras y tablas necesitan de un campo."""
    img = np.asarray(imagen, dtype=np.float64)
    medidas = medir_haz(haz)
    sigma_total = sigma_mad(img)
    sin_recta, franja, recta = quitar_recta(img, medidas.fwhm, sigma_total)
    compactas, mascara = catalogo(img, haz, primario)
    libre = zona_libre(img.shape, compactas, mascara | franja, medidas.fwhm)
    sigma = sigma_mad(img, libre)
    delgada = estructuras_delgadas(img, medidas.fwhm, sigma_total)
    acumulador = hough(delgada)
    return {
        "imagen": img,
        "sin_recta": sin_recta,
        "franja": franja,
        "recta": recta,
        "medidas": medidas,
        "compactas": compactas,
        "mascara": mascara,
        "libre": libre,
        "sigma": sigma,
        "sigma_total": sigma_total,
        "umbral": UMBRAL_SIGMA * sigma,
        "otsu": umbral_otsu(img),
        "delgada": delgada,
        "acumulador": acumulador,
        "pico_hough": recta_principal(*acumulador) if delgada.any() else None,
    }


def _pixel(y, x, forma):
    return tuple(np.clip(np.rint([y, x]).astype(int), 0, np.array(forma) - 1))


def _correlacion(imagen, libre, d):
    """Correlacion del ruido entre pixeles a d columnas, ambos en la region libre."""
    pares = libre[:, d:] & libre[:, :-d]
    return float(np.corrcoef(imagen[:, d:][pares], imagen[:, :-d][pares])[0, 1])


def tabla_caracterizacion(campos, primario):
    """T1: ruido, umbrales, haz y haz primario de cada campo."""
    filas = []
    for nombre, c in campos.items():
        picos = [s * primario[_pixel(y, x, primario.shape)] for y, x, s in c["compactas"]]
        filas.append(
            {
                "campo": nombre,
                "sigma_imagen": float(c["sigma_total"]),
                "sigma_region": float(c["sigma"]),
                "pixeles_region": int(c["libre"].sum()),
                "correlacion_1px": _correlacion(c["imagen"], c["libre"], 1),
                "correlacion_4px": _correlacion(c["imagen"], c["libre"], 4),
                "otsu": float(c["otsu"]),
                "otsu_en_sigma": float(c["otsu"] / c["sigma"]),
                "umbral_5_sigma": float(c["umbral"]),
                "pixeles_sobre_otsu": int(binarizar(c["imagen"], c["otsu"]).sum()),
                "compactas": len(picos),
                "compactas_sobre_otsu": int(sum(p >= c["otsu"] for p in picos)),
                "fwhm_haz_px": float(c["medidas"].fwhm),
                "radio_lobulos_px": float(c["medidas"].radio_lobulos),
                "amplitud_lobulos": float(c["medidas"].amplitud_lobulos),
                "primario_min": float(primario.min()),
                "primario_max": float(primario.max()),
            }
        )
    return filas


def vistas_de_contraste(campo):
    """Los estiramientos que se comparan."""
    img = campo["imagen"]
    return {
        "lineal": estiramiento(img, "lineal"),
        "gamma 0.5": estiramiento(img, "gamma", 0.5),
        "log": estiramiento(img, "log"),
        "ecualizacion": estiramiento(img, "ecualizacion"),
    }


def tabla_cocientes(campo, vistas, puntos):
    """T2: cociente de picos de dos compactas antes y despues de estirar."""
    original = None
    filas = []
    for modo, vista in {"original": campo["imagen"], **vistas}.items():
        uno, dos = (float(vista[_pixel(y, x, vista.shape)]) for y, x in puntos)
        cociente = uno / dos
        original = cociente if original is None else original
        filas.append(
            {
                "modo": modo,
                "pico_1": uno,
                "pico_2": dos,
                "cociente": cociente,
                "cociente_relativo": cociente / original,
            }
        )
    return filas


def tabla_catalogo(campos, primario):
    """T6: catalogo de cada campo."""
    filas = []
    for nombre, c in campos.items():
        for k, (y, x, s) in enumerate(c["compactas"], 1):
            pixel = _pixel(y, x, primario.shape)
            filas.append(
                {
                    "campo": nombre,
                    "n": k,
                    "y": float(y),
                    "x": float(x),
                    "S": float(s),
                    "pico_en_sigma": float(s * primario[pixel] / c["sigma"]),
                    "sobre_la_recta": "si" if c["franja"][pixel] else "no",
                }
            )
    return filas


def tabla_descriptor(campos):
    """T6: tamano de cada region frente al de una fuente puntual del mismo pico."""
    filas = []
    for nombre, c in campos.items():
        sigma = sigma_mad(c["sin_recta"])
        for region, area, puntual in medir_regiones(c["sin_recta"], c["medidas"], sigma):
            y, x = np.argwhere(region).mean(axis=0)
            filas.append(
                {
                    "campo": nombre,
                    "y": float(y),
                    "x": float(x),
                    "area_px": area,
                    "area_puntual_px": puntual,
                    "razon": area / puntual,
                    "clase": "extendida" if area > RAZON_AREA * puntual else "compacta",
                }
            )
    return filas


def _recortar(img, y, x, lado):
    """Recorte cuadrado de lado x lado centrado en (y, x), dentro de la imagen."""
    fila = int(np.clip(round(float(y)) - lado // 2, 0, max(img.shape[0] - lado, 0)))
    col = int(np.clip(round(float(x)) - lado // 2, 0, max(img.shape[1] - lado, 0)))
    return img[fila : fila + lado, col : col + lado]


def recortes_de_bordes(campo, lado=44):
    """F6: (recorte, magnitud de Sobel) de una compacta y de la emision extendida."""
    img = campo["imagen"]
    centro = np.array(img.shape) / 2
    compacta = campo["compactas"][0, :2] if len(campo["compactas"]) else centro
    extendida = np.argwhere(campo["mascara"]).mean(axis=0) if campo["mascara"].any() else centro
    salida = {}
    for nombre, (y, x) in (("compacta", compacta), ("emision extendida", extendida)):
        recorte = _recortar(img, y, x, lado)
        salida[nombre] = (recorte, sobel(recorte)[0])
    return salida


def _origen_de_sobrantes(campo, filas, primario, umbral):
    """Cuantas filas de mas caen en un lobulo y cuantas en el borde de la recta."""
    medidas = campo["medidas"]
    # solo tienen lobulos visibles las fuentes cuyo lobulo se acerca al umbral
    brillantes = [
        (y, x)
        for y, x, s in campo["compactas"]
        if s * primario[_pixel(y, x, primario.shape)] * medidas.amplitud_lobulos >= 0.6 * umbral
    ]
    lobulos = recta = 0
    for y, x, _ in filas:
        if any(abs(np.hypot(y - a, x - b) - medidas.radio_lobulos) <= 2 for a, b in brillantes):
            lobulos += 1
        elif campo["recta"] is not None:
            rho, theta = campo["recta"]
            recta += bool(abs(x * np.cos(theta) + y * np.sin(theta) - rho) <= 1.5)
    return lobulos, recta


def tabla_comparacion(campos, haz, primario, ensayos):
    """T7: limpieza iterativa contra maximos locales, en los campos y en sinteticos."""
    filas = []
    for nombre, c in campos.items():
        medidas = c["medidas"]
        excluir = dilatacion(c["mascara"], elemento_disco(max(1, round(medidas.fwhm / 2))))
        umbral = UMBRAL_SIGMA * sigma_mad(c["sin_recta"], ~excluir)
        maximos = maximos_locales(c["sin_recta"], primario, umbral, excluir)
        pares = emparejar(maximos, c["compactas"], 2.0)
        sobrantes = np.delete(maximos, [j for _, j in pares], axis=0)
        lobulos, recta = _origen_de_sobrantes(c, sobrantes, primario, umbral)
        for metodo, n, extra, en_lobulos, en_recta in (
            ("limpieza iterativa", len(c["compactas"]), 0, 0, 0),
            ("maximos locales", len(maximos), len(sobrantes), lobulos, recta),
        ):
            filas.append(
                {
                    "datos": nombre,
                    "metodo": metodo,
                    "filas": n,
                    "de_mas": extra,
                    "en_lobulos": en_lobulos,
                    "sobre_la_recta": en_recta,
                    "perdidas": "",
                    "error_flujo": "",
                }
            )
    for fila in comparar_metodos(haz, primario, ensayos.escenas):
        filas.append(
            {
                "datos": "escenas sinteticas",
                "metodo": fila["metodo"],
                "filas": fila["filas"],
                "de_mas": fila["de_mas"],
                "en_lobulos": "",
                "sobre_la_recta": "",
                "perdidas": fila["perdidas"],
                "error_flujo": fila["error_flujo"],
            }
        )
    return filas


def _ejecutar(tareas, procesos):
    """Corre funciones independientes (funcion, argumentos), en paralelo si se puede."""
    if procesos == 1:
        return [funcion(*argumentos) for funcion, argumentos in tareas]
    with ProcessPoolExecutor(procesos) as grupo:
        pendientes = [grupo.submit(funcion, *argumentos) for funcion, argumentos in tareas]
        return [p.result() for p in pendientes]


def experimentos(datos, ensayos):
    """Curvas de inyeccion, filas en puro ruido y fuentes sobre la recta."""
    haz, primario = datos["haz"], datos["haz_primario"]
    claves_curva = [(c, u) for u in ensayos.umbrales for c in CAMPOS]
    tareas = [
        (curva_inyeccion, (datos[c], haz, primario, ensayos.picos, ensayos.inyecciones, 5, 0, u))
        for c, u in claves_curva
    ]
    tareas += [
        (filas_en_ruido, (haz, primario, u, ensayos.imagenes_ruido))
        for u in ensayos.umbrales_ruido
    ]
    claves_recta = [(c, p) for c in CAMPOS for p in (8.0, 12.0)]
    tareas += [
        (inyeccion_sobre_recta, (datos[c], haz, primario, p, ensayos.sobre_recta))
        for c, p in claves_recta
    ]
    resultados = iter(_ejecutar(tareas, ensayos.procesos))

    curvas = {c: {} for c in CAMPOS}
    for campo, umbral in claves_curva:
        curvas[campo][umbral] = next(resultados)
    ruido = [
        {"umbral_sigma": u, "filas_por_imagen": float(next(resultados))}
        for u in ensayos.umbrales_ruido
    ]
    recta = [
        {"campo": campo, "pico_sigma": pico, **fila}
        for campo, pico in claves_recta
        for fila in next(resultados)
    ]
    return curvas, ruido, recta


def generar(datos, salida, ensayos):
    """Escribe todas las figuras en salida/figuras y las tablas en salida/tablas."""
    tablas = Path(salida) / "tablas"
    imagenes = Path(salida) / "figuras"
    tablas.mkdir(parents=True, exist_ok=True)
    imagenes.mkdir(parents=True, exist_ok=True)
    haz, primario = datos["haz"], np.asarray(datos["haz_primario"], dtype=np.float64)

    print("Analizando los campos...", flush=True)
    escribir_csv(tabla_datos(datos), tablas / "datos.csv")
    campos = {c: analizar_campo(datos[c], haz, primario) for c in CAMPOS}

    escribir_csv(tabla_caracterizacion(campos, primario), tablas / "T1_caracterizacion.csv")
    figuras.histogramas(campos, imagenes / "F1_histogramas.png")

    vistas = vistas_de_contraste(campos["campo_a"])
    puntos = [(y, x) for y, x, _ in campos["campo_a"]["compactas"][:2]]
    if len(puntos) == 2:
        cocientes = tabla_cocientes(campos["campo_a"], vistas, puntos)
        escribir_csv(cocientes, tablas / "T2_cocientes.csv")
    figuras.estiramientos(vistas, puntos, imagenes / "F2_estiramientos.png")

    escribir_csv(medir_filtros(), tablas / "T3_filtros.csv")
    escribir_csv(medir_epocas(datos), tablas / "T4_desplazamiento.csv")
    escribir_csv(medir_medio_pixel(), tablas / "T5_medio_pixel.csv")

    rectas = []
    for nombre, c in campos.items():
        if c["recta"] is not None:
            rho_h, theta_h = c["pico_hough"]
            rho, theta = c["recta"]
            rectas.append(
                {
                    "campo": nombre,
                    "theta_hough_grados": float(np.rad2deg(theta_h)),
                    "rho_hough_px": float(rho_h),
                    "theta_grados": float(np.rad2deg(theta)),
                    "rho_px": float(rho),
                }
            )
    if rectas:
        escribir_csv(rectas, tablas / "F4_recta.csv")
    figuras.hough_recta(campos, imagenes / "F4_hough.png")

    escribir_csv(tabla_catalogo(campos, primario), tablas / "T6_catalogo.csv")
    escribir_csv(tabla_descriptor(campos), tablas / "T6_descriptor.csv")
    figuras.catalogos(campos, imagenes / "F5_catalogo.png")
    figuras.bordes(recortes_de_bordes(campos["campo_a"]), imagenes / "F6_sobel.png")
    escribir_csv(tabla_comparacion(campos, haz, primario, ensayos), tablas / "T7_comparacion.csv")

    print("Experimentos al azar (curva de inyeccion, ruido y recta)...", flush=True)
    curvas, ruido, recta = experimentos(datos, ensayos)
    escribir_csv(
        [
            {"campo": campo, "umbral_sigma": umbral, **fila}
            for campo, por_umbral in curvas.items()
            for umbral, filas in por_umbral.items()
            for fila in filas
        ],
        tablas / "F3_inyeccion.csv",
    )
    escribir_csv(ruido, tablas / "F3_ruido.csv")
    if recta:
        escribir_csv(recta, tablas / "T8_sobre_recta.csv")
    figuras.inyeccion(curvas, imagenes / "F3_inyeccion.png")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="psi-lab2", description=__doc__)
    parser.add_argument("--datos", default="data", help="carpeta con los seis FITS")
    parser.add_argument("--salida", default="resultados", help="carpeta de salida")
    parser.add_argument("--sintetico", action="store_true", help="usa datos generados")
    parser.add_argument(
        "--rapido", action="store_true", help="experimentos al azar reducidos, para probar"
    )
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

    inicio = time.perf_counter()
    generar(datos, args.salida, RAPIDOS if args.sintetico or args.rapido else Ensayos())
    print(f"Figuras y tablas guardadas en {args.salida} ({time.perf_counter() - inicio:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
