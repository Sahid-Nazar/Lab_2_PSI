"""Evaluacion en escenas sinteticas al azar. No la corre pytest: tarda varios minutos.

    python tests/lab2/robustez.py --salida resultados/tablas

R1: condiciones del catalogo en escenas al azar, por tipo de escena.
R2: error del desplazamiento entre epocas en campos completos.
R3: efecto de cambiar cada parametro, uno a la vez.
"""

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np
from simulador import Campo, comparar

from psi_lab.lab2 import catalogo as modulo_catalogo
from psi_lab.lab2 import recta as modulo_recta
from psi_lab.lab2.evaluacion import iou
from psi_lab.lab2.geometria import desplazar, estimar_desplazamiento

LADO = 256
CASOS = (
    "base",
    "sin recta",
    "sin disco",
    "dos discos",
    "disco chico",
    "disco debil",
    "recta debil",
    "recta fuerte",
)
CASOS_DESPLAZAMIENTO = (
    "base",
    "hasta 2 px",
    "segunda epoca interpolada",
    "recta sobre la dominante",
    "dominante debil",
)
# los casos en que mas pesan los parametros
CASOS_PARAMETROS = ("base", "disco chico", "recta fuerte")
MODULOS = {"catalogo": modulo_catalogo, "recta": modulo_recta}
# (modulo, constante, valor usado, alternativas)
PARAMETROS = (
    ("catalogo", "REGULARIZACION", 0.3, (0.1, 1.0)),
    ("catalogo", "RADIO_AJUSTE", 0.8, (0.5, 1.2)),
    ("catalogo", "PASADAS_REAJUSTE", 3, (0, 6)),
    ("catalogo", "SEPARACION_MINIMA", 0.5, (0.3, 1.0)),
    ("catalogo", "CONFIRMACION", 0.8, (0.5, 1.0)),
    ("catalogo", "UMBRAL_EXTENDIDA", 3.0, (2.5, 4.0)),
    ("catalogo", "RAZON_AREA", 2.5, (2.0, 3.0)),
    ("recta", "CONTRASTE_MINIMO", 1.5, (1.0, 2.5)),
    ("recta", "MARGEN_FRANJA", 0.25, (0.0, 0.75)),
)


def _disco_aparte(campo, centros, radios, radio):
    """Centro de un disco que no se toca con los anteriores."""
    while True:
        p = campo.rng.uniform(radio + 8, LADO - radio - 9, 2)
        if all(
            np.hypot(*(p - q)) > radio + r + 3 * campo.fwhm
            for q, r in zip(centros, radios, strict=True)
        ):
            return p


def _posiciones_libres(campo, n, centros, radios):
    """Posiciones de puntuales, separadas entre si y de los discos."""
    while True:
        puntos = campo.posiciones(n, margen=10, separacion=2.5)
        if all(
            np.hypot(*(p - q)) > r + 2.5 * campo.fwhm
            for p in puntos
            for q, r in zip(centros, radios, strict=True)
        ):
            return puntos


def escena_catalogo(caso, semilla):
    """(campo, imagen, fuentes, mascara_verdadera) de una escena al azar."""
    campo = Campo(semilla, lado=LADO)
    rng, sigma = campo.rng, campo.sigma_ruido
    centros, radios, cielo = [], [], np.zeros((LADO, LADO))
    for _ in range({"sin disco": 0, "dos discos": 2}.get(caso, 1)):
        radio = rng.uniform(6, 9) if caso == "disco chico" else rng.uniform(9, 16)
        centro = _disco_aparte(campo, centros, radios, radio)
        brillo = rng.uniform(5, 7) if caso == "disco debil" else rng.uniform(9, 16)
        cielo = cielo + campo.disco(*centro, radio, brillo * sigma)
        centros.append(centro)
        radios.append(radio)

    # una dominante de 30 a 80 sigma y seis de 9 a 25 sigma
    picos = [rng.uniform(30, 80), *rng.uniform(9, 25, 6)]
    rng.shuffle(picos)
    puntos = _posiciones_libres(campo, len(picos), centros, radios)
    fuentes = [
        (y, x, pico / campo.primario(y, x)) for (y, x), pico in zip(puntos, picos, strict=True)
    ]
    imagen = campo.imagen(fuentes) + cielo
    if caso != "sin recta":
        rangos = {"recta debil": (2.5, 4), "recta fuerte": (10, 20)}
        brillo = rng.uniform(*rangos.get(caso, (5, 8))) * sigma
        imagen = imagen + campo.recta(
            *puntos[0], rng.uniform(0, np.pi), brillo, semiancho=rng.uniform(0.6, 1.0)
        )
    return campo, imagen, fuentes, cielo > 3 * sigma


def evaluar_escena(args):
    """(perdidas, con flujo errado, filas de mas, IoU) de una escena.

    args: (caso, semilla, cambio); cambio es None o (modulo, constante, valor).
    """
    caso, semilla, cambio = args
    campo, imagen, fuentes, verdad = escena_catalogo(caso, semilla)
    if cambio is not None:
        modulo, nombre, valor = MODULOS[cambio[0]], cambio[1], cambio[2]
        original = getattr(modulo, nombre)
        setattr(modulo, nombre, valor)
    try:
        tabla, mascara = modulo_catalogo.catalogo(imagen, campo.haz, campo.haz_primario)
    finally:
        if cambio is not None:
            setattr(modulo, nombre, original)
    errores, _, sobran = comparar(tabla, fuentes)
    perdidas = int(np.isinf(errores).sum())
    errados = int((np.isfinite(errores) & (errores > 0.25)).sum())
    return perdidas, errados, int(sobran), iou(mascara, verdad)


def error_de_desplazamiento(args):
    """Error en pixeles del desplazamiento estimado en una escena de dos epocas."""
    caso, semilla = args
    campo = Campo(semilla, lado=LADO)
    rng, sigma = campo.rng, campo.sigma_ruido
    radio = rng.uniform(9, 16)
    centro = rng.uniform(radio + 8, LADO - radio - 9, 2)
    dominante = rng.uniform(25, 40) if caso == "dominante debil" else rng.uniform(40, 90)
    picos = [dominante, *rng.uniform(9, 25, 6)]
    puntos = _posiciones_libres(campo, len(picos), [centro], [radio])
    fuentes = [
        (y, x, pico / campo.primario(y, x)) for (y, x), pico in zip(puntos, picos, strict=True)
    ]
    brillo_disco = rng.uniform(9, 16) * sigma
    brillo_recta, theta = rng.uniform(5, 8) * sigma, rng.uniform(0, np.pi)
    por = puntos[0] if caso == "recta sobre la dominante" else puntos[1]
    limite = 2.0 if caso == "hasta 2 px" else 1.0
    dy, dx = rng.uniform(-limite, limite, 2)
    textura = rng.integers(1 << 30)

    def cielo(cy, cx):
        campo.rng = np.random.default_rng(textura)
        salida = campo.disco(centro[0] + cy, centro[1] + cx, radio, brillo_disco)
        salida += campo.recta(por[0] + cy, por[1] + cx, theta, brillo_recta, semiancho=0.8)
        movidas = [(y + cy, x + cx, f) for y, x, f in fuentes]
        return salida + campo.imagen(movidas, con_ruido=False)

    primera = cielo(0.0, 0.0)
    if caso == "segunda epoca interpolada":
        segunda = desplazar(primera, dy, dx, "bilineal")
    else:
        segunda = cielo(dy, dx)
    campo.rng = np.random.default_rng(semilla + 10**6)
    ey, ex = estimar_desplazamiento(primera + campo.ruido(), segunda + campo.ruido())
    return float(np.hypot(ey - dy, ex - dx))


def _correctas(resultados):
    return sum(p == 0 and e == 0 and s == 0 and j >= 0.6 for p, e, s, j in resultados)


def tabla_condiciones(grupo, n_base, n_otros, semilla=5000):
    """R1: escenas que cumplen posicion, flujo, filas e IoU a la vez."""
    filas = []
    for caso in CASOS:
        n = n_base if caso == "base" else n_otros
        r = grupo.map(evaluar_escena, [(caso, s, None) for s in range(semilla, semilla + n)])
        filas.append(
            {
                "caso": caso,
                "escenas": n,
                "correctas_pct": f"{100 * _correctas(r) / n:.1f}",
                "perdidas": sum(x[0] for x in r),
                "flujo_mayor_25": sum(x[1] for x in r),
                "filas_de_mas": sum(x[2] for x in r),
                "iou_bajo_06": sum(x[3] < 0.6 for x in r),
                "iou_mediana": f"{np.median([x[3] for x in r]):.3f}",
            }
        )
    return filas


def tabla_desplazamiento(grupo, n, semilla=7000):
    """R2: fraccion de escenas con error de desplazamiento de a lo mas 0,30 px."""
    filas = []
    for caso in CASOS_DESPLAZAMIENTO:
        e = np.array(
            grupo.map(error_de_desplazamiento, [(caso, s) for s in range(semilla, semilla + n)])
        )
        filas.append(
            {
                "caso": caso,
                "escenas": n,
                "dentro_de_030_pct": f"{100 * np.mean(e <= 0.30):.1f}",
                "error_mediano_px": f"{np.median(e):.3f}",
                "error_maximo_px": f"{e.max():.3f}",
            }
        )
    return filas


def tabla_parametros(grupo, n, semilla=5000):
    """R3: escenas correctas al cambiar un parametro y dejar los demas."""

    def medir(cambio):
        return [
            f"{100 * _correctas(grupo.map(evaluar_escena, tareas)) / n:.1f}"
            for tareas in (
                [(caso, s, cambio) for s in range(semilla, semilla + n)]
                for caso in CASOS_PARAMETROS
            )
        ]

    columnas = [f"{c.replace(' ', '_')}_pct" for c in CASOS_PARAMETROS]
    usados = medir(None)
    filas = []
    for modulo, nombre, usado, alternativas in PARAMETROS:
        print(f"  variando {nombre}", flush=True)
        for valor in sorted((usado, *alternativas)):
            medidas = usados if valor == usado else medir((modulo, nombre, valor))
            filas.append(
                {
                    "parametro": nombre,
                    "valor": valor,
                    "usado": "si" if valor == usado else "no",
                    **dict(zip(columnas, medidas, strict=True)),
                }
            )
    return filas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--salida", default="resultados/tablas", help="carpeta de las tablas")
    parser.add_argument("--rapido", action="store_true", help="muy pocas escenas, para probar")
    parser.add_argument("--procesos", type=int, default=None, help="por defecto, uno por nucleo")
    args = parser.parse_args(argv)
    n_base, n_otros, n_despl, n_param = (2, 2, 2, 1) if args.rapido else (1000, 300, 1000, 300)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    with mp.Pool(args.procesos) as grupo:
        for nombre, construir in (
            ("R1_condiciones", lambda: tabla_condiciones(grupo, n_base, n_otros)),
            ("R2_desplazamiento", lambda: tabla_desplazamiento(grupo, n_despl)),
            ("R3_parametros", lambda: tabla_parametros(grupo, n_param)),
        ):
            filas = construir()
            with open(salida / f"{nombre}.csv", "w", newline="", encoding="utf-8") as archivo:
                escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]), lineterminator="\n")
                escritor.writeheader()
                escritor.writerows(filas)
            print(f"\n{nombre}")
            for fila in filas:
                print("  " + ", ".join(f"{k}={v}" for k, v in fila.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
