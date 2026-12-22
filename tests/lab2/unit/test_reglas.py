"""Verifica las reglas de implementacion del enunciado sobre el codigo fuente."""

import ast
from pathlib import Path

import pytest

PROHIBIDOS = {"scipy", "skimage", "cv2", "photutils", "sep", "pyralysis"}
RAIZ = Path(__file__).resolve().parents[3]
ARCHIVOS = sorted([*(RAIZ / "src").rglob("*.py"), *(RAIZ / "tests").rglob("*.py")])


def importaciones_prohibidas(codigo):
    """Nombres importados que el enunciado no permite."""
    malas = []
    for nodo in ast.walk(ast.parse(codigo)):
        if isinstance(nodo, ast.Import):
            nombres = [alias.name for alias in nodo.names]
        elif isinstance(nodo, ast.ImportFrom) and nodo.level == 0:
            nombres = [f"{nodo.module}.{alias.name}" for alias in nodo.names]
        else:
            continue
        for nombre in nombres:
            raiz = nombre.split(".")[0]
            # de astropy solo se permite la lectura de FITS
            otro_astropy = raiz == "astropy" and not f"{nombre}.".startswith("astropy.io.fits.")
            if raiz in PROHIBIDOS or otro_astropy:
                malas.append(nombre)
    return malas


def test_hay_archivos_que_revisar():
    assert any(a.name == "datos.py" for a in ARCHIVOS)


@pytest.mark.parametrize("archivo", ARCHIVOS, ids=lambda a: a.relative_to(RAIZ).as_posix())
def test_sin_importaciones_prohibidas(archivo):
    assert importaciones_prohibidas(archivo.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "linea",
    [
        "import scipy",
        "from scipy import ndimage",
        "import skimage.filters",
        "import cv2",
        "import astropy",
        "from astropy import wcs",
        "from astropy.convolution import convolve",
    ],
)
def test_detecta_importaciones_prohibidas(linea):
    assert importaciones_prohibidas(linea) != []


@pytest.mark.parametrize(
    "linea", ["import numpy as np", "from astropy.io import fits", "import astropy.io.fits"]
)
def test_acepta_importaciones_permitidas(linea):
    assert importaciones_prohibidas(linea) == []
