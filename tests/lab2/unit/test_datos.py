import numpy as np
import pytest
from astropy.io import fits

from psi_lab.lab2.datos import NOMBRES, cargar


@pytest.fixture
def carpeta(tmp_path):
    # cada archivo con un valor distinto, para detectar lecturas cruzadas
    for i, nombre in enumerate(NOMBRES):
        datos = np.full((8, 6), i, dtype=np.float64)
        datos[1, 2] = -0.5
        fits.writeto(tmp_path / f"{nombre}.fits", datos)
    return tmp_path


def test_devuelve_los_seis_arreglos_en_float32(carpeta):
    datos = cargar(carpeta)
    assert tuple(datos) == NOMBRES
    for i, nombre in enumerate(NOMBRES):
        assert datos[nombre].dtype == np.float32
        assert datos[nombre].shape == (8, 6)
        assert datos[nombre][0, 0] == i
        assert datos[nombre][1, 2] == -0.5


def test_acepta_la_ruta_como_texto(carpeta):
    assert set(cargar(str(carpeta))) == set(NOMBRES)


def test_archivo_faltante(carpeta):
    (carpeta / "haz.fits").unlink()
    with pytest.raises(FileNotFoundError, match="haz.fits"):
        cargar(carpeta)


@pytest.mark.parametrize("datos", [None, np.zeros((2, 3, 4), dtype=np.float32)])
def test_hdu_primario_sin_imagen_2d(carpeta, datos):
    fits.PrimaryHDU(datos).writeto(carpeta / "campo_b.fits", overwrite=True)
    with pytest.raises(ValueError, match="campo_b.fits"):
        cargar(carpeta)
