import numpy as np
import pytest
from simulador import Campo

from psi_lab.lab2.catalogo import inyectar


@pytest.fixture
def campo():
    return Campo(semilla=1, lado=96)


def agregado(campo, y, x, flujo, fondo=None):
    fondo = np.zeros((campo.lado, campo.lado)) if fondo is None else fondo
    return inyectar(fondo, campo.haz, campo.haz_primario, y, x, flujo) - fondo


def test_no_modifica_la_entrada(campo):
    fondo = campo.ruido()
    original = fondo.copy()
    salida = inyectar(fondo, campo.haz, campo.haz_primario, 40, 50, 10.0)
    np.testing.assert_array_equal(fondo, original)
    assert salida is not fondo


@pytest.mark.parametrize(("y", "x"), [(48, 48), (20, 70), (75, 15)])
def test_el_pico_es_el_flujo_por_el_haz_primario(campo, y, x):
    salida = agregado(campo, y, x, 30.0)
    assert salida[y, x] == pytest.approx(30.0 * campo.haz_primario[y, x])
    assert np.unravel_index(salida.argmax(), salida.shape) == (y, x)


@pytest.mark.parametrize(("y", "x"), [(48, 48), (30.5, 60.25), (61.7, 33.4)])
def test_agrega_el_haz_completo_tambien_en_posiciones_fraccionarias(campo, y, x):
    salida = agregado(campo, y, x, 20.0)
    esperado = 20.0 * campo.primario(y, x) * campo.patron(y, x)
    # el haz se recorta bajo 1e-3 de su pico
    np.testing.assert_allclose(salida, esperado, atol=20.0 * 2e-3)


def test_es_lineal_en_el_flujo(campo):
    fondo = campo.ruido()
    uno = agregado(campo, 33.3, 52.8, 1.0, fondo)
    cinco = agregado(campo, 33.3, 52.8, 5.0, fondo)
    np.testing.assert_allclose(cinco, 5.0 * uno, atol=1e-10)


def test_en_el_borde_no_hay_envoltura(campo):
    salida = agregado(campo, 0, 1, 40.0)
    assert salida[0, 1] == pytest.approx(40.0 * campo.haz_primario[0, 1])
    np.testing.assert_array_equal(salida[-10:], 0.0)
    np.testing.assert_array_equal(salida[:, -10:], 0.0)


@pytest.mark.parametrize(("y", "x"), [(-1, 10), (10, 96), (200, 5)])
def test_posicion_fuera_de_la_imagen(campo, y, x):
    with pytest.raises(ValueError):
        agregado(campo, y, x, 1.0)


def test_haz_primario_de_otra_forma(campo):
    with pytest.raises(ValueError):
        inyectar(np.zeros((96, 96)), campo.haz, np.ones((50, 50)), 10, 10, 1.0)
