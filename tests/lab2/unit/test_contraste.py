import numpy as np
import pytest

from psi_lab.lab2.contraste import MODOS, estiramiento


@pytest.fixture
def imagen():
    # ruido con valores negativos, como en los campos de radio
    return np.random.default_rng(0).standard_normal((40, 30)) * 5.0


@pytest.mark.parametrize("modo", MODOS)
def test_forma_rango_y_entrada_intacta(imagen, modo):
    original = imagen.copy()
    salida = estiramiento(imagen, modo, gamma=0.5)
    assert salida.shape == imagen.shape
    assert salida.min() >= 0.0
    assert salida.max() == pytest.approx(1.0)
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize("modo", MODOS)
def test_es_monotono(imagen, modo):
    salida = estiramiento(imagen, modo, gamma=2.0)
    orden = np.argsort(imagen, axis=None)
    assert np.all(np.diff(salida.ravel()[orden]) >= 0)


@pytest.mark.parametrize("modo", MODOS)
@pytest.mark.parametrize("valor", [-3.0, 0.0, 7.5])
def test_constante_sigue_constante(modo, valor):
    salida = estiramiento(np.full((5, 4), valor), modo)
    np.testing.assert_array_equal(salida, np.zeros((5, 4)))


def test_lineal_lleva_extremos_a_cero_y_uno(imagen):
    salida = estiramiento(imagen, "lineal")
    assert salida.flat[imagen.argmin()] == 0.0
    assert salida.flat[imagen.argmax()] == 1.0


def test_lineal_no_depende_de_escala_ni_de_nivel(imagen):
    np.testing.assert_allclose(
        estiramiento(3.0 * imagen - 8.0, "lineal"), estiramiento(imagen, "lineal"), atol=1e-12
    )


def test_gamma_uno_coincide_con_lineal(imagen):
    np.testing.assert_array_equal(
        estiramiento(imagen, "gamma", gamma=1.0), estiramiento(imagen, "lineal")
    )


def test_gamma_aclara_u_oscurece(imagen):
    lineal = estiramiento(imagen, "lineal")
    assert np.all(estiramiento(imagen, "gamma", gamma=0.5) >= lineal)
    assert np.all(estiramiento(imagen, "gamma", gamma=2.0) <= lineal)


def test_log_con_minimo_negativo(imagen):
    salida = estiramiento(imagen, "log")
    assert np.isfinite(salida).all()
    assert salida.flat[imagen.argmin()] == 0.0
    assert salida.flat[imagen.argmax()] == 1.0
    # el logaritmo es concavo: queda sobre la recta que une los extremos
    assert np.all(salida >= estiramiento(imagen, "lineal") - 1e-12)


def test_ecualizacion_de_una_rampa():
    rampa = np.linspace(-2.0, 9.0, 1000).reshape(20, 50)
    salida = estiramiento(rampa, "ecualizacion")
    assert np.all(np.diff(salida.ravel()) >= 0)
    assert salida.min() >= 0.0
    assert salida.max() == 1.0


def test_ecualizacion_reparte_los_valores():
    # tras ecualizar, los cuantiles de una gaussiana quedan casi uniformes
    img = np.random.default_rng(1).standard_normal((200, 200))
    salida = estiramiento(img, "ecualizacion")
    q = np.linspace(0.1, 0.9, 9)
    np.testing.assert_allclose(np.quantile(salida, q), q, atol=0.02)


@pytest.mark.parametrize("modo", MODOS)
def test_no_conserva_cocientes_de_flujo(modo):
    img = np.array([-1.0, 2.0, 8.0])
    salida = estiramiento(img, modo, gamma=1.0)
    assert salida[2] / salida[1] != pytest.approx(img[2] / img[1], rel=0.05)


@pytest.mark.parametrize(
    ("img", "modo", "gamma"),
    [
        (np.ones((3, 3)), "otro", 1.0),
        (np.ones((3, 3)), "gamma", 0.0),
        (np.ones((3, 3)), "gamma", -1.0),
        (np.ones((3, 3)), "gamma", np.nan),
        (np.array([1.0, np.nan]), "lineal", 1.0),
        (np.array([1.0, np.inf]), "log", 1.0),
        (np.empty((0, 3)), "lineal", 1.0),
    ],
)
def test_entradas_invalidas(img, modo, gamma):
    with pytest.raises(ValueError):
        estiramiento(img, modo, gamma)
