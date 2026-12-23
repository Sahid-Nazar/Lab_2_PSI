import numpy as np
import pytest

from psi_lab.lab2.hough import hough, recta_principal

PASO = np.pi / 180
ANGULOS = [0, 1, 17, 30, 45, 63, 89, 90, 91, 117, 135, 160, 179]


def recta(forma, theta, rho):
    """Pixeles a no mas de medio pixel de la recta de normal theta."""
    y, x = np.indices(forma)
    return np.abs(x * np.cos(theta) + y * np.sin(theta) - rho) <= 0.5


def recta_por_el_centro(theta, lado=128, corrimiento=7.0):
    rho = (lado / 2) * (np.cos(theta) + np.sin(theta)) + corrimiento
    return recta((lado, lado), theta, rho), rho


def diferencia_de_angulo(a, b):
    # theta y theta + pi describen la misma direccion
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


def test_forma_y_rangos():
    acumulador, rhos, angulos = hough(np.zeros((30, 40), bool), n_angulos=90)
    d = 50.0
    assert rhos[0] == -d
    assert rhos[-1] == d
    assert np.all(np.diff(rhos) <= 1.0)
    assert angulos.shape == (90,)
    assert angulos[0] == 0.0
    assert angulos[-1] < np.pi
    assert acumulador.shape == (rhos.size - 1, 90)
    assert not acumulador.any()


def test_cada_pixel_vota_una_vez_por_angulo():
    m = np.random.default_rng(0).random((25, 31)) < 0.3
    acumulador, _, _ = hough(m)
    np.testing.assert_array_equal(acumulador.sum(axis=0), m.sum())


def test_un_punto_dibuja_una_sinusoide():
    m = np.zeros((20, 30), bool)
    m[12, 23] = True
    acumulador, rhos, angulos = hough(m)
    filas = acumulador.argmax(axis=0)
    rho = 23 * np.cos(angulos) + 12 * np.sin(angulos)
    assert np.all(rhos[filas] <= rho)
    assert np.all(rho <= rhos[filas + 1])


@pytest.mark.parametrize("grados", ANGULOS)
def test_el_pico_cae_en_el_angulo_de_la_normal(grados):
    theta = np.deg2rad(grados)
    mascara, rho = recta_por_el_centro(theta)
    acumulador, rhos, angulos = hough(mascara)
    _, columna = np.unravel_index(acumulador.argmax(), acumulador.shape)
    assert diferencia_de_angulo(angulos[columna], theta) <= PASO + 1e-9
    rho_leido, theta_leido = recta_principal(acumulador, rhos, angulos)
    assert diferencia_de_angulo(theta_leido, theta) <= PASO + 1e-9
    assert rho_leido == pytest.approx(rho, abs=1.5)


def test_recta_vertical_y_horizontal():
    m = np.zeros((40, 40), bool)
    m[:, 11] = True
    for mascara, esperado in ((m, 0.0), (m.T, np.pi / 2)):
        rho, theta = recta_principal(*hough(mascara))
        assert diferencia_de_angulo(theta, esperado) <= PASO + 1e-9
        assert rho == pytest.approx(11, abs=1)


def test_recta_entre_ruido_y_un_disco():
    theta = np.deg2rad(72)
    mascara, _ = recta_por_el_centro(theta)
    y, x = np.indices(mascara.shape)
    mascara |= np.hypot(y - 90, x - 40) <= 12
    mascara |= np.random.default_rng(1).random(mascara.shape) < 0.02
    _, leido = recta_principal(*hough(mascara))
    assert diferencia_de_angulo(leido, theta) <= PASO + 1e-9


@pytest.mark.parametrize("n_angulos", [0, -3, 2.5])
def test_numero_de_angulos_invalido(n_angulos):
    with pytest.raises(ValueError):
        hough(np.ones((4, 4), bool), n_angulos)


def test_mascara_invalida():
    with pytest.raises(ValueError):
        hough(np.full((4, 4), 2.0))


def test_recta_principal_sin_votos():
    with pytest.raises(ValueError):
        recta_principal(*hough(np.zeros((8, 8), bool)))
