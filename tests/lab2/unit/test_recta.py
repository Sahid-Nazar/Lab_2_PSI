import numpy as np
import pytest
from simulador import Campo

from psi_lab.lab2.recta import quitar_recta


def diferencia_de_angulo(a, b):
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


@pytest.mark.parametrize("grados", [0, 17, 62, 90, 107, 155])
def test_encuentra_y_resta_la_recta(grados):
    campo = Campo(semilla=grados)
    theta = np.deg2rad(grados)
    recta = campo.recta(70, 55, theta, 7.0)
    fondo = campo.ruido()
    sin_recta, franja, leida = quitar_recta(fondo + recta, campo.fwhm, 1.0)
    rho, leido = leida
    assert diferencia_de_angulo(leido, theta) < np.deg2rad(0.3)
    signo = np.sign(np.cos(leido - theta))
    assert signo * rho == pytest.approx(55 * np.cos(theta) + 70 * np.sin(theta), abs=0.6)
    # casi toda la franja cubre la recta y lo que queda es del tamano del ruido
    assert franja[recta > 0].mean() > 0.99
    assert np.median(np.abs(sin_recta - fondo)[recta > 0]) < 1.0  # sigma del ruido = 1


def test_no_cambia_los_pixeles_lejos_de_la_recta():
    campo = Campo(semilla=1)
    imagen = campo.ruido() + campo.recta(64, 64, 0.7, 7.0)
    sin_recta, franja, _ = quitar_recta(imagen, campo.fwhm, 1.0)
    np.testing.assert_array_equal(sin_recta[~franja], imagen[~franja])


def test_una_fuente_sobre_la_recta_queda_casi_intacta():
    campo = Campo(semilla=2)
    fuente = 30.0 * campo.patron(60.0, 70.0)
    fondo = campo.ruido()
    imagen = fondo + fuente + campo.recta(60.0, 70.0, 1.1, 7.0)
    sin_recta, _, _ = quitar_recta(imagen, campo.fwhm, 1.0)
    cerca = np.s_[55:66, 65:76]
    np.testing.assert_allclose(sin_recta[cerca], (fondo + fuente)[cerca], atol=4.0)
    assert sin_recta[60, 70] == pytest.approx((fondo + fuente)[60, 70], abs=2.0)


@pytest.mark.parametrize("semilla", range(4))
def test_sin_recta_no_resta_nada(semilla):
    campo = Campo(semilla)
    imagen = campo.imagen(campo.fuentes([60.0, 25.0, 12.0])) + campo.disco(40, 40, 12, 12.0)
    sin_recta, franja, recta = quitar_recta(imagen, campo.fwhm, 1.0)
    assert recta is None
    assert not franja.any()
    np.testing.assert_array_equal(sin_recta, imagen)


def test_imagen_de_ceros():
    sin_recta, franja, recta = quitar_recta(np.zeros((32, 32)), 5.0, 0.0)
    assert recta is None
    assert not franja.any()
    assert not sin_recta.any()


def test_no_modifica_la_entrada():
    campo = Campo(semilla=3)
    imagen = campo.ruido() + campo.recta(64, 64, 2.0, 7.0)
    original = imagen.copy()
    quitar_recta(imagen, campo.fwhm, 1.0)
    np.testing.assert_array_equal(imagen, original)
