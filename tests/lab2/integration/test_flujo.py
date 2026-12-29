"""Flujo completo sobre campos sinteticos, sin leer los FITS."""

import numpy as np
import pytest
from simulador import Campo, comparar, escena

from psi_lab.lab2.catalogo import catalogo, inyectar
from psi_lab.lab2.geometria import estimar_desplazamiento


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_dos_puntuales_un_disco_y_una_recta():
    campo = Campo(semilla=11, lado=128)
    # las puntuales se agregan con la funcion del paquete; una queda sobre la recta
    fuentes = [(40.0, 40.0, 40.0), (90.5, 30.25, 30.0)]
    imagen = campo.ruido() + campo.disco(80, 90, 13, 12.0) + campo.recta(40, 40, 1.2, 7.0)
    for y, x, flujo in fuentes:
        imagen = inyectar(imagen, campo.haz, campo.haz_primario, y, x, flujo)

    compactas, mascara = catalogo(imagen, campo.haz, campo.haz_primario)

    errores, _, sobran = comparar(compactas, fuentes)
    assert sobran == 0
    assert errores.max() <= 0.25
    assert mascara.dtype == bool
    assert mascara.shape == imagen.shape
    assert iou(mascara, campo.disco(80, 90, 13, 12.0) > 3.0) >= 0.8
    assert not mascara[40, 40]
    assert not mascara[90, 30]


@pytest.mark.parametrize("semilla", range(6))
def test_escenas_con_parametros_al_azar(semilla):
    campo = Campo(semilla, lado=192)
    picos = [campo.rng.uniform(30, 80), *campo.rng.uniform(11, 25, 4)]
    imagen, fuentes, verdad = escena(campo, picos)

    compactas, mascara = catalogo(imagen, campo.haz, campo.haz_primario)

    errores, _, sobran = comparar(compactas, fuentes)
    assert sobran == 0
    assert errores.max() <= 0.25
    assert iou(mascara, verdad) >= 0.6
    assert np.all(np.diff(compactas[:, 2]) <= 0)


def test_campo_solo_con_ruido():
    campo = Campo(semilla=7)
    compactas, mascara = catalogo(campo.ruido(), campo.haz, campo.haz_primario)
    assert compactas.shape == (0, 3)
    assert not mascara.any()


@pytest.mark.parametrize("semilla", range(3))
def test_imagen_sin_ruido(semilla):
    # sin ruido el umbral baja y el haz se ve unido a sus lobulos
    campo = Campo(semilla, lado=160)
    fuentes = [(50.0, 50.0, 40.0), (100.0, 110.0, 20.0)]
    imagen = np.zeros((160, 160))
    for y, x, flujo in fuentes:
        imagen = inyectar(imagen, campo.haz, campo.haz_primario, y, x, flujo)

    compactas, mascara = catalogo(imagen, campo.haz, campo.haz_primario)

    errores, _, sobran = comparar(compactas, fuentes)
    assert sobran == 0
    assert errores.max() < 0.02
    assert not mascara.any()

    disco = campo.disco(80, 45, 13, 12.0)
    compactas, mascara = catalogo(imagen + disco, campo.haz, campo.haz_primario)

    errores, _, sobran = comparar(compactas, fuentes)
    assert sobran == 0
    assert errores.max() < 0.05
    assert mascara[disco > 3.0].all()


@pytest.mark.parametrize("semilla", range(6))
def test_desplazamiento_entre_epocas_del_campo_completo(semilla):
    # segunda epoca: el mismo cielo (fuentes, disco y recta) movido, con otro ruido
    campo = Campo(semilla, lado=160)
    dy, dx = campo.rng.uniform(-1.5, 1.5, 2)
    theta = campo.rng.uniform(0, np.pi)
    fuentes = [(60.3, 55.7, 80.0), (100.2, 40.4, 15.0), (45.6, 110.9, 12.0)]

    def cielo(corrimiento_y, corrimiento_x):
        campo.rng = np.random.default_rng(100 + semilla)  # misma textura del disco
        salida = campo.disco(115 + corrimiento_y, 105 + corrimiento_x, 12, 13.0)
        salida += campo.recta(100 + corrimiento_y, 80 + corrimiento_x, theta, 6.0)
        movidas = [(y + corrimiento_y, x + corrimiento_x, f) for y, x, f in fuentes]
        return salida + campo.imagen(movidas, con_ruido=False)

    primera = cielo(0.0, 0.0)
    segunda = cielo(dy, dx)
    campo.rng = np.random.default_rng(200 + semilla)

    estimado = estimar_desplazamiento(primera + campo.ruido(), segunda + campo.ruido())

    assert np.hypot(estimado[0] - dy, estimado[1] - dx) <= 0.30
