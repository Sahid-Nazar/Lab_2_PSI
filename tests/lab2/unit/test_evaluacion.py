import numpy as np
import pytest
from simulador import Campo

from psi_lab.lab2.evaluacion import (
    curva_inyeccion,
    emparejar,
    filas_en_ruido,
    iou,
    ruido_correlacionado,
)


def test_iou_de_mascaras():
    a = np.zeros((6, 6), bool)
    b = np.zeros((6, 6), bool)
    assert iou(a, b) == 1.0

    a[:2] = True
    b[1:3] = True

    assert iou(a, a) == 1.0
    assert iou(a, b) == pytest.approx(1 / 3)
    assert iou(a, ~a) == 0.0
    with pytest.raises(ValueError):
        iou(a, b[:3])


def test_emparejar_no_repite_filas():
    fuentes = [(10.0, 10.0, 1.0), (10.0, 11.0, 1.0), (30.0, 30.0, 1.0)]
    filas = np.array([[10.0, 10.8, 1.0], [50.0, 50.0, 1.0]])

    # la unica fila cercana va a la fuente mas proxima
    assert emparejar(filas, fuentes) == [(1, 0)]
    assert emparejar(np.empty((0, 3)), fuentes) == []


def test_curva_de_inyeccion():
    campo = Campo(semilla=4, lado=160)
    imagen = campo.imagen(campo.fuentes([30.0, 15.0]))
    copia = imagen.copy()

    curva = curva_inyeccion(imagen, campo.haz, campo.haz_primario, [2.0, 12.0], n=12, por_imagen=3)

    debil, fuerte = curva
    assert debil["pico_sigma"] == 2.0
    assert debil["detectadas"] <= 0.1
    assert fuerte["detectadas"] == 1.0
    assert fuerte["flujo_ok"] == 1.0
    assert fuerte["falsas"] == 0.0
    assert np.array_equal(imagen, copia)
    assert curva == curva_inyeccion(
        imagen, campo.haz, campo.haz_primario, [2.0, 12.0], n=12, por_imagen=3
    )


def test_sin_zonas_vacias():
    campo = Campo(semilla=4, lado=48)
    with pytest.raises(ValueError):
        curva_inyeccion(campo.ruido(), campo.haz, campo.haz_primario, [8.0], n=20, por_imagen=20)


def test_ruido_con_la_forma_del_haz():
    ruido = ruido_correlacionado((256, 256), 5.0, 2.0, np.random.default_rng(1))

    assert ruido.std() == pytest.approx(2.0, rel=0.1)
    # pixeles vecinos muy parecidos, lejanos casi independientes
    assert np.corrcoef(ruido[:, 1:].ravel(), ruido[:, :-1].ravel())[0, 1] > 0.9
    assert abs(np.corrcoef(ruido[:, 16:].ravel(), ruido[:, :-16].ravel())[0, 1]) < 0.05


def test_bajar_el_umbral_suma_filas_falsas():
    campo = Campo(semilla=2, lado=128)
    bajo = filas_en_ruido(campo.haz, campo.haz_primario, umbral_sigma=3.0, n=4)
    alto = filas_en_ruido(campo.haz, campo.haz_primario, umbral_sigma=5.0, n=4)

    assert bajo > 0.5
    assert alto == 0.0
