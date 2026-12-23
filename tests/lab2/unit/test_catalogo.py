import numpy as np
import pytest
from simulador import Campo, comparar

from psi_lab.lab2.catalogo import detectar_compactas, medir_haz


def detectar(campo, imagen, **opciones):
    return detectar_compactas(imagen, campo.haz, campo.haz_primario, **opciones)


# --- medicion del haz ---


@pytest.mark.parametrize("semilla", range(5))
def test_medir_haz(semilla):
    campo = Campo(semilla)
    haz = medir_haz(campo.haz)
    assert haz.fwhm == pytest.approx(campo.fwhm, abs=0.05)
    assert haz.radio_lobulos == pytest.approx(campo.radio_lobulos, abs=1.0)
    assert haz.amplitud_lobulos == pytest.approx(campo.amplitud_lobulos, abs=0.01)
    lado = haz.estampa.shape[0]
    assert lado % 2 == 1
    assert haz.estampa[lado // 2, lado // 2] == 1.0


@pytest.mark.parametrize("haz", [np.zeros((9, 9)), np.pad([[1.0]], 4)])
def test_haz_no_medible(haz):
    with pytest.raises(ValueError):
        medir_haz(haz)


# --- fuentes puntuales ---


@pytest.mark.parametrize("semilla", range(4))
def test_sin_ruido_recupera_posicion_y_flujo(semilla):
    campo = Campo(semilla, lado=160)
    fuentes = campo.fuentes([70.0, 40.0, 25.0, 15.0, 10.0])
    tabla = detectar(campo, campo.imagen(fuentes, con_ruido=False))
    errores, distancias, sobran = comparar(tabla, fuentes)
    assert sobran == 0
    assert distancias.max() < 0.1
    assert errores.max() < 0.02


@pytest.mark.parametrize("semilla", range(8))
def test_con_ruido_no_pierde_ni_inventa_fuentes(semilla):
    campo = Campo(semilla, lado=160)
    picos = [80.0, *campo.rng.uniform(10, 25, 6)]
    fuentes = campo.fuentes(picos)
    tabla = detectar(campo, campo.imagen(fuentes))
    errores, _, sobran = comparar(tabla, fuentes)
    assert sobran == 0
    assert errores.max() <= 0.25


def test_los_lobulos_de_una_fuente_brillante_no_son_fuentes():
    campo = Campo(semilla=3)
    fuentes = [(64.0, 64.0, 90.0)]
    imagen = campo.imagen(fuentes)
    # los lobulos superan con holgura el umbral de deteccion
    assert 90.0 * campo.amplitud_lobulos > 5.0 * campo.sigma_ruido
    tabla = detectar(campo, imagen)
    assert len(tabla) == 1
    np.testing.assert_allclose(tabla[0, :2], [64.0, 64.0], atol=0.2)


@pytest.mark.parametrize("semilla", range(4))
def test_separa_dos_fuentes_cercanas(semilla):
    campo = Campo(semilla)
    d = 1.3 * campo.fwhm
    fuentes = [(60.0, 50.0, 40.0), (60.0 + 0.6 * d, 50.0 + 0.8 * d, 25.0)]
    tabla = detectar(campo, campo.imagen(fuentes))
    errores, _, sobran = comparar(tabla, fuentes)
    assert sobran == 0
    assert errores.max() <= 0.25


def test_filas_ordenadas_por_flujo_y_en_y_x():
    campo = Campo(semilla=2)
    # cerca del borde el flujo intrinseco supera al de una fuente central mas brillante
    fuentes = [(64.0, 70.0, 30.0), (15.0, 110.0, 60.0)]
    tabla = detectar(campo, campo.imagen(fuentes, con_ruido=False))
    assert tabla.shape == (2, 3)
    np.testing.assert_allclose(tabla[:, :2], [[15.0, 110.0], [64.0, 70.0]], atol=0.05)
    np.testing.assert_allclose(tabla[:, 2], [60.0, 30.0], rtol=0.02)


@pytest.mark.parametrize("semilla", range(4))
def test_solo_ruido_no_entrega_filas(semilla):
    campo = Campo(semilla)
    assert detectar(campo, campo.ruido()).shape == (0, 3)


def test_imagen_de_ceros():
    campo = Campo(semilla=0)
    assert detectar(campo, np.zeros((128, 128))).shape == (0, 3)


def test_respeta_la_mascara_de_exclusion():
    campo = Campo(semilla=4)
    fuentes = [(30.0, 30.0, 40.0), (90.0, 90.0, 40.0)]
    imagen = campo.imagen(fuentes)
    excluir = np.zeros(imagen.shape, bool)
    excluir[15:46, 15:46] = True
    tabla = detectar(campo, imagen, excluir=excluir)
    assert len(tabla) == 1
    np.testing.assert_allclose(tabla[0, :2], [90.0, 90.0], atol=1.0)
    assert detectar(campo, imagen, excluir=np.ones_like(excluir)).shape == (0, 3)


def test_no_modifica_las_entradas():
    campo = Campo(semilla=5)
    imagen = campo.imagen(campo.fuentes([30.0, 20.0]))
    original = imagen.copy()
    detectar(campo, imagen)
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize("primario", [np.ones((10, 10)), np.zeros((128, 128))])
def test_haz_primario_invalido(primario):
    campo = Campo(semilla=0)
    with pytest.raises(ValueError):
        detectar_compactas(campo.ruido(), campo.haz, primario)


def test_exclusion_de_otra_forma():
    campo = Campo(semilla=0)
    with pytest.raises(ValueError):
        detectar(campo, campo.ruido(), excluir=np.zeros((5, 5), bool))
