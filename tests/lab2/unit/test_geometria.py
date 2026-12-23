import numpy as np
import pytest

from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano
from psi_lab.lab2.geometria import desplazar, estimar_desplazamiento

# tolerancia que exige el enunciado, en pixeles
TOLERANCIA = 0.30
CORRIMIENTOS = [(0.3, -0.4), (0.5, 0.5), (-0.25, 0.75), (1.6, -2.3), (-7.4, 5.8), (0.0, 0.0)]


def gaussiana(forma, cy, cx, sigma=2.0, pico=1.0):
    y, x = np.indices(forma)
    return pico * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2.0 * sigma**2))


def error(estimado, real):
    return np.hypot(estimado[0] - real[0], estimado[1] - real[1])


def corrimiento_sin_envoltura(img, dy, dx):
    esperado = np.zeros_like(img)
    alto, ancho = img.shape
    for y in range(alto):
        for x in range(ancho):
            if 0 <= y - dy < alto and 0 <= x - dx < ancho:
                esperado[y, x] = img[y - dy, x - dx]
    return esperado


@pytest.mark.parametrize("metodo", ["vecino", "bilineal"])
@pytest.mark.parametrize(("dy", "dx"), [(0, 0), (2, 0), (0, -3), (-1, 4), (9, 1), (50, -50)])
def test_corrimiento_entero_sin_envoltura(metodo, dy, dx):
    img = np.random.default_rng(0).standard_normal((9, 11))
    np.testing.assert_array_equal(
        desplazar(img, dy, dx, metodo), corrimiento_sin_envoltura(img, dy, dx)
    )


def test_bilineal_reproduce_una_rampa_en_el_interior():
    y, x = np.indices((20, 25), dtype=float)
    salida = desplazar(3.0 * y - 2.0 * x + 1.0, 1.3, -0.6, "bilineal")
    esperado = 3.0 * (y - 1.3) - 2.0 * (x + 0.6) + 1.0
    np.testing.assert_allclose(salida[3:-3, 3:-3], esperado[3:-3, 3:-3])


def test_fuera_del_borde_vale_cero():
    salida = desplazar(np.full((4, 4), 8.0), 0.0, 0.5, "bilineal")
    np.testing.assert_allclose(salida[:, 0], 4.0)
    np.testing.assert_allclose(salida[:, 1:], 8.0)


def test_medio_pixel_conserva_la_suma_pero_no_el_pico():
    img = np.zeros((9, 9))
    img[4, 4] = 1.0
    bilineal = desplazar(img, 0.5, 0.5, "bilineal")
    assert bilineal.sum() == pytest.approx(1.0)
    assert bilineal.max() == pytest.approx(0.25)
    vecino = desplazar(img, 0.5, 0.5, "vecino")
    assert vecino.sum() == 1.0
    assert vecino.max() == 1.0


@pytest.mark.parametrize(("dy", "dx"), CORRIMIENTOS)
def test_recupera_el_desplazamiento_sin_ruido(dy, dx):
    ref = gaussiana((64, 64), 30, 34, pico=10.0)
    imagen = desplazar(ref, dy, dx, "bilineal")
    assert error(estimar_desplazamiento(ref, imagen), (dy, dx)) < TOLERANCIA


@pytest.mark.parametrize(("dy", "dx"), CORRIMIENTOS)
@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_recupera_el_desplazamiento_con_ruido_independiente(dy, dx, semilla):
    rng = np.random.default_rng(semilla)
    cielo = gaussiana((96, 96), 48, 48, pico=40.0) + gaussiana((96, 96), 20, 70, pico=8.0)
    ref = cielo + rng.standard_normal(cielo.shape)
    imagen = desplazar(cielo, dy, dx, "bilineal") + rng.standard_normal(cielo.shape)
    assert error(estimar_desplazamiento(ref, imagen), (dy, dx)) < TOLERANCIA


def ruido_correlacionado(rng, forma, sigma_haz=2.1):
    """Ruido de desviacion 1, correlacionado a la escala del haz."""
    nucleo = kernel_gaussiano(sigma_haz, 13)
    return convolucion(rng.standard_normal(forma), nucleo) / np.sqrt((nucleo**2).sum())


def test_ruido_correlacionado_con_fuente_a_30_sigma():
    rng = np.random.default_rng(30)
    for _ in range(40):
        cy, cx = rng.uniform(30, 66, 2)
        real = rng.uniform(-1.0, 1.0, 2)
        ref = gaussiana((96, 96), cy, cx, sigma=2.12, pico=30.0)
        imagen = gaussiana((96, 96), cy + real[0], cx + real[1], sigma=2.12, pico=30.0)
        ref += ruido_correlacionado(rng, ref.shape)
        imagen += ruido_correlacionado(rng, ref.shape)
        assert error(estimar_desplazamiento(ref, imagen), real) < TOLERANCIA


def test_una_recta_fija_que_cruza_la_fuente():
    y, x = np.indices((128, 128))
    recta = 6.0 * np.exp(-((y - 0.3 * x - 40.8) ** 2) / 2.0)
    rng = np.random.default_rng(5)
    ref = gaussiana((128, 128), 60, 64, pico=60.0) + recta + ruido_correlacionado(rng, y.shape)
    imagen = gaussiana((128, 128), 60.4, 63.5, pico=60.0) + recta
    imagen += ruido_correlacionado(rng, y.shape)
    assert error(estimar_desplazamiento(ref, imagen), (0.4, -0.5)) < TOLERANCIA


@pytest.mark.parametrize(("dy", "dx"), [(0.4, -0.3), (-0.6, 0.45)])
def test_una_recta_fija_no_arrastra_la_estimacion(dy, dx):
    y, x = np.indices((128, 128))
    recta = 6.0 * np.exp(-((y - 0.3 * x - 70) ** 2) / 2.0)
    cielo = gaussiana((128, 128), 60, 64, pico=60.0)
    rng = np.random.default_rng(4)
    ref = cielo + recta + rng.standard_normal(cielo.shape)
    imagen = desplazar(cielo, dy, dx, "bilineal") + recta + rng.standard_normal(cielo.shape)
    assert error(estimar_desplazamiento(ref, imagen), (dy, dx)) < TOLERANCIA


@pytest.mark.parametrize(("dy", "dx"), [(0.35, 0.65), (-2.5, 1.2)])
def test_estructura_extendida(dy, dx):
    y, x = np.indices((96, 96))
    # disco de borde suave
    ref = 10.0 / (1.0 + np.exp((np.hypot(y - 40, x - 52) - 12) / 1.5))
    imagen = desplazar(ref, dy, dx, "bilineal")
    assert error(estimar_desplazamiento(ref, imagen), (dy, dx)) < TOLERANCIA


def test_fuente_cerca_del_borde():
    # a menos de unos 6 px la fuente queda cortada y la estimacion se degrada
    ref = gaussiana((40, 40), 6, 33, pico=20.0)
    imagen = desplazar(ref, 0.4, -0.4, "bilineal")
    assert error(estimar_desplazamiento(ref, imagen), (0.4, -0.4)) < TOLERANCIA


def test_convencion_de_signos():
    ref = gaussiana((48, 48), 20, 24)
    dy, dx = estimar_desplazamiento(ref, desplazar(ref, 3, -2, "vecino"))
    assert dy == pytest.approx(3.0, abs=0.05)
    assert dx == pytest.approx(-2.0, abs=0.05)


@pytest.mark.parametrize(
    ("img", "dy", "metodo"),
    [(np.ones((3, 3)), 1.0, "cubico"), (np.ones((3, 3)), np.nan, "vecino"),
     (np.ones(3), 1.0, "bilineal")],
)
def test_desplazar_invalido(img, dy, metodo):
    with pytest.raises(ValueError):
        desplazar(img, dy, 0.0, metodo)


@pytest.mark.parametrize(
    ("ref", "imagen"),
    [
        (np.ones((8, 8)), np.ones((8, 9))),
        (np.ones((8, 8)), np.ones((8, 8))),
        (np.eye(8), np.full((8, 8), np.nan)),
    ],
)
def test_estimar_invalido(ref, imagen):
    with pytest.raises(ValueError):
        estimar_desplazamiento(ref, imagen)
