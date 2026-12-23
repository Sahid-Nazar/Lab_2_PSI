import numpy as np
import pytest

from psi_lab.lab2.umbral import binarizar, sigma_mad, umbral_otsu


@pytest.fixture
def ruido():
    return np.random.default_rng(0).standard_normal((300, 300))


def varianza_entre_clases(x, t):
    altos = x[x >= t]
    bajos = x[x < t]
    if altos.size == 0 or bajos.size == 0:
        return 0.0
    return altos.size * bajos.size / x.size**2 * (altos.mean() - bajos.mean()) ** 2


def test_sigma_de_ruido_normal_estandar(ruido):
    assert sigma_mad(ruido) == pytest.approx(1.0, abs=0.02)


def test_sigma_sigue_la_escala_y_no_el_nivel(ruido):
    assert sigma_mad(3.0 * ruido + 100.0) == pytest.approx(3.0 * sigma_mad(ruido))


def test_sigma_resiste_fuentes_brillantes(ruido):
    con_fuentes = ruido.copy()
    con_fuentes[:15] += 50.0  # 5 % de los pixeles
    assert sigma_mad(con_fuentes) == pytest.approx(1.0, abs=0.1)
    assert con_fuentes.std() > 10.0


def test_sigma_usa_solo_la_mascara(ruido):
    img = ruido.copy()
    mascara = np.zeros(img.shape, dtype=bool)
    mascara[:, :150] = True
    img[~mascara] *= 40.0
    assert sigma_mad(img, mascara) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize(
    "mascara",
    [np.ones((300, 300), dtype=int), np.ones((2, 2), dtype=bool), np.zeros((300, 300), bool)],
)
def test_sigma_con_mascara_invalida(ruido, mascara):
    with pytest.raises(ValueError):
        sigma_mad(ruido, mascara)


def test_sigma_con_valores_no_finitos():
    with pytest.raises(ValueError):
        sigma_mad(np.array([1.0, np.nan]))


@pytest.mark.parametrize(
    ("bajo", "alto", "columnas"),
    [(0.0, 1.0, 10), (-5.0, -2.0, 2), (10.0, 80.0, 18), (1.0, 1.001, 10)],
)
def test_otsu_separa_dos_mesetas(bajo, alto, columnas):
    img = np.full((20, 20), bajo)
    img[:, columnas:] = alto
    t = umbral_otsu(img)
    assert bajo < t < alto
    assert t == pytest.approx((bajo + alto) / 2)
    np.testing.assert_array_equal(binarizar(img, t), img == alto)


def test_otsu_entre_dos_poblaciones():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0.0, 1.0, 5000), rng.normal(10.0, 1.0, 5000)])
    assert 3.0 < umbral_otsu(x) < 7.0


def test_otsu_maximiza_la_varianza_entre_clases():
    # histograma asimetrico, no bimodal
    x = np.random.default_rng(2).exponential(size=4000)
    mejor = max(varianza_entre_clases(x, t) for t in np.linspace(x.min(), x.max(), 2000))
    assert varianza_entre_clases(x, umbral_otsu(x)) >= 0.999 * mejor


def test_otsu_sigue_escala_y_nivel(ruido):
    paso = np.ptp(ruido) / 256
    assert umbral_otsu(4.0 * ruido - 7.0) == pytest.approx(
        4.0 * umbral_otsu(ruido) - 7.0, abs=4.0 * paso
    )


def test_otsu_de_una_constante():
    assert umbral_otsu(np.full((4, 4), 2.5)) == 2.5


def test_binarizar_incluye_el_umbral():
    salida = binarizar(np.array([[1.0, 2.0, 3.0]]), 2.0)
    assert salida.dtype == bool
    np.testing.assert_array_equal(salida, [[False, True, True]])
