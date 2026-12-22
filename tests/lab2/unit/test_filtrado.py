import numpy as np
import pytest

from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano, kernel_promedio, mediana


@pytest.fixture
def imagen():
    return np.random.default_rng(0).standard_normal((17, 23))


def impulso(forma, dy=0, dx=0):
    nucleo = np.zeros(forma)
    nucleo[forma[0] // 2 + dy, forma[1] // 2 + dx] = 1.0
    return nucleo


def gaussiana(lado, sigma, pico=1.0):
    y, x = np.indices((lado, lado)) - lado // 2
    return pico * np.exp(-(x**2 + y**2) / (2.0 * sigma**2))


def convolucion_por_definicion(img, k):
    cy, cx = k.shape[0] // 2, k.shape[1] // 2
    ext = np.pad(img, ((cy, cy), (cx, cx)), mode="reflect")
    salida = np.zeros(img.shape)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            for i in range(k.shape[0]):
                for j in range(k.shape[1]):
                    salida[y, x] += k[i, j] * ext[y + 2 * cy - i, x + 2 * cx - j]
    return salida


def test_impulso_central_no_cambia_la_imagen(imagen):
    np.testing.assert_array_equal(convolucion(imagen, impulso((5, 5))), imagen)


@pytest.mark.parametrize(("k", "l"), [(1, 0), (0, -2), (2, 3), (-3, -1)])
def test_impulso_desplazado_desplaza_la_imagen(imagen, k, l):
    salida = convolucion(imagen, impulso((7, 7), k, l))
    ext = np.pad(imagen, 3, mode="reflect")
    alto, ancho = imagen.shape
    np.testing.assert_array_equal(salida, ext[3 - k : 3 - k + alto, 3 - l : 3 - l + ancho])


def test_es_convolucion_y_no_correlacion():
    # la respuesta a un impulso es el nucleo sin invertir
    nucleo = np.arange(9.0).reshape(3, 3)
    salida = convolucion(impulso((9, 9)), nucleo)
    np.testing.assert_array_equal(salida[3:6, 3:6], nucleo)


def test_coincide_con_la_definicion(imagen):
    nucleo = np.random.default_rng(1).standard_normal((3, 5))
    np.testing.assert_allclose(
        convolucion(imagen, nucleo), convolucion_por_definicion(imagen, nucleo), atol=1e-12
    )


def test_es_lineal(imagen):
    otra = np.random.default_rng(2).standard_normal(imagen.shape)
    nucleo = kernel_gaussiano(1.3, 7)
    np.testing.assert_allclose(
        convolucion(2.0 * imagen - 3.0 * otra, nucleo),
        2.0 * convolucion(imagen, nucleo) - 3.0 * convolucion(otra, nucleo),
        atol=1e-12,
    )


def test_nucleo_mas_grande_que_la_imagen():
    salida = convolucion(np.full((3, 3), 4.0), kernel_promedio(9))
    np.testing.assert_allclose(salida, 4.0)


def test_gaussiana_con_gaussiana():
    # las varianzas se suman y el pico baja en sigma^2 / (sigma^2 + sigma_k^2)
    img = gaussiana(65, sigma=3.0, pico=10.0)
    salida = convolucion(img, kernel_gaussiano(2.0, 21))
    assert salida[32, 32] == pytest.approx(10.0 * 9.0 / 13.0, rel=1e-3)
    assert salida.sum() == pytest.approx(img.sum(), rel=1e-6)


@pytest.mark.parametrize("nucleo", [kernel_gaussiano(0.8, 3), kernel_gaussiano(2.0, 9),
                                    kernel_promedio(1), kernel_promedio(7)])
def test_nucleos_suman_uno_y_son_simetricos(nucleo):
    assert nucleo.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(nucleo, nucleo.T)
    np.testing.assert_allclose(nucleo, nucleo[::-1, ::-1])
    assert nucleo[nucleo.shape[0] // 2, nucleo.shape[1] // 2] == pytest.approx(nucleo.max())


def test_nucleo_gaussiano_sigue_la_gaussiana():
    nucleo = kernel_gaussiano(1.5, 9)
    assert nucleo.shape == (9, 9)
    assert nucleo[4, 6] / nucleo[4, 4] == pytest.approx(np.exp(-(2**2) / (2 * 1.5**2)))


def test_mediana_coincide_con_la_definicion(imagen):
    ext = np.pad(imagen, 2, mode="reflect")
    esperado = [[np.median(ext[y : y + 5, x : x + 5]) for x in range(imagen.shape[1])]
                for y in range(imagen.shape[0])]
    np.testing.assert_array_equal(mediana(imagen, 5), np.array(esperado))


def test_mediana_de_lado_uno_es_la_identidad(imagen):
    np.testing.assert_array_equal(mediana(imagen, 1), imagen)


def test_mediana_elimina_un_pixel_aislado():
    img = impulso((11, 11))
    np.testing.assert_array_equal(mediana(img, 3), np.zeros((11, 11)))


def test_mediana_conserva_un_escalon():
    img = np.zeros((10, 12))
    img[:, 6:] = 5.0
    np.testing.assert_array_equal(mediana(img, 5), img)


@pytest.mark.parametrize("n", [0, -1, 4, 3.0])
def test_tamano_invalido(imagen, n):
    for llamada in (lambda: kernel_promedio(n), lambda: kernel_gaussiano(1.0, n),
                    lambda: mediana(imagen, n)):
        with pytest.raises(ValueError):
            llamada()


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan])
def test_sigma_invalido(sigma):
    with pytest.raises(ValueError):
        kernel_gaussiano(sigma, 5)


@pytest.mark.parametrize(
    ("img", "nucleo"),
    [
        (np.ones((4, 4)), np.ones((2, 3))),
        (np.ones((4, 4)), np.ones(3)),
        (np.ones(4), np.ones((3, 3))),
        (np.empty((0, 4)), np.ones((3, 3))),
    ],
)
def test_convolucion_invalida(img, nucleo):
    with pytest.raises(ValueError):
        convolucion(img, nucleo)
