import numpy as np
import pytest

from psi_lab.lab2.morfologia import (
    apertura,
    cierre,
    componentes_conexas,
    dilatacion,
    elemento_disco,
    erosion,
    sobel,
)

# elemento asimetrico: distingue la dilatacion de su reflejo
ELE = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
ELEMENTOS = [elemento_disco(1), elemento_disco(2), ELE, np.ones((1, 3), dtype=bool)]


@pytest.fixture
def mascara():
    return np.random.default_rng(0).random((25, 30)) < 0.55


def disco(forma, cy, cx, radio):
    y, x = np.indices(forma)
    return np.hypot(y - cy, x - cx) <= radio


def morfologia_por_definicion(m, ee, operacion):
    cy, cx = ee.shape[0] // 2, ee.shape[1] // 2
    puntos = [(i - cy, j - cx) for i, j in zip(*np.nonzero(ee), strict=True)]
    alto, ancho = m.shape
    salida = np.zeros(m.shape, dtype=bool)
    for y in range(alto):
        for x in range(ancho):
            if operacion == "erosion":
                salida[y, x] = all(
                    not (0 <= y + dy < alto and 0 <= x + dx < ancho) or m[y + dy, x + dx]
                    for dy, dx in puntos
                )
            else:
                salida[y, x] = any(
                    0 <= y - dy < alto and 0 <= x - dx < ancho and m[y - dy, x - dx]
                    for dy, dx in puntos
                )
    return salida


# --- Sobel ---


def test_escalon_vertical():
    img = np.zeros((10, 10))
    img[:, 5:] = 1.0
    magnitud, angulo = sobel(img)
    # solo hay gradiente horizontal y apunta hacia +x
    assert magnitud[:, 4:6].min() == pytest.approx(4.0)
    np.testing.assert_allclose(angulo[:, 4:6], 0.0, atol=1e-12)
    np.testing.assert_allclose(magnitud[:, :3], 0.0)


def test_escalon_horizontal_apunta_hacia_abajo():
    img = np.zeros((10, 10))
    img[5:] = 1.0
    _, angulo = sobel(img)
    np.testing.assert_allclose(angulo[4:6], np.pi / 2)


@pytest.mark.parametrize(("a", "b"), [(2.0, 0.0), (1.0, 1.0), (-0.5, 2.0), (3.0, -4.0)])
def test_rampa(a, b):
    y, x = np.indices((12, 14), dtype=float)
    magnitud, angulo = sobel(a * x + b * y + 7.0)
    np.testing.assert_allclose(magnitud[1:-1, 1:-1], 8.0 * np.hypot(a, b))
    np.testing.assert_allclose(angulo[1:-1, 1:-1], np.arctan2(b, a))


def test_imagen_constante_no_tiene_bordes():
    magnitud, _ = sobel(np.full((6, 7), 3.0))
    np.testing.assert_array_equal(magnitud, np.zeros((6, 7)))


# --- elemento estructurante ---


def test_disco_pequeno():
    np.testing.assert_array_equal(elemento_disco(0), [[True]])
    np.testing.assert_array_equal(elemento_disco(1), [[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    assert elemento_disco(1.5).all()


@pytest.mark.parametrize("radio", [2, 2.5, 5, np.sqrt(13), 7.9])
def test_disco_cumple_la_distancia(radio):
    ee = elemento_disco(radio)
    r = int(radio)
    assert ee.shape == (2 * r + 1, 2 * r + 1)
    for i in range(ee.shape[0]):
        for j in range(ee.shape[1]):
            assert ee[i, j] == (np.hypot(i - r, j - r) <= radio + 1e-9)


@pytest.mark.parametrize("radio", [-1.0, np.nan, np.inf])
def test_disco_invalido(radio):
    with pytest.raises(ValueError):
        elemento_disco(radio)


# --- morfologia ---


@pytest.mark.parametrize("ee", ELEMENTOS)
def test_coincide_con_la_definicion(mascara, ee):
    np.testing.assert_array_equal(
        erosion(mascara, ee), morfologia_por_definicion(mascara, ee, "erosion")
    )
    np.testing.assert_array_equal(
        dilatacion(mascara, ee), morfologia_por_definicion(mascara, ee, "dilatacion")
    )


@pytest.mark.parametrize("ee", ELEMENTOS)
def test_apertura_contenida_y_cierre_que_contiene(mascara, ee):
    abierta = apertura(mascara, ee)
    cerrada = cierre(mascara, ee)
    assert not np.any(abierta & ~mascara)
    assert not np.any(mascara & ~cerrada)
    np.testing.assert_array_equal(apertura(abierta, ee), abierta)
    np.testing.assert_array_equal(cierre(cerrada, ee), cerrada)


@pytest.mark.parametrize("ee", ELEMENTOS)
def test_dualidad(mascara, ee):
    reflejado = ee[::-1, ::-1]
    np.testing.assert_array_equal(erosion(mascara, ee), ~dilatacion(~mascara, reflejado))


def test_erosionar_un_disco_lo_achica_sin_moverlo():
    grande = disco((41, 41), 18, 23, 10)
    chico = erosion(grande, elemento_disco(2))
    assert 0 < chico.sum() < grande.sum()
    assert not np.any(chico & ~grande)
    np.testing.assert_allclose(np.argwhere(chico).mean(axis=0), [18, 23])


def test_apertura_quita_lo_delgado_y_conserva_lo_ancho():
    img = disco((60, 60), 40, 40, 10)
    ancho = img.copy()
    img[10, :] = True
    img[3, 3] = True
    img |= disco((60, 60), 25, 10, 2)
    salida = apertura(img, elemento_disco(4))
    assert not salida[10].any()
    assert not salida[25, 10]
    assert (salida & ancho).sum() >= 0.95 * ancho.sum()


def test_el_borde_de_la_imagen_no_erosiona():
    llena = np.ones((8, 9), dtype=bool)
    np.testing.assert_array_equal(erosion(llena, elemento_disco(3)), llena)
    assert not dilatacion(~llena, elemento_disco(3)).any()


def test_acepta_ceros_y_unos():
    m = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    salida = erosion(m, np.ones((1, 1)))
    assert salida.dtype == bool
    np.testing.assert_array_equal(salida, m.astype(bool))


@pytest.mark.parametrize(
    ("m", "ee"),
    [
        (np.ones((4, 4), bool), np.ones((2, 2), bool)),
        (np.ones((4, 4), bool), np.zeros((3, 3), bool)),
        (np.full((4, 4), 0.5), np.ones((3, 3), bool)),
        (np.ones(4, bool), np.ones((3, 3), bool)),
    ],
)
def test_morfologia_invalida(m, ee):
    for operacion in (erosion, dilatacion, apertura, cierre):
        with pytest.raises(ValueError):
            operacion(m, ee)


# --- componentes conexas ---


def regiones_por_propagacion(m):
    """Referencia: propaga el maximo entre vecinos hasta que no cambie."""
    etiquetas = np.where(m, np.arange(1, m.size + 1).reshape(m.shape), 0)
    while True:
        ext = np.pad(etiquetas, 1)
        vecinos = [ext[i : i + m.shape[0], j : j + m.shape[1]] for i in range(3) for j in range(3)]
        nuevas = np.where(m, np.max(vecinos, axis=0), 0)
        if np.array_equal(nuevas, etiquetas):
            return etiquetas
        etiquetas = nuevas


def test_componentes_coinciden_con_la_propagacion(mascara):
    etiquetas, n = componentes_conexas(mascara)
    referencia = regiones_por_propagacion(mascara)
    assert n == np.unique(referencia[mascara]).size
    np.testing.assert_array_equal(etiquetas > 0, mascara)
    # cada etiqueta corresponde a una sola region de referencia
    pares = set(zip(etiquetas[mascara], referencia[mascara], strict=True))
    assert len(pares) == n


def test_componentes_separa_objetos():
    m = disco((30, 30), 7, 7, 4) | disco((30, 30), 20, 20, 5)
    etiquetas, n = componentes_conexas(m)
    assert n == 2
    assert etiquetas[7, 7] == 1
    assert etiquetas[20, 20] == 2
    assert etiquetas[0, 0] == 0


def test_conectividad_diagonal():
    m = np.eye(5, dtype=bool)
    assert componentes_conexas(m, 8)[1] == 1
    assert componentes_conexas(m, 4)[1] == 5


def test_componentes_de_una_mascara_vacia_o_llena():
    assert componentes_conexas(np.zeros((4, 4), bool))[1] == 0
    etiquetas, n = componentes_conexas(np.ones((4, 4), bool))
    assert n == 1
    assert (etiquetas == 1).all()


def test_conectividad_invalida():
    with pytest.raises(ValueError):
        componentes_conexas(np.ones((2, 2), bool), 6)
