"""Desplazamiento subpixel y estimacion del corrimiento entre dos imagenes."""

import numpy as np

from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano
from psi_lab.lab2.umbral import sigma_mad

METODOS = ("vecino", "bilineal")
MAX_PASOS = 10
# antes de la medicion fina se suaviza (contra ruido pixel a pixel) y se aplica el
# laplaciano cambiado de signo (contra ruido suave y fondo)
SIGMA_SUAVIZADO = 1.0
REALCE = np.array([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])
# umbral de la correlacion gruesa, en sigmas
CORTE_GRUESO = 3.0
# la medicion fina usa los pixeles sobre esta fraccion del maximo
FRACCION_PLANTILLA = 0.4


def _imagen_2d(img):
    x = np.asarray(img, dtype=np.float64)
    if x.ndim != 2 or x.size == 0:
        raise ValueError("la imagen debe ser un arreglo 2D no vacio")
    return x


def _tomar(x, indices, eje):
    """x[indices] a lo largo de `eje`, con 0 fuera de la imagen."""
    largo = x.shape[eje]
    dentro = (indices >= 0) & (indices < largo)
    valores = np.take(x, np.clip(indices, 0, largo - 1), axis=eje)
    forma = (-1, 1) if eje == 0 else (1, -1)
    return np.where(dentro.reshape(forma), valores, 0.0)


def _desplazar_eje(x, d, eje, metodo):
    # posicion de la entrada que ve cada pixel de salida
    origen = np.arange(x.shape[eje]) - d
    if metodo == "vecino":
        return _tomar(x, np.floor(origen + 0.5).astype(np.intp), eje)
    base = np.floor(origen).astype(np.intp)
    fraccion = (origen - base).reshape((-1, 1) if eje == 0 else (1, -1))
    return (1 - fraccion) * _tomar(x, base, eje) + fraccion * _tomar(x, base + 1, eje)


def desplazar(img, dy, dx, metodo):
    """Mueve el contenido de `img` en +(dy, dx) pixeles.

    La salida en (y, x) muestra la entrada en (y - dy, x - dx). metodo: 'vecino'
    o 'bilineal'. Fuera de la imagen el valor es 0. Devuelve float64.
    """
    if metodo not in METODOS:
        raise ValueError(f"metodo desconocido: {metodo!r}; opciones: {', '.join(METODOS)}")
    if not (np.isfinite(dy) and np.isfinite(dx)):
        raise ValueError("dy y dx deben ser finitos")
    x = _imagen_2d(img)
    # la interpolacion bilineal es separable: primero filas y luego columnas
    return _desplazar_eje(_desplazar_eje(x, dy, 0, metodo), dx, 1, metodo)


def _resaltar(x):
    """Filtro pasa banda: gaussiano seguido del laplaciano."""
    lado = 2 * int(np.ceil(3 * SIGMA_SUAVIZADO)) + 1
    return convolucion(convolucion(x, kernel_gaussiano(SIGMA_SUAVIZADO, lado)), REALCE)


def _corrimiento_entero(ref, img):
    """Corrimiento entero que maximiza la correlacion cruzada de toda la imagen."""
    # relleno con ceros al doble para que la correlacion no sea circular
    forma = (2 * ref.shape[0], 2 * ref.shape[1])
    cruzada = np.fft.irfft2(np.conj(np.fft.rfft2(ref, forma)) * np.fft.rfft2(img, forma), forma)
    pico = np.unravel_index(np.argmax(cruzada), forma)
    # la segunda mitad de cada eje corresponde a corrimientos negativos
    return [int(p) if p < n // 2 else int(p) - n for p, n in zip(pico, forma, strict=True)]


def _radio_a_media_altura(x, fila, col):
    """Alcance, en pixeles, de la estructura que rodea al maximo."""
    mitad = x[fila, col] / 2
    rayos = (x[fila, col:], x[fila, col::-1], x[fila:, col], x[fila::-1, col])
    return max(int(np.argmax(r < mitad)) if (r < mitad).any() else r.size for r in rayos)


def _vertice(antes, centro, despues):
    """Posicion del maximo de la parabola que pasa por tres puntos equiespaciados."""
    curvatura = antes - 2 * centro + despues
    if curvatura >= 0:
        return 0.0
    return float(np.clip(0.5 * (antes - despues) / curvatura, -0.5, 0.5))


def estimar_desplazamiento(referencia, imagen):
    """(dy, dx) tal que `imagen` es `referencia` desplazada en +(dy, dx).

    Misma convencion que `desplazar`, con precision subpixel. Supone que hay una
    estructura brillante que no este cortada por el borde: la medicion fina se hace
    en una ventana a su alrededor, sobre las imagenes filtradas en pasa banda.
    """
    ref = _imagen_2d(referencia)
    img = _imagen_2d(imagen)
    if ref.shape != img.shape:
        raise ValueError("las dos imagenes deben tener la misma forma")
    if not (np.isfinite(ref).all() and np.isfinite(img).all()):
        raise ValueError("las imagenes deben tener solo valores finitos")
    # se quita el fondo para que la correlacion dependa de las estructuras
    ref = ref - np.median(ref)
    img = img - np.median(img)
    if ref.max() <= 0 or not img.any():
        raise ValueError("no hay estructura con la que medir el desplazamiento")

    # solo lo que sobresale del ruido entra en la busqueda entera
    senal_ref = np.where(ref > CORTE_GRUESO * sigma_mad(ref), ref, 0.0)
    senal_img = np.where(img > CORTE_GRUESO * sigma_mad(img), img, 0.0)
    dy, dx = _corrimiento_entero(senal_ref, senal_img)

    # plantilla: ventana de la referencia centrada en su maximo
    fila, col = np.unravel_index(np.argmax(ref), ref.shape)
    medio = max(8, 4 * _radio_a_media_altura(ref, fila, col))
    lado = 2 * medio + 1
    margen = medio + max(ref.shape) + MAX_PASOS + 1
    zona = np.pad(ref > FRACCION_PLANTILLA * ref.max(), margen)
    ref_ext = np.pad(_resaltar(ref), margen)
    img_ext = np.pad(_resaltar(img), margen)
    y0, x0 = fila + margen - medio, col + margen - medio
    recorte = (slice(y0, y0 + lado), slice(x0, x0 + lado))
    plantilla = ref_ext[recorte] * zona[recorte]

    def correlacion(cy, cx):
        return np.sum(plantilla * img_ext[y0 + cy : y0 + cy + lado, x0 + cx : x0 + cx + lado])

    # sube hasta que el maximo quede en el centro de una vecindad de 3 x 3
    for _ in range(MAX_PASOS):
        vecindad = np.array([[correlacion(dy + i, dx + j) for j in (-1, 0, 1)] for i in (-1, 0, 1)])
        i, j = np.unravel_index(np.argmax(vecindad), vecindad.shape)
        if vecindad[i, j] <= vecindad[1, 1]:
            break
        dy, dx = dy + int(i) - 1, dx + int(j) - 1

    # ajuste subpixel con una parabola en cada eje
    return (
        dy + _vertice(*vecindad[:, 1]),
        dx + _vertice(*vecindad[1, :]),
    )
