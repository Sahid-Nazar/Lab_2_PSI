"""Catalogo de un campo de radio: fuentes puntuales y emision extendida."""

from dataclasses import dataclass

import numpy as np

from psi_lab.lab2.morfologia import (
    apertura,
    cierre,
    componentes_conexas,
    dilatacion,
    elemento_disco,
)
from psi_lab.lab2.recta import quitar_recta
from psi_lab.lab2.umbral import sigma_mad

# umbral de deteccion en unidades de sigma_mad
UMBRAL_SIGMA = 5.0
# el haz se recorta donde su valor absoluto baja de este nivel
NIVEL_ESTAMPA = 1e-3
# radio de la ventana de ajuste y separacion minima entre fuentes, en FWHM
RADIO_AJUSTE = 0.8
SEPARACION_MINIMA = 0.5
# parte de ruido sin correlacion que supone el ajuste ponderado
REGULARIZACION = 0.3
# vueltas de reajuste de cada fuente con las demas ya restadas
PASADAS_REAJUSTE = 3
# el umbral nunca baja de esta fraccion del pico (para imagenes sin ruido)
PISO_RELATIVO = 1e-3
# fraccion del umbral que una fuente debe alcanzar sin los pixeles dudosos
CONFIRMACION = 0.8
# emision extendida: umbral en sigmas y area minima respecto de una fuente puntual
UMBRAL_EXTENDIDA = 3.0
RAZON_AREA = 2.5
# si sigma es despreciable frente al pico (sin ruido), el umbral es una fraccion del pico
SIGMA_NULO = 1e-6
PISO_SIN_RUIDO = 0.02


@dataclass(frozen=True)
class Haz:
    """Medidas del haz y recorte cuadrado de lado impar centrado en su pico."""

    fwhm: float
    radio_lobulos: float
    amplitud_lobulos: float
    estampa: np.ndarray


def _arreglo_2d(arreglo, nombre):
    x = np.asarray(arreglo, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError(f"{nombre} debe ser un arreglo 2D finito")
    return x


def medir_haz(haz):
    """Mide el haz: FWHM del lobulo principal y lobulo secundario mas alto.

    El FWHM sale de ajustar una gaussiana al logaritmo de los pixeles sobre la
    mitad del pico. Los lobulos se buscan a mas de 1,5 FWHM del centro, donde la
    cola del lobulo principal ya es despreciable.
    """
    h = _arreglo_2d(haz, "haz")
    cy, cx = np.unravel_index(np.argmax(h), h.shape)
    if h[cy, cx] <= 0:
        raise ValueError("el haz no tiene un pico positivo")
    h = h / h[cy, cx]
    y, x = np.indices(h.shape)
    r = np.hypot(y - cy, x - cx)

    etiquetas, _ = componentes_conexas(h >= 0.5)
    nucleo = etiquetas == etiquetas[cy, cx]
    nucleo[cy, cx] = False
    if not nucleo.any():
        raise ValueError("el lobulo principal del haz es de un solo pixel")
    r2 = r[nucleo] ** 2
    varianza = np.sum(r2**2) / (2 * np.sum(r2 * -np.log(h[nucleo])))
    fwhm = float(np.sqrt(8 * np.log(2) * varianza))

    fuera = np.where(r > 1.5 * fwhm, h, 0.0)
    lobulo = np.unravel_index(np.argmax(fuera), h.shape)

    radio = int(np.ceil(max(r[np.abs(h) > NIVEL_ESTAMPA].max(), 2 * fwhm))) + 2
    estampa = np.pad(h, radio)[cy : cy + 2 * radio + 1, cx : cx + 2 * radio + 1]
    return Haz(fwhm, float(r[lobulo]), float(fuera[lobulo]), estampa)


def _desplazar_fase(estampa, fy, fx):
    """Desplaza una fraccion de pixel con una rampa de fase, sin ensanchar el haz."""
    if fy == 0 and fx == 0:
        return estampa
    v = np.fft.fftfreq(estampa.shape[0])[:, None]
    u = np.fft.fftfreq(estampa.shape[1])[None, :]
    rampa = np.exp(-2j * np.pi * (v * fy + u * fx))
    return np.real(np.fft.ifft2(np.fft.fft2(estampa) * rampa))


def _sumar_haz(imagen, estampa, y, x, amplitud):
    """Suma sobre `imagen` (en el lugar) el haz centrado en (y, x), sin envoltura."""
    iy, ix = int(np.rint(y)), int(np.rint(x))
    modelo = amplitud * _desplazar_fase(estampa, y - iy, x - ix)
    radio = estampa.shape[0] // 2
    alto, ancho = imagen.shape
    y0, y1 = max(iy - radio, 0), min(iy + radio + 1, alto)
    x0, x1 = max(ix - radio, 0), min(ix + radio + 1, ancho)
    imagen[y0:y1, x0:x1] += modelo[
        y0 - iy + radio : y1 - iy + radio, x0 - ix + radio : x1 - ix + radio
    ]


def _interpolar(arreglo, y, x):
    """Valor bilineal en (y, x), con las coordenadas recortadas a la imagen."""
    alto, ancho = arreglo.shape
    y, x = np.clip(y, 0, alto - 1), np.clip(x, 0, ancho - 1)
    iy, ix = min(int(y), alto - 2), min(int(x), ancho - 2)
    fy, fx = y - iy, x - ix
    v = arreglo[iy : iy + 2, ix : ix + 2]
    return float(np.array([1 - fy, fy]) @ v @ np.array([1 - fx, fx]))


def inyectar(imagen, haz, haz_primario, y, x, flujo):
    """Devuelve una copia de `imagen` con una fuente puntual agregada.

    (y, x) en pixeles, puede ser fraccionario; flujo es intrinseco, en las
    unidades de la imagen. El haz agregado tiene pico flujo * P(y, x), con P el
    haz primario en esa posicion. No modifica `imagen`.
    """
    salida = _arreglo_2d(imagen, "imagen").copy()
    primario = _arreglo_2d(haz_primario, "haz_primario")
    if primario.shape != salida.shape:
        raise ValueError("haz_primario debe tener la forma de la imagen")
    if not (0 <= y <= salida.shape[0] - 1 and 0 <= x <= salida.shape[1] - 1):
        raise ValueError("(y, x) debe estar dentro de la imagen")
    estampa = medir_haz(haz).estampa
    _sumar_haz(salida, estampa, y, x, flujo * _interpolar(primario, y, x))
    return salida


def _ajustar(residuo, haz, y, x, validos=None):
    """Ajusta posicion subpixel y amplitud del haz cerca de (y, x).

    Gauss-Newton por minimos cuadrados en una ventana circular, ponderados por la
    covarianza del ruido: en una imagen restaurada el ruido tiene la forma del
    lobulo principal. Si se da `validos`, solo usa esos pixeles.
    Devuelve (y, x, amplitud), o None si quedan muy pocos pixeles.
    """
    radio = max(RADIO_AJUSTE * haz.fwhm, 1.5)
    cy, cx = int(np.rint(y)), int(np.rint(x))
    r = int(radio)
    yy, xx = np.mgrid[
        max(cy - r, 0) : min(cy + r + 1, residuo.shape[0]),
        max(cx - r, 0) : min(cx + r + 1, residuo.shape[1]),
    ]
    dentro = np.hypot(yy - cy, xx - cx) <= radio
    if validos is not None:
        dentro &= validos[yy, xx]
    yy, xx = yy[dentro], xx[dentro]
    if yy.size < 4:
        return None
    d2 = (yy[:, None] - yy[None, :]) ** 2 + (xx[:, None] - xx[None, :]) ** 2
    covarianza = np.exp(-2 * np.log(2) * d2 / haz.fwhm**2) + REGULARIZACION * np.eye(yy.size)
    # blanqueo: tras multiplicar por w el ruido queda sin correlacion
    w = np.linalg.inv(np.linalg.cholesky(covarianza))
    datos = w @ residuo[yy, xx]
    medio = haz.estampa.shape[0] // 2

    def modelo(py, px):
        iy, ix = int(np.rint(py)), int(np.rint(px))
        desplazada = _desplazar_fase(haz.estampa, py - iy, px - ix)
        gy, gx = np.gradient(desplazada)
        puntos = (yy - iy + medio, xx - ix + medio)
        return desplazada[puntos], gy[puntos], gx[puntos]

    py, px = float(y), float(x)
    for _ in range(10):
        m, gy, gx = modelo(py, px)
        jacobiano = w @ np.column_stack([m, -gy, -gx])
        coef = np.linalg.lstsq(jacobiano, datos, rcond=None)[0]
        if coef[0] <= 0:
            break
        dy, dx = np.clip(coef[1:] / coef[0], -0.5, 0.5)
        py = float(np.clip(py + dy, max(cy - 1.5, 0), min(cy + 1.5, residuo.shape[0] - 1)))
        px = float(np.clip(px + dx, max(cx - 1.5, 0), min(cx + 1.5, residuo.shape[1] - 1)))
        if max(abs(dy), abs(dx)) < 1e-3:
            break
    m = w @ modelo(py, px)[0]
    return py, px, float(datos @ m / (m @ m))


def _cerca(fuente, otras, distancia):
    return any(np.hypot(fuente[0] - o[0], fuente[1] - o[1]) < distancia for o in otras)


def _reajustar(residuo, haz, fuentes):
    """Vuelve a medir cada fuente con las demas ya restadas. Modifica sus argumentos."""
    for _ in range(PASADAS_REAJUSTE):
        for i, (y, x, amplitud) in enumerate(fuentes):
            _sumar_haz(residuo, haz.estampa, y, x, amplitud)
            y, x, amplitud = _ajustar(residuo, haz, y, x)
            _sumar_haz(residuo, haz.estampa, y, x, -amplitud)
            fuentes[i] = (y, x, amplitud)


def _confirmar(residuo, haz, fuentes, dudosos, minimo):
    """Descarta las fuentes que no se sostienen sin los pixeles dudosos.

    Una fuente real se ve tambien a los lados de la franja; un resto de la recta, no.
    Lejos de la franja la medida no cambia.
    """
    confirmadas = []
    for y, x, amplitud in fuentes:
        _sumar_haz(residuo, haz.estampa, y, x, amplitud)
        lados = _ajustar(residuo, haz, y, x, ~dudosos)
        if lados is not None and lados[2] < minimo:
            continue
        _sumar_haz(residuo, haz.estampa, y, x, -amplitud)
        confirmadas.append((y, x, amplitud))
    return confirmadas


def detectar_compactas(
    imagen, haz, haz_primario, umbral_sigma=UMBRAL_SIGMA, excluir=None, dudosos=None
):
    """Fuentes puntuales de `imagen`, restando el haz completo de cada una.

    Repite: toma el maximo del residuo, ajusta el haz en ese punto y lo resta con
    sus lobulos, hasta que no queda nada sobre umbral_sigma * sigma_mad.
    excluir: mascara booleana de pixeles donde no se buscan fuentes.
    dudosos: mascara booleana de pixeles poco confiables (la franja de la recta);
    una fuente sobre ellos debe verse tambien en los pixeles de alrededor.

    Devuelve un arreglo (N, 3) con columnas y, x, flujo intrinseco (amplitud
    dividida por el haz primario), ordenado por flujo decreciente.
    """
    img = _arreglo_2d(imagen, "imagen")
    primario = _arreglo_2d(haz_primario, "haz_primario")
    if primario.shape != img.shape or primario.min() <= 0:
        raise ValueError("haz_primario debe tener la forma de la imagen y ser positivo")
    vetado = np.zeros(img.shape, bool) if excluir is None else np.array(excluir, dtype=bool)
    if vetado.shape != img.shape:
        raise ValueError("excluir debe tener la forma de la imagen")
    if dudosos is not None and np.shape(dudosos) != img.shape:
        raise ValueError("dudosos debe tener la forma de la imagen")
    medidas = medir_haz(haz)
    separacion = SEPARACION_MINIMA * medidas.fwhm
    umbral = 0.0
    if not vetado.all():
        sigma = sigma_mad(img, ~vetado)
        umbral = max(umbral_sigma * sigma, PISO_RELATIVO * img[~vetado].max())

    residuo = img.copy()
    fuentes = []
    while True:
        libre = np.where(vetado, -np.inf, residuo)
        y, x = np.unravel_index(np.argmax(libre), img.shape)
        if not libre[y, x] > umbral:
            break
        # cada pixel es candidato una sola vez, asi el ciclo siempre termina
        vetado[y, x] = True
        fuente = _ajustar(residuo, medidas, y, x)
        if fuente[2] < umbral or _cerca(fuente, fuentes, separacion):
            continue
        _sumar_haz(residuo, medidas.estampa, fuente[0], fuente[1], -fuente[2])
        fuentes.append(fuente)

    _reajustar(residuo, medidas, fuentes)
    if dudosos is not None:
        dudosos = np.asarray(dudosos, dtype=bool)
        confirmadas = _confirmar(residuo, medidas, fuentes, dudosos, CONFIRMACION * umbral)
        if len(confirmadas) < len(fuentes):
            fuentes = confirmadas
            _reajustar(residuo, medidas, fuentes)

    finales = []
    for fuente in sorted(fuentes, key=lambda f: -f[2]):
        if fuente[2] >= umbral and not _cerca(fuente, finales, separacion):
            finales.append(fuente)
    filas = [(y, x, a / _interpolar(primario, y, x)) for y, x, a in finales]
    filas.sort(key=lambda f: -f[2])
    return np.array(filas, dtype=np.float64).reshape(-1, 3)


def _area_puntual(estampa, pico, umbral):
    """Pixeles sobre el umbral, unidos al centro, de una fuente puntual de ese pico."""
    etiquetas, _ = componentes_conexas(pico * estampa > umbral)
    centro = estampa.shape[0] // 2
    etiqueta = etiquetas[centro, centro]
    return np.count_nonzero(etiquetas == etiqueta) if etiqueta else 0


def medir_regiones(imagen, medidas, sigma):
    """Regiones que pueden ser emision extendida y su tamano.

    medidas: salida de medir_haz; sigma: ruido de la imagen. Toma las regiones
    sobre UMBRAL_EXTENDIDA * sigma que sobreviven a una apertura del tamano del
    haz. Devuelve una lista de (region, area, area_puntual): region es booleana y
    area_puntual, los pixeles que ocuparia el haz con el mismo pico (como minimo
    su lobulo principal).
    """
    img = _arreglo_2d(imagen, "imagen")
    pico = img.max()
    umbral = UMBRAL_EXTENDIDA * sigma if sigma > SIGMA_NULO * pico else PISO_SIN_RUIDO * pico
    if not umbral > 0:
        return []
    ee = elemento_disco(max(1, round(medidas.fwhm / 2)))
    etiquetas, n = componentes_conexas(apertura(img > umbral, ee))
    area_minima = np.pi * (medidas.fwhm / 2) ** 2
    regiones = []
    for k in range(1, n + 1):
        region = etiquetas == k
        puntual = _area_puntual(medidas.estampa, img[region].max(), umbral)
        regiones.append((region, int(region.sum()), float(max(puntual, area_minima))))
    return regiones


def mascara_extendida(imagen, medidas, sigma):
    """Mascara booleana de la emision que no cabe en el haz.

    Deja las regiones de medir_regiones que ocupan mas de RAZON_AREA veces lo que
    ocuparia el haz con el mismo pico.
    """
    img = _arreglo_2d(imagen, "imagen")
    mascara = np.zeros(img.shape, bool)
    for region, area, puntual in medir_regiones(img, medidas, sigma):
        if area > RAZON_AREA * puntual:
            mascara |= region
    return cierre(mascara, elemento_disco(max(1, round(medidas.fwhm / 2))))


def catalogo(imagen, haz, haz_primario, umbral_sigma=UMBRAL_SIGMA):
    """Fuentes puntuales y emision extendida de un campo.

    Pasos: medir el haz y el ruido, restar el artefacto lineal, separar la emision
    extendida y detectar las fuentes puntuales fuera de ella.
    umbral_sigma: deteccion de las puntuales, en unidades de sigma_mad.

    Devuelve (compactas, mascara): compactas es un arreglo (N, 3) con columnas
    y, x, flujo intrinseco, de mayor a menor flujo; mascara es booleana, con la
    forma de la imagen, True en la emision extendida.
    """
    img = _arreglo_2d(imagen, "imagen")
    medidas = medir_haz(haz)
    fwhm = medidas.fwhm
    sin_recta, franja, _ = quitar_recta(img, fwhm, sigma_mad(img))
    mascara = mascara_extendida(sin_recta, medidas, sigma_mad(sin_recta))
    # margen para no detectar fuentes en el borde de la emision extendida
    excluir = dilatacion(mascara, elemento_disco(max(1, round(fwhm / 2))))
    compactas = detectar_compactas(
        sin_recta, haz, haz_primario, umbral_sigma, excluir=excluir, dudosos=franja
    )
    return compactas, mascara
