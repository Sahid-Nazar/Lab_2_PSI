"""Evaluacion del catalogo: emparejamiento, IoU y curva de inyeccion."""

import numpy as np

from psi_lab.lab2.catalogo import UMBRAL_SIGMA, catalogo, inyectar, medir_haz
from psi_lab.lab2.morfologia import dilatacion, elemento_disco
from psi_lab.lab2.recta import quitar_recta
from psi_lab.lab2.umbral import sigma_mad

# criterios de aceptacion del enunciado: pixeles y error relativo de flujo
DISTANCIA_MAXIMA = 1.0
ERROR_FLUJO_MAXIMO = 0.25
# separacion, en FWHM, a las fuentes del campo y entre las inyectadas
LEJOS_DE_DETECTADAS = 2.0
ENTRE_INYECTADAS = 4.0


def iou(mascara, verdad):
    """Indice de Jaccard entre dos mascaras booleanas; 1 si ambas estan vacias."""
    mascara = np.asarray(mascara, dtype=bool)
    verdad = np.asarray(verdad, dtype=bool)
    if mascara.shape != verdad.shape:
        raise ValueError("las dos mascaras deben tener la misma forma")
    union = np.count_nonzero(mascara | verdad)
    return np.count_nonzero(mascara & verdad) / union if union else 1.0


def emparejar(compactas, fuentes, distancia=DISTANCIA_MAXIMA):
    """Empareja uno a uno las filas del catalogo con las fuentes verdaderas.

    compactas y fuentes: filas (y, x, ...). Devuelve pares (indice_fuente,
    indice_fila), partiendo por el mas cercano; ninguno se repite.
    """
    candidatos = sorted(
        (float(np.hypot(c[0] - f[0], c[1] - f[1])), i, j)
        for i, f in enumerate(fuentes)
        for j, c in enumerate(compactas)
    )
    pares, usadas_f, usadas_c = [], set(), set()
    for d, i, j in candidatos:
        if d <= distancia and i not in usadas_f and j not in usadas_c:
            pares.append((i, j))
            usadas_f.add(i)
            usadas_c.add(j)
    return pares


def _zona_libre(shape, compactas, ocupado, fwhm):
    """Pixeles donde se puede inyectar: lejos de fuentes, emision, recta y bordes."""
    libre = ~dilatacion(ocupado, elemento_disco(max(1, round(fwhm))))
    y, x = np.indices(shape)
    for fy, fx, _ in compactas:
        libre &= np.hypot(y - fy, x - fx) > LEJOS_DE_DETECTADAS * fwhm
    margen = max(1, round(fwhm))
    libre[:margen] = libre[-margen:] = False
    libre[:, :margen] = libre[:, -margen:] = False
    return libre


def _posiciones(libre, n, separacion, rng):
    """n posiciones fraccionarias al azar dentro de `libre`, separadas entre si."""
    candidatos = np.argwhere(libre)
    puntos = []
    for pixel in candidatos[rng.permutation(len(candidatos))]:
        punto = pixel + rng.uniform(-0.5, 0.5, 2)
        if all(np.hypot(*(punto - q)) >= separacion for q in puntos):
            puntos.append(punto)
        if len(puntos) == n:
            return puntos
    raise ValueError("no hay zonas vacias suficientes para inyectar")


def curva_inyeccion(
    imagen,
    haz,
    haz_primario,
    picos,
    n=100,
    por_imagen=5,
    semilla=0,
    umbral_sigma=UMBRAL_SIGMA,
):
    """Fraccion de fuentes inyectadas que recupera catalogo, segun su brillo.

    picos: brillos observados S * P en unidades de sigma. Las fuentes se ponen en
    zonas vacias, por_imagen a la vez, hasta completar n por cada brillo; todos
    los brillos usan las mismas posiciones.

    Devuelve un diccionario por brillo: pico_sigma; detectadas, fraccion con una
    fila a no mas de 1 px; flujo_ok, fraccion que ademas tiene el flujo dentro del
    25 %; falsas, filas por imagen que no son ni inyectadas ni del campo original.
    """
    img = np.asarray(imagen, dtype=np.float64)
    medidas = medir_haz(haz)
    fwhm = medidas.fwhm
    sin_recta, franja, _ = quitar_recta(img, fwhm, sigma_mad(img))
    sigma = sigma_mad(sin_recta)
    originales, mascara = catalogo(img, haz, haz_primario, umbral_sigma)
    libre = _zona_libre(img.shape, originales, mascara | franja, fwhm)

    rng = np.random.default_rng(semilla)
    tandas = [
        _posiciones(libre, por_imagen, ENTRE_INYECTADAS * fwhm, rng)
        for _ in range(int(np.ceil(n / por_imagen)))
    ]
    filas = []
    for pico in picos:
        detectadas = flujo_ok = falsas = 0
        for posiciones in tandas:
            pixeles = np.rint(posiciones).astype(int)
            fuentes = [
                (y, x, pico * sigma / haz_primario[fila, col])
                for (y, x), (fila, col) in zip(posiciones, pixeles, strict=True)
            ]
            con_fuentes = img
            for y, x, flujo in fuentes:
                con_fuentes = inyectar(con_fuentes, haz, haz_primario, y, x, flujo)
            compactas, _ = catalogo(con_fuentes, haz, haz_primario, umbral_sigma)
            pares = emparejar(compactas, fuentes)
            detectadas += len(pares)
            flujo_ok += sum(
                abs(compactas[j, 2] / fuentes[i][2] - 1) <= ERROR_FLUJO_MAXIMO for i, j in pares
            )
            nuevas = {j for _, j in pares}
            viejas = {j for _, j in emparejar(compactas, originales, fwhm / 2)}
            falsas += len(compactas) - len(nuevas | viejas)
        total = len(tandas) * por_imagen
        filas.append(
            {
                "pico_sigma": float(pico),
                "detectadas": detectadas / total,
                "flujo_ok": flujo_ok / total,
                "falsas": falsas / len(tandas),
            }
        )
    return filas


def ruido_correlacionado(forma, fwhm, sigma, rng):
    """Ruido blanco suavizado por una gaussiana de ancho fwhm, con desviacion sigma."""
    fy = np.fft.fftfreq(forma[0])[:, None]
    fx = np.fft.fftfreq(forma[1])[None, :]
    ancho = fwhm / (2 * np.sqrt(2 * np.log(2)))
    filtro = np.exp(-2 * np.pi**2 * ancho**2 * (fy**2 + fx**2))
    ruido = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(forma)) * filtro))
    return sigma * ruido / np.sqrt(np.mean(filtro**2))


def filas_en_ruido(haz, haz_primario, umbral_sigma=UMBRAL_SIGMA, n=50, semilla=0):
    """Filas que entrega catalogo, en promedio, sobre imagenes de puro ruido."""
    fwhm = medir_haz(haz).fwhm
    forma = np.shape(haz_primario)
    rng = np.random.default_rng(semilla)
    total = 0
    for _ in range(n):
        ruido = ruido_correlacionado(forma, fwhm, 1.0, rng)
        total += len(catalogo(ruido, haz, haz_primario, umbral_sigma)[0])
    return total / n
