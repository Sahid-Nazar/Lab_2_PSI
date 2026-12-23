"""Gradiente de Sobel, morfologia binaria y componentes conexas."""

import numpy as np

from psi_lab.lab2.filtrado import convolucion

GX = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
GY = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])


def sobel(img):
    """Magnitud y angulo del gradiente de `img`, con borde reflejado.

    El angulo es atan2(Gy, Gx) en radianes: 0 hacia +x y pi/2 hacia +y (abajo).
    Devuelve (magnitud, angulo).
    """
    # las matrices se aplican como correlacion: se convoluciona con ellas invertidas
    gx = convolucion(img, GX[::-1, ::-1])
    gy = convolucion(img, GY[::-1, ::-1])
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def elemento_disco(radio):
    """Disco booleano de los pixeles a distancia euclidiana <= radio del centro."""
    if not (np.isfinite(radio) and radio >= 0):
        raise ValueError("radio debe ser un numero finito no negativo")
    r = int(radio)
    y, x = np.indices((2 * r + 1, 2 * r + 1)) - r
    return np.hypot(y, x) <= radio + 1e-9


def como_binaria(arreglo, nombre):
    x = np.asarray(arreglo)
    if x.ndim != 2 or x.size == 0 or not np.isin(x, (0, 1)).all():
        raise ValueError(f"{nombre} debe ser un arreglo 2D booleano no vacio")
    return x.astype(bool)


def _copias_desplazadas(mascara, ee, relleno, signo):
    """Entrega la mascara leida en (y + signo*dy, x + signo*dx) para cada punto de ee."""
    m = como_binaria(mascara, "mascara")
    e = como_binaria(ee, "ee")
    if e.shape[0] % 2 == 0 or e.shape[1] % 2 == 0 or not e.any():
        raise ValueError("ee debe tener lados impares y al menos un punto")
    cy, cx = e.shape[0] // 2, e.shape[1] // 2
    alto, ancho = m.shape
    extendida = np.pad(m, ((cy, cy), (cx, cx)), constant_values=relleno)
    for i, j in zip(*np.nonzero(e), strict=True):
        y0, x0 = cy + signo * (i - cy), cx + signo * (j - cx)
        yield extendida[y0 : y0 + alto, x0 : x0 + ancho]


def erosion(mascara, ee):
    """True donde `ee`, centrado en el pixel, cabe entero dentro de la mascara.

    Fuera de la imagen se considera True, para que el borde no erosione por si solo.
    """
    return np.logical_and.reduce(list(_copias_desplazadas(mascara, ee, True, 1)))


def dilatacion(mascara, ee):
    """Union de copias de `ee` centradas en cada pixel True de la mascara.

    Fuera de la imagen se considera False.
    """
    return np.logical_or.reduce(list(_copias_desplazadas(mascara, ee, False, -1)))


def apertura(mascara, ee):
    """Erosion y luego dilatacion: quita lo que es mas chico que `ee`."""
    return dilatacion(erosion(mascara, ee), ee)


def cierre(mascara, ee):
    """Dilatacion y luego erosion: rellena huecos y cortes mas chicos que `ee`."""
    return erosion(dilatacion(mascara, ee), ee)


def componentes_conexas(mascara, conectividad=8):
    """Numera las regiones conexas de la mascara.

    conectividad: 4 (lados) u 8 (lados y diagonales). Devuelve (etiquetas, n):
    etiquetas es un arreglo entero con 0 en el fondo y de 1 a n en las regiones.
    """
    if conectividad not in (4, 8):
        raise ValueError("conectividad debe ser 4 u 8")
    # un marco de fondo evita revisar los limites de la imagen
    extendida = np.pad(como_binaria(mascara, "mascara"), 1)
    ancho = extendida.shape[1]
    vecinos = [-ancho, -1, 1, ancho]
    if conectividad == 8:
        vecinos += [-ancho - 1, -ancho + 1, ancho - 1, ancho + 1]

    plana = extendida.ravel()
    etiquetas = np.zeros(plana.size, dtype=np.intp)
    n = 0
    for semilla in np.flatnonzero(plana):
        if etiquetas[semilla]:
            continue
        n += 1
        etiquetas[semilla] = n
        pila = [semilla]
        while pila:
            actual = pila.pop()
            for paso in vecinos:
                vecino = actual + paso
                if plana[vecino] and not etiquetas[vecino]:
                    etiquetas[vecino] = n
                    pila.append(vecino)
    return etiquetas.reshape(extendida.shape)[1:-1, 1:-1], n
