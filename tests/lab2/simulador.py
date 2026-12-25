"""Campos de radio sinteticos con parametros elegidos al azar.

Sigue el modelo del enunciado y no usa el codigo del paquete: cada fuente se
evalua con su formula, tambien en posiciones fraccionarias.
"""

import numpy as np

FWHM_POR_SIGMA = np.sqrt(8 * np.log(2))


class Campo:
    """Haz con cuatro lobulos, haz primario gaussiano y ruido con la forma del haz."""

    def __init__(self, semilla, lado=128, sigma_ruido=1.0):
        self.rng = np.random.default_rng(semilla)
        self.lado = lado
        self.sigma_ruido = sigma_ruido
        self.fwhm = self.rng.uniform(4.0, 6.5)
        self.radio_lobulos = self.rng.uniform(2.4, 3.2) * self.fwhm
        self.amplitud_lobulos = self.rng.uniform(0.05, 0.15)
        self.angulo = self.rng.uniform(0, np.pi / 2)
        self.sigma_primario = self.rng.uniform(0.3, 0.6) * lado

        centro = lado // 2
        self.haz = self.patron(centro, centro)
        y, x = np.indices((lado, lado))
        r2 = (y - centro) ** 2 + (x - centro) ** 2
        self.haz_primario = np.exp(-r2 / (2 * self.sigma_primario**2))

    def patron(self, cy, cx):
        """Haz de pico 1 centrado en (cy, cx)."""
        y, x = np.indices((self.lado, self.lado))
        sigma = self.fwhm / FWHM_POR_SIGMA

        def gauss(dy, dx):
            return np.exp(-((y - cy - dy) ** 2 + (x - cx - dx) ** 2) / (2 * sigma**2))

        salida = gauss(0, 0)
        for k in range(4):
            a = self.angulo + k * np.pi / 2
            dy, dx = self.radio_lobulos * np.sin(a), self.radio_lobulos * np.cos(a)
            salida = salida + self.amplitud_lobulos * gauss(dy, dx)
        return salida

    def primario(self, y, x):
        centro = self.lado // 2
        return np.exp(-((y - centro) ** 2 + (x - centro) ** 2) / (2 * self.sigma_primario**2))

    def _filtrar(self, arreglo):
        """Convoluciona con el lobulo principal, normalizado a suma 1."""
        sigma = self.fwhm / FWHM_POR_SIGMA
        fy = np.fft.fftfreq(self.lado)[:, None]
        fx = np.fft.fftfreq(self.lado)[None, :]
        filtro = np.exp(-2 * np.pi**2 * sigma**2 * (fy**2 + fx**2))
        return np.real(np.fft.ifft2(np.fft.fft2(arreglo) * filtro)), filtro

    def ruido(self):
        """Ruido blanco filtrado por el lobulo principal, con desviacion sigma_ruido."""
        ruido, filtro = self._filtrar(self.rng.standard_normal((self.lado, self.lado)))
        return self.sigma_ruido * ruido / np.sqrt(np.mean(filtro**2))

    def disco(self, cy, cx, radio, brillo):
        """Emision extendida sin ruido: disco con textura, suavizado por el haz."""
        y, x = np.indices((self.lado, self.lado))
        fase = self.rng.uniform(0, 2 * np.pi, 2)
        textura = 1 + 0.15 * np.sin(y / 3 + fase[0]) * np.sin(x / 4 + fase[1])
        cielo = np.where(np.hypot(y - cy, x - cx) <= radio, brillo * textura, 0.0)
        return self._filtrar(cielo)[0]

    def recta(self, cy, cx, theta, brillo, semiancho=0.75):
        """Recta de normal theta que pasa por (cy, cx), de ancho 2 * semiancho."""
        y, x = np.indices((self.lado, self.lado))
        d = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
        return np.where(np.abs(d) <= semiancho, brillo, 0.0)

    def posiciones(self, n, margen=8, separacion=2.0):
        """n posiciones fraccionarias separadas al menos `separacion` FWHM."""
        puntos = []
        while len(puntos) < n:
            p = self.rng.uniform(margen, self.lado - 1 - margen, 2)
            if all(np.hypot(*(p - q)) >= separacion * self.fwhm for q in puntos):
                puntos.append(p)
        return puntos

    def fuentes(self, picos, **opciones):
        """Lista (y, x, flujo intrinseco) para los picos observados pedidos."""
        puntos = self.posiciones(len(picos), **opciones)
        return [(y, x, pico / self.primario(y, x)) for (y, x), pico in zip(puntos, picos, strict=True)]

    def imagen(self, fuentes, con_ruido=True):
        salida = self.ruido() if con_ruido else np.zeros((self.lado, self.lado))
        for y, x, flujo in fuentes:
            salida = salida + flujo * self.primario(y, x) * self.patron(y, x)
        return salida


def escena(campo, picos):
    """Fuentes puntuales, un disco y una recta que cruza la primera fuente.

    Devuelve (imagen, fuentes, mascara_verdadera); la mascara es la emision
    extendida sin ruido sobre 3 sigma.
    """
    rng = campo.rng
    radio = rng.uniform(9, 15)
    centro = rng.uniform(radio + 6, campo.lado - radio - 7, 2)
    while True:
        puntos = campo.posiciones(len(picos), margen=10, separacion=2.5)
        if all(np.hypot(*(p - centro)) > radio + 2.5 * campo.fwhm for p in puntos):
            break
    fuentes = [(y, x, pico / campo.primario(y, x)) for (y, x), pico in zip(puntos, picos, strict=True)]
    disco = campo.disco(*centro, radio, rng.uniform(9, 16) * campo.sigma_ruido)
    recta = campo.recta(*puntos[0], rng.uniform(0, np.pi), rng.uniform(5, 8) * campo.sigma_ruido,
                        semiancho=rng.uniform(0.6, 1.0))
    imagen = campo.imagen(fuentes) + disco + recta
    return imagen, fuentes, disco > 3 * campo.sigma_ruido


def comparar(catalogo, fuentes, distancia=1.0):
    """Empareja cada fuente verdadera con su fila mas cercana.

    Devuelve (errores relativos de flujo, distancias, filas sin pareja). Una fuente
    sin fila a menos de `distancia` pixeles cuenta con error de flujo infinito.
    """
    libres = list(range(len(catalogo)))
    errores, distancias = [], []
    for y, x, flujo in fuentes:
        d = [np.hypot(catalogo[i, 0] - y, catalogo[i, 1] - x) for i in libres]
        if d and min(d) <= distancia:
            i = libres.pop(int(np.argmin(d)))
            errores.append(abs(catalogo[i, 2] - flujo) / flujo)
            distancias.append(min(d))
        else:
            errores.append(np.inf)
    return np.array(errores), np.array(distancias), len(libres)
