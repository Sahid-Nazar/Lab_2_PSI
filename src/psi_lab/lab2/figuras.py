"""Figuras del informe. Solo dibujan: los calculos llegan hechos."""

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

ANCHO = 6.8  # pulgadas, el ancho de texto del informe
MAPA = "magma"
matplotlib.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.frameon": False})


def _figura(filas, columnas, alto, ancho=ANCHO):
    fig = Figure(figsize=(ancho, alto), layout="constrained")
    ejes = fig.subplots(filas, columnas, squeeze=False)
    return fig, ejes


def _guardar(fig, ruta):
    fig.savefig(ruta, dpi=170)


def _campo(nombre):
    """"campo_a" se muestra como "campo A"."""
    return f"campo {nombre[-1].upper()}" if nombre.startswith("campo_") else nombre


def _mostrar(ax, imagen, titulo, **opciones):
    opciones.setdefault("cmap", MAPA)
    mapa = ax.imshow(imagen, interpolation="nearest", **opciones)
    ax.set_title(titulo)
    ax.tick_params(labelsize=6)
    return mapa


def _realce(imagen):
    """asinh(I / 2): comprime los brillos altos, solo para ver."""
    return np.arcsinh(np.asarray(imagen) / 2)


def histogramas(campos, ruta):
    """F1: region donde se mide sigma e histograma con los umbrales."""
    fig, ejes = _figura(len(campos), 2, 2.5 * len(campos))
    for fila, (nombre, c) in zip(ejes, campos.items(), strict=True):
        _mostrar(fila[0], _realce(c["imagen"]), f"{_campo(nombre)}: velado, fuera de σ")
        velo = np.zeros((*c["libre"].shape, 4))
        velo[~c["libre"]] = (1.0, 1.0, 1.0, 0.45)
        fila[0].imshow(velo)

        ax = fila[1]
        ax.hist(c["imagen"].ravel(), bins=200, color="0.6", log=True)
        for valor, estilo, color, texto in (
            (3 * c["sigma"], ":", "C0", "3σ"),
            (c["umbral"], "-", "C3", "5σ"),
            (c["otsu"], "--", "C2", "Otsu"),
        ):
            ax.axvline(valor, ls=estilo, color=color, label=f"{texto} = {valor:.1f}")
        ax.set_title(f"{_campo(nombre)}: histograma (σ = {c['sigma']:.2f})")
        ax.set_xlabel("Jy/beam")
        ax.set_ylabel("píxeles")
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)
    _guardar(fig, ruta)


def estiramientos(vistas, puntos, ruta):
    """F2: la misma imagen con cada estiramiento y las dos fuentes comparadas."""
    fig, ejes = _figura(1, len(vistas), 2.0)
    for ax, (modo, vista) in zip(ejes[0], vistas.items(), strict=True):
        _mostrar(ax, vista, modo.replace("ecualizacion", "ecualización"), cmap="gray", vmin=0, vmax=1)
        for k, (y, x) in enumerate(puntos, 1):
            ax.add_patch(Circle((x, y), 7, fill=False, color="C1", lw=0.8))
            ax.annotate(str(k), (x + 7, y - 7), color="C1", fontsize=7)
    _guardar(fig, ruta)


def inyeccion(curvas, ruta):
    """F3: fraccion recuperada segun el brillo, por campo y umbral."""
    campos = list(curvas)
    fig, ejes = _figura(1, len(campos), 2.6)
    for ax, campo in zip(ejes[0], campos, strict=True):
        for k, (umbral, filas) in enumerate(curvas[campo].items()):
            x = [f["pico_sigma"] for f in filas]
            ax.plot(x, [f["detectadas"] for f in filas], "o-", ms=3, color=f"C{k}",
                    label=f"umbral {umbral:g}σ")
            if umbral == 5.0:
                ax.plot(x, [f["flujo_ok"] for f in filas], "--", color=f"C{k}",
                        label="5σ, flujo dentro de 25 %")
        ax.axvline(8, color="0.4", ls=":", lw=0.8)
        ax.set_title(_campo(campo))
        ax.set_xlabel("pico observado S·P/σ")
        ax.set_ylabel("fracción recuperada")
        ax.tick_params(labelsize=6)
    ejes[0][0].legend(fontsize=6)
    _guardar(fig, ruta)


def hough_recta(campos, ruta):
    """F4: pixeles delgados, acumulador y recta leida."""
    fig, ejes = _figura(len(campos), 3, 2.2 * len(campos))
    for fila, (nombre, c) in zip(ejes, campos.items(), strict=True):
        _mostrar(fila[0], c["delgada"], f"{_campo(nombre)}: delgadas", cmap="gray_r")
        acumulador, rhos, _ = c["acumulador"]
        extension = (0, 180, rhos[-1], rhos[0])
        votos = np.log1p(acumulador)  # en escala logaritmica se ven las sinusoides
        _mostrar(fila[1], votos, "Hough, log(1 + votos)", extent=extension, aspect="auto",
                 cmap="gray_r")
        fila[1].set_xlabel("θ (grados)")
        fila[1].set_ylabel("ρ (px)")
        _mostrar(fila[2], _realce(c["imagen"]), "recta leída")
        if c["pico_hough"] is not None:
            rho, theta = c["pico_hough"]
            fila[1].plot(np.rad2deg(theta), rho, "o", mfc="none", color="red", ms=9)
        if c["recta"] is not None:
            rho, theta = c["recta"]
            alto, ancho = c["imagen"].shape
            # se recorre la recta por el eje en que esta mas extendida
            if abs(np.sin(theta)) >= abs(np.cos(theta)):
                x = np.array([0, ancho - 1])
                y = (rho - x * np.cos(theta)) / np.sin(theta)
            else:
                y = np.array([0, alto - 1])
                x = (rho - y * np.sin(theta)) / np.cos(theta)
            fila[2].plot(x, y, "--", color="cyan", lw=0.8)
            fila[2].set_xlim(0, ancho - 1)
            fila[2].set_ylim(alto - 1, 0)
            fila[2].set_title(f"θ = {np.rad2deg(theta):.1f}°, ρ = {rho:.1f}")
    _guardar(fig, ruta)


def catalogos(campos, ruta):
    """F5: cada campo con sus puntuales numeradas y la mascara extendida."""
    fig, ejes = _figura(1, len(campos), 3.4)
    for ax, (nombre, c) in zip(ejes[0], campos.items(), strict=True):
        _mostrar(ax, _realce(c["imagen"]), f"{_campo(nombre)}: catálogo y máscara")
        velo = np.zeros((*c["mascara"].shape, 4))
        velo[c["mascara"]] = (0.0, 0.9, 1.0, 0.45)
        ax.imshow(velo)
        for k, (y, x, _) in enumerate(c["compactas"], 1):
            ax.add_patch(Circle((x, y), 5, fill=False, color="cyan", lw=0.8))
            ax.annotate(str(k), (x + 5, y - 5), color="white", fontsize=7)
    _guardar(fig, ruta)


def bordes(recortes, ruta):
    """F6: recorte y magnitud de Sobel de una compacta y de la emision extendida."""
    fig, ejes = _figura(len(recortes), 2, 2.3 * len(recortes), ancho=ANCHO * 0.75)
    for fila, (nombre, (recorte, magnitud)) in zip(ejes, recortes.items(), strict=True):
        titulo = nombre.replace("emision", "emisión")
        fig.colorbar(_mostrar(fila[0], recorte, titulo), ax=fila[0], label="Jy/beam")
        fig.colorbar(_mostrar(fila[1], magnitud, "magnitud de Sobel"), ax=fila[1])
    _guardar(fig, ruta)
