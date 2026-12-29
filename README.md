# Laboratorio 2 · Procesamiento de Señales e Imágenes (13318)

[![CI](https://github.com/Sahid-Nazar/Lab_2_PSI/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahid-Nazar/Lab_2_PSI/actions/workflows/ci.yml)

Del píxel al catálogo: fuentes compactas y emisión extendida en imágenes de radio.
Todo el cálculo usa solo NumPy; los FITS se leen con `astropy.io.fits`.

- Informe: [`informe/lab2.pdf`](informe/lab2.pdf)
- Las dos funciones del resultado esperado: `catalogo` y `estimar_desplazamiento`

## Integrantes

| Integrante | RUT | Usuario de GitHub | Rol |
|---|---|---|---|
| Sahid Nazar | por completar | Sahid-Nazar | Coordinación e integración: repositorio, CI, Docker y revisión del informe |
| Andrés Ordoñez | por completar | andresordonez-collab | Contraste y filtrado espacial (tareas 1 y 2) |
| Renato Segura | por completar | rsegurapardo-cyber | Ruido, umbral y geometría (tareas 3 y 4) |
| Mario Nova | por completar | marito1226 | Bordes, morfología, Hough y artefacto lineal (tarea 5) |
| Lucas Silva | por completar | Wibloop | Catálogo, curva de inyección y análisis de resultados |

## Instalación

Requiere Python 3.11 o superior. Para usar Docker basta con tener Docker con Compose.

```bash
git clone https://github.com/Sahid-Nazar/Lab_2_PSI.git
cd Lab_2_PSI
python -m venv .venv
.venv\Scripts\Activate.ps1    # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Pruebas

No necesitan los datos del laboratorio.

```bash
pytest
ruff check .
```

Con Docker:

```bash
docker compose build
docker compose run --rm tests
```

## Ejecución

Los datos no se versionan. Se descomprime el zip del curso en `data/`, o se indica otra carpeta.

Uso desde Python:

```python
from psi_lab.lab2.catalogo import catalogo
from psi_lab.lab2.datos import cargar
from psi_lab.lab2.geometria import estimar_desplazamiento

datos = cargar("data")
compactas, mascara = catalogo(datos["campo_a"], datos["haz"], datos["haz_primario"])
dy, dx = estimar_desplazamiento(datos["campo_a"], datos["campo_a_ep2"])
```

Sin Docker:

```bash
psi-lab2 --datos data --salida resultados
psi-lab2 --sintetico          # sin datos reales
```

Con Docker (la carpeta de los FITS se elige con la variable `LAB2_DATOS`, por defecto `./data`):

```bash
docker compose run --rm lab2
LAB2_DATOS=/ruta/a/los/fits docker compose run --rm lab2               # Linux/macOS
$env:LAB2_DATOS="C:\ruta\a\los\fits"; docker compose run --rm lab2     # PowerShell
```

El comando escribe en `resultados/figuras` y `resultados/tablas`. Tarda unos 2 minutos, casi todo en
los experimentos al azar; `--rapido` los reduce para probar.

| Salida | Contenido |
|---|---|
| `F1_histogramas.png`, `T1_caracterizacion.csv` | Región y valor de σ, umbrales (Otsu y kσ), haz y haz primario |
| `F2_estiramientos.png`, `T2_cocientes.csv` | Cociente de picos de dos compactas antes y después de estirar |
| `T3_filtros.csv` | Pico y suma de una gaussiana tras cada filtro |
| `F3_inyeccion.png`, `F3_inyeccion.csv`, `F3_ruido.csv` | Curva de inyección por campo y filas en puro ruido |
| `T4_desplazamiento.csv`, `T5_medio_pixel.csv` | Desplazamiento entre épocas y efecto de interpolar medio píxel |
| `F4_hough.png`, `F4_recta.csv` | Acumulador de Hough y recta leída |
| `F5_catalogo.png`, `T6_catalogo.csv`, `T6_descriptor.csv` | Catálogos, máscaras y descriptor de tamaño |
| `F6_sobel.png` | Magnitud de Sobel de una compacta y de la emisión extendida |
| `T7_comparacion.csv` | Limpieza iterativa frente a máximos locales |
| `T8_sobre_recta.csv` | Fuentes sobre la recta, con y sin restarla |

### Evaluación en escenas sintéticas

`tests/lab2/robustez.py` genera miles de campos al azar y mide cuántos cumplen las condiciones del
catálogo, el error del desplazamiento y el efecto de cambiar cada parámetro. Tarda varios minutos y
no necesita datos.

```bash
python tests/lab2/robustez.py --salida resultados/tablas      # sin Docker
docker compose run --rm tests python tests/lab2/robustez.py   # con Docker
```

`--rapido` usa muy pocas escenas, para comprobar que corre.

## Interfaz

Las coordenadas son píxeles: eje 0 = `y` (fila), eje 1 = `x` (columna).

### `psi_lab.lab2.datos`

| Función | Entrada | Salida |
|---|---|---|
| `cargar(directorio)` | Carpeta con los seis FITS | Diccionario con `campo_a`, `campo_a_ep2`, `campo_b`, `campo_b_ep2`, `haz`, `haz_primario`: arreglos 2D `float32`. Campos en Jy/beam; haces sin unidad |

`cargar` lanza `FileNotFoundError` si falta un archivo y `ValueError` si el HDU primario no es una
imagen 2D.

### `psi_lab.lab2.contraste`

| Función | Entrada | Salida |
|---|---|---|
| `estiramiento(img, modo, gamma=1.0)` | `img`: arreglo de valores finitos (Jy/beam en los campos). `modo`: `lineal`, `gamma`, `log` o `ecualizacion`. `gamma > 0`, solo en modo `gamma` | Arreglo `float64` en [0, 1], sin unidad, con la forma de `img` |

Sirve para mostrar la imagen, no para medir: en general no conserva cocientes de flujo. Una imagen
constante devuelve ceros. La ecualización usa 256 bins y asigna a cada píxel la fracción acumulada
de píxeles hasta su bin. Un modo desconocido, `gamma <= 0` o valores no finitos lanzan `ValueError`.

### `psi_lab.lab2.filtrado`

| Función | Entrada | Salida |
|---|---|---|
| `convolucion(img, kernel)` | `img` 2D; `kernel` 2D de lados impares | Arreglo `float64` con la forma y las unidades de `img` (si el núcleo no tiene unidad) |
| `kernel_gaussiano(sigma, n)` | `sigma > 0` en píxeles; `n` entero impar | Arreglo `n x n` que suma 1 |
| `kernel_promedio(n)` | `n` entero impar | Arreglo `n x n` que suma 1 |
| `mediana(img, n)` | `img` 2D; `n` entero impar | Arreglo `float64` con la forma y las unidades de `img` |

El borde se refleja sin repetir el píxel extremo (`np.pad`, modo `reflect`). Un tamaño par, un
`sigma` no positivo o un arreglo que no sea 2D lanzan `ValueError`.

### `psi_lab.lab2.umbral`

| Función | Entrada | Salida |
|---|---|---|
| `sigma_mad(img, mascara=None)` | `img` de valores finitos; `mascara` booleana con la misma forma (solo entran los `True`) | `float`: `1.4826 * mediana(\|x - mediana(x)\|)`, en las unidades de `img` |
| `umbral_otsu(img)` | `img` de valores finitos | `float` en las unidades de `img`: el corte que maximiza la varianza entre clases (256 bins) |
| `binarizar(img, umbral)` | `img`; `umbral` en sus unidades | Arreglo booleano `img >= umbral` |

Si la imagen es constante, `umbral_otsu` devuelve ese valor. Una máscara que no sea booleana, que
tenga otra forma o que no seleccione nada, y los valores no finitos, lanzan `ValueError`.

### `psi_lab.lab2.geometria`

| Función | Entrada | Salida |
|---|---|---|
| `desplazar(img, dy, dx, metodo)` | `img` 2D; `dy`, `dx` en píxeles (pueden ser fraccionarios); `metodo`: `vecino` o `bilineal` | Arreglo `float64` con la forma de `img`; en `(y, x)` muestra la entrada en `(y - dy, x - dx)` |
| `estimar_desplazamiento(referencia, imagen)` | Dos arreglos 2D de la misma forma | `(dy, dx)` en píxeles: `imagen` es `referencia` desplazada en `+(dy, dx)` |

Fuera de la imagen el valor es 0. En `vecino`, un medio píxel exacto se redondea hacia arriba
(`floor(v + 0.5)`). `estimar_desplazamiento` necesita una estructura brillante: busca el corrimiento
entero con la correlación cruzada de los píxeles sobre 3σ y lo afina en una ventana alrededor del
máximo de `referencia`, sobre ambas imágenes filtradas (gaussiano de σ = 1 px y laplaciano) y con una
parábola en cada eje. La estructura más brillante debe estar a unos 6 px o más del borde: si queda
cortada, el error puede superar 0,3 px. Lanza `ValueError` si no hay estructura.

### `psi_lab.lab2.morfologia`

| Función | Entrada | Salida |
|---|---|---|
| `sobel(img)` | `img` 2D | `(magnitud, angulo)`, ambos `float64` con la forma de `img`; magnitud en unidades de `img`, ángulo `atan2(Gy, Gx)` en radianes |
| `elemento_disco(radio)` | `radio >= 0` en píxeles | Disco booleano de lado `2*int(radio) + 1` con los píxeles a distancia `<= radio` |
| `erosion(mascara, ee)`, `dilatacion(mascara, ee)` | `mascara` 2D booleana; `ee` booleano de lados impares con al menos un punto | Máscara booleana con la forma de `mascara` |
| `apertura(mascara, ee)`, `cierre(mascara, ee)` | Igual que las anteriores | Máscara booleana |
| `componentes_conexas(mascara, conectividad=8)` | `mascara` 2D booleana; `conectividad` 4 u 8 | `(etiquetas, n)`: enteros con 0 en el fondo y de 1 a `n` en cada región |

El ángulo 0 apunta hacia `+x` y `π/2` hacia `+y` (hacia abajo). Fuera de la imagen se considera
`False` al dilatar y `True` al erosionar, así la apertura queda contenida en la máscara y el cierre
la contiene. Las máscaras pueden venir como booleanos o como ceros y unos.

### `psi_lab.lab2.hough`

| Función | Entrada | Salida |
|---|---|---|
| `hough(mascara, n_angulos=180)` | `mascara` 2D booleana; `n_angulos` entero positivo | `(acumulador, rhos, angulos)`: acumulador entero de forma `(len(rhos) - 1, n_angulos)`; `rhos` son los bordes de los bins en píxeles, en `[-d, d]` con `d` la diagonal; `angulos` en radianes, en `[0, π)` |
| `recta_principal(acumulador, rhos, angulos)` | La salida de `hough` | `(rho, theta)` de la recta más votada: píxeles y radianes |

`theta` es el ángulo de la **normal** a la recta, medido desde `+x` hacia `+y` (hacia abajo), y
`rho = x*cos(theta) + y*sin(theta)`. Los bins de `rho` miden un poco menos de 1 píxel.

### `psi_lab.lab2.catalogo`

| Función | Entrada | Salida |
|---|---|---|
| `medir_haz(haz)` | `haz` 2D con el pico en el centro del lóbulo principal | `Haz(fwhm, radio_lobulos, amplitud_lobulos, estampa)`: píxeles, píxeles, fracción del pico y recorte del haz |
| `inyectar(imagen, haz, haz_primario, y, x, flujo)` | Imagen y haz primario de igual forma; `(y, x)` en píxeles, puede ser fraccionario; `flujo` intrínseco en Jy/beam | Copia de `imagen` (`float64`) con la fuente agregada, de pico `flujo * P(y, x)` |
| `detectar_compactas(imagen, haz, haz_primario, umbral_sigma=5.0, excluir=None, dudosos=None)` | `excluir`: máscara booleana donde no se buscan fuentes; `dudosos`: píxeles poco confiables (franja de la recta) | Arreglo `float64` `(N, 3)` con `y`, `x` (píxeles) y flujo intrínseco (Jy/beam), de mayor a menor flujo; `(0, 3)` si no hay |
| `mascara_extendida(imagen, medidas, sigma)` | `medidas`: salida de `medir_haz`; `sigma` del ruido | Máscara booleana de la emisión extendida |
| `medir_regiones(imagen, medidas, sigma)` | Igual que `mascara_extendida` | Lista de `(region, area, area_puntual)` en píxeles: el descriptor de tamaño |
| `catalogo(imagen, haz, haz_primario, umbral_sigma=5.0)` | Tres arreglos 2D; imagen y haz primario de igual forma | `(compactas, mascara)`: arreglo `float64` `(N, 3)` con `y`, `x` (píxeles) y flujo intrínseco (Jy/beam), de mayor a menor flujo, y máscara booleana de la emisión extendida con la forma de `imagen` |

`detectar_compactas` toma el máximo del residuo, ajusta posición y amplitud del haz, lo resta con sus
lóbulos y repite hasta bajar de `umbral_sigma * sigma_mad`. El ajuste pondera los píxeles según la
correlación del ruido, que en una imagen restaurada tiene la forma del lóbulo principal.

`catalogo` encadena cuatro pasos: medir el haz y el ruido, restar el artefacto lineal, separar la
emisión extendida y detectar las fuentes puntuales fuera de ella. Una región es extendida si ocupa
más de 2,5 veces lo que ocuparía el haz medido con su mismo pico. Límite conocido: no se
buscan fuentes puntuales superpuestas a la emisión extendida.

El umbral de 5σ se eligió con la curva de inyección de los dos campos y con imágenes de puro ruido:
no aparecen filas falsas y se recupera al menos el 99 % de las fuentes de 8σ.

### `psi_lab.lab2.evaluacion`

| Función | Entrada | Salida |
|---|---|---|
| `iou(mascara, verdad)` | Dos máscaras booleanas de igual forma | Índice de Jaccard en [0, 1]; 1 si ambas están vacías |
| `emparejar(compactas, fuentes, distancia=1.0)` | Filas `(y, x, ...)`; `distancia` en píxeles | Lista de pares `(indice_fuente, indice_fila)`, sin repetir |
| `curva_inyeccion(imagen, haz, haz_primario, picos, n=100, por_imagen=5, semilla=0, umbral_sigma=5.0)` | `picos`: brillos observados `S * P` en unidades de sigma | Un diccionario por brillo: `pico_sigma`, `detectadas`, `flujo_ok` (fracciones) y `falsas` (filas por imagen) |
| `ruido_correlacionado(forma, fwhm, sigma, rng)` | `fwhm` en píxeles; `rng` de NumPy | Ruido con la correlación del haz y desviación `sigma` |
| `filas_en_ruido(haz, haz_primario, umbral_sigma=5.0, n=50, semilla=0)` | Haz y haz primario 2D | Filas que entrega `catalogo`, en promedio, sobre imágenes de puro ruido |
| `zona_libre(shape, compactas, ocupado, fwhm)` | `ocupado`: máscara de emisión y recta | Máscara de píxeles sin fuentes, emisión ni bordes |
| `maximos_locales(imagen, haz_primario, umbral, excluir=None)` | `umbral` en Jy/beam | Arreglo `(N, 3)` de máximos locales, sin restar el haz; método de comparación |
| `comparar_metodos(haz, haz_primario, n=100, semilla=0, umbral_sigma=5.0)` | Haz y haz primario 2D | Un diccionario por método con filas, filas de más, perdidas y error de flujo por escena |
| `inyeccion_sobre_recta(imagen, haz, haz_primario, pico, n=100, semilla=0)` | `pico` en unidades de sigma | Resultados con y sin restar la recta; lista vacía si no hay recta |

### `psi_lab.lab2.recta`

| Función | Entrada | Salida |
|---|---|---|
| `quitar_recta(imagen, fwhm, sigma)` | `imagen` 2D; `fwhm` del haz en píxeles; `sigma` del ruido | `(sin_recta, franja, recta)`: imagen con la recta restada, máscara de los píxeles que toca y `(rho, theta)`, o `None` si no hay recta |
| `estructuras_delgadas(imagen, fwhm, sigma)` | Igual que `quitar_recta` | Máscara de los píxeles donde se busca la recta |

## Estructura

```
src/psi_lab/lab2/   paquete del laboratorio
tests/lab2/         pruebas unitarias y de integración, y la evaluación en escenas sintéticas
informe/            informe del laboratorio (lab2.pdf)
compose.yaml        servicios tests y lab2
Dockerfile          imagen en etapas: pruebas y ejecución
.github/workflows/  integración continua: lint, pruebas en 3.11 a 3.13 y Docker
```
