# Laboratorio 2 · Procesamiento de Señales e Imágenes (13318)

[![CI](https://github.com/Sahid-Nazar/Lab_2_PSI/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahid-Nazar/Lab_2_PSI/actions/workflows/ci.yml)

Del píxel al catálogo: fuentes compactas y emisión extendida en imágenes de radio.
Todo el cálculo usa solo NumPy; los FITS se leen con `astropy.io.fits`.

## Instalación

Requiere Python 3.11 o superior.

```bash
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

## Interfaz

Las coordenadas son píxeles: eje 0 = `y` (fila), eje 1 = `x` (columna).

### `psi_lab.lab2.datos`

| Función | Entrada | Salida |
|---|---|---|
| `cargar(directorio)` | Carpeta con los seis FITS | Diccionario con `campo_a`, `campo_a_ep2`, `campo_b`, `campo_b_ep2`, `haz`, `haz_primario`: arreglos 2D `float32`. Campos en Jy/beam; haces sin unidad |

`cargar` lanza `FileNotFoundError` si falta un archivo y `ValueError` si el HDU primario no es una
imagen 2D.

## Estructura

```
src/psi_lab/lab2/   paquete del laboratorio
tests/lab2/         pruebas unitarias y de integración
```
