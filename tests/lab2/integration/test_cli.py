import csv

import pytest

from psi_lab.lab2.datos import NOMBRES
from psi_lab.lab2.generar_resultados import main
from psi_lab.lab2.sinteticos import CORRIMIENTO_SINTETICO, escribir_sinteticos

FIGURAS = (
    "F1_histogramas",
    "F2_estiramientos",
    "F3_inyeccion",
    "F4_hough",
    "F5_catalogo",
    "F6_sobel",
)


@pytest.fixture(scope="module")
def salida(tmp_path_factory):
    carpeta = tmp_path_factory.mktemp("sintetico")
    assert main(["--sintetico", "--salida", str(carpeta)]) == 0
    return carpeta


def leer(salida, tabla):
    with open(salida / "tablas" / f"{tabla}.csv", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_genera_las_figuras(salida):
    for nombre in FIGURAS:
        assert (salida / "figuras" / f"{nombre}.png").stat().st_size > 10_000


def test_tabla_de_datos(salida):
    assert [f["nombre"] for f in leer(salida, "datos")] == list(NOMBRES)


def test_caracterizacion(salida):
    for fila in leer(salida, "T1_caracterizacion"):
        # el ruido sintetico tiene sigma 1 y un haz de 5 px
        assert float(fila["sigma_region"]) == pytest.approx(1.0, abs=0.15)
        assert float(fila["fwhm_haz_px"]) == pytest.approx(5.0, abs=0.2)
        # ruido correlacionado como el haz: casi igual a 1 px, mucho menos a 4 px
        assert float(fila["correlacion_1px"]) > 0.9
        assert float(fila["correlacion_4px"]) < 0.6


def test_los_estiramientos_no_conservan_el_cociente(salida):
    filas = leer(salida, "T2_cocientes")
    assert float(filas[0]["cociente_relativo"]) == 1.0
    for fila in filas[1:]:
        assert float(fila["cociente_relativo"]) < 0.99


def test_tabla_de_filtros(salida):
    filas = leer(salida, "T3_filtros")
    assert len(filas) == 7
    for fila in filas[1:]:
        assert float(fila["pico_relativo"]) < 1.0
        suma = float(fila["suma_relativa"])
        # los filtros lineales de suma 1 conservan la suma; la mediana no
        if fila["filtro"] == "mediana":
            assert suma < 1.0
        else:
            assert suma == pytest.approx(1.0, abs=1e-3)


def test_tabla_de_desplazamiento(salida):
    filas = leer(salida, "T4_desplazamiento")
    assert [f["campo"] for f in filas] == ["campo_a"]
    assert float(filas[0]["dy"]) == pytest.approx(CORRIMIENTO_SINTETICO[0], abs=0.3)
    assert float(filas[0]["dx"]) == pytest.approx(CORRIMIENTO_SINTETICO[1], abs=0.3)


def test_tabla_de_medio_pixel(salida):
    for fila in leer(salida, "T5_medio_pixel"):
        assert float(fila["suma_relativa"]) == pytest.approx(1.0, abs=1e-3)
        if fila["metodo"] == "vecino":
            assert float(fila["pico_relativo"]) == pytest.approx(1.0)
        else:
            assert float(fila["pico_relativo"]) < 0.99


def test_recta_leida(salida):
    angulos = {f["campo"]: float(f["theta_grados"]) for f in leer(salida, "F4_recta")}
    assert angulos["campo_a"] == pytest.approx(100.0, abs=2.0)
    assert angulos["campo_b"] == pytest.approx(62.0, abs=2.0)


def test_catalogo_y_descriptor(salida):
    catalogo = leer(salida, "T6_catalogo")
    assert [sum(f["campo"] == c for f in catalogo) for c in ("campo_a", "campo_b")] == [3, 4]
    assert any(f["sobre_la_recta"] == "si" for f in catalogo)
    clases = [f["clase"] for f in leer(salida, "T6_descriptor") if f["campo"] == "campo_a"]
    assert clases.count("extendida") == 1


def test_los_maximos_locales_dan_filas_de_mas(salida):
    tabla = leer(salida, "T7_comparacion")
    for fila in tabla:
        if fila["metodo"] == "maximos locales" and fila["sobre_la_recta"]:
            origen = int(fila["en_lobulos"]) + int(fila["sobre_la_recta"])
            assert origen <= int(fila["de_mas"])
    filas = [f for f in tabla if f["datos"] == "escenas sinteticas"]
    limpieza, maximos = sorted(filas, key=lambda f: f["metodo"])
    assert float(maximos["de_mas"]) > float(limpieza["de_mas"])


def test_curva_y_ruido(salida):
    curva = leer(salida, "F3_inyeccion")
    for fila in curva:
        esperado = 1.0 if fila["pico_sigma"] == "8.0000" else 0.0
        assert float(fila["detectadas"]) == pytest.approx(esperado, abs=0.2)
    assert {f["umbral_sigma"] for f in curva} == {"4.0000", "5.0000"}
    assert len(leer(salida, "F3_ruido")) == 2


def test_la_recta_se_resta(salida):
    filas = leer(salida, "T8_sobre_recta")
    fuertes = [f for f in filas if f["pico_sigma"] == "12.0000"]
    for fila in fuertes:
        if fila["metodo"] == "restando la recta":
            assert float(fila["flujo_ok"]) == 1.0


def test_lee_una_carpeta_de_datos(tmp_path):
    datos = tmp_path / "data"
    datos.mkdir()
    escribir_sinteticos(datos)
    assert main(["--datos", str(datos), "--salida", str(tmp_path / "out"), "--rapido"]) == 0
    haz = next(f for f in leer(tmp_path / "out", "datos") if f["nombre"] == "haz")
    assert (haz["filas"], haz["columnas"], float(haz["maximo"])) == ("128", "128", 1.0)


def test_sin_datos_termina_con_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--datos", str(tmp_path), "--salida", str(tmp_path / "out")])
    assert error.value.code == 2
    assert "campo_a.fits" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
