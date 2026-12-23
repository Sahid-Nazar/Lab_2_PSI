import csv

import pytest

from psi_lab.lab2.datos import NOMBRES
from psi_lab.lab2.generar_resultados import CORRIMIENTO_SINTETICO, escribir_sinteticos, main


def leer_tabla(salida):
    with open(salida / "tablas" / "datos.csv", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_modo_sintetico(tmp_path):
    assert main(["--sintetico", "--salida", str(tmp_path)]) == 0
    assert [fila["nombre"] for fila in leer_tabla(tmp_path)] == list(NOMBRES)


def test_lee_una_carpeta_de_datos(tmp_path):
    datos = tmp_path / "data"
    datos.mkdir()
    escribir_sinteticos(datos, lado=32)
    assert main(["--datos", str(datos), "--salida", str(tmp_path / "out")]) == 0
    haz = next(f for f in leer_tabla(tmp_path / "out") if f["nombre"] == "haz")
    assert (haz["filas"], haz["columnas"], float(haz["maximo"])) == ("32", "32", 1.0)


def test_tabla_de_filtros(tmp_path):
    main(["--sintetico", "--salida", str(tmp_path)])
    with open(tmp_path / "tablas" / "T3_filtros.csv", encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    assert len(filas) == 7
    for fila in filas[1:]:
        assert float(fila["pico_relativo"]) < 1.0
        suma = float(fila["suma_relativa"])
        # los filtros lineales de suma 1 conservan la suma; la mediana no
        if fila["filtro"] == "mediana":
            assert suma < 1.0
        else:
            assert suma == pytest.approx(1.0, abs=1e-3)


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_tabla_de_desplazamiento(tmp_path):
    main(["--sintetico", "--salida", str(tmp_path)])
    filas = leer_csv(tmp_path / "tablas" / "T4_desplazamiento.csv")
    assert [f["campo"] for f in filas] == ["campo_a"]
    assert float(filas[0]["dy"]) == pytest.approx(CORRIMIENTO_SINTETICO[0], abs=0.3)
    assert float(filas[0]["dx"]) == pytest.approx(CORRIMIENTO_SINTETICO[1], abs=0.3)


def test_tabla_de_medio_pixel(tmp_path):
    main(["--sintetico", "--salida", str(tmp_path)])
    for fila in leer_csv(tmp_path / "tablas" / "T5_medio_pixel.csv"):
        assert float(fila["suma_relativa"]) == pytest.approx(1.0, abs=1e-3)
        if fila["metodo"] == "vecino":
            assert float(fila["pico_relativo"]) == pytest.approx(1.0)
        else:
            assert float(fila["pico_relativo"]) < 0.99


def test_sin_datos_termina_con_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as salida:
        main(["--datos", str(tmp_path), "--salida", str(tmp_path / "out")])
    assert salida.value.code == 2
    assert "campo_a.fits" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
