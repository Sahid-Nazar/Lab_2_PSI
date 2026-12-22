import csv

import pytest

from psi_lab.lab2.datos import NOMBRES
from psi_lab.lab2.generar_resultados import escribir_sinteticos, main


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


def test_sin_datos_termina_con_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as salida:
        main(["--datos", str(tmp_path), "--salida", str(tmp_path / "out")])
    assert salida.value.code == 2
    assert "campo_a.fits" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
