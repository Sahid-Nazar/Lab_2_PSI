import csv

import robustez


def test_el_script_de_robustez_corre(tmp_path):
    assert robustez.main(["--rapido", "--procesos", "1", "--salida", str(tmp_path)]) == 0
    for nombre, filas in (("R1_condiciones", 8), ("R2_desplazamiento", 5), ("R3_parametros", 27)):
        with open(tmp_path / f"{nombre}.csv", encoding="utf-8") as archivo:
            assert len(list(csv.DictReader(archivo))) == filas
