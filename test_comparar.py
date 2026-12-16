"""Casos sintéticos para los controles de cobertura y de proyección."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import comparar


class Comparacion(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.raiz = Path(carpeta.name)
        self.video = "a" * 64
        self.clip = dict(id="demo", sha256_video=self.video, cuadros=4, fps=30, utiles=3,
                         con_homografia=2, poses_observadas=2, pista_medida=1,
                         pista_interpolada=1, lectura="dos", encendidos=[2, 3])

    def leer(self, clips, completos=1):
        informe = self.raiz / "visor.json"
        informe.write_text(json.dumps({
            "formato": "fencingly.campana/1", "fuente": "campana", "arma": "foil",
            "estado": {"completos": completos}, "clips": clips,
        }), encoding="utf-8")
        return comparar.leer(informe)

    def test_exige_los_mismos_videos_a_la_misma_cadencia(self):
        base = self.leer([self.clip])
        for cambio in [{"sha256_video": "b" * 64}, {"fps": 60}]:
            with self.assertRaises(ValueError):
                comparar.comparar(base, self.leer([{**self.clip, **cambio}]))
        with self.assertRaises(ValueError):
            self.leer([self.clip], 2)
        with self.assertRaises(ValueError):
            self.leer([self.clip, self.clip], 2)

    def test_parejas_con_relleno_no_cuentan_dos_veces(self):
        for campo in [{"pista_interpolada": 2}, {"poses_observadas": 0}, {"pista_medida": True},
                      {"fps": 0}, {"fps": float("nan")}]:
            with self.assertRaises(ValueError):
                self.leer([{**self.clip, **campo}])

    def test_hueco_interpolado_no_exige_una_tercera_homografia(self):
        clip = dict(self.clip, pista_medida=2, pista_interpolada_sin_homografia=1)
        self.assertEqual(self.leer([clip])[self.video]["con_homografia"], 2)
        for n in (0, 2, -1, True):
            with self.assertRaises(ValueError):
                self.leer([dict(clip, pista_interpolada_sin_homografia=n)])

    def test_omite_baja_confianza_singularidades_y_horizonte_pero_conserva_el_centro(self):
        import numpy as np

        clips = self.leer([self.clip])
        d = self.raiz / "clips" / "aa" / "demo"
        d.mkdir(parents=True)
        pista = d / "pista_h_demo.npz"
        matrices = np.repeat(np.eye(3)[None], 4, axis=0)
        matrices[0, 0, 2] = -5
        matrices[2, 1] = 0
        matrices[3, 2, 0] = -0.2
        np.savez(pista, H=matrices, conf=[1, 0.1, 1, 1], W=100, H_px=60, min_conf=0.35)
        estado = {"clip": "demo", "sha256_video": self.video, "etapas": {"pista": {
            "resultado": "ok", "archivos": {"pista_h": hashlib.sha256(pista.read_bytes()).hexdigest()}
        }}}
        (d / "estado.json").write_text(json.dumps(estado), encoding="utf-8")
        csv = self.raiz / "marcas.csv"
        csv.write_text("sha256_video,cuadro,x_px,y_px,x_m\n" +
                       "".join(f"{self.video},{k},5,10,0\n" for k in range(4)), encoding="utf-8")
        marcas = comparar.leer_marcas(csv, clips)
        self.assertEqual(comparar.errores(self.raiz, clips, marcas), {(self.video, 0, 5, 10): 0})
        pista.write_bytes(b"incompleto")
        with self.assertRaises(ValueError):
            comparar.errores(self.raiz, clips, marcas)
