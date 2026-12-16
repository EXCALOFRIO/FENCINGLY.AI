"""Compara campañas locales de FencingLy con los mismos vídeos y controles de suelo."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def leer(ruta):
    informe = ruta / "informes/campana/visor.json" if ruta.is_dir() else ruta
    datos = json.loads(informe.read_text(encoding="utf-8"))
    if (datos["formato"] != "fencingly.campana/1" or datos["fuente"] != "campana"
            or datos["arma"] != "foil"):
        raise ValueError("Se necesita un informe de campaña de florete")
    completos = datos["estado"]["completos"]
    if (type(completos) is not int or not isinstance(datos["clips"], list)
            or not datos["clips"] or len(datos["clips"]) != completos):
        raise ValueError("Vuelve a exportar todos los clips con --max-detalles suficiente")
    clips = {}
    for clip in datos["clips"]:
        huella = clip["sha256_video"]
        if not re.fullmatch(r"[0-9a-f]{64}", huella) or huella in clips:
            raise ValueError("Vídeo duplicado o sin SHA-256 válido")
        n = clip["utiles"]
        medidos = clip["pista_medida"]
        pares = medidos + clip["pista_interpolada"]
        sin_h = clip.get("pista_interpolada_sin_homografia", 0)
        campos = ("cuadros", "utiles", "poses_observadas", "con_homografia",
                  "pista_medida", "pista_interpolada")
        if (any(type(clip[k]) is not int or clip[k] < 0 for k in campos)
                or not clip["cuadros"] or type(clip["fps"]) not in (int, float)
                or not math.isfinite(clip["fps"]) or clip["fps"] <= 0
                or not medidos <= clip["poses_observadas"] <= n <= clip["cuadros"]
                or type(sin_h) is not int or not 0 <= sin_h <= clip["pista_interpolada"]
                or (sin_h and clip["con_homografia"] < 2)
                or not pares - sin_h <= clip["con_homografia"] <= n - sin_h):
            raise ValueError("Conteos de cobertura incompatibles")
        clips[huella] = clip
    return clips


def cobertura(clips):
    def total(campo):
        return sum(c[campo] for c in clips.values())

    n = total("utiles")
    observados = total("poses_observadas")
    medidos = total("pista_medida")
    relleno = total("pista_interpolada")
    print(f"  {len(clips)} vídeos · {n}/{total('cuadros')} cuadros útiles")
    print(f"  Dos poses observadas {observados}/{n} · homografía válida {total('con_homografia')}/{n}")
    print(f"  Dos posiciones medidas {medidos}/{n} · con algún relleno {relleno}/{n}"
          f" · pareja incompleta {n - medidos - relleno}/{n}")
    controles = [c.get("controles", {}) for c in clips.values()]
    campos = ("eventos_publicables", "eventos_medidos", "eventos")
    if all(all(k in c for k in campos) for c in controles):
        for clip in clips.values():
            publicables, con_medida, eventos = [clip["controles"][k] for k in campos]
            if (any(type(x) is not int for x in (publicables, con_medida, eventos))
                    or not 0 <= publicables <= con_medida <= eventos
                    or (publicables and clip["escala_publicable"] is not True)):
                raise ValueError("Conteos de eventos incompatibles con la calibración")
        aptos, medidos, eventos = [sum(c[k] for c in controles) for k in campos]
        print(f"  Eventos con medición {medidos}/{eventos} · aptos para perfiles {aptos}/{eventos}")
    else:
        print("  Conteo completo de eventos no disponible")


def comparar(base, variante):
    if base.keys() != variante.keys():
        raise ValueError("Los informes deben contener exactamente los mismos MP4 por SHA-256")
    cambios = 0
    for huella, a in base.items():
        b = variante[huella]
        if a["cuadros"] != b["cuadros"] or not math.isclose(a["fps"], b["fps"], rel_tol=1e-5):
            raise ValueError("Diferencia de cadencia o longitud para un mismo vídeo")
        if a["lectura"] != b["lectura"] or a["encendidos"] != b["encendidos"]:
            cambios += 1
    print(f"Cambios en la lectura o el instante de las luces {cambios}/{len(base)}")


def leer_marcas(ruta, clips):
    marcas = defaultdict(dict)
    with ruta.open(encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            huella = fila["sha256_video"]
            cuadro = int(fila["cuadro"])
            x, y, esperado = (float(fila[k]) for k in ("x_px", "y_px", "x_m"))
            if (huella not in clips or not 0 <= cuadro < clips[huella]["cuadros"]
                    or not all(map(math.isfinite, (x, y, esperado))) or abs(esperado) > 7
                    or (cuadro, x, y) in marcas[huella]):
                raise ValueError("Referencia repetida o incompatible con la campaña")
            marcas[huella][cuadro, x, y] = esperado
    if not marcas:
        raise ValueError("CSV sin referencias de suelo")
    return marcas


def errores(raiz, clips, marcas):
    import numpy as np

    resultado = {}
    pendientes = set(marcas)
    for ruta in (raiz / "clips").glob("*/*/estado.json"):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        huella = datos.get("sha256_video")
        if huella not in pendientes or datos["clip"] != clips[huella]["id"]:
            continue
        pendientes.remove(huella)
        pista = datos["etapas"]["pista"]
        if pista["resultado"] == "sin_calibracion":
            continue
        archivo = ruta.parent / f"pista_h_{ruta.parent.name}.npz"
        if hashlib.sha256(archivo.read_bytes()).hexdigest() != pista["archivos"]["pista_h"]:
            raise ValueError("El archivo de homografías ha cambiado. Comprueba la campaña.")
        with np.load(archivo, allow_pickle=False) as z:
            matrices, confianza = z["H"], z["conf"]
            ancho, alto, minimo = int(z["W"]), int(z["H_px"]), float(z["min_conf"])
        if (confianza.ndim != 1 or matrices.shape != (len(confianza), 3, 3) or not 0 <= minimo <= 1
                or len(matrices) > clips[huella]["cuadros"]):
            raise ValueError("Homografías incompatibles con el informe")
        for (k, x, y), esperado in marcas[huella].items():
            if not (0 <= x < ancho and 0 <= y < alto):
                raise ValueError("Las marcas deben estar en píxeles del vídeo original")
            if k >= len(matrices) or not np.isfinite(confianza[k]) or confianza[k] < minimo:
                continue
            h = matrices[k].astype(float)
            if not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3:
                continue
            u, _, w = h @ [x, y, 1]
            if np.isfinite([u, w]).all() and abs(w) > np.finfo(np.float32).eps:
                resultado[huella, k, x, y] = abs(u / w - esperado)
    if pendientes:
        raise ValueError("Faltan los estados de algunos vídeos del informe en esta campaña")
    return resultado


def mostrar_errores(valores, n):
    import numpy as np

    if not valores:
        print(f"  Referencias válidas 0/{n}")
        return
    cm = 100 * np.array(list(valores))
    print(f"  Referencias válidas {len(cm)}/{n} · error longitudinal absoluto en cm"
          f" · media {cm.mean():.2f} · P95 {np.percentile(cm, 95):.2f} · máximo {cm.max():.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path, help="Carpeta de campaña o visor.json")
    p.add_argument("variante", type=Path, nargs="?", help="Segunda campaña con los mismos vídeos")
    p.add_argument("--marcas", type=Path, help="CSV de referencias en el suelo. Requiere carpetas y NumPy")
    args = p.parse_args()
    rutas = [args.base, args.variante] if args.variante else [args.base]
    try:
        informes = [leer(ruta) for ruta in rutas]
        if args.variante:
            comparar(*informes)
        medidas = []
        if args.marcas:
            if not all(ruta.is_dir() for ruta in rutas):
                p.error("--marcas requiere las carpetas de campaña")
            marcas = leer_marcas(args.marcas, informes[0])
            n = sum(len(grupo) for grupo in marcas.values())
        for ruta, clips in zip(rutas, informes):
            print(ruta)
            cobertura(clips)
            if args.marcas:
                medidas.append(errores(ruta, clips, marcas))
                mostrar_errores(medidas[-1].values(), n)
        if len(medidas) == 2:
            comunes = medidas[0].keys() & medidas[1].keys()
            print("Referencias comunes a ambas campañas (base y variante)")
            for resultado in medidas:
                mostrar_errores([resultado[k] for k in comunes], n)
    except (OSError, ImportError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
