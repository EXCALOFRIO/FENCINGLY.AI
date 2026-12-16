# FencingLy · Laboratorio

Aquí se comparan las pruebas de visión y los modelos de esgrima. Los vídeos de demostración proceden de [FencingDatabase](https://fencingdatabase.com/). Gracias a su equipo por permitir su uso.

| Quiero… | Dónde empezar |
| --- | --- |
| Procesar tres vídeos o entrenar con GPU | [FENCINGLY_PROYECTO, cuaderno de Colab y CLI](https://github.com/EXCALOFRIO/FENCINGLY_PROYECTO) |
| Ver poses, revisar las acciones o consultar perfiles | [FENCINGLY_AI_FRONT, apartado Campañas](https://github.com/EXCALOFRIO/FENCINGLY_AI_FRONT) |
| Medir el efecto de un cambio de detector o calibración | [Comparar dos campañas](#comparar-dos-campañas) |
| Consultar las pruebas anteriores con los vídeos originales | [Cuaderno histórico en inglés](HISTORICO.md) |

![Ejemplo histórico de trazado de posiciones en la pista](media/pista_trazado.gif)

La imagen pertenece al archivo de pruebas. También se pueden consultar la [pose](media/capa_pose.gif), el [mapa cenital](media/pista_mapa.gif) y el [montaje completo](media/pista_completa.gif). Cada medición histórica corresponde a la versión descrita en ese archivo.

## Comparar dos campañas

Usa dos carpetas de trabajo distintas y reutiliza los mismos MP4. En cada carpeta ejecuta
`estado --verificar` y `exportar --fuente campana` desde el proyecto de extracción.
Para comparar más de 250 vídeos, aumenta `--max-detalles` hasta cubrir todos los clips seleccionados.
Con Python 3.10 o posterior puedes comparar los informes descargados o las carpetas completas.

```bash
python -B comparar.py base/visor.json variante/visor.json
python -B comparar.py /ruta/campana_base /ruta/campana_variante
```

El comparador vincula los vídeos por SHA-256. Exige la misma selección, cadencia y duración en cuadros.
Cuenta las observaciones de ambas personas, las parejas de posiciones medidas, las que usan interpolación,
las incompletas y los eventos aptos para los perfiles. Comprueba si cambiaron las luces o su instante.
Una posición interpolada puede cubrir un hueco de calibración entre mediciones del mismo plano.
Ese cuadro cuenta como interpolado y queda fuera del total de homografías válidas.
Un único informe también sirve para revisar la cobertura.

### Comprobar una marca de la pista

Elige fotogramas en los que se reconozca la marca y anótala sobre la imagen original antes de ver la proyección.
En cada fila del CSV escribe la huella del vídeo, el índice de fotograma desde cero, las coordenadas
en píxeles desde la esquina superior izquierda y la posición longitudinal conocida en metros desde el centro.
Conserva el CSV en tu carpeta de trabajo. Ejemplo sintético de una marca central en el fotograma 25 de una imagen de 1280 × 720.

```csv
sha256_video,cuadro,x_px,y_px,x_m
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,25,640,520,0
```

Usa el entorno del extractor para esta prueba. NumPy lee las homografías locales.

```bash
python -B comparar.py /ruta/campana_base /ruta/campana_variante --marcas controles.csv
python -B -m unittest -v
```

Cada error es la distancia absoluta entre la coordenada longitudinal proyectada y la anotada.
El informe da media, percentil 95 y máximo en centímetros. Lee también la cobertura. El último bloque
usa la intersección de las referencias válidas, para comparar exactamente los mismos puntos.

## Seguimiento de los tiradores

Ensayo con tres fragmentos de demostración, 873 fotogramas en total y 615 útiles. Se recalibró en CPU
con las poses de dos extracciones, una de CPU y otra de NVIDIA T4. Las versiones de las bibliotecas
de detección también variaron. Las dos ejecuciones usaron la revisión 8 de pista y la 5 de eventos.

| Medida | Poses de CPU | Poses de T4 |
| --- | ---: | ---: |
| Ambos cuerpos observados | 570/615 | 570/615 |
| Calibración disponible | 615/615 | 615/615 |
| Ambas posiciones medidas | 542/615 | 540/615 |
| Alguna posición interpolada | 73/615 | 75/615 |
| Eventos con posición medida | 60/75 | 61/75 |
| Eventos aptos para estadísticas | 0/75 | 0/75 |

Se usan tres líneas centrales para estimar perspectiva, con un control previo del centro a partir de las exteriores.
Durante un paneo, dos líneas solo pueden confirmar una traslación uniforme. La vía de marcas centrales
sigue en evaluación. Las comprobaciones físicas incluyen separación de los pies, recorrido transversal y límites de pista.

| Controles visuales del suelo | Poses de CPU | Poses de T4 |
| --- | ---: | ---: |
| Primera selección, error medio | 1,29 cm en 30/30 | 1,40 cm en 30/30 |
| Segunda selección, error medio | 1,31 cm en 237/302 | 1,35 cm en 231/302 |
| Segunda selección, P95 en los 231 comunes | 3,26 cm | 4,79 cm |
| Segunda selección, máximo en los 231 comunes | 10,16 cm | 10,00 cm |

Ambas selecciones proceden de los mismos tres vídeos utilizados durante el ajuste. Los puntos se marcaron
visualmente en el suelo. Para medir el error de los apoyos hace falta etiquetar los pies de forma independiente.

## ¿Qué predice el modelo?

La referencia de 500 ms estima el lado al que se concedió el punto en acciones de dos luces.
Usa movimiento corporal y tiempos de luces. Se reservaron torneos completos para cada partición
con 1.477 ejemplos de entrenamiento, 192 de validación y 441 de prueba.

| Lectura de la evaluación | Resultado |
| --- | ---: |
| Elegir el lado más frecuente del entrenamiento | 242/441 · 54,9 % |
| Predicción del modelo en toda la prueba | 293/441 · 66,4 % |
| Respuestas con confianza mínima de 0,70 | 108/441 · 24,5 % |
| Aciertos entre esas respuestas | 84/108 · 77,8 % |

En los 75 casos de prueba con un iniciador identificado, quien inició ganó el punto 56 veces.
El modelo acertó 43 veces en esos mismos casos. La identidad de quien inicia procede de una anotación
y el modelo de 500 ms trabaja solo con lo observado en vídeo.

### Revisar prioridad

En Campañas, observa el vídeo original con el resultado oculto. Anota por separado quién inició y, con dos luces,
quién tuvo prioridad. Si el material permite descartar ambos lados, elige **Ninguno**. Si la acción queda fuera
de plano o resulta dudosa, elige **Dudoso**. Descarga las revisiones para reabrirlas en el visor.

El entrenamiento binario de prioridad acepta las asignaciones explícitas izquierda/derecha en clips con dos luces.
Las anotaciones históricas de agentes sirven para explorar hipótesis. La validación deportiva requiere decisiones
independientes de árbitros en torneos reservados.
