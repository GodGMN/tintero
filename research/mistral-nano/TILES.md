# K16 por forma y selección de claves en Mistral 5 Nano

27 de diciembre de 2026 · [Estudio](README.md) · [Perfil de partida](PROFILE.md) · [Datos del experimento](gpu/tiles)

**Con 64.000 tokens se pasó de 2.565,3 a 2.605,9 tok/s (+1,58 %).** Se ahorraron 388 ms de prefill. K16 por forma aportó 259 ms por separado y la selección dispersa 125 ms. La nueva distribución de las claves para calcular puntuaciones no produjo una mejora suficiente y se descartó.

| Entrada | Control J | Solo K16 por forma | Solo índice | Ambos | Mejora con ambos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Código · 8.192 | 2.637,9 | 2.664,7 | 2.633,8 | 2.662,9 | +0,95 % |
| Registros · 8.192 | 2.630,1 | 2.658,2 | 2.630,5 | 2.659,4 | +1,11 % |
| Registros · 64.000 | 2.565,3 | 2.592,2 | 2.578,3 | 2.605,9 | +1,58 % |

Rendimiento en tok/s calculado como tokens divididos por el tiempo medio de dos pasadas sin instrumentar. Se compara con el control medido en el mismo binario. La [referencia previa](PROFILE.md) de 2.569,2 tok/s se midió en otra ejecución. En 64.000, los tiempos de J fueron 24,935 y 24,961 s y los de B fueron 24,559 y 24,561 s. El beneficio se repitió en ambos sentidos del orden (+1,53 % y +1,63 %). Con solo dos repeticiones por entrada, las pequeñas diferencias en 8.192 entre K y B no justifican preferir uno a otro. El índice solo varió entre −0,16 % y +0,02 % en esas dos entradas cortas.

**Paridad.** En los cuatro casos de evaluación coincidieron los hashes SHA-256 de los 262.144 logits finales, del estado y de toda la caché KV activa, los IDs greedy y el motivo de parada con el control archivado. El calentamiento alcanzó el límite de 8 tokens. Código, registros cortos y registros largos finalizaron en EOS con 158, 23 y 44 IDs. Esta validación cubre los ejemplos ensayados frente al prototipo rápido. El motor de producción quedó intacto.

## De dónde sale la mejora

La [traza de 64.000](gpu/tiles/kernels.csv) con rocprofv3 mide 58.267 lanzamientos en cada brazo, con la misma cantidad de llamadas por forma. Los tiempos se suman dentro de los [intervalos de prefill](gpu/tiles/ranges.csv). La variación de cada fila es relativa a su propio tiempo de control.

| Kernels | J | B | Variación de tiempo |
| --- | ---: | ---: | ---: |
| K16, 12 formas | 6.765 ms | 6.512 ms | −3,74 % |
| Puntuación de claves | 1.573 ms | 1.577 ms | +0,21 % |
| Selección de 2.048 claves | 465 ms | 315 ms | −32,23 % |
| Índice completo, suma de las dos filas anteriores | 2.038 ms | 1.892 ms | −7,19 % |

Las doce formas K16 redujeron tiempo en la captura. Las dos proyecciones prioritarias, 3.072 → 9.216 y 3.072 → 4.608, ahorraron 63,5 y 30,3 ms (3,52 % y 3,28 %). La de 4.096 → 3.072 ahorró otros 39,0 ms. La nueva selección ahorró 149,8 ms. La puntuación usó el mismo kernel y varió 3,3 ms. El resto de los kernels consumió unos 47 ms más en conjunto. El tiempo de pared instrumentado cayó de 24,959 a 24,607 s. Esta captura es independiente de los 388 ms de ahorro medio medidos sin instrumentación.

**Cuándo compensa el índice.** Con 8.192 tokens, la selección original apenas ocupa 8,1–8,2 ms y el nuevo selector ahorra menos de 1 ms. Con 64.000, 86,7 de los 149,8 ms ahorrados vienen del tramo posterior a 40.960. En el último bloque completo del caso largo, el índice todavía tarda 106 ms de 820 ms de kernels.

**Siguiente experimento.** Conservaría el reparto K16 y el selector de tres pasadas como base de investigación. Dentro del índice, el 83 % del tiempo restante corresponde a puntuación. Probaría repartir cada clave entre dos o cuatro hilos y reproducir el mismo árbol FP32, midiendo el coste de los intercambios entre hilos. Para rendimiento general, K16 e IQ todavía suman 12,91 s de 24,36 s de kernels. En expertos, las dos llamadas IQ2 más caras suman 4,40 s. Merece la pena medir cuántos pares de bloques de 16 rutas comparten experto y si reutilizar la decodificación de pesos supera el coste de mantener más acumuladores.

**Distancia al objetivo.** Alcanzar 3.222 tok/s con esta misma entrada supondría 19,863 s de prefill. Aún faltarían 4,697 s (19,12 % del tiempo actual). Es un cálculo de sensibilidad. Los [resultados de Radiance](RADIANCE.md) corresponden a otros pesos y condiciones.

## Qué se probó

El control J es la máscara 53 de la [serie anterior](PROFILE.md), con K16 desenrollado ×4, expertos IQ rápidos, compuertas compartidas, convolución paralela corregida y empaquetado fusionado. K activa solo la nueva distribución K16 (117). I activa el plan del índice (437). B combina ambos (501). Se usa el mismo ejecutable para los cuatro. La vía de IQ rápida ya cambia los logits frente al motor de producción.

**K16.** Se mantienen los operandos empaquetados y el orden de los productos WMMA enteros y sus acumulaciones FP32. Cambian los grupos de 16 tokens × 16 filas por onda, el orden de recorrido, el desenrollado y los incrementos de K. Solo se despachan ondas completas. Se ensayan 13 variantes además del control y dos más con K constante si es 3.072. En los lotes de 2.048 ganan tres configuraciones.

| ID | Trabajo por onda | Paso de K | Forma elegida en 2.048 tokens |
| --- | --- | ---: | --- |
| 13 | 32 tokens × 64 filas | 128 | 3.072 → 9.216 y 12.288, y las cuatro formas con K distinto de 3.072 |
| 15 | 32 tokens × 32 filas | 128 | K fijo de 3.072 → 1.536, 3.072, 4.096 y 4.608 |
| 4 | 16 tokens × 32 filas | 256 | 3.072 → 256 y 768 |

Para la cola de 512 tokens cambia el reparto y también gana el ID 3 (32 × 32, paso 256, desenrollado ×8) en dos formas. El [plan](gpu/tiles/plan.txt) contiene familia, lote, K o tramo de contexto, filas e ID. Los ID están definidos en [tiles_probe.cuh](tiles_probe.cuh). En calibración, las medianas para 3.072 → 9.216 y 3.072 → 4.608 con lote 2.048 bajaron un 5,58 % y un 4,26 %. La caída del 32,27 % en 3.072 → 256 tiene poco peso por su corta duración.

**Puntuación del índice.** El control procesa seis consultas por bloque y usa directamente las 128 componentes del índice dentro de cada fila de 640 elementos KV. Se probaron grupos de 4, 6, 8 y 12 consultas, bloques de 64 o 128 hilos y vistas compactas o transpuestas de las claves. Cada vista se construye dentro del intervalo medido, reutilizando la memoria temporal de IQ. Las once alternativas preservan la reducción FP32. La vista contigua con seis consultas costó entre un 2,1 % y un 5,8 % más según el tramo. En los tramos medio y largo de los lotes completos, las mejores variantes ahorraron solo el 1,70 % y el 0,98 %. **Se mantuvo la puntuación original en todos los tramos.**

**Selección del índice.** Se conservan las 2.048 claves de mayor puntuación con desempate por posición más antigua y salida en orden de posición. El control trabaja con claves en registros hasta 16.384 y usa cuatro pasadas de ocho bits para el contexto largo. El nuevo selector calcula el umbral en tres pasadas de 11, 11 y 10 bits. Replica el primer histograma en memoria compartida para reducir la contención. El recuento final de empates y la escritura de posiciones proceden del selector largo original. El coste aislado incluye la compactación.

| Lote | Contexto visible | Copias del primer histograma | Ahorro de tiempo en calibración |
| ---: | --- | ---: | ---: |
| 2.048 | Hasta 16.384 | 2 | 23,94 % |
| 2.048 | 16.385–40.960 | 2 | 25,99 % |
| 2.048 | 40.961–65.536 | 1 | 25,63 % |
| 512 | 61.952 en calibración, 64.000 en prueba | 4 | 28,18 % |

## Método y comprobaciones

- R9700 gfx1201 del .121 con límite de 250 W, GGUF DMix-Q2_K de NemoChonk 95B-A7B residente, SHA-256 `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0`. Base de código `6fcec8d2`. Contexto máximo de 65.536 y lotes de 2.048. Las pruebas se ejecutaron en una copia privada generada con [stage_tiles.py](stage_tiles.py).
- Una entrada independiente de 61.952 tokens (P) sirve para calibrar [los kernels](tiles_kernels.cuh) con entradas reales. Se mide la primera aparición de cada una de las 12 formas en lotes de 2.048 y 512. Para el índice se muestrea una capa con 8.192, 16.384, 24.576, 38.912, 49.152, 61.440 y 61.952 posiciones visibles. Cuando no caben todas las puntuaciones temporales se mide cada fracción de consultas por separado, con su prefijo causal completo.
- En cada muestra se comparan primero los resultados de todos los candidatos con la vía original. Se miden seis rondas mediante eventos HIP con rotación e inversión de orden. Para cada clave del plan se suman las medianas de sus muestras y solo se cambia de kernel si se ahorra más del 2 % sin diferencias. Se restituye el resultado de referencia antes de avanzar. Los 320 MiB de referencia de calibración se liberan antes de las pruebas. [Las 512 filas](gpu/tiles/probe.csv) no muestran diferencias en los valores comparados, incluido el relleno enmascarado de puntuaciones. Se verificaron 78.643.200 índices de candidatos.
- Además de `nemochonk_hip_test`, se contrastaron 64 filas de selección contra una ordenación estable independiente en CPU. Incluyen empates en el corte, puntuaciones constantes o negativas y límites de segmentos de 16.384. La prueba usa un stride de 65.536 para las cuatro longitudes.
- Plan congelado antes de las entradas de evaluación. Calentamiento de 2.049 tokens con los cuatro brazos. Orden JKIBBIKJ para código y contexto largo, JBIKKIBJ para registros de 8.192. Se reinicia el motor entre pasadas, sin prefijo reutilizado y sin subidas de expertos. Se verifican 280 consultas de experto por posición. El prefill incluye el último vector de logits y la sincronización. La lectura del estado y el decode greedy se miden aparte del prefill. El decode mantiene la ruta anterior.
- La traza se repite en otro proceso con el [plan guardado](gpu/tiles/plan.txt), J y B una vez por entrada. Se comprueba cada familia, forma y número de lanzamientos. Para los tiempos de usuario se emplean solo las [pasadas sin instrumentación](gpu/tiles/control.csv).

## Intento descartado y restauración

En un primer intento se adelantó la primera suma del árbol de reducción para guardar 16 pares en lugar de 32 acumuladores. Los metadatos de AMD clang registraron 771 derrames de registros escalares en `index_fold<6,0>` frente a cero en el original. A 16.384 posiciones, la mediana subió de 2,828 a 10,633 ms. Durante esa calibración se activó la protección preventiva de 104 °C y se restauró automáticamente Qwen4. La serie incompleta quedó excluida.

Para repetir se recuperaron los 32 acumuladores, se verificó la ausencia de derrames escalares en las variantes y se espaciaron los microensayos fuera de los eventos HIP. Se esperaron 6 ms por comprobación y 4 ms cada tres lanzamientos de K16 y selección, o 12 ms en puntuación, también al terminar cada ronda. Las pasadas de evaluación no incluyen estas esperas.

Antes de cada reserva se verificaron la identidad de la GPU, el servicio de usuario y sus procesos, conexiones, actividad de la API, clientes de dispositivo, bloqueo, memoria, potencia y carga durante varias muestras. Se repitieron los controles antes de pausar exclusivamente Qwen4. La unidad transitoria independiente de SSH tomó el bloqueo con `flock -n` y vigiló la exclusividad y temperatura, con tiempo máximo y restauración en la salida. En la serie completa la pausa fue de 13:02:24 a 13:09:48 (Madrid). El máximo muestreado fue de 101 °C. Al acabar, Qwen4 recuperó el bloqueo y las comprobaciones remota y por túnel devolvieron `ready=true`. Se mantuvo el límite de 250 W. No se desplegó ningún cambio.

Las trazas completas se conservaron en el .121 bajo `/mnt/ai/tintero/benchmarks/nano-tiles-6fcec8d2.TwEcws4l/retry/trace`. El perfilador indicó que utilizó una cola de interceptación en memoria de sistema.

## Reproducción

La auditoría local solo requiere Python 3.10+ y los archivos de la rama. Para revisar el conjunto archivado basta con ejecutar `python3 -B research/mistral-nano/analyze_tiles.py` desde la raíz. Se reconstruye el plan con los tiempos originales y se contrastan los resultados con el [control histórico](gpu/profile/follow/control.csv).

La generación requiere el entorno de tokenizer de [NemoChonk](../../tools/nemochonk), el GGUF en la variable `gguf` como ruta absoluta, ROCm con rocprofv3 y ROCTx, CMake, Ninja y OpenSSL de desarrollo. Se usó AMD clang 23.0.0git, revisión `8f497e0992fb`. En Bash, desde la raíz de la rama, preparar la copia y el binario antes de reservar la GPU.

```bash
set -euo pipefail
study=$PWD/research/mistral-nano
dest=$(mktemp -d)
python3 -B "$study/tiles_inputs.py" "$gguf" "$dest" > "$dest/prompts.txt"
python3 -B "$study/stage_tiles.py" "$dest/study"
cmake -S "$dest/study" -B "$dest/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build "$dest/build" --target bench_profile nemochonk_hip_test --parallel 3
```

Estos comandos describen la carga dentro de una reserva exclusiva con supervisión térmica y la GPU seleccionada por UUID en `ROCR_VISIBLE_DEVICES`. En el .121 se aplicó además el procedimiento local de comprobación de inactividad, bloqueo y restauración.

```bash
(
    cd "$dest"
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR NEMO_MTP_B50
    export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    ./build/nemochonk_hip_test
    ./build/bench_profile "$gguf" < control.in > control.csv
    /opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --marker-trace \
        -d "$dest/trace" -o nano -f csv -- "$dest/build/bench_profile" "$gguf" --replay \
        < trace.in > trace.csv
)
```

Liberada la GPU, reducir y verificar las capturas en CPU.

```bash
python3 -B "$study/reduce_profile.py" "$dest/trace" "$dest"
python3 -B "$study/analyze_tiles.py" "$dest"
```
