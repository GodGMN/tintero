# Expertos IQ2 e IQ3 en el prefill de Mistral 5 Nano

27 de diciembre de 2026 · [Estudio de Tintero](README.md) · [Lotes y K16 denso](R9700_RAD.md) · [Datos de GPU](gpu/iq)

**El mayor ahorro se consigue reordenando las activaciones por experto y usando una sola onda por bloque de 16 rutas y 16 filas.** En registros de 64.000 tokens, con lote de 2.048, esa ruta pasó de 1.341 a 1.511 tok/s (+12,72 %). Combinada con K16 denso llegó a 2.271 tok/s (+19,15 % sobre K16 solo). Cambia los logits. La mejor selección con paridad bit a bit llegó a 1.369 tok/s (+2,11 % sobre el mismo control de 2.048).

## Rendimiento del modelo completo

Se muestran tokens de entrada divididos por tiempo de prefill, sumando las dos repeticiones. La última columna compara únicamente el cambio en expertos a igual lote y kernel denso. En los modos A, C y M los expertos conservan la implementación original.

| Modo | Lote | Denso | Expertos | Código 8.192 | Registros 8.192 | Registros 64.000 | Segundos a 64.000 | Δ tok/s por IQ a 64.000 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 512 | Original | Originales | 1.272 | 1.275 | 1.261 | 50,75 | — |
| E | 512 | Original | Exactos | 1.289 | 1.289 | 1.275 | 50,18 | +1,13 % |
| C | 2.048 | Original | Originales | 1.355 | 1.350 | 1.341 | 47,74 | — |
| F | 2.048 | Original | Exactos | 1.383 | 1.379 | 1.369 | 46,76 | +2,11 % |
| I | 2.048 | Original | Rápidos | 1.528 | 1.524 | 1.511 | 42,35 | +12,72 % |
| M | 2.048 | K16 | Originales | 1.945 | 1.942 | 1.906 | 33,58 | — |
| J | 2.048 | K16 | Rápidos | 2.325 | 2.317 | 2.271 | 28,18 | +19,15 % |

- **Ganancia aislada.** A 64.000, cambiar solo los expertos ahorró 0,99 s con paridad y 5,39 s con la vía rápida. Sobre K16 se ahorraron 5,40 s. Es casi el mismo ahorro absoluto, con más peso relativo porque el denso ya tarda menos. Las ganancias por pareja de J frente a M fueron +19,09 % y +19,20 %. En las entradas de 8.192, F ganó un 2,03–2,15 % sobre C, I un 12,71–12,82 % sobre C y J un 19,36–19,53 % sobre M.
- **Paridad.** E y F coincidieron con A en las 12 pasadas medidas y en ambos calentamientos, incluidos los 262.144 logits finales, el estado recurrente, todas las filas KV, los IDs y la parada. En I los errores L2 relativos de logits frente a A fueron 0,161 en código y 0,104 y 0,118 en registros de 8.192 y 64.000. En código cambió el tercer ID. En registros coincidieron todos los IDs pese a las diferencias en logits, estado y KV. M y J cambiaron los IDs en las 12 pasadas medidas. No se compararon entre sí sus vectores completos de logits.
- **Respuestas.** Las 28 búsquedas recuperaron `595` y las 14 generaciones de código terminaron en EOS con las cinco llamadas de Python en el orden solicitado. Se comprobó el texto visible y su AST, sin ejecutar código generado. Se trata de tres entradas distintas con repetición, insuficientes para establecer equivalencia de calidad.
- **Decode.** En registros de 64.000, J emitió 44 IDs frente a 29 en M. El tiempo medio posterior al primer ID subió de 0,296 a 0,467 s. El ahorro conjunto en prefill más generación fue de 5,22 s. El estudio modifica exclusivamente la lectura de la entrada.

### Decisión para Tintero

Para una vía exacta probaría una implementación sencilla de permutación de signos a 512 y el método 3 a 2.048, con medición independiente de extremo a extremo antes de integrarla. La selección E/F medida aquí ofrece un incremento pequeño y consistente. Mantendría **el método 7 separado y optativo** mientras se amplía la evaluación de calidad con más tareas y continuaciones forzadas. El prototipo conserva los pesos GGUF y el enrutamiento del modelo. El código de producción y el servicio quedaron sin cambios.

**Estimación para el objetivo de Radiance.** A 3.222 tok/s, 64.000 tokens dispondrían de 19,86 s, unos 8,32 s menos que la media de J. Si los tiempos de calibración del método 7 se trasladaran íntegramente a esa petición, las dos proyecciones ocuparían `31 × 214,511 + 71,743 ≈ 6.722 ms`. Incluso eliminar ese coste estimado dejaría unos 21,46 s. Es una extrapolación con datos calientes. Conviene trazar J completo para priorizar denso, atención y otras operaciones. Los [3.222 publicados](RADIANCE.md) corresponden a otros pesos y protocolo.

## Qué consume el 28 %

En la [traza histórica](results.txt) de 65.536 tokens, los kernels de proyección de expertos sumaban **14,432 s de 51,307 s de kernels GPU** con lotes de 512. La subida de 768 a 4.096 canales consumía 7,701 s y la bajada a 768, otros 6,731 s. La cuantización, la planificación de rutas y la combinación final de expertos se contabilizaban aparte. El 28,13 % describe esa traza. La fracción cambia con el lote, el texto y la velocidad de los kernels densos.

El GGUF DMix-Q2_K de esta prueba tiene 28 capas MoE con 512 expertos y diez selecciones por token. Hay 19 matrices de subida IQ2_XS y nueve IQ2_XXS. En la bajada hay 18 IQ2_XXS y diez IQ3_XXS. Para este modelo, el [motor](../../src/nemochonk/projections.cuh) ya agrupa rutas por experto y usa WMMA INT8 de 16 × 16. Cada grupo corto de hasta cuatro rutas usa una vía directa. Los [umbrales adaptativos](../../docs/nemochonk/R9700_PROFILE.md#adaptive-iq2-and-iq3-expert-tiles) evitan gran parte del relleno.

La diferencia importante está en la reducción. El control enmascara alternativamente cada mitad de K16 y obtiene **dos productos de ocho**. Con ello puede reproducir la acumulación FP32 de las rutas escalares. El kernel rápido utiliza ambas mitades a la vez. IQ2_XS comparte escala cada 16 pesos. IQ2_XXS e IQ3_XXS la comparten cada 32, así que en estos dos formatos se acumulan dos productos enteros K16 antes de aplicar la escala. En ambos casos se respeta la escala de la activación Q8 de 32 elementos. Cambia dónde se redondea la suma.

## Calibración con activaciones reales

En [iq_probe.cuh](iq_probe.cuh) se interceptan las 56 proyecciones de cada entrada de calibración. Para cada proyección se reutilizan exactamente los mismos pesos, activaciones cuantizadas y rutas. Se comprueba que cada ruta aparece una vez, que el relleno va al final de cada grupo y que se escribe toda la salida. Se inicializa el destino con NaN y se compara con el control **antes** de medir. Solo la salida original avanza a la siguiente capa.

Las cifras en milisegundos son sumas de medianas por capa y dirección. Se hizo un calentamiento y cuatro rondas por variante con eventos HIP en el mismo stream. El orden rota con la capa y se invierte en rondas alternas. Cada medida incluye el reordenamiento de activaciones cuando existe. Excluye la instrumentación, las verificaciones, la cuantización común y la generación de rutas. Repetir una proyección favorece la reutilización de caché. Los tiempos de modelo completo se miden por separado.

| Método | Implementación en [iq_tiles.cuh](iq_tiles.cuh) | Lote 512 | Lote 2.048 |
| --- | --- | ---: | ---: |
| 0 | Control nativo | 113,411 | 387,797 |
| 1 | Signos con permutación de bytes RDNA4, 4 ondas | 109,557 | 375,362 |
| 2 | Como 1, con bucle sobre grupos y rejilla limitada a 256 en Y | 119,572 | 408,316 |
| 3 | Como 1, con activaciones y escalas contiguas por grupo | 111,303 | 364,749 |
| 4 | 8 ondas con lectura indirecta | 122,785 | 414,458 |
| 5 | 8 ondas con activaciones reordenadas | 113,033 | 369,542 |
| 6 | Una onda, producto completo, lectura indirecta | 83,609 | 276,823 |
| 7 | Una onda, producto completo y activaciones reordenadas | **71,743** | **214,511** |
| 8 | 4 ondas, producto K16 y lectura indirecta | 89,783 | 312,826 |
| 9 | 4 ondas, producto K16 y activaciones reordenadas | 82,701 | 261,645 |

Los métodos 1–5 conservan los dos productos de ocho, el árbol de reducción y el tratamiento directo de grupos cortos. Coincidieron bit a bit en los 3.486.515.200 valores FP32 comprobados por método en ambas entradas. Los métodos 6–9 alteran la acumulación. En 6 y 7 también se usa WMMA para grupos cortos. El método 7 modificó el 79,2 % de los valores pese a que su máximo error L2 relativo por proyección fue de 2,22 × 10⁻⁷ o menos. La tolerancia local por sí sola resulta insuficiente para decidir sobre la paridad del modelo.

### Selección por dirección y tipo

Para cada lote, dirección y tipo, se elige el menor tiempo acumulado entre 0–5 para la ruta exacta y entre 0–9 para la rápida. Si el ahorro es inferior al 2 % se conserva el control. Para otras longitudes se usa el control. El último bloque de 64.000 con lote de 2.048 tiene 512 tokens y utiliza la selección de 512.

| Lote | Dirección y formato | Control ms | Exacto ms (método) | Rápido ms (7) | Ahorro rápido |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | ↑ IQ2_XS | 41,335 | 39,734 (1) | 27,007 | 34,66 % |
| 512 | ↑ IQ2_XXS | 19,465 | 19,465 (0) | 10,107 | 48,08 % |
| 512 | ↓ IQ2_XXS | 33,518 | 32,282 (3) | 22,472 | 32,96 % |
| 512 | ↓ IQ3_XXS | 19,093 | 18,187 (1) | 12,157 | 36,33 % |
| 2.048 | ↑ IQ2_XS | 139,697 | 130,392 (5) | 80,409 | 42,44 % |
| 2.048 | ↑ IQ2_XXS | 64,265 | 62,434 (3) | 30,465 | 52,60 % |
| 2.048 | ↓ IQ2_XXS | 114,662 | 107,411 (3) | 66,096 | 42,36 % |
| 2.048 | ↓ IQ3_XXS | 69,173 | 63,904 (3) | 37,541 | 45,73 % |

- **Ruta exacta.** El tiempo combinado bajó a 109,669 ms (−3,30 %) y 364,142 ms (−6,10 %). La selección se hizo por tipo. A 512 el método 1 fijo fue prácticamente igual y ligeramente más rápido en conjunto. A 2.048 el método 3 fijo quedó a 0,61 ms del seleccionado. Estas pequeñas diferencias requieren más repeticiones antes de justificar un selector complejo.
- **Ruta rápida.** El método 7 ganó en los ocho grupos. Ahorró el 36,74 % y el 44,68 %. A 2.048 el cambio de 6 a 7 por sí solo pasó de 276,823 a 214,511 ms. Reordenar las activaciones una vez evitó repetir lecturas dispersas por cada bloque de 16 filas. Pasar de 9 a 7 también cambió el ancho de acumulación de XXS y la vía para grupos cortos, así que ese contraste no aísla únicamente el número de ondas.
- **Recursos compilados.** Según [los metadatos de gfx1201](gpu/iq/resources.csv), el núcleo del método 7 usa entre 65 y 102 VGPR y 0 bytes de LDS frente a 168 VGPR y 8 KiB de LDS en el control. El método 3 usa hasta 192 VGPR y registra un derrame en IQ2_XS. Son recursos estáticos. No se midió la ocupación efectiva.
- **Relleno.** A 512 había 3.991 grupos cortos de 13.767. La vía adaptativa calculaba 165.164 posiciones para 143.360 rutas útiles. A 2.048 hubo 4.147 grupos cortos de 41.451 y 606.506 posiciones para 573.440 rutas. Ahorrar solo relleno tiene menos margen al crecer el lote. El método 7 procesa las 220.272 y 663.216 posiciones físicas respectivamente y aun así ganó.

## Diseño de la prueba de extremo a extremo

Se usó la R9700 del .121, gfx1201 a 250 W, en una copia de `2257040a` con los cambios de investigación de esta carpeta. El GGUF SHA-256 `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0` quedó residente en un único proceso. El motor reservó 65.536 posiciones, 2.048 tokens de lote y 25.008 MiB de caché de expertos. Tras la carga quedaban 2.332.033.024 bytes libres. Se reservaron 116,875 MiB adicionales para activaciones ordenadas y escalas en todos los modos. La referencia de 320 MiB se liberó tras la calibración. El espacio de pesos densos comparte memoria con la salida de subida y no puede reutilizarse durante esa proyección.

Tras calibrar con coordenadas sintéticas distintas del ensayo, se calentaron todos los modos con 2.049 tokens. Las tres entradas medidas conservan los [hashes de IDs](gpu/iq/prompts.txt) de la [comparativa anterior](gpu/radiance/prompts.txt). Dos pasadas por modo y entrada en orden espejo. En cada una se reinició el modelo sin prefijo persistente. El cronómetro de prefill va desde antes del primer bloque hasta después de sincronizar los logits del último. El modelo ya está cargado. La verificación de estado, KV y logits, y la generación posterior, quedan fuera del cronómetro. Se controlaron posición y tráfico de expertos, con 280 búsquedas por posición y cero subidas.

La generación greedy siempre usó el motor original. El primer ID sale de los logits del prefill. Los demás usan la misma ruta de decode en todos los modos. Se registraron EOS o límite, todos los IDs y el primer desacuerdo. Cambiar la longitud generada puede reducir la duración de una respuesta sin acelerar el decode.

### Cierre de la reserva

El 27 de diciembre la pausa duró unos 14 minutos, de 11:17:49 a 11:31:54 CET. Solo estaba cargado Qwen4, sin actividad ni conexiones. Se confirmó antes de detenerlo y se comprobó la exclusividad durante la prueba. Pasó `nemochonk_hip_test`. La unidad transitoria cerró con éxito, devolvió el límite de potencia de 250 W a los 300 W encontrados al inicio, liberó el bloqueo y arrancó Qwen4. La temperatura máxima de unión muestreada fue de 103 °C, cerca del corte preventivo de 104 °C. Se verificaron el bloqueo del servicio, sus cuatro plazas, la API remota y el túnel mediante `estado.sh --health`. No hubo despliegue.

## Reproducción

Los CSV permiten verificar los cálculos sin GPU ni tokenizer. La opción `--gguf` comprueba además las respuestas visibles y clasifica el AST del código generado sin ejecutarlo. Requiere el entorno Python de [tools/nemochonk](../../tools/nemochonk).

```bash
study=research/mistral-nano
python3 -B "$study/analyze_iq.py"
python3 -B "$study/analyze_iq.py" --gguf "$gguf"
```

Para compilar otra copia en un directorio nuevo se necesita ROCm para gfx1201. Se usó AMD clang 23.0.0git, revisión `8f497e0992fb`. El generador hereda los controles del estudio de Radiance y solo añade el despacho experimental al ejecutable `bench_iq`.

```bash
study=research/mistral-nano
out=$(mktemp -d)
python3 -B "$study/stage_iq.py" "$out/src"
cmake -S "$out/src" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build "$out/build" --target bench_iq nemochonk_hip_test --parallel 4
python3 -B "$study/iq_inputs.py" "$gguf" > "$out/inputs.txt" 2> "$out/prompts.txt"
obj="$out/build/CMakeFiles/bench_iq.dir/src/nemochonk/engine_iq.hip.o"
/opt/rocm/llvm/bin/llvm-objdump --offloading "$obj"
/opt/rocm/llvm/bin/llvm-readobj --notes "$obj".0.hipv4-amdgcn-amd-amdhsa--gfx1201 \
  | python3 -B "$study/iq_resources.py" > "$out/resources.csv"
```

Solo en una R9700 disponible y reservada para la prueba, con un único dispositivo visible y el límite de potencia verificado, se ejecutan los binarios. En el .121 el procedimiento de la estación usa una unidad transitoria con tiempo máximo, restauración al salir y bloqueo exclusivo. Estos comandos describen la carga dentro de esa reserva. Se presupone una ruta absoluta en `gguf`.

```bash
(
  cd "$out" || exit 1
  unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR NEMO_MTP_B50
  export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
  ./build/nemochonk_hip_test && ./build/bench_iq "$gguf" 2048 < inputs.txt > prefill.csv
  # El binario deja la calibración en iq.csv.
)
```

El archivo [projections.csv](gpu/iq/projections.csv) corresponde a `iq.csv`. Los tiempos `t0…t3` están en ms. [prefill.csv](gpu/iq/prefill.csv) guarda segundos, IDs, motivos de parada y comparaciones contra la primera pasada de cada caso. Sus dos primeras filas incluyen toda la instrumentación de calibración y la siguiente entrada es el calentamiento. Se excluyen del rendimiento publicado. Al archivar se eliminaron los espacios al final de las filas.
