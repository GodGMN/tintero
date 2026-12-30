# IQ3_XXS en la R9700 · reutilizar pesos entre bloques del mismo experto

27 de diciembre de 2026 · NemoChonk 95B-A7B DMix-Q2_K · rama de investigación

**Con 64.000 tokens, reutilizar los pesos IQ3_XXS redujo el tiempo de estas diez proyecciones un 36,93 % y el tiempo activo del prefill completo un 2,08 %.** La variante elegida procesa hasta cuatro bloques de 16 rutas por onda, con desenrollado ×2. IQ3 ya representaba una fracción pequeña del trabajo, el 4,66 % de los tiempos de kernel. Ahora representa el 3,01 %.

El resultado respalda conservar esta variante en el prototipo. Para mejorar más el prefill merece la pena centrar el siguiente perfil en K16. Ocupa 6,236 s de los 21,813 s de kernels del caso largo (28,59 %). Solo la forma 3.072 × 9.216 consume 1,641 s, más del doble que todas las proyecciones IQ3 juntas. No se ha desplegado ningún cambio.

## Medición con el modelo completo

J ya incluye K16 por forma, el índice disperso y la reutilización IQ2. B añade IQ3. Cada celda de tiempos muestra **J → B** en segundos, con la media de dos pasadas por variante en los textos cortos y una por variante en el largo. Un ahorro positivo significa que se tardó menos.

| Entrada | Tiempo IQ3 | Ahorro IQ3 | Todos los kernels | Tiempo activo del prefill | Ahorro activo | Prefill con pausas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Código · 8.192 | 0,1312 → 0,0832 | 36,56 % | 2,746 → 2,694 | 2,927 → 2,935 | −0,26 % | 11,185 → 11,191 |
| Registros · 8.192 | 0,1309 → 0,0817 | 37,54 % | 2,747 → 2,693 | 2,940 → 2,877 | 2,13 % | 11,200 → 11,133 |
| Registros · 64.000 | 1,0395 → 0,6556 | 36,93 % | 22,284 → 21,813 | 23,745 → 23,252 | 2,08 % | 97,332 → 93,713 |

- **Contexto largo.** Las 320 proyecciones IQ3 ahorraron 384 ms. Fueron más rápidas en los 31 lotes completos (mediana del ahorro 37,08 %, rango 36,10–38,01 %) y en la cola de 512 tokens (18,46 %). Los demás kernels ahorraron en conjunto 87 ms, aunque sus planes eran los mismos. De los 493 ms de mejora activa total, solo los 384 ms están localizados en los kernels modificados. Los 3,62 s de diferencia de pared incluyen pausas térmicas distintas.
- **Entradas cortas.** Los [kernels de prefill](gpu/iq3/kernels.csv) en conjunto tardaron un 1,87 % menos en código y un 1,96 % menos en registros. En código, el rendimiento activo varió un −2,04 % y un +1,59 % por pareja. En registros ganó un 2,46 % y un 1,90 %. El [intervalo entre la sincronización de un lote y la copia del siguiente](gpu/iq3/gaps.csv), descontando la pausa programada, sumó 96,3 ms en la primera pasada de código (B) frente a 1,0–1,1 ms en las demás. También hubo 21,2 ms en la primera de registros (J). Se mantienen todas las pasadas. La traza no determina el origen de esa variación.
- **Paridad.** En las [12 pasadas](gpu/iq3/trace.csv), incluidas las dos de calentamiento, coincidieron los SHA-256 de los 262.144 logits finales, del estado y de la caché KV con el prototipo IQ2 archivado. Coincidieron todos los IDs greedy y las paradas. Calentamiento llegó al límite de 8 tokens y las otras tres entradas terminaron en EOS con 158, 23 y 44 tokens, respectivamente. El [analizador](analyze_iq3.py) comprueba también los recuentos de rutas y las variantes de kernel lanzadas durante el prefill y descarta el uso del kernel nuevo en decode.

**Alcance.** El 2,08 % de ahorro activo equivale a un 2,12 % más de rendimiento en ese par de pasadas instrumentadas. Las pausas térmicas y el perfilador impiden convertirlo en una tasa sostenida o sumarlo a porcentajes históricos. La comparación es con el prototipo rápido anterior, que ya cambia los logits frente a producción. No se ha establecido paridad con producción ni se ha medido una mejora del decode.

## Qué cambia en el motor

NemoChonk 95B-A7B DMix-Q2_K usa IQ3_XXS (tipo GGUF 18) solo en diez proyecciones de bajada de expertos, de 4.096 a 768 columnas. Corresponden a los bloques 14, 15, 17–20 y 22–25 del GGUF. Las demás proyecciones de expertos son IQ2. El [kernel experimental](reuse.cuh) mantiene el formato de 98 bytes por cada 256 pesos. Decodifica los índices, signos y escala de un fragmento una vez por onda de 32 hilos y usa esos pesos con uno, dos o cuatro bloques de 16 rutas **del mismo experto**. Cada grupo de 32 pesos se acumula con dos WMMA de enteros antes de aplicar las escalas en el orden FP32 anterior.

Se reutilizan las listas de trabajo ya construidas para la subida IQ2. Los restos de tres bloques se resuelven como dos más uno. Un bloque parcialmente lleno solo escribe posiciones válidas. Las matrices originales, el empaquetado Q8 y la asignación de rutas no cambian. Fuera de los lotes 2.048 y 512 el motor sigue por la vía anterior. La [copia instrumentada](stage_iq3.py) activa la variante mediante `NANO_REUSE_IQ3`. El experimento IQ2 original queda disponible.

En los 64.000 tokens se contaron 459.829 bloques de 16 rutas para las diez proyecciones. El 71,18 % de los bloques y el 80,72 % de las rutas válidas admiten grupos de cuatro. Hay 81.831 grupos de cuatro, 29.385 parejas restantes y 73.735 bloques sueltos. Eso elimina el 59,78 % de las decodificaciones lógicas de pesos respecto a una onda por bloque. Es un recuento de operaciones. El tráfico real de memoria depende también de las cachés. [Cobertura por bloque y capa](gpu/iq3/coverage.csv).

## Calibración y verificación

- **CPU.** El [oráculo escalar](iq3_host.cpp) usa pesos del GGUF real y activaciones Q8 sintéticas permutadas. En cada capa se comprueban 16 filas con 13 expertos y entre 1 y 65 rutas por experto, incluyendo los límites de los grupos de 16. El [extractor](iq3_host.py) permite ejecutar en CPU la lógica del kernel emulando las instrucciones WMMA enteras. Las seis variantes coincidieron bit a bit en [461.760 salidas FP32](gpu/iq3/host.csv).
- **GPU.** Se usaron 2.560 tokens independientes de las entradas de evaluación, repartidos en 2.048 y 512. La máscara 1141 conserva el índice original solo durante la calibración, por la [clave ausente en la cola corta](REUSE.md). Se mantiene el plan IQ2. El [comprobador](reuse_probe.cuh) valida los grupos frente al enrutador, inicializa cada destino con NaN y contrasta todas las salidas con la referencia. **Cero discrepancias en 1.179.648.000 comparaciones FP32** de las seis variantes. Solo se propaga el resultado del control.
- **Selección.** Se midieron el producto y la escritura de resultados con eventos HIP, activaciones empaquetadas y seis rondas rotando e invirtiendo el orden después del calentamiento. Se sumó la mediana de cada capa y se exigió más de un 2 % de ahorro [para elegir una variante](gpu/iq3/iq3.txt). Los tiempos en milisegundos se obtienen del [registro completo](gpu/iq3/iq3.csv). Los factores indican cuánto se desenrolla el bucle interior sobre K.

| Lote | Control | Parejas ×1 | ×2 | ×4 | Hasta cuatro ×1 | ×2 | ×4 | Mejor ahorro |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.048 | 33,69 | 30,68 | 26,16 | 25,91 | 23,37 | **22,12** | 55,09 | 34,34 % |
| 512 | 12,78 | 11,07 | 9,12 | 9,06 | 8,85 | **8,59** | 17,01 | 32,84 % |

**Resultado negativo.** Con hasta cuatro bloques, desenrollar ×4 empeoró los dos tamaños. En 2.048 fue un 63,52 % más lento que el control. Los [metadatos](gpu/iq3/resources.csv) muestran 98 registros vectoriales por hilo en el control, 191 en la ganadora ×2 y 181 en la ×4, sin derrames. Esas cifras por sí solas no explican la regresión.

## Condiciones del ensayo

Una R9700 gfx1201 del .121 a 250 W y un único proceso instrumentado con rocprofv3. Se partió de `c7788eb7`. Se verificó el SHA-256 del GGUF `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0`. Contexto de 65.536, expertos residentes, reinicio sin prefijo en cada pasada, 280 búsquedas de expertos por posición y cero cargas adicionales de pesos. Se calentó con 2.049 tokens en orden JB. El [orden de evaluación](gpu/iq3/prompts.txt) fue BJJB en código, JBBJ en registros y BJ en contexto largo. El control J (8693) es la variante B del [estudio IQ2](REUSE.md). B (25077) añade solo el bit 16384 para IQ3. Los planes [K16 e índice](gpu/iq3/plan.txt) e [IQ2](gpu/iq3/reuse.txt) se conservaron byte por byte.

El [registro de tiempos](gpu/iq3/pace.csv) separa las pausas entre lotes y las internas. Se esperan al menos 600 ms y un punto caliente de 56 °C o menos antes de cada lote. En lotes de 512 o más, al final de las capas impares con FFN se sincroniza el stream y se espera en intervalos de 100 ms hasta alcanzar como máximo 62 °C. El tiempo activo suma `forward_s − cooling_s`, conserva las sincronizaciones e incluye el coste del perfilador. El tiempo de pared de prefill añade las pausas internas y entre lotes y excluye la inicial. Durante el decode se intercalan también pausas. Solo se verifica la salida de esa fase.

Antes de reservar se verificaron la identidad PCI y el UUID de la R9700, los procesos y clientes, el bloqueo, la memoria, la carga y la ausencia de solicitudes, colas y conexiones. Se esperó a que Qwen4 terminara de atender las consultas y se repitieron los controles inmediatamente antes de pausarlo. Solo se detuvo su unidad de usuario. La unidad transitoria, con tiempo máximo, tomó el bloqueo exclusivo con `flock -n` y vigiló clientes y temperatura con corte preventivo a 100 °C. El máximo muestreado fue de 82 °C. Pasó `nemochonk_hip_test`. Finalizado el proceso, se liberó el bloqueo y se restauró Qwen4 automáticamente. A las 23:38 del 27 de diciembre (Madrid) el servicio estaba activo, con su bloqueo recuperado y `ready=true` por la API remota y el túnel. El límite seguía en 250 W. Los originales están en el .121 en `/mnt/ai/tintero/benchmarks/nano-iq3-c7788eb7.VrVdy1zQ`.

## Reproducción

Para comprobar las medidas archivadas sin GPU basta con ejecutar `python3 -B research/mistral-nano/analyze_iq3.py` desde la raíz con Python 3.10+. La opción `--host-only` comprueba los datos del oráculo, los metadatos y los planes anteriores y calcula la cobertura histórica. No ejecuta de nuevo el C++.

Para reproducir el ensayo se necesita el [entorno de NemoChonk](../../tools/nemochonk), el GGUF en la variable `gguf` como ruta absoluta y la cadena HIP del [ensayo IQ2](REUSE.md). Se usaron ROCm 10 y AMD clang 23.0.0git. Los archivos tokenizados de IQ2 se pueden reutilizar si se verifican sus firmas. En tal caso, usar su directorio en lugar de `$out/prior` y omitir los pasos con `tiles_inputs` y `reuse_inputs`.

```bash
set -euo pipefail
s=$PWD/research/mistral-nano
out=$(mktemp -d)
mkdir "$out/prior" "$out/inputs"
python3 -B "$s/tiles_inputs.py" "$gguf" "$out/inputs" > "$out/inputs/prompts.txt"
python3 -B "$s/reuse_inputs.py" "$out/inputs/control.in" "$out/prior" > "$out/prior/prompts.txt"
python3 -B "$s/iq3_inputs.py" "$out/prior" "$out" > "$out/prompts.txt"
cp "$s/gpu/reuse/"{plan,reuse}.txt "$out/"
python3 -B "$s/iq3_host.py" "$out/iq3_wave.inc"
g++ -std=c++20 -O2 -ffp-contract=off -I"$out" -Isrc "$s/iq3_host.cpp" -o "$out/iq3_host"
echo layer,routes,compared > "$out/host.csv"
"$out/iq3_host" "$gguf" >> "$out/host.csv"
python3 -B "$s/stage_iq3.py" "$out/study"
cmake -S "$out/study" -B "$out/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build "$out/build" --target bench_profile nemochonk_hip_test --parallel 3
obj=$out/build/CMakeFiles/bench_profile.dir/src/nemochonk/engine_profile.hip.o
llvm=/opt/rocm/llvm/bin
"$llvm/llvm-objdump" --offloading "$obj" >/dev/null
"$llvm/llvm-readobj" --notes "$obj".0.hipv4-amdgcn-amd-amdhsa--gfx1201 \
    | python3 -B "$s/reuse_resources.py" --iq3 > "$out/resources.csv"
```

Solo dentro de una reserva exclusiva con supervisión externa, límite de tiempo y restauración automática. Seleccionar una sola GPU por UUID en `ROCR_VISIBLE_DEVICES` y usar su sensor de punto caliente. La dirección PCI del ejemplo corresponde al .121. Se ejecutan la calibración y las evaluaciones en un único proceso.

```bash
(
    cd "$out"
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR NEMO_MTP_B50
    export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export NANO_REUSE_SENSOR=$(realpath /sys/bus/pci/devices/0000:03:00.0/hwmon/*/temp2_input)
    ./build/nemochonk_hip_test
    /opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --marker-trace \
        -d "$out/trace" -o nano -f csv -- "$out/build/bench_profile" "$gguf" \
        < trace.in > rocprofv3.out
)
```

Tras devolver la GPU, excluir del perfil la pasada de calibración y analizar en CPU.

```bash
grep -v '^cal,' "$out/rocprofv3.out" > "$out/trace.csv"
python3 -B "$s/reduce_profile.py" "$out/trace" "$out"
python3 -B "$s/iq3_gaps.py" "$out" > "$out/gaps.csv"
python3 -B "$s/analyze_iq3.py" "$out"
```
