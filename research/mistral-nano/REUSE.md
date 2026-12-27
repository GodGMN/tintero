# Reutilización de pesos IQ2 entre bloques de rutas

27 de diciembre de 2026 · [Mistral 5 Nano](README.md) · [Control K16 e índice disperso](TILES.md) · [Datos del ensayo](gpu/reuse)

**En entradas de 8.192 tokens, compartir pesos IQ2 mejoró el rendimiento activo del prefill entre un 7,89 % y un 9,02 %.** Permitir hasta cuatro bloques por onda superó a usar solo parejas en los dos textos y los dos sentidos del orden. Las pausas térmicas impiden afirmar una velocidad sostenida. Los datos se comparan con el mismo protocolo, frente al prototipo de K16 e IQ rápido que ya modifica los logits respecto a producción.

| Entrada | Modo | Tiempo activo | Rendimiento activo | Cambio | Tiempo con pausas |
| --- | --- | ---: | ---: | ---: | ---: |
| Código | J · control | 3,243 s | 2.526 tok/s | — | 5,046 s |
| Código | P · parejas | 3,026 s | 2.707 tok/s | +7,16 % | 4,830 s |
| Código | B · hasta cuatro | 2,974 s | 2.754 tok/s | +9,02 % | 4,778 s |
| Registros | J · control | 3,240 s | 2.529 tok/s | — | 5,246 s |
| Registros | P · parejas | 3,054 s | 2.682 tok/s | +6,07 % | 4,909 s |
| Registros | B · hasta cuatro | 3,003 s | 2.728 tok/s | +7,89 % | 4,857 s |

Cada tasa divide 8.192 por la media de dos tiempos activos. Con B se ahorraron 268 ms en código y 237 ms en registros. La ganancia en rendimiento activo por pareja de pasadas fue +10,51 % y +7,55 % en código, +8,53 % y +7,25 % en registros. La duración de las pausas puede variar con la temperatura. Se conservan las [pasadas completas](gpu/reuse/control.csv) y los [tiempos por bloque](gpu/reuse/pace_control.csv).

## Qué se comparte

Cada token activa diez expertos. Tintero ya reúne las rutas de cada experto en bloques de 16. En IQ rápido, cada onda de 32 hilos calcula 16 filas de salida para uno de esos bloques. Dos ondas que trabajan sobre bloques del mismo experto vuelven a decodificar los mismos códigos, signos y escalas IQ2.

[El prototipo](reuse.cuh) conserva los pesos GGUF originales. Una onda decodifica un fragmento y lo usa inmediatamente con las activaciones de uno, dos o cuatro bloques consecutivos. Mantiene ocho acumuladores FP32 independientes por hilo y bloque. Los productos enteros abarcan 16 pesos para IQ2_XS y 32 para IQ2_XXS. Se conserva el orden de las operaciones y se escribe cada resultado en su posición original. La vía de IQ3 permanece intacta.

Se aprovecha el recuento por experto del agrupador original para construir dos listas de trabajo en el espacio temporal de los índices, ya libre al terminar la atención. El modo de parejas divide cada serie en grupos de dos y, si hace falta, un bloque suelto. El de cuatro descompone los restos de tres en dos más uno. Un bloque parcialmente lleno puede compartir pesos con otro del mismo experto. Las posiciones de relleno no escriben resultados. Las dos proyecciones usan el mismo orden de rutas aunque se elijan anchos distintos.

## Calibración independiente con el modelo real

Se usaron los primeros 2.560 tokens de la entrada de coordenadas del [estudio anterior](gpu/tiles/prompts.txt), en un bloque de 2.048 y una cola de 512. Hay 19 matrices IQ2_XS y nueve IQ2_XXS de subida, 18 IQ2_XXS de bajada y diez IQ3_XXS de bajada. En cada una de las 92 proyecciones IQ2 se comparó el kernel anterior con seis variantes. Los ID 1–3 admiten dos bloques y los ID 4–6 admiten cuatro. Cada terna usa desenrollados de K de 1, 2 y 4, respectivamente. El ID 0 es el control.

[El comprobador](reuse_probe.cuh) contrasta las listas generadas por la GPU con los IDs de experto del enrutador. Exige que cada ruta aparezca exactamente una vez, que todos los bloques de un grupo compartan experto y que los huecos sean finales. Después de inicializar el destino con NaN, contrasta cada salida con la referencia bit a bit. **Cero diferencias en 19.739.443.200 comparaciones FP32** de los seis candidatos. Solo se propaga el resultado de referencia a la capa siguiente.

Se registran seis rondas de eventos HIP tras el calentamiento con entradas reales, rotando e invirtiendo el orden y dejando pausas fuera del cronómetro. Los [microensayos](gpu/reuse/reuse.csv) miden el producto y la escritura de resultados con las activaciones ya empaquetadas. El motor completo incluye además la creación de las listas, el empaquetado y la combinación de expertos. Se suman las medianas de cada proyección por lote, formato y dirección. El [plan](gpu/reuse/reuse.txt) recoge lote, columnas de entrada, tipo GGUF e ID ganador para parejas, grupos de cuatro y elección global. La elección global exige un ahorro superior al 2 % para abandonar el control.

| Lote | Producto | Control | Mejor con parejas | Mejor hasta cuatro | Selección global | Ahorro |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 2.048 | Subida IQ2_XS | 73,53 ms | 55,75 ms | 52,21 ms | 4 bloques, ×2 | 29,00 % |
| 2.048 | Subida IQ2_XXS | 27,62 ms | 22,56 ms | 21,06 ms | 4 bloques, ×1 | 23,75 % |
| 2.048 | Bajada IQ2_XXS | 56,50 ms | 41,55 ms | 36,14 ms | 4 bloques, ×2 | 36,04 % |
| 512 | Subida IQ2_XS | 26,01 ms | 20,97 ms | 21,14 ms | 2 bloques, ×4 | 19,37 % |
| 512 | Subida IQ2_XXS | 9,63 ms | 8,68 ms | 8,72 ms | 2 bloques, ×2 | 9,95 % |
| 512 | Bajada IQ2_XXS | 19,91 ms | 16,56 ms | 15,81 ms | 4 bloques, ×2 | 20,57 % |

**Resultado negativo.** Con cuatro bloques, desenrollar ×4 perjudicó los tres productos. En la subida IQ2_XXS de 2.048 se pasó de 27,62 a 55,33 ms. Los [metadatos del compilador](gpu/reuse/resources.csv) muestran 183 registros vectoriales por hilo en esa variante, 137 en la ganadora y 102 en el control. No hubo derrames de registros. No se midió la ocupación efectiva.

## Cobertura en los textos de evaluación

En código de 8.192 tokens, el 68,81 % de los bloques pudo agruparse de cuatro en cuatro. En registros de esa longitud, el 70,66 %. Esos bloques contienen el 78,70 % y el 80,70 % de las rutas válidas, respectivamente. Los grupos sueltos tienden a estar menos llenos, aunque WMMA sigue calculando una matriz completa para cada bloque de 16. Los [recuentos por capa](gpu/reuse/coverage_control.csv) coinciden en ambas pasadas de B.

En los [64.000 tokens](gpu/reuse/coverage.csv) se observaron 1.298.506 bloques en las 28 capas de expertos y 17.920.000 rutas válidas. El 83,00 % de los bloques admite parejas y el 70,40 % admite grupos de cuatro. Estos últimos cubren el 80,55 % de las rutas. En la cola de 512 tokens las parejas cubren el 79,31 % de las rutas y los grupos de cuatro el 53,21 %.

Al contar por separado las proyecciones IQ2 de subida y bajada y aplicar el plan de cada una, las decodificaciones lógicas de una matriz pasan de 2.137.183 a 878.516 (−58,89 %). Es un cálculo sobre las rutas observadas. No mide bytes leídos de VRAM ni aciertos de caché.

## Captura de 64.000 tokens

| Suma de tiempos de kernels | Control J | Optimizado B | Reducción |
| --- | ---: | ---: | ---: |
| IQ2_XS de subida | 2,420 s | 1,725 s | 28,71 % |
| IQ2_XXS de subida | 0,900 s | 0,680 s | 24,49 % |
| IQ2_XXS de bajada | 1,858 s | 1,175 s | 36,74 % |
| **Total de productos IQ2** | **5,178 s** | **3,580 s** | **30,86 %** |
| IQ3_XXS de bajada | 1,043 s | 1,042 s | 0,10 % |
| Agrupación de rutas | 18,9 ms | 21,6 ms | −14,36 % |
| Todos los kernels del prefill | 23,881 s | 22,311 s | 6,57 % |

La [traza por bloque](gpu/reuse/kernels.csv) muestra un ahorro en IQ2 en los 31 bloques completos, con mediana del 31,04 % y rango del 30,69 % al 31,28 %. En la cola de 512 se ahorró el 18,19 %. Formar las dos listas costó 2,7 ms más en toda la petición. El número de lanzamientos, 58.267 en cada brazo, y los kernels de K16 e índice se mantuvieron.

**La captura larga no demuestra una mejora de latencia de extremo a extremo.** En una pasada por modo, el [tiempo de pared](gpu/reuse/ranges.csv) subió de 96,150 a 99,812 s. El tiempo sin kernels ni copias subió de 72,260 a 77,492 s. Se añadieron pausas internas de refrigeración dependientes de la temperatura y se ejecutó primero J. No se aislaron el efecto del orden y el de las esperas internas. No se deduce una tasa continua de tokens a partir de la suma de tiempos de GPU.

Los 19 ensayos completados entre ambas series, incluidos los calentamientos, coincidieron con la máscara 501 archivada en los SHA-256 de los 262.144 logits finales, del estado y de la caché KV activa. También coincidieron los ID greedy y la causa de parada. El calentamiento alcanzó el límite de ocho tokens y las otras entradas terminaron en EOS con 158, 23 y 44 ID para código, registros cortos y largos.

**Decisión.** Conservaría la selección por forma para la siguiente prueba. Empezaría por repetir el contexto largo con orden invertido y refrigeración estable antes de proponer un cambio de producción. Entre los productos restantes destaca la bajada IQ3_XXS, que aún ocupa 1,042 s y utiliza la misma agrupación de rutas. Sería el siguiente candidato para compartir pesos.

## Diseño del ensayo en la R9700

Se partió de la revisión `8d291e34` y de su [plan K16 e índice](gpu/tiles/plan.txt). El GGUF DMix-Q2_K de NemoChonk 95B-A7B tiene SHA-256 `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0`. La prueba usó una R9700 gfx1201 del .121 con límite de 250 W, contexto de 65.536, expertos residentes y lotes de 2.048. Se comprobó el hash del modelo antes de la reserva. Se mantuvieron los pesos, los perfiles y el servicio de producción sin modificaciones.

- J usa el prototipo anterior, máscara 501. P añade solo el plan de parejas (2549). B permite elegir entre el control, parejas o grupos de cuatro por forma (8693). B coincide con la opción de hasta cuatro en todas las proyecciones con lote 2.048. Para 512 prefiere parejas en las subidas. No se repite una configuración de cuatro fija que duplicaría B en las dos entradas de 8.192.
- Tras calentar con 2.049 tokens en orden JPB, se usó JPBBPJ para código y JBPPBJ para los registros cortos. Cada pasada empieza sin prefijo reutilizado. Se verifican 280 consultas de experto por posición y ninguna subida de pesos. Se miden dos pasadas por modo sin perfilador en cada texto de 8.192. La captura aparte con rocprofv3 usa JB en calentamiento y contexto largo. El decode mantiene la ruta anterior.
- En las pruebas de 8.192 se registra por cada bloque la duración de `model.forward` y de la sincronización de GPU que lo completa. Las esperas, la lectura de sensores y la escritura del CSV quedan fuera del tiempo activo. El tiempo de pared de cada prefill incluye las pausas entre bloques. Ambos intervalos excluyen la preparación anterior al primer bloque y las comprobaciones y generación posteriores al último. Los recuentos por experto se escriben en la GPU durante el agrupado y se leen en CPU después del prefill de B.
- El control J se compara con el mismo protocolo de pausas y sincronizaciones. Cambian la frecuencia de arranque y las condiciones térmicas frente al estudio anterior. Con dos repeticiones por entrada se pueden comprobar los dos sentidos del orden, sin establecer la variabilidad entre sesiones o máquinas.

### Incidencias y protección del servicio

El primer intento encontró una clave ausente al consultar el plan del índice para una cola de 512 tokens a 2.560 posiciones. El estudio anterior solo había calibrado la cola de 512 en contexto largo. Se descartó la calibración parcial y se usó el índice original **solo en la entrada de calibración** (máscara 1141). En la segunda ejecución se completó el plan IQ2 y se activó la protección preventiva de 104 °C durante el calentamiento posterior. Se conservó la calibración completa y se descartaron esos tiempos de calentamiento.

Para la evaluación se reutilizó el objeto HIP compilado y el plan guardado, cambiando el programa anfitrión para espaciar las llamadas. [El control de pausas](reuse_pace.hpp) espera al menos 600 ms y comprueba que el sensor del punto caliente marque como máximo 56 °C al iniciar cada bloque. Si no enfría en el plazo previsto, aborta. Las dos series de 8.192 terminaron antes de que el corte externo de 104 °C volviese a activarse durante el primer bloque de la entrada larga. Se archivaron solo las pasadas terminadas. No se obtuvo una medida continua de 64.000.

La captura de 64.000 se realizó en otra copia, con el mismo plan y pausas adicionales dentro de `forward`. En bloques de 512 o más, al final de las capas impares con FFN se sincroniza el stream y se espera en intervalos de 100 ms hasta que el sensor marque 62 °C o menos. Las capas sin FFN omiten ese punto de pausa. Se bajó el corte externo a 100 °C. El campo `active_s` del [registro instrumentado](gpu/reuse/pace.csv) incluye por ello las esperas internas. Para esta captura se comparan los tiempos de ejecución de los kernels obtenidos mediante rocprofv3.

Antes de cada reserva se comprobó que la R9700 del .121 estaba inactiva, sin peticiones, colas, conexiones ni clientes ajenos a la unidad de usuario de Qwen4. Se repitieron los controles antes de detenerla. Se usaron unidades transitorias con tiempo máximo, bloqueo exclusivo con `flock -n`, vigilancia de clientes y restauración en la salida aun si se cortaba SSH. Tras cada intento se verificaron las API remota y por túnel. En la última captura el máximo muestreado fue de 91 °C. El servicio recuperó su bloqueo a las 23:05 del 27 de diciembre (Madrid) y volvió a responder con `ready=true`. Los datos originales se conservaron en el .121 en `/mnt/ai/tintero/benchmarks/nano-reuse-8d291e34.IJ7ZO5J4`, con las series en `complete`, `paced` y `trace64`.

## Reproducción

Para auditar los resultados archivados basta Python 3.10+ y la rama completa. Ejecutar `python3 -B research/mistral-nano/analyze_reuse.py` desde la raíz. El [analizador](analyze_reuse.py) reconstruye el plan, comprueba los tokens y hashes del experimento anterior, la cobertura de rutas y la correspondencia entre los kernels lanzados y los seleccionados.

Para regenerar las dos copias y las entradas se necesita el [entorno de NemoChonk](../../tools/nemochonk), el GGUF en la variable `gguf` como ruta absoluta y la cadena HIP del [ensayo anterior](TILES.md). Se usaron ROCm 10 y AMD clang 23.0.0git. Los ID del ensayo se verificaron contra los hashes de [tiles_inputs.py](tiles_inputs.py). En el .121 se reutilizó su archivo tokenizado.

```bash
set -euo pipefail
s=$PWD/research/mistral-nano
out=$(mktemp -d)
mkdir "$out/inputs"
python3 -B "$s/tiles_inputs.py" "$gguf" "$out/inputs" > "$out/inputs/prompts.txt"
python3 -B "$s/reuse_inputs.py" "$out/inputs/control.in" "$out" > "$out/prompts.txt"
cp "$s/gpu/tiles/plan.txt" "$out/"
for variant in short long; do
    flags=()
    if [[ $variant == long ]]; then flags=(--trace64); fi
    python3 -B "$s/stage_reuse.py" "$out/$variant" "${flags[@]}"
    cmake -S "$out/$variant" -B "$out/build-$variant" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
        -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
    cmake --build "$out/build-$variant" --target bench_profile nemochonk_hip_test --parallel 3
done
```

Las siguientes son las cargas de trabajo dentro de una reserva exclusiva con supervisión térmica externa y una sola GPU visible por UUID. En el .121 se aplica además el procedimiento local de exclusividad, límite temporal y restauración. El sensor debe corresponder al punto caliente de esa GPU. La calibración se puede sustituir por los archivos `reuse.csv` y `reuse.txt` de la rama para repetir la selección archivada.

```bash
(
    cd "$out"
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR NEMO_MTP_B50
    export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export NANO_REUSE_SENSOR=$(realpath /sys/bus/pci/devices/0000:03:00.0/hwmon/*/temp2_input)
    ./build-short/nemochonk_hip_test
    ./build-short/bench_profile "$gguf" < cal.in > cal.csv
    ./build-short/bench_profile "$gguf" --replay < control.in > control.csv
    mv pace.csv pace_control.csv
    mv coverage.csv coverage_control.csv
    ./build-long/nemochonk_hip_test
    /opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --marker-trace \
        -d "$out/trace" -o nano -f csv -- "$out/build-long/bench_profile" "$gguf" --replay \
        < trace.in > trace.csv
)
```

En CPU, después de liberar la reserva, reducir los eventos y comprobar los resultados.

```bash
obj=$out/build-short/CMakeFiles/bench_profile.dir/src/nemochonk/engine_profile.hip.o
llvm=/opt/rocm/llvm/bin
"$llvm/llvm-objdump" --offloading "$obj" >/dev/null
"$llvm/llvm-readobj" --notes "$obj".0.hipv4-amdgcn-amd-amdhsa--gfx1201 \
    | python3 -B "$s/reuse_resources.py" > "$out/resources.csv"
python3 -B "$s/reduce_profile.py" "$out/trace" "$out"
python3 -B "$s/analyze_reuse.py" "$out"
```
