# Validación en la R9700 · Mistral 5 Nano

26 de diciembre de 2026 · [Estudio y antecedentes](README.md) · [Recalcular las tablas en CPU](analyze_gpu.py)

**Priorizaría el sufijo local como opción experimental para salidas repetitivas.** Aceleró el decode un 9,86 % en la serie original y un 2,72 % en seis casos nuevos. Las búsquedas nuevas perdieron un 1,05 %. Mantendría greedy como valor predeterminado hasta medir un conjunto mayor de conversaciones reales y probar la convivencia con la caché. La reducción Q6 de cuatro ondas aceleró el prefill del modelo completo alrededor del 0,66 %. Su beneficio absoluto fue de 21 ms en 4.032 tokens.

No hubo diferencias de IDs ni en los motivos de parada. Ambas mejoras se midieron por separado. Queda por validar su uso conjunto y su comportamiento en contexto largo.

## Qué se midió

Una Radeon AI PRO R9700 de 32 GB a 250 W en el servidor .121, objetivo HIP `gfx1201`, modo residente con 512 expertos por capa y 25.008 MiB de caché de expertos. Se verificó el SHA-256 completo del GGUF DMix-Q2_K de [la serie anterior](README.md#mediciones-históricas-y-pruebas-en-cpu). El motor corresponde a `42a4c0eb` con los ensayos de `4f258d8d` y la instrumentación de esta carpeta. No se usó la B50.

Los dos modos de decode comparten el mismo proceso, ventana de 4.096, bloques de 512, grafos HIP y reserva de una fila especulativa. Cada petición empieza desde cero. Para repetir el decode se restaura un único checkpoint tras el prefill del control. Se excluyeron carga de pesos, tokenización, restauración y HTTP. Hay una sola petición a la vez. El tiempo de prefill incluye los logits que producen el primer ID. El de decode incluye todos los pasos restantes y la sincronización final del dispositivo.

## Prefill

### Proyección Q6_K aislada

[Datos de 400 intervalos](gpu/q6.csv) con matrices reales del GGUF y activaciones sintéticas de semilla fija. El [microbenchmark](bench_q6.hip) comprobó igualdad byte a byte de las salidas FP32, finitud y ausencia de escrituras en el margen de las 16 combinaciones de tamaño y longitud. Tras calentar, se hicieron cinco rondas por combinación, cada una con empaquetado P y orden ABBA. Cada intervalo promedia ocho lanzamientos con eventos HIP. A usa ocho ondas, B cuatro secuenciales. Las dos proyecciones leen los mismos datos empaquetados.

| Matriz a 512 tokens | P, ms | A, ms | B, ms | Variación del tiempo B sobre A por ronda |
|---|---:|---:|---:|---:|
| 3.072 × 9.216 | 0,061 | 1,614 | 1,592 | −1,49 % [−1,68 a −1,02] |
| 3.072 × 4.608 | 0,040 | 0,733 | 0,721 | −1,61 % [−2,30 a −0,75] |
| 3.072 × 4.096 | 0,043 | 0,651 | 0,641 | −1,48 % [−2,83 a −0,72] |
| 4.096 × 3.072 | 0,046 | 0,644 | 0,638 | −0,68 % [−3,05 a −0,15] |

Se muestra la mediana de cinco rondas. Para la variación se calcula primero el cociente de los tiempos medios B/A de cada ronda y se indican los extremos entre corchetes. B tardó menos en 77 de 80 rondas entre 384, 385, 511 y 512 tokens. La mayor variación se dio en la primera matriz a 384 tokens, del −13,93 al −0,37 %. El control térmico, el orden fijo de las formas y la reutilización de datos calientes limitan la extrapolación.

### Prefill de todo el modelo

Cada caso tuvo un calentamiento con A y otro con B antes de las cuatro [pasadas cronometradas](gpu/prefill.csv). Se volvió a procesar todo el prompt, incluida la última fracción de bloque, sin reutilizar prefijos. En todas las pasadas coincidieron los 262.144 logits finales FP32 bit a bit con los del primer control. La comparación solo sustituye la proyección Q6_K en los bloques aptos para el empaquetado. El último control deja seleccionada la ruta original para la prueba de decode.

| Tokens de entrada | A, tok/s | B, tok/s | Cambio de tasa | Cambio por par | Ahorro medio |
|---:|---:|---:|---:|---:|---:|
| 2.047 | 1.228,81 | 1.236,84 | +0,65 % | +0,61 / +0,70 % | 10,82 ms |
| 4.032 | 1.280,63 | 1.289,17 | +0,67 % | +0,66 / +0,67 % | 20,84 ms |

Los dos pares favorecieron a B en ambas longitudes. La diferencia es pequeña respecto al tiempo total y ambos textos comparten relleno e instrucción. No se repitió el contexto de 65.536 tokens en esta ventana. Los 51,79 s del estudio histórico no permiten cuantificar el ahorro allí.

## Decode con una propuesta local

El [ensayo](bench_suffix.cpp) compara greedy (A) con [una propuesta por sufijo de al menos cuatro tokens](suffix_trial.hpp) y verificación de dos filas en el modelo completo (B). Ambos usan selección greedy. El segundo modo incluye construir y actualizar el índice de sufijos y revertir la segunda fila tras cada rechazo. Cada caso calienta A y B y mide ABBA. Las tasas dividen el total de pasos útiles por el tiempo acumulado en cada modo. El par 1 compara la primera A con la primera B y el par 2 la última A con la última B. Son dos repeticiones por modo, insuficientes para atribuir diferencias pequeñas al algoritmo.

[CSV de las 132 ejecuciones](gpu/decode.csv), incluidos los calentamientos. Los conteos de la tabla son por una ejecución completa de cada conjunto. Las filas de detalle son subconjuntos.

| Conjunto | Pasos útiles | Aciertos útiles / propuestas | Greedy, tok/s | Sufijo, tok/s | Cambio de tasa | Cambio por par |
|---|---:|---:|---:|---:|---:|---:|
| **Serie original, 16 casos** | 1.062 | 121/134 | 102,14 | 112,21 | **+9,86 %** | +9,85 / +9,87 % |
| Código corto | 382 | 38/44 | 104,59 | 113,60 | +8,61 % | +8,61 / +8,62 % |
| JSON | 198 | 28/30 | 104,63 | 118,22 | +12,99 % | +12,96 / +13,02 % |
| Cinco casos de frontera | 315 | 55/60 | 97,78 | 112,74 | +15,30 % | +15,30 / +15,30 % |
| Calentamiento de la serie, aritmética y registros | 167 | 0/0 | 102,35 | 102,27 | −0,08 % | −0,10 / −0,06 % |
| **Seis casos nuevos** | 434 | 16/24 | 104,34 | 107,18 | **+2,72 %** | +2,70 / +2,74 % |
| Código nuevo | 222 | 8/11 | 104,57 | 107,45 | +2,75 % | +2,72 / +2,77 % |
| Conversación | 158 | 8/10 | 104,53 | 108,77 | +4,06 % | +4,03 / +4,09 % |
| Búsqueda de registros | 54 | 0/3 | 102,87 | 101,80 | −1,05 % | −1,04 / −1,05 % |

**Cuánto se ahorra.** En la serie original el tiempo medio acumulado de decode bajó de 10,398 a 9,464 s. En los casos nuevos bajó de 4,159 a 4,049 s. Si se suma a ambos modos el mismo prefill de control medido una vez por caso (16,104 y 1,702 s respectivamente), el ahorro estimado de tiempo interno completo es del **3,52 % y del 1,88 %**. Esta suma excluye el calentamiento extra de los algoritmos y las pasadas repetidas. No se midió latencia HTTP.

**Qué cuesta una propuesta.** En la serie original un paso individual dentro de B costó 9,775 ms de media. Las llamadas al verificador de dos filas tardaron 11,762 ms al acertar y 11,671 ms al fallar, 11,753 ms en conjunto. Un acierto útil entrega dos IDs y un rechazo solo uno. Los 13 rechazos por pasada están incluidos en el tiempo total de B. El retroceso copia estado de forma asíncrona. Su coste con sincronización explícita fue 0,119 ms por rechazo en el calentamiento. En las rondas medidas su finalización puede recaer en el paso siguiente. No se debe volver a sumar ese tiempo. El CSV distingue en `rollback_ms` la llamada sincronizada en la pasada −1 del tiempo de envío en las pasadas 1 y 2.

En las entradas de 2.046 a 2.049 tokens el coste medio de verificación fue de 12,417 a 12,449 ms. Con 4.032 llegó a 12,559 ms. La comparativa no muestra un salto de latencia al cruzar el selector de 2.048. En los seis casos nuevos la media fue 11,214 ms, con ocho rechazos por pasada. La nueva tarea de TypeScript perdió el 0,37 % al fallar sus dos propuestas. La tarea Python ganó un 6,07 % con ocho aciertos de nueve.

**Contraste con la simulación.** Las 121 propuestas útiles de la serie original coinciden con la [predicción en CPU](README.md#1-sufijo-local-con-una-propuesta-y-verificación-completa). Para calcular el coste de equilibrio se prorratea el tiempo de A por paso de cada caso, se multiplica por propuestas más aciertos útiles y se divide la suma por el número total de propuestas. Para estimar el coste efectivo por ventana se descuenta de ese presupuesto el ahorro de tiempo medido de B antes de dividir. Ambas cifras incluyen el impacto del trabajo que queda en serie, por lo que son estimaciones. En la serie original se obtienen 18,765 ms de equilibrio y 11,798 ms efectivos. En los casos nuevos, 15,955 y 11,364 ms. Con pocas coincidencias hay poco margen de ahorro aunque el verificador sea rápido.

**Paridad.** En las seis pasadas por caso coincidieron todos los IDs, la posición final, el motivo de parada y el contador de subidas de expertos, que permaneció a cero. La serie histórica contenía 19.646 tokens de entrada y 1.078 de salida, ocho finales EOS y ocho por límite. Los seis casos nuevos sumaron 1.807 de entrada y 440 de salida, dos finales EOS y cuatro por límite. En los casos históricos terminados por EOS se usó como tope la longitud grabada más uno. Esto permite distinguir una parada real de la llegada al límite.

### Controles y alcance

- [Pruebas numéricas HIP](../../tests/nemochonk_cuda_test.cu) superadas. Con [check_mtp.cpp](../../tools/nemochonk/check_mtp.cpp) se compararon 36 filas completas del vocabulario, con cero diferencias bit a bit. Se usaron prefijos de 42, 2.047 y 2.049 tokens con seis IDs forzados cada uno, aceptación, rechazo y continuación. El control también comprueba los estados de prefill. Este ensayo independiente utiliza el kernel Q6 original.
- Los prefijos de frontera repiten la misma instrucción de programación tras cantidades distintas de relleno. Los [seis casos adicionales](extra_cases.py) cubren dos tareas de código, dos explicaciones y dos búsquedas de registros. Se comparan con la primera pasada greedy de cada petición. La igualdad entre modos verifica reproducibilidad, sin evaluar la calidad de las respuestas.
- GCC 15 avisó sobre el tamaño de destino en `SuffixDraft::copy_edit` al especializar para un solo ID. La copia está limitada por el espacio restante. El replay de las 16 peticiones y una [prueba sintética de edición](check_suffix.cpp) con 111.108 consultas pasaron con AddressSanitizer y UndefinedBehaviorSanitizer en CPU. Conviene mantener una prueba del límite de escritura antes de integrar la ruta en el servidor.
- Las pruebas no cubren muestreo, otros criterios de parada, concurrencia, cancelación, restauración entre conversaciones ni compatibilidad con cachés persistentes. Se mantuvo intacto el motor de producción.

## Ventana y restauración

La validación ocupó dos pausas el 26 de diciembre de 2026, hora de Madrid. Antes de cada una se comprobó que la R9700 estuviese reservada exclusivamente por Qwen4, sin solicitudes, cola ni conexiones. Se verificaron identidad, procesos, memoria, actividad, consumo y bloqueo. Se usaron unidades transitorias de usuario, con restauración al salir y vigilancia de otros clientes.

- **06:04:09–06:04:52.** Tras la prueba de logits, la lectura de VRAM hecha 28 ms después de finalizar el proceso aún marcaba 30,41 GB. No había clientes. La protección abortó antes de iniciar el siguiente binario y restauró el servicio.
- **06:05:29–06:08:05.** Tras verificar de nuevo ambas API y la inactividad, se esperó la liberación de la memoria y se ejecutó solo el binario pendiente con el A/B del modelo completo. La pausa terminó con Qwen4 activo y el bloqueo de nuevo en su poder.

La comprobación final de la API remota y el túnel local devolvió Qwen4 listo, visión activa, cuatro plazas y contexto de 260.096. Se conservó el límite de 250 W.

## Reproducción

Para verificar las tablas con Python 3.10+ basta con ejecutar `python3 research/mistral-nano/analyze_gpu.py` desde la raíz. Lee los CSV locales, valida el diseño y los conteos de la serie histórica y emite también los intervalos y costes por grupo. No abre conexiones ni utiliza HIP.

[stage.py](stage.py) crea un directorio nuevo con una copia de fuentes y una selección del kernel que se compila solo en `bench_suffix`. El resto de los objetivos conserva el código original. La siguiente preparación usa CMake, Ninja, ROCm, Python con `regex`, la ruta del modelo en `GGUF` y el registro optimizado de la [serie histórica](README.md#reproducción-y-siguiente-validación) en `AFTER`. También se puede generar ese registro con la [receta de control](../../docs/nemochonk/R9700_PROFILE.md#resident-hip-comparison).

```bash
set -eo pipefail
out=$(mktemp -d)
study=research/mistral-nano
c++ -O2 -std=c++20 -Isrc -fsanitize=address,undefined -fno-omit-frame-pointer \
  "$study/check_suffix.cpp" -o "$out/check_suffix"
"$out/check_suffix"
python3 "$study/stage.py" "$out/ab"
cmake -S "$out/ab" -B "$out/bin" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C "$out/bin" -j4 bench_q6 nemochonk_hip_test nemochonk_mtp_check bench_suffix
python3 "$study/audit.py" --fixtures "$AFTER" > "$out/cases.txt"
python3 "$study/extra_cases.py" "$GGUF" > "$out/extra.txt"
cat "$out/cases.txt" "$out/extra.txt" > "$out/all.txt"
awk '$1==42||$1==2047||$1==2049 {if (seen[$1]++) next; printf "%d", $1;
  for(i=4;i<=3+$1+6;i++) printf " %d",$i; print ""}' "$out/cases.txt" > "$out/forced.txt"
```

Solo con la GPU autorizada, libre, seleccionada por UUID y bajo el bloqueo de la guía local, ejecutar en esa misma shell. En el .121 la pausa y la restauración de Qwen4 se gestionan fuera de los binarios. Esperar a que el controlador haya liberado la VRAM entre procesos.

```bash
unset NEMO_MTP_B50 NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR
export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$out/bin/nemochonk_hip_test"
"$out/bin/bench_q6" "$GGUF" > "$out/q6.csv"
"$out/bin/nemochonk_mtp_check" "$GGUF" 1 < "$out/forced.txt"
"$out/bin/bench_suffix" "$GGUF" < "$out/all.txt" > "$out/decode.csv" 2> "$out/engine.log"
{ echo n,pass,paired,ms; sed -n 's/^PP,//p' "$out/engine.log"; } > "$out/prefill.csv"
python3 "$study/analyze_gpu.py" "$out"
```
