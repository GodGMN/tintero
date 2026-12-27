# Mistral 5 Nano en Tintero · prefill y decode

26 de diciembre de 2026 · [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · código revisado en `42a4c0eb`.

**[Reutilización de pesos IQ3_XXS en la R9700](IQ3.md).** Con 64.000 tokens, compartir los pesos entre hasta cuatro bloques del mismo experto redujo el tiempo de las diez proyecciones IQ3 un 36,93 % y el tiempo activo del prefill un 2,08 % frente al prototipo con reutilización IQ2. En 8.192 tokens mejoró en registros y quedó casi igual en código. Se conservaron las salidas del prototipo anterior. Las pruebas incluyeron perfilado y pausas térmicas.

**[Reutilización de pesos IQ2 entre bloques del mismo experto](REUSE.md).** En entradas de 8.192 tokens, procesar hasta cuatro bloques por onda mejoró el rendimiento activo entre un 7,89 % y un 9,02 % sobre K16 por forma e índice disperso. Las pausas térmicas impiden comparar estos tiempos con las tasas sostenidas de los ensayos anteriores.

**[K16 por forma e índice disperso en la R9700](TILES.md).** Con 64.000 tokens, el prefill pasó de 2.565 a 2.606 tok/s (+1,58 %) en el mismo binario. Ajustar el trabajo por onda aportó un 1,05 % y seleccionar las claves en tres pasadas un 0,50 % por separado. Se conservó la puntuación original. Las salidas coincidieron con el prototipo rápido anterior.

**[Perfil conjunto de K16 e IQ rápido en la R9700](PROFILE.md).** Con 64.000 tokens, el prototipo pasó de 2.272 a 2.569 tok/s (+13,09 %). Compartir las compuertas recurrentes aportó la mayor ganancia. Las otras mejoras fueron desenrollar K16, paralelizar la convolución respetando el orden FP32 y fusionar la cuantización con el reordenamiento de los expertos. La paridad se comprobó frente a K16 con IQ rápido.

**[Expertos IQ2 e IQ3 en la R9700, 27 de diciembre](IQ.md).** Con 64.000 tokens y el mismo lote de 2.048, la vía exacta mejoró el prefill un 2,11 % y la rápida un 12,72 %. Al combinar la vía rápida con K16 denso se alcanzaron 2.271 tok/s, un 19,15 % más que con K16 solo. La vía rápida cambia los logits y sigue aislada del motor de producción.

**[Validación del 26 de diciembre en la R9700](GPU.md).** El sufijo local de un token aceleró el decode un 9,86 % en los 16 casos históricos y un 2,72 % en seis casos nuevos. En búsqueda de registros perdió un 1,05 %. La proyección Q6_K secuencial de cuatro ondas mejoró el prefill completo un 0,65–0,67 %. Coincidieron los IDs y las razones de parada. Los cambios siguen aislados del motor de producción.

**[Validación de los lotes grandes, la fusión y K16](R9700_RAD.md).** Con 64.000 tokens, el lote de 2.048 ganó un 6,36 % con paridad exacta frente a 512. K16 con lote de 4.096 pasó de 1.264 a 1.929 tok/s y cambió las secuencias de salida. La fusión de proyecciones no aceleró las dos entradas de 8.192. [Comparación con Radiance](RADIANCE.md).

Para una lectura nueva de 65.536 tokens sigue siendo prioritario reducir el prefill. En la prueba larga de código, leer la entrada consumió 51,79 de los 53,83 s de la primera respuesta. El borrador B50 ahorró 0,17 s de generación, casi todo absorbido por el coste adicional del prefill. En ediciones con historial compartido, la mayor mejora ya disponible proviene de restaurar prefijos.

## Mediciones históricas y pruebas en CPU

[Resultados recalculados](results.txt) con [audit.py](audit.py) sobre registros del servidor .121 de los días 19 a 22 de diciembre. Esta primera fase combinó ejecuciones históricas, simulación en CPU, análisis de traza y compilación estática para `gfx1201`. La [validación posterior en GPU](GPU.md) se hizo en una copia aislada.

**Condiciones.** Una Radeon AI PRO R9700 de 32 GB a 250 W, Ryzen 9 9900X, 32 GB DDR5, ROCm 10.0, HIP 7.15. [DMix-Q2_K](../../docs/nemochonk/README.md) de 30.691.576.064 bytes, SHA-256 `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0` según el registro de carga. Bloques de 512, 14.336 pares de expertos residentes, una solicitud a la vez. El formato combina densas Q6_K, auxiliares Q8_0 y expertos IQ2/IQ3. El nombre del fichero no describe todas sus matrices.

**Medición.** Prefill (PP) = suma de tokens de entrada nuevos / suma de segundos de prefill. Decode (TG) = suma de (salidas − 1) / suma de segundos de generación. El primer token sale de los logits del prompt. Tiempos internos sin carga de pesos, tokenización ni HTTP. TTFT mide la espera hasta el primer token y se informa aparte. «Frío» se refiere a prefijos, con el modelo ya cargado.

### Una R9700 sin borrador

| Medición | PP tok/s | TG tok/s | Qué representa |
|---|---:|---:|---|
| [PR 248](https://github.com/GodGMN/tintero/pull/248), base `c8768716` | 277,28 | 64,25 | Primer motor HIP residente |
| Misma serie, `d69318de` | **1.226,58** | **101,73** | 4.096 posiciones, 16 peticiones con calentamiento |
| Mismo candidato sin calentamiento | 1.230,45 | 101,80 | Las 15 restantes |
| Candidato con `IK2_RAM_GB=0` | 1.217,84 | 101,02 | Otro proceso, mismas 16 peticiones |
| Código con 65.536 tokens | 1.265,42 | 94,16 | Una lectura y tres generaciones de 192 IDs |
| Recuperación con 65.536 tokens | 1.261,60 | 93,69 | Una lectura y once generaciones de 29 IDs |

En el A/B de 4.096 coincidieron los 19.646 IDs de entrada, 1.078 de salida y 16 finales. Hubo 1.062 pasos de decode, cero reutilización y cero subidas de expertos. PP + TG pasó de 87,38 a 26,46 s. Los factores 4,42× y 1,58× describen cambios ya integrados. Se excluyeron los ensayos incompletos de la [PR 239](https://github.com/GodGMN/tintero/pull/239). En 64 Ki se reservaron 256.000 posiciones y se restauró el mismo prefijo tras la primera generación. Los controles de ajuste son de revisiones anteriores a la integración. Repetir exactamente la misma salida no da una distribución de tareas.

El [ensayo de capacidad de 332.768 tokens](../../docs/nemochonk/R9700_PROFILE.md#long-context-memory-and-verification) dio 516,4 PP y 52,8 TG con kernels anteriores. Se agotaron los 32 tokens de salida antes de responder. Es una prueba de cabida, insuficiente para inferir la calidad o la velocidad actual a 325 Ki.

### Cuándo compensa la B50

[Política MTP y verificación](../../docs/nemochonk/B50_MTP.md#acceptance-based-drafting) con 8.192 posiciones y solapamiento `auto`. Cada columna de TG usa el mismo subconjunto en los cinco modos. Los dos últimos grupos se miden por separado de las 16 peticiones principales.

| Borrador | PP 16 | TG 16 | PP + TG 16, s | TG código | TG JSON | TG registros | TG muestreo y prefijo (8) | TG estrés (2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apagado | 1.217,00 | 101,85 | 26,570 | 104,52 | 104,37 | **99,62** | **99,63** | **97,86** |
| 1 continuo | 1.202,88 | **121,28** | **25,089** | **131,50** | 133,46 | 97,45 | 88,77 | 76,03 |
| 1 adaptativo | 1.200,49 | 119,12 | 25,280 | 127,92 | **133,53** | 95,91 | 98,19 | 94,39 |
| 3 continuos | 1.207,63 | 73,36 | 30,745 | 80,01 | 74,78 | 55,03 | 45,39 | 38,36 |
| 3 adaptativos | 1.204,21 | 76,92 | 30,122 | 85,40 | 74,64 | 58,89 | 72,05 | 71,70 |

Las tasas están en tok/s. Se verificaron los 1.735 IDs y finales de las 26 peticiones por modo. Con un borrador continuo se aceptaron 446 de 617 propuestas en las 16 principales. El 19,1 % más de TG solo recortó un **5,6 % del tiempo total**. El ensayo de estrés fuerza la distribución con sesgos. La política se afinó usando estos casos.

Con 65.536 tokens, un borrador continuo dio 103,02 TG en código y 88,08 en recuperación. Con pausas adaptativas dio 102,91 y 89,69. Para código, los tiempos completos del primer turno fueron 53,825 s sin borrador, 53,855 s continuo y 53,807 s adaptativo. Tratar como empate por haber una sola lectura en frío por modo. Mantendría MTP apagado por defecto y ofrecería un paso para código con salidas largas o prefijo repetido. Una decisión automática debería comparar milisegundos por ID útil, incluyendo espera, verificaciones fallidas y reparación, además de la tasa de aceptación.

### Caché y sesgo de medida

En los [40 casos de la PR 290](https://github.com/GodGMN/tintero/pull/290), los tres procesos produjeron las mismas respuestas. El motor anterior reutilizó 64.673 de 270.181 tokens. Con 512 MiB de caché de host se reutilizaron 225.920. El prefill acumulado bajó de 165,74 a 37,59 y 37,62 s y el decode se mantuvo en 97 tok/s. Medianas de TTFT, con un control y dos procesos nuevos agrupados, en ms.

| Caso | Antes | Con caché |
|---|---:|---:|
| Continuar incluyendo toda la respuesta | 472 | 359 |
| Continuar omitiendo el razonamiento | 421 | 428 |
| Editar último turno | 6.079 | 380 |
| Editar después de una respuesta | 5.995 | 293 |
| Chat nuevo con mismo sistema | 3.597 | 729 |
| Alternar conversaciones | 6.901 | 291 |

Con B50 solo se conserva el último prompt. Combinar el ahorro de esta tabla con la mejora MTP sobrestimaría el resultado.

**Precaución para repetir la PR 248.** [Replay en CPU](replay.cpp) con la clase `PrefixCache` actual, tamaños reales y copias de datos simuladas. El valor predeterminado reutilizaría 1.536 tokens en cada una de las entradas de 2.048, 2.049 y 4.032, más 512 y 2.713 en la segunda ronda. Son 7.833 de 19.646. [El lector del benchmark](../../tools/nemochonk/bench.py) exige cero y abortaría en el primer acierto. Con `TINTERO_NANO_PREFIX_MIB=0`, `TINTERO_NANO_PREFIX_TURN=0` y sin persistencia se reprodujeron cero en las 16. El checkpoint del último prompt sigue permitiendo la verificación separada. Usar la [receta de control](../../docs/nemochonk/R9700_PROFILE.md#resident-hip-comparison) también para la fase sin borrador de las comparaciones MTP.

## Resultados de otros motores

| Motor y hardware | Entrada | Salida de un flujo | Límites de la comparación |
|---|---|---|---|
| [llama.cpp Vulkan, WumboLabs](https://wumbolabs.dev/evaluations/nemochonk-nano-95b-a7b-preview/#performance), 1× R9700 | Mediana 974,41 tok/s con 3.692 tokens, TTFT 3,813 s | 106,03 tok/s | [UD-IQ2_XXS, 16 Ki, 3 repeticiones, 25 salidas](https://github.com/WumboLabs/evaluations/blob/e6bf68a4e863add99dcce782c21d0a95fa66101b/models/nemochonk-nano-95b-a7b-preview/events/nemochonk-nano-r9700-vulkan-ordinary/website-publication.json). Ventana corta y pesos diferentes. |
| [Radiance HIP](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/docs/NEMOCHONK.md#benchmarks), 1× R9700 | Mediana **3.222 tok/s** en la [prueba «64.000»](RADIANCE.md), sin IDs publicados | 77,2 tok/s ponderados, 77,9 en código y 67 en chat | MXFP4/BF16 por niveles, KV FP8, hasta 4.096 tokens por lote y MTP adaptativo de hasta 4. Prefijo frío, temperatura 1 y cinco pases por categoría. PP y TG proceden de tareas distintas. |
| [TensorFold HIP, revisión 03e39d5c](https://github.com/jayleaton/mistral5-nano-r9700-tensorfold#results), 2× R9700 a 300 W | 11.852 tok/s en la prueba «64K» con unos 47.497 tokens reales | 234,5 tok/s ponderados | TP2, MTP3, BetterBench 0.6.1 con 40 ejecuciones. Dos GPU, otro formato y método de temporización. |
| [SGLang](https://docs.sglang.io/cookbook/autoregressive/Mistral/Mistral-5#2-benchmarks), 4× GB300 | TTFT bruto 41,5 ms y token cero 35,2 ms sin MTP | 492,6 tok/s sin MTP y 455,1 con NEXTN de 3 pasos | TP4, W4A8, KV FP8, entrada 1.024 y salida 256, concurrencia 1. TTFT incluye costes adicionales al prefill. |
| [vLLM en DGX Spark GB10](https://forums.developer.nvidia.com/t/mistral-5-nano-95b-on-a-single-dgx-spark-49-4-tok-s-c1-201-2-c10-138-9-100k-0-custom-cuda-0-0195-kld/393119) | Sin PP comparable en esta prueba | 25,7 → 49,4 tok/s | Receta comunitaria con cambios simultáneos de precisión, borrador y procesamiento de la respuesta. |

La referencia más cercana en longitud de entrada y tarjeta es Radiance. La diferencia justifica investigar el procesamiento por bloques y la ruta de matrices densas. **No se encontró un A/B público en la misma R9700 con el SHA de DMix, las mismas secuencias y los mismos límites.** En el [A/B existente de Tintero y llama.cpp con DMix](../../docs/nemochonk/RESULTS.md#dmix), la segunda ronda en una L4 limitada a 10.600 MiB libres dio 98,61/24,74 y 79,61/12,78 tok/s (PP/TG), respectivamente. Hubo 342 y 347 pasos de decode y descarga parcial de expertos.

## Dónde invertir en prefill

Reprocesé con [summarize_hip.py](../../tools/nemochonk/summarize_hip.py) la última traza disponible de 64 Ki con la fusión de residuales, sin MTP. El directorio lleva el nombre `35360818` pero los tres archivos de motor, kernels y proyecciones archivados coinciden por SHA-256 con `d1306cc8`. El perfil corresponde a esa etapa, anterior a las rutas de verificación de dos filas y a la caché actual. Los controles sin instrumentación duraron 51,764 s en PP y 10,615 ms por paso de TG. La traza duró 52,207 s y 11,914 ms por paso. Los porcentajes siguientes dividen duraciones de kernels de una misma fase. Excluyen pausas entre lanzamientos y trabajo de CPU.

| Prefill · 225.443 ejecuciones de kernels | Tiempo GPU | Cuota |
|---|---:|---:|
| Q6_K denso | 22,084 s | 43,04 % |
| Empaquetar pesos y entradas Q6_K | 1,436 s | 2,80 % |
| Proyecciones de expertos IQ2/IQ3 | 14,432 s | 28,13 % |
| Recurrencia GDP | 4,079 s | 7,95 % |
| Atención | 2,235 s | 4,36 % |
| Índice | 2,149 s | 4,19 % |
| Todos los kernels | 51,307 s | 100 % |

El índice subió de 136 a 908 ms entre el primer y el último tramo de 16 Ki. Al explorar contextos mayores conviene volver a perfilar. Si se recortara el tiempo de Q6_K denso un 20 % dejando fijo lo demás, la tasa relativa de kernels subiría un 9,4 % según `1/(1 − 0,43043 × 0,20)`. El mismo supuesto en expertos da un 6,0 %. Son escenarios de sensibilidad.

### 1. Reducción exacta para Q6_K empaquetado

El [kernel actual](../../src/nemochonk/projections.cuh#L598) ya usa INT8 WMMA, empaquetado desde 384 tokens y cuatro productos enmascarados para conservar el redondeo. La forma 3.072 × 9.216 consumió 6,005 s en 4.096 llamadas. Siguiendo la idea de reducir parciales entre grupos de hilos de [MARLIN, sección 3.4](https://arxiv.org/html/2408.11743v1), [q6_waves.hip](q6_waves.hip) empareja las particiones `w` y `w+4`, conserva los acumuladores independientes y hace la primera suma en registros. La cuadrícula se conserva y el bloque pasa de `(32,8)` a `(32,4)`.

| Ensamblado de AMD Clang 23, gfx1201 | LDS por bloque | VGPR por hilo | Scratch por hilo | Occupancy del compilador |
|---|---:|---:|---:|---:|
| Control empaquetado | 32 KiB | 113 | 0 B | 12 |
| 4 ondas intercaladas | 16 KiB | 192 | 112 B | 8 |
| 4 ondas secuenciales | 16 KiB | 145 | 0 B | 9 |

**Descarto la variante intercalada como primera opción.** El compilador generó accesos a memoria privada. La secuencial evita esos volcados y reduce el tráfico lógico de LDS de 64 a 32 KiB por baldosa. Todavía aumenta los registros y reduce la ocupación estimada. La [comparación cronometrada](GPU.md#prefill) mide el efecto en el kernel y en el modelo completo.

[Prueba CPU](check_q6.cpp) de las 129 longitudes de 384 a 512 con una escritura por elemento y de 32.768 reducciones con igualdad bit a bit. La prueba cubre la indexación de salida y el árbol de sumas. El ensayo posterior en la R9700 comprobó también las salidas FP32 y los logits finales. Sustituir los cuatro productos por un único K16 escalado dio 9644,1904296875 frente a 9644,189453125 en un ejemplo de una sola partición. Se conserva el enmascarado.

### 2. Expertos y recurrencia

- **MoE.** [MegaBlocks](https://arxiv.org/abs/2211.15841) estudia el trabajo desperdiciado por relleno en expertos. Tintero ya [adapta las baldosas](../../docs/nemochonk/R9700_PROFILE.md#adaptive-iq2-and-iq3-expert-tiles). Con 512 tokens, [project_routes](../../src/nemochonk/projections.cuh#L754) reserva hasta 800 grupos por capa para evitar leer en CPU el contador. En la muestra de 56 capas hubo 27.058 grupos activos de 44.800 posibles. El 39,6 % de huecos sale pronto y no equivale a ese porcentaje de tiempo. Probar un límite de 256 o 384 en Y y recorrer grupos con paso `gridDim.y`, preservando el orden de las rutas y sincronizando antes de reutilizar LDS. Medir ambas proyecciones y la distribución de rutas.
- **GDP.** En [32 capas recurrentes](../../src/nemochonk/kernels.cuh#L380) se aplican tres actualizaciones por token. Primero probaría precalcular el decaimiento y las tres sigmoides una vez por cabeza y token. La alternativa [DeltaProduct](https://arxiv.org/abs/2502.10297) con [factorización WY por bloques en Radiance](https://github.com/constantix/radiance-nemochonk/blob/2e093e9f6dd8a21a7a5914a89a6573b47cab0e95/libr4d/r4d_gdp.hip#L1-L32) paraleliza la preparación y deja un recorrido secuencial más corto. Su orden de acumulación cambia. Comprobar estado, restauración y logits por separado.

## Dónde invertir en decode

A 64 Ki hubo 308 pasos y 199.276 ejecuciones de kernels, 647 por paso. La suma fue 8,990 ms por paso. Los kernels densos con Q6_K (incluidos los que también hacen Q8_0, enrutado o residuales) consumieron 5,036 ms, el 56,02 %. Aparte, la cabeza de vocabulario y argmax consumió 1,034 ms (11,50 %), los expertos 1,082 ms (12,04 %) y el índice más Split-KV 0,873 ms (9,71 %).

La cabeza lee lógicamente `3072 × 262144 × 210 / 256 = 660.602.880` bytes de pesos por paso. Dividir por 1,034 ms da unos 639 GB/s frente a [640 GB/s nominales](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html). Es un cociente de bytes útiles y tiempo de kernel. Sin contadores de caché y DRAM no demuestra saturación. El motor ya devuelve el ganador en ocho bytes. Priorizaría amortizar una lectura entre dos filas.

### 1. Sufijo local con una propuesta y verificación completa

[Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html) justifican verificar candidatos por bloques. [SuffixDecoding](https://arxiv.org/abs/2411.04975) usa patrones previos como fuente de candidatos. Aquí ensayé una sola propuesta y un índice por petición, sin compartir historiales. En [CUDA](../../src/nemochonk/protocol.cpp#L184) hay especulación por sufijo. En [HIP](../../src/nemochonk/protocol_hip.cpp#L345) se accede al verificador mediante el trabajador B50. Activar la opción CUDA no basta en HIP.

[Simulación](suffix_trial.hpp) con `SuffixDraft` real, seguimiento de ediciones, sin pausas, greedy y EOS 2. El índice solo ve el prompt y tokens ya emitidos. Se consulta el ID grabado después de proponer. En un fallo se deshace la segunda fila. El paso adicional solo cuenta si la respuesta continúa.

| Longitud mínima | Propuestas | Aciertos útiles | Pasos que quedan en serie | Coste medio de equilibrio por pareja |
|---|---:|---:|---:|---:|
| 6 | 113 | 102 | 847 | 18,875 ms |
| 4 | 134 | 121 | 807 | 18,825 ms |

El 90,3 % de acierto con mínimo 4 cubre 255 de 1.062 pasos. Los 121 aciertos se reparten entre JSON (28), código (38) y las cinco variantes de la misma instrucción de código con relleno (55). En aritmética y búsqueda de registros no hubo propuestas. La muestra contiene repeticiones.

Estimación del umbral con los tiempos medios por petición. Sumar `TG_ms_i × (propuestas_i + pasos_ahorrados_i) / pasos_i` da 2.522,556 ms para las 134 ventanas. Dividir entre 134 incluye en el presupuesto cualquier coste extra de búsqueda, verificación, rechazo y mantenimiento del índice. A 14 ms efectivos por ventana la simulación daría 108,45 tok/s, a 20 ms daría 100,22 frente a 101,73. Los [11,49 ms históricos](../../docs/nemochonk/B50_MTP.md#two-row-verification-on-gfx1201) proceden de parejas forzadas tras 512 tokens. La [medición en HIP](GPU.md#decode-con-una-propuesta-local) contrasta esta predicción con propuestas reales.

[bench_suffix.cpp](bench_suffix.cpp) prepara ese A/B fuera del servidor HTTP, reservando una sola ancla de 30,19 MiB y sin trabajador B50. Comparte el bucle con la simulación. Antes de integrar habría que separar la reserva de anclas de la política de prefijos, sincronizar `prefix.decoded` tras cada rechazo y probar cancelación, cambio de turno y restauración. Mantener el modo experimental restringido a greedy residente hasta validar el resto.

### 2. Vocabulario del borrador B50

[FR-Spec](https://arxiv.org/abs/2502.14856) restringe la proyección del borrador a tokens frecuentes. [DynaSpec](https://arxiv.org/abs/2510.13847) estudia la pérdida de cobertura fuera del corpus. [Radiance](https://github.com/constantix/radiance-nemochonk/blob/2e093e9f6dd8a21a7a5914a89a6573b47cab0e95/arch/mistrallarge5/mistrallarge5.cpp#L611-L650) toma por defecto los primeros 49.152 de una [lista de 131.072 IDs](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance/blob/58aadd75f4b2c5b00d24129f86cfce85125955dc/draft-vocab.txt). Comparé el conjunto fijo con añadir los IDs 0–999 y las últimas 128 salidas ya vistas de esa respuesta. Cobertura de los tokens posteriores al primero, sin repetir el segundo proceso de caché.

| Filas frecuentes | Serie 16 fija | Serie 16 ampliada | Serie 40 fija | Serie 40 ampliada | Q8_0 ampliado como máximo |
|---|---:|---:|---:|---:|---:|
| 32.768 | 957/1.062 | 1.001/1.062 | 2.857/3.224 | 2.944/3.224 | 105,51 MiB |
| 49.152 | 996/1.062 | **1.026/1.062** | 2.987/3.224 | **3.028/3.224** | 156,51 MiB |
| 65.536 | 1.006/1.062 | 1.034/1.062 | 3.063/3.224 | 3.088/3.224 | 207,51 MiB |

La [ruta actual](../../src/nemochonk/mtp_b50.cpp#L385) considera 262.144 filas INT4, 384 MiB de códigos más 48 MiB de escalas y 6,375 MiB para volver a puntuar 2.048 candidatos Q8_0. Una tabla de 49.152 filas Q8_0 ocupa 153 MiB. Son bytes lógicos por propuesta. Hay que medir la actualización de la lista, las lecturas dispersas y el coste de consultar la B50. La cobertura de la lista ampliada fue del 96,6 % y 93,9 %. Un token incluido puede no ganar. **Cobertura y aceptación son métricas distintas.** La verificación del modelo principal debe conservar todo el vocabulario.

### 3. Contextos por encima de 256.000

[DecodeGraphs](../../src/nemochonk/engine_hip.cu#L216) y [el selector de índice](../../src/nemochonk/kernels.cuh#L743) terminan en 256.000 posiciones visibles. Por encima se pierden la reproducción del grafo y el selector paralelo. Mantendría ese tramo y añadiría otro hasta 332.800. [Modelo de CPU](check_index.cpp) del histograma de 11+11+10 bits, desempate y compactación estable. La estructura ampliada necesita 674.352 de los 1.048.576 bytes de logits disponibles por fila. Coincidieron 27/27 selecciones con ordenación parcial, incluidos empates y ceros con signo. Falta comprobar captura, acceso causal, estado tras retroceso y margen de VRAM. Probar sin MTP al límite de memoria.

## Reproducción y siguiente validación

Desde la raíz, `python3 research/mistral-nano/audit.py` compila y ejecuta los dos controles sintéticos en CPU. Requiere Python 3.10+ y C++20. Con un directorio de registros como argumento adicional, comprueba los conteos y la paridad, procesa el perfil con el analizador del proyecto, mide cobertura y ejecuta las simulaciones en CPU. No abre conexiones ni lanza inferencia. Los [resultados agregados](results.txt) se incluyen sin historiales, pesos o volcados del perfil.

Para reproducir el análisis completo, conservar estas rutas relativas al directorio de registros de Tintero en el servidor .121. Copiar siguiendo los enlaces simbólicos. El nombre del directorio puede referirse a la revisión de partida de la compilación.

```text
nemo-hip-da29e364/split-c8768716-cOWHhv/base1.jsonl
nemo-review-d366ab67-jMmfis/{after,resident}.jsonl
nemo-accept-5c7f0f00-N8Nq5S/bench.jsonl
nemo-accept-5c7f0f00-N8Nq5S/{profile,code64-auto,mtp64}/control.jsonl
nemo-async-ef3f5a95-2mxbt0/{code64-target,code64-auto,mtp64}/control.jsonl
nemo-cache-build-GGVAK8/gpu/{original7,nuevo7,nuevo8}.out
nemo-remaining-35360818-Uy0xhM/profile/{control.jsonl,trace.jsonl,nemo_kernel_trace.csv,nemo_hip_api_trace.csv}
```

Añadir [draft-vocab.txt](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance/resolve/58aadd75f4b2c5b00d24129f86cfce85125955dc/draft-vocab.txt) en la raíz de la copia. El script valida su SHA-256. Para obtener el ensamblado con ROCm sin lanzar kernels, ejecutar en Bash desde la raíz del código.

```bash
out=$(mktemp -d)
study=research/mistral-nano
flags=(-O3 -std=gnu++20 -DNDEBUG -DSTRATA_USE_HIP=1 -I. -Isrc/ik2
       -Iinclude/strata/hip_compat -include include/strata/hip_compat/cuda_runtime.h
       -x hip --offload-arch=gfx1201 --offload-device-only -S)
/opt/rocm/llvm/bin/clang++ "${flags[@]}" "$study/q6_waves.hip" -o "$out/sequential.s"
/opt/rocm/llvm/bin/clang++ "${flags[@]}" -DINTERLEAVE "$study/q6_waves.hip" -o "$out/interleaved.s"
```

### Diseño de la prueba A/B en GPU

La [receta de validación](GPU.md#reproducción) compila ambos ensayos y reproduce las medidas de la R9700. Para compilar solo [bench_q6.hip](bench_q6.hip) se puede usar ROCm y el mismo directorio temporal. La compilación y el enlace se comprobaron con los dispositivos ocultos. Ejecutar los binarios requiere disponibilidad exclusiva de la tarjeta y autorización para la ventana de medida.

```bash
/opt/rocm/llvm/bin/clang++ -O3 -std=gnu++20 -DNDEBUG -DSTRATA_USE_HIP=1 \
  -I. -Isrc/ik2 -Iinclude/strata/hip_compat -include include/strata/hip_compat/cuda_runtime.h \
  -x hip --offload-arch=gfx1201 "$study/bench_q6.hip" --hip-link \
  -x c++ src/nemochonk/model.cpp -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include -o "$out/bench_q6"
```

1. **Prefill.** El binario acepta como único argumento el GGUF. Toma la primera matriz Q6_K de cada forma (3.072 × 9.216, 3.072 × 4.608, 3.072 × 4.096 y 4.096 × 3.072) con activaciones sintéticas reproducibles. Para 384, 385, 511 y 512 tokens, comprueba valores finitos, paridad FP32 bit a bit y el margen sin escribir. Cronometra con eventos HIP el empaquetado conjunto de entrada y pesos (P), el control `project_q6_wmma<true>` (A) y la variante secuencial (B) con idénticos buffers y rejilla. Tras un calentamiento, emite cinco rondas PABBA a CSV, ocho lanzamientos por media. La reutilización de datos calientes limita la extrapolación al modelo completo. Si gana, validar en una compilación aislada con [pruebas numéricas](../../tests/nemochonk_cuda_test.cu), [logits forzados](../../tools/nemochonk/logits.cpp) y entradas frías de 4 y 64 Ki.
2. **Decode.** `python3 research/mistral-nano/audit.py --fixtures after.jsonl > casos.txt` prepara el stdin de `bench_suffix.cpp`. [stage.py](stage.py) prepara una copia con el motor instrumentado para compilar [bench_suffix.cpp](bench_suffix.cpp). Acepta como único argumento el GGUF. Usa la salida grabada como referencia y comprueba IDs, posición final y ausencia de subidas. Excluye prefill y restauración. Descartar pasadas −2 y −1 y sumar pasos y tiempos por mínimo en las pasadas 0–3 (orden ABBA, 0 serial y 4 con propuesta). Registrar también rechazos, paridad de logits en verificación y sensibilidad al cruce de 2.048. El ejecutable aislado no evalúa HTTP ni cambios de conversación. Los [resultados](GPU.md) incluyen seis casos nuevos y dos controles de prefill.
3. **Decisión.** Comparar en el mismo binario cuando se pueda, calentar y alternar el orden durante varias rondas. Separar carga, PP frío, restauración, TG y total. Añadir tareas de código, recuperación y conversación nuevas en español e inglés. Publicar dispersión y diferencias de exactitud. Conservar el comportamiento actual ante divergencia de IDs, cambios de residencia o ganancias dentro de la variabilidad.
