# De dónde salen los 3.222 tok/s de Radiance

26 de diciembre de 2026 · [Estudio de Tintero](README.md) · [Mediciones previas en la R9700](GPU.md)

**Sí podemos probar la misma estrategia de agrupar trabajo y reutilizar pesos.** Empezaría con lotes de 1.024 y 2.048 tokens sobre DMix y mediría los expertos junto con las proyecciones densas. La traza histórica de Tintero a 64.000 tokens pone un límite a una optimización aislada. Aunque todo el Q6 denso y su empaquetado fueran gratis, el resto de kernels consumiría 27,10 s. Para alcanzar 3.222 tok/s todo el prefill tendría que caber en 19,86 s.

En esta investigación se leyó código, se reprocesó una traza y se hicieron pruebas de CPU y compilación cruzada para `gfx1201`. La ventana de GPU del [ensayo anterior](GPU.md) ya había terminado. Los prototipos nuevos siguen sin tiempos de GPU. No se modificaron el motor, los pesos ni el servicio.

## Qué se publicó

La [tabla original del 18 de diciembre](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/docs/NEMOCHONK.md#benchmarks) da 3.222 tok/s de mediana para la prueba «64.000» con **una** Radeon AI PRO R9700 de 32 GiB. Las cifras de dos y cuatro tarjetas son 6.032 y 7.797. Los 77,2 tok/s de generación ponderada, el TTFT p50 de 374 ms y la concurrencia de cuatro peticiones son otras métricas. Los 374 ms no son el tiempo de leer la entrada larga.

- **Protocolo publicado.** Corpus v1.0, cinco pasadas por categoría, temperatura 1, prefijo frío mediante un identificador nuevo por petición y ventana de 65.536 posiciones. Hasta 4.096 tokens por paso, `--prefill-span 8`, cuatro secuencias como máximo y borrador MTP adaptativo de hasta cuatro tokens. El [bucle de inferencia](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/arch/mistrallarge5/mistrallarge5.cpp#L871-L904) recorre el tronco con todas las filas de entrada y proyecta al vocabulario solo las filas solicitadas. Las propuestas MTP afectan principalmente a la generación.
- **Pesos y ubicación.** La [ficha de esa fecha](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance/blob/52fa5f5a7e78ef94414e8eaf914937e167c7a607/README.md) describe 58,80 GiB en formato nativo, con expertos MXFP4, tronco y cabeza BF16, más 782 MiB de cabeza INT8 auxiliar para el borrador. Usa memoria de GPU y RAM para expertos y deja la torre visual en RAM. La [ficha posterior](https://huggingface.co/gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance/blob/58aadd75f4b2c5b00d24129f86cfce85125955dc/README.md) conserva la tabla con un contenedor de 58,05 GiB y cabeza INT8 compartida. Descargar ese fichero cambia el experimento.
- **Límite de reproducibilidad.** La [receta de dos GPU](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/docs/NEMOCHONK.md#L18-L34) pide aumentar el pool de host para una tarjeta, aunque la tabla indica 24.000 MiB comunes. Esa cifra más 32 GiB suma 55,44 GiB. El tamaño en disco incluye componentes que pueden asignarse por separado y no determina la memoria mínima. Faltan la distribución real de expertos, la RAM usada, el consumo eléctrico, el ejecutable exacto y los registros por petición. En el .121 hay 32 GB de RAM instalados. No daría por viable replicar ese montaje sin medir primero la memoria disponible.
- **Tintero.** [DMix-Q2_K](README.md#mediciones-históricas-y-pruebas-en-cpu) ocupa 28,58 GiB en disco. Las densas principales son Q6_K y los expertos IQ2/IQ3 caben completos en la GPU. Obtuvo 1.261,60–1.265,42 tok/s de prefill interno en dos entradas de 65.536 tokens reales, con ventana reservada de 256.000 y límite de 250 W. El cociente aparente de 2,55× mezcla formatos, entradas y mediciones. La revisión de Radiance usada aquí es la que publicó la tabla, sin atribuirle cambios posteriores ni suponer que identifica el binario de la prueba.

### ¿Cuántos tokens tenía «64.000»?

La publicación no identifica la herramienta ni adjunta los IDs. Como prueba de sensibilidad reproduje con el tokenizador de Tintero una prueba pública compatible con esas categorías. [BetterBench del 17 de diciembre](https://github.com/GGZ14/BetterBench/blob/84caba06982e9bec47fcb6e49d17cd2507774254/betterbench/prefill.py#L66-L74) estima la longitud por caracteres, genera 256.000 caracteres para ese objetivo y añade la instrucción y el identificador. [El cliente](https://github.com/GGZ14/BetterBench/blob/84caba06982e9bec47fcb6e49d17cd2507774254/betterbench/client.py#L320-L328) divide los tokens comunicados por el servidor entre el tiempo al primer fragmento. [El resumen](https://github.com/GGZ14/BetterBench/blob/84caba06982e9bec47fcb6e49d17cd2507774254/betterbench/report.py#L259-L273) usa la mediana. Las [dos pasadas de calentamiento y ocho medidas](https://github.com/GGZ14/BetterBench/blob/84caba06982e9bec47fcb6e49d17cd2507774254/betterbench/config.py#L31-L39) pertenecen al barrido de prefill de BetterBench.

Con semilla 42, [plantilla de Tintero](../../tools/nemochonk/bench.py#L28) y tokenizador del GGUF, en CPU, obtuve 47.527 y 47.530 tokens de calentamiento y luego 47.391, 47.380, 47.591, 47.466, 47.796, 47.690, 47.420 y 47.593. **Mediana de 47.528,5 tokens reales.** Eso demuestra la sensibilidad de la etiqueta al tokenizador. No identifica la longitud usada por Radiance ni justifica corregir sus 3.222 tok/s. Incluso si la carga fuera de unas 47.600 posiciones, en la traza de Tintero el ahorro necesario apenas cambia.

## Cómo trabaja Radiance y qué se puede trasladar

### Lotes y reutilización de datos

`--prefill-span 8` permite agrupar intervalos de checkpoint en una petición sola. El [intervalo predeterminado](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/core/rad_core.h#L1242) es de 2.048. Con ese valor, el [presupuesto de 4.096](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/core/sched/geometry.cpp#L228-L249) admite dos intervalos completos. El [planificador](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/core/sched/scheduler.cpp#L1734-L1747) trata aparte el primero por defecto. El parámetro 8 no multiplica por ocho el presupuesto ni acredita qué lotes se ejecutaron realmente.

En las 32 capas recurrentes, Radiance [agrupa Q, K, V y la puerta en una GEMM y los dos controles en otra](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/arch/mistrallarge5/rad_block_gdp.h#L7-L16). Para matrices anchas con [más de 64 filas](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/libr4d/r4d_gemm_args.h#L131-L136), la [ruta BF16 de prefill](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/libr4d/r4d_gemm_bf16_nt_tiled.hip#L1-L20) reparte un bloque de 128×128 o 64×64 entre ocho ondas. Carga fragmentos de profundidad 64 en memoria compartida, reutiliza cada fragmento en varias operaciones matriciales y adelanta la siguiente carga. Acumula en FP32.

Tintero [ya usa WMMA INT8](../../src/nemochonk/projections.cuh#L597-L692). Ocho ondas cooperan sobre las mismas 16×16 salidas, reparten la dimensión K y combinan parciales en 32 KiB de memoria compartida. Cada grupo de 16 productos requiere cuatro instrucciones enmascaradas para conservar el redondeo de los grupos de cuatro. Se vuelven a empaquetar pesos en cada lote. El [agrupamiento Q/K/V existente](../../src/nemochonk/projections.cuh#L775-L805) está orientado al decode. El prefill [ya comparte la entrada cuantizada y empaquetada](../../src/nemochonk/engine_hip.cu#L729-L744) mediante [prepare](../../src/nemochonk/projections.cuh#L845-L852).

**Fusión que cabe en la reserva actual.** Verifiqué con [check_k16.cpp](check_k16.cpp) sobre el GGUF que las 32 capas recurrentes tienen Q, K, V y puerta en Q6_K. Juntas son 18.432 filas de anchura 3.072. El [formato empaquetado](../../src/nemochonk/projections.cuh#L896-L913) usa 1 byte por peso más 8 por cada 32, en total 67,5 MiB por capa. El búfer reutilizable de 512 tokens ofrece 80 MiB. Se podría empaquetar el conjunto y lanzar las cuatro matrices en una cuadrícula, seleccionando el destino por fila sin concatenar salidas. Pasar de cuatro empaquetados y cuatro proyecciones a uno y una ahorraría seis lanzamientos por capa recurrente, 24.000 en 125 lotes. La aritmética por salida puede conservarse. Para reducir también el tráfico hay que reutilizar fragmentos entre salidas dentro del bloque. El ahorro de lanzamientos por sí solo no elimina el trabajo matricial.

### Expertos

Radiance [agrupa por experto](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/arch/mistrallarge5/rad_block_latent_moe.h#L12-L20). [Convierte los códigos MXFP4 a FP8 en registros](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/libr4d/r4d_moe_mxfp4.hip#L1-L36), usa WMMA FP8 y aplica escalas en FP32 por grupos de 32. Con geometría uniforme y activaciones agrupadas de 32, [a partir de 512 filas enrutadas](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/libr4d/r4d_moe_mxfp4.hip#L1126-L1184) puede usar bloques de 32×64 y solapar carga y cálculo. Son filas tras el enrutado de diez expertos por token. Hay soporte para tablas en memoria de host mapeada. La publicación no cuantifica el tráfico PCIe.

Tintero [ya agrupa las rutas residentes](../../src/nemochonk/engine_hip.cu#L606-L639) y [adapta las colas pequeñas](../../src/nemochonk/projections.cuh#L290-L355). Para el resto divide cada K16 en dos productos de ocho. Al crecer el lote aumenta la oportunidad de reutilizar pesos y llenar los grupos de 16. Mediría el histograma por capa antes de cambiar a grupos de 32. Habilitar el formato de Radiance exigiría modificar el [cargador BF16](../../src/nemochonk/model.cpp#L57-L64), las [restricciones MXFP4 en HIP](../../src/nemochonk/model.cpp#L147-L170), los kernels y la política de residencia. Eso constituye otra comparación de calidad, memoria y velocidad.

### Recurrencia y atención

Radiance [factoriza la recurrencia GDP en bloques WY](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/libr4d/r4d_gdp.hip#L1-L32) de 64 pasos de Householder, tres pasos por token. Prepara normas, decaimientos, productos de Gram y resolución triangular en paralelo. Luego recorre los bloques en orden con estado FP32 y pares BF16 alto/bajo para ciertas operaciones. El [autor comunicó un factor de 1,7–2,1×](https://github.com/constantix/radiance-nemochonk/commit/1f1d659c6d6923da53900cbf94656a9f57601bc7) al separar la preparación. El cambio se comprobó con dos tarjetas y el punto de partida era otro. En [Tintero](../../src/nemochonk/kernels.cuh#L380) la recurrencia completa cuesta el 7,95 % de los kernels a 65.536 tokens. Reducirla a la mitad solo aceleraría el conjunto un 4,1 %.

La [atención dispersa de Radiance](https://github.com/constantix/radiance-nemochonk/blob/d83b1c34633e01c9de0acbc5b60b64a650d20b4f/arch/mistrallarge5/rad_block_sdsa.h#L27-L40) selecciona hasta 2.048 posiciones y admite una fila de 528 bytes de K/V FP8 más un índice propio. Tintero reserva [640 valores FP16 por capa y posición contando el índice](../../src/nemochonk/engine_hip.cu#L161). Compactar la caché liberaría espacio para lotes grandes, con riesgo de cambiar la selección y los logits. Lo probaría por separado después de las densas y los expertos.

## Presupuesto de tiempo en Tintero

[Script de cálculo](radiance_budget.py) y [traza histórica](README.md#dónde-invertir-en-prefill) de recuperación de registros, sin borrador, código de motor equivalente a `d1306cc8`. Sumé duraciones de kernels de los primeros 93, 125 y 128 lotes de 512. Las dos primeras filas son cortes de la misma petición y omiten la cabeza final. No incluyen huecos de lanzamiento, CPU ni red. La columna objetivo divide la longitud real elegida entre 3.222. Es un presupuesto de tiempo y no una medición de Radiance.

| Tokens | Kernels registrados | Objetivo | Recorte | Techo si Q6 y empaquetado costasen cero |
|---:|---:|---:|---:|---:|
| 47.616 | 36,918 s | 14,778 s | 59,97 % | 2.400,5 tok/s |
| 64.000 | 50,068 s | 19,863 s | 60,33 % | 2.361,8 tok/s |
| 65.536 | 51,307 s | 20,340 s | 60,36 % | 2.358,5 tok/s |

En el corte de 64.000, Q6 denso consume 21,568 s, empaquetado 1,402 s, expertos 14,094 s, GDP 3,984 s, índice y atención 4,244 s y resto 4,776 s. Dejando fijos los últimos tres grupos, las densas, el empaquetado y los expertos tendrían que pasar conjuntamente de 37,06 s a 6,86 s, **5,40×**. Es una cuenta optimista porque todo el tiempo disponible se dedica a kernels.

Incluso suponiendo empaquetado gratis, densas 4× y expertos 2×, el cálculo da 2.515 tok/s. Si GDP y atención con índice también duplicasen su rendimiento, daría 3.001 tok/s. Son escenarios hipotéticos, sin estimación de probabilidad. El recuento de instrucciones de un kernel no basta para pronosticar estos factores.

## Dos pruebas aisladas

### 1. Ampliar el lote con las operaciones actuales

La [CLI](../../src/ik2/ik2_main.cu#L1908) limita `--chunk` a 512 y el [constructor](../../src/nemochonk/engine_hip.cu#L306) rechaza lotes mayores. [stage.py](stage.py) genera una copia del motor con el límite del constructor elevado a 4.096, enlazada únicamente con [bench_chunk](bench_chunk.cpp). El control y el candidato comparten reserva de memoria, modelo y kernels. El binario usa `Engine::forward` por bloques, pide los logits solo al final, reinicia el estado y prescinde del protocolo, la caché de prefijo y MTP.

Aproximación para la R9700 del .121 a partir de [Workspace::layout](../../src/nemochonk/engine_hip.cu#L118-L150), [política de residencia](../../src/nemochonk/engine_hip.cu#L323-L355) y tamaños del GGUF leídos en CPU. De los 34.208.743.424 bytes reportados por el dispositivo se descuentan 3.593.948.416 fijos, 26.222.788.608 de expertos, dos estados recurrentes, 10.240 bytes de KV por posición, el espacio temporal y la reserva de 384 MiB. El margen aún debe absorber el entorno HIP, fragmentación y otras asignaciones.

| Lote | Rutas medias por experto y capa | Espacio temporal | Margen con 65.536 | Margen con 256.000 |
|---:|---:|---:|---:|---:|
| 512 | 10 | 262 MiB | 2.842 MiB | 982 MiB |
| 1.024 | 20 | 523 MiB | 2.581 MiB | 721 MiB |
| 2.048 | 40 | 1.046 MiB | 2.059 MiB | 199 MiB |
| 4.096 | 80 | 2.090 MiB | 1.014 MiB | −846 MiB |

La media es `lote × 10 / 512`, incluidos expertos con cero rutas. No predice el reparto real. Priorizaría 1.024 y 2.048 con ventana de 65.536. Probaría 4.096 después, vigilando el cruce de la posición 2.048 donde [cambia la ruta de atención](../../src/nemochonk/engine_hip.cu#L509-L516). Con 256.000 posiciones y lotes de 4.096 habría que reducir antes el espacio temporal, por ejemplo procesando el MoE por sublotes.

El binario calienta ambos modos y cronometra ABBA hasta disponer de los logits en CPU. Verifica fuera del cronómetro posición, finitud, igualdad byte a byte de 262.144 logits, estado recurrente y todas las filas KV. Comprueba los 25.008 MiB de expertos residentes y ausencia de cargas durante la petición. Para atribuir una diferencia al tamaño de lote, comparar siempre las dos ramas del mismo proceso. El control de 512 también usa la reserva ampliada para el índice. Antes de integrar habría que contrastarlo con el binario ordinario a 512.

### 2. Reutilización de fragmentos con K16 en las densas

[q6_k16.hip](q6_k16.hip) conserva las entradas y pesos empaquetados del motor. Cada onda calcula 32×32 salidas y reutiliza los fragmentos de dos entradas y dos grupos de columnas. Cuatro ondas cubren 64×64 sin reducción entre ellas. Un producto entero de 16 elementos sustituye a los cuatro productos enmascarados. Este cambio reduce a un cuarto las instrucciones WMMA por salida útil sin relleno y **cambia el redondeo FP32**.

| Compilación AMD Clang 23 para gfx1201 | VGPR por hilo | LDS por bloque | Memoria privada por hilo | Ocupación estimada |
|---|---:|---:|---:|---:|
| Control Q6 | 113 | 32 KiB | 0 B | 12 |
| Cuatro ondas secuenciales del [ensayo previo](GPU.md#prefill) | 145 | 16 KiB | 0 B | 9 |
| K16 nuevo | 75 | 0 B | 0 B | 16 |

[Prueba de CPU](check_k16.cpp) con 64 embeddings Q8_0 del GGUF como entradas de prueba, 256 filas de cada matriz Q6_K y FMA explícita. Los embeddings no representan las activaciones intermedias de esas capas. Se comprobó también que cada salida se escribe una vez en 516 configuraciones de tamaños y bordes.

| Forma | Cambios con K16 y ocho sumas parciales | Cambios con K16 secuencial | Error L2 relativo secuencial | Máximo absoluto secuencial |
|---|---:|---:|---:|---:|
| 3.072 × 9.216 | 12.196 | 14.399 | 2,39 × 10⁻⁷ | 1,19 × 10⁻⁷ |
| 3.072 × 4.608 | 11.840 | 14.423 | 2,33 × 10⁻⁷ | 1,19 × 10⁻⁷ |
| 3.072 × 4.096 | 12.942 | 14.606 | 2,71 × 10⁻⁷ | 4,47 × 10⁻⁸ |

Cambian 43.428 de 49.152 resultados con K16 secuencial. Incluso reteniendo las ocho particiones cambian 36.978. **Descartado como sustitución exacta.** Si se considera un modo de prefill con tolerancia numérica, falta medir el kernel en GPU, logits bajo secuencias forzadas, decisiones del enrutador, divergencias de IDs, calidad en tareas largas y compatibilidad de prefijos guardados. La ocupación estimada por el compilador no demuestra una ganancia de velocidad. El experimento previo de cuatro ondas, con paridad exacta, mejoró el prefill completo solo un 0,65–0,67 %.

## Reproducción

Desde la raíz, con C++20, Python 3.10+ y `regex`. `PROFILE` es el directorio `nemo-remaining-35360818-Uy0xhM/profile` descrito en el [inventario de registros](README.md#reproducción-y-siguiente-validación). `GGUF` apunta a DMix y `BETTERBENCH` a una copia revisada en `84caba06982e9bec47fcb6e49d17cd2507774254`. La prueba de tamaños importa el generador de esa copia sin lanzar el cliente. Se pueden omitir tanto `--gguf` como `--betterbench` para analizar solo la traza, y también `--profile` para calcular solo la memoria.

```bash
out=$(mktemp -d)
study=research/mistral-nano
c++ -O2 -std=c++20 -ffp-contract=off -DSTRATA_USE_HIP=1 -Isrc \
  "$study/check_k16.cpp" src/nemochonk/model.cpp -o "$out/check_k16"
"$out/check_k16"                    # cobertura sin pesos
"$out/check_k16" "$GGUF"            # cálculos sobre los pesos en CPU
python3 -B "$study/radiance_budget.py" --profile "$PROFILE" --gguf "$GGUF" --betterbench "$BETTERBENCH"
```

Para compilar sin ejecutar kernels, usar [la preparación con CMake en un directorio nuevo](GPU.md#reproducción) hasta configurar Ninja y ejecutar `ninja -C "$out/bin" -j4 bench_chunk`. Para el microbenchmark K16 añadir `-DSTUDY_K16=1` a la [compilación manual de bench_q6](README.md#diseño-de-la-prueba-ab-en-gpu) y darle otro nombre de salida. Sin la macro se conserva la comparación anterior. Con ella se comprueban 64 muestras por forma y longitud frente al cálculo escalar K16, finitud, margen sin escribir y L2 relativo ≤ 10⁻⁵ frente al control. Las dos variantes enlazaron para `gfx1201`, al igual que `bench_chunk`.

Generar en CPU casos a longitud exacta para `bench_chunk` con [bench_context.py](../../tools/nemochonk/bench_context.py#L11-L21).

```bash
PYTHONPATH=tools/nemochonk python3 -B - "$GGUF" > "$out/inputs.txt" <<'PY'
import sys
from pathlib import Path
from bench_context import Tokenizer, prompt
tok = Tokenizer.from_gguf(Path(sys.argv[1]))
for n in (2047, 2048, 2049, 8192, 47616, 64000):
    print(n, *prompt(tok, n))
PY
```

En una futura ventana autorizada de GPU, la invocación por candidato sería `"$out/bin/bench_chunk" "$GGUF" 1024 < "$out/inputs.txt"`, sustituyendo el último argumento por 2048 o 4096. Descartar pasadas −2 y −1. Empezar por las entradas cortas y repetir con código y conversación. Registrar potencia, memoria libre tras carga, distribución de rutas, tiempos por fase, dispersión y rendimiento de decode posterior. Separar PP interno y TTFT por HTTP. Para comparar con Radiance guardar los mismos IDs y su huella, la plantilla, el número real de tokens, los fallos de caché y el tiempo a la primera salida en ambos motores. Validar la paridad contra el control de cada formato.
