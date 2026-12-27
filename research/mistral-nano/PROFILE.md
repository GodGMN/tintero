# Perfil conjunto de K16 e IQ rápido en Mistral 5 Nano

27 de diciembre de 2026 · [Estudio](README.md) · [Expertos IQ2 e IQ3](IQ.md) · [Datos completos por kernel y bloque](gpu/profile)

**Resultado medido.** En registros de 64.000 tokens, K16 con IQ rápido alcanzó 2.272 tok/s. Compartir las compuertas recurrentes y desenrollar el bucle K16 elevó el rendimiento a 2.484 tok/s. Con la convolución corregida y la fusión de cuantización y reordenamiento, el prototipo llegó a **2.569 tok/s**. Leer la entrada pasó de 28,17 a 24,91 s. Son 3,26 s menos y un 13,09 % más de tokens por segundo al comparar los extremos de las dos series. Las ganancias emparejadas dentro de cada serie fueron del 9,32 % y el 3,42 %.

La referencia de paridad es **K16 más IQ rápido**, que ya cambiaba la salida frente al motor original. El control de la segunda serie y el conjunto final coincidieron con la referencia en los hashes de logits, estado, KV y en los IDs de la prueba larga. La primera convolución paralela falló y quedó descartada. Los experimentos viven en esta carpeta. No se modificaron los binarios ni las rutas de producción.

## Dónde seguir mejorando

La última [traza de prefill](gpu/profile/follow/ranges.csv) midió 24,963 s de pared y 24,714 s de kernels. El coste de los kernels es el principal objetivo. Las siguientes son propuestas a validar, ordenadas por tiempo medido y por cómo varía con el contexto.

| Objetivo | Coste final en 64.000 | Experimento siguiente |
| --- | ---: | --- |
| Proyecciones densas K16 | 6,768 s · 27,39 % | Especializar el reparto entre ondas para las formas 3.072 → 9.216 y 3.072 → 4.608. Suman 2,73 s. Comparar por forma reutilización de fragmentos y presión de registros con el desenrollado ×4 actual |
| Productos de expertos IQ | 6,383 s · 25,83 % | Empezar por IQ2_XS de subida (2,480 s) e IQ2_XXS de bajada (1,910 s). Probar dos bloques contiguos de 16 rutas del mismo experto por onda para compartir la decodificación de pesos. Medir también cuántas parejas existen y mantener la vía actual para colas |
| Atención e índice disperso | 4,129 s · 16,71 % | Priorizar para contexto largo. Medir otros tamaños de bloque de consultas en `index_scores_tile<6>` y una vista contigua de claves del índice para reducir el salto de 640 elementos por clave. Incluir el tiempo de construir la vista y verificar los índices elegidos |
| Recurrencia y compuertas | 2,461 s · 9,96 % | Comparar lectura anticipada de 2 y 4 posiciones con el bucle actual, conservando el orden de las tres actualizaciones causales y la reducción FP32 |

**El crecimiento con el contexto se concentra en el índice.** En la última traza, los bloques completos 1–7 y 23–30, numerados desde cero, pasaron en promedio de 742 a 827 ms de kernels. Solo el índice pasó de 20 a 108 ms. El resto de la atención se mantuvo cerca de 61–64 ms. Se excluyen el bloque 0, que sigue la ruta inicial de atención, y el 31, de 512 tokens. La puntuación de claves ocupó 1,574 s y la selección larga 0,432 s en toda la petición. Si el caso de uso es contexto largo, atacaría la puntuación del índice en paralelo con el ajuste de las proyecciones. Los tiempos se pueden inspeccionar por bloque en [kernels.csv](gpu/profile/follow/kernels.csv).

**Presupuesto para 3.222 tok/s.** Son 19,86 s para 64.000 tokens. Aún hay que ahorrar 5,05 s, un 20,26 % del tiempo de pared de la última configuración. Si toda la mejora tuviera que salir de los dos núcleos K16 e IQ, sus 13,15 s medidos tendrían que reducirse un 38,4 % en conjunto, con todo lo demás constante. Es un cálculo de sensibilidad. Los [resultados publicados de Radiance](RADIANCE.md) usan otros pesos y condiciones.

## Primera serie con la combinación anterior

El control de 64.000 reprodujo los 2.271 tok/s del [estudio de expertos](IQ.md). Las dos medidas de lectura fueron 28,160 y 28,183 s. Las variantes R + W tardaron 25,763 y 25,775 s. La mejora fue del **9,32 %** (+9,30 y +9,34 % por pareja), con los mismos resultados que J. Cada modo emitió 44 IDs hasta EOS. Incluir la instrumentación elevó el tiempo de prefill un 0,19 % en J y un 0,37 % en R + W.

| Cambio individual | Código 8.192, tok/s | Registros 8.192, tok/s | Mejora conjunta en 8.192 | Paridad con J |
| --- | ---: | ---: | ---: | --- |
| J, control | 2.332 | 2.317 | — | Sí |
| C, convolución paralela inicial | 2.367 | 2.350 | +1,45 % | **No** |
| T, dos tokens por iteración | 2.364 | 2.349 | +1,36 % | Sí |
| R, T con compuertas compartidas | 2.496 | 2.482 | **+7,07 %** | Sí |
| U, desenrollado ×2 | 2.357 | 2.345 | +1,14 % | Sí |
| W, desenrollado ×4 | 2.386 | 2.376 | **+2,41 %** | Sí |

### Distribución medida en 64.000 tokens

Los porcentajes se calculan sobre 27,976 s de kernels de J. La última columna incluye los nuevos lanzamientos de preparación de compuertas. Los intervalos son exclusivos por grupo. El tiempo de pared de la traza de J fue 28,223 s, con 58.139 despachos. Las copias fuera de los kernels ocuparon 7,5 ms y los huecos restantes 240 ms. Incluso eliminar todos esos huecos ahorraría menos de un 1 %.

| Grupo | J, segundos | Fracción de J | R + W, segundos |
| --- | ---: | ---: | ---: |
| Proyección densa K16 | 7,313 | 26,14 % | 6,754 |
| Productos IQ2/IQ3 | 6,294 | 22,50 % | 6,372 |
| Recurrencia y compuertas GDP | 4,407 | 15,75 % | 2,447 |
| Atención, KV y normalización de capa | 2,073 | 7,41 % | 2,091 |
| Índice disperso | 2,007 | 7,17 % | 2,030 |
| Cuantización y activación | 1,409 | 5,04 % | 1,423 |
| Convolución y norma L2 de Q/K | 1,257 | 4,49 % | 1,261 |
| Empaquetado de Q6 | 0,409 | 1,46 % | 0,410 |
| Reordenación de activaciones IQ | 0,328 | 1,17 % | 0,330 |
| Resto, incluidas lecturas y escrituras de streams | 2,480 | 8,86 % | 2,492 |
| **Suma de kernels** | **27,976** | **100 %** | **25,610** |

**Por qué funcionó.** El kernel recurrente original evalúa un decaimiento y tres sigmoides por posición, cabeza y columna. El prototipo R los prepara una vez para las 64 columnas y reutiliza sus buffers. Los 1.024 lanzamientos adicionales de `gates_once` costaron en total unos 13 ms. El conjunto recurrente ahorró 1,960 s. La segunda ganancia fue de 0,559 s en K16. El resto del trabajo varió ligeramente en dirección contraria. La ganancia global se calcula con el cronómetro sin perfilador.

**Por qué se descartó C.** El ensamblado gfx1201 del control empieza por `w.y*b` redondeado y añade `w.x*a` con FMA. Al desenrollar la convolución de 16 posiciones, el compilador empezó por `w.x*a` y añadió `w.y*b` con FMA. Los hashes de logits, estado y KV cambiaron. La segunda serie fija el orden mediante tres `fmaf` explícitos y vuelve a comprobar la paridad en el modelo completo.

## Segunda serie y comprobación del redondeo

Se compiló otra copia. En sus CSV la letra J indica el nuevo control, que incorpora R y W (máscara 20). El control tardó 25,762 s a 64.000, frente a los 25,769 s de la primera serie con esos mismos cambios. Los hashes de logits, estado, KV y las secuencias de salida coincidieron entre compilaciones.

- **C corregida, máscara 21.** Se mantuvo el reparto de la convolución por bloques de 16 posiciones y se fijaron el primer producto y las tres FMA en el orden observado en el control. Pasó de fallar la paridad a conservarla. Ganó un 1,20 % en la suma de las pruebas de 8.192.
- **F, máscara 52.** El kernel [relu_pack](profile_pack.cuh) lee la subida del experto, aplica la activación, cuantiza cada grupo de 32 canales y escribe directamente en el orden requerido por la bajada IQ7. Así desaparece el viaje intermedio de los valores Q8 y sus escalas por memoria global. La subida conserva su reordenación original. Esta variante ganó un 2,35 % en 8.192.
- **B, máscara 53.** Combina las dos anteriores. Conservó los resultados del control en 64.000. Con el mismo lote de 2.048 pasó de 25,736 y 25,788 s a **24,905 y 24,916 s** (+3,34 y +3,50 % por pareja). Se verificó el registro 52 con respuesta `595` y los 44 IDs completos hasta EOS. B solo se cronometró en la entrada larga. Las dos variantes individuales se seleccionaron con las dos entradas de 8.192.

| Configuración de la segunda serie | Código 8.192, tok/s | Registros 8.192, tok/s | Registros 64.000, tok/s |
| --- | ---: | ---: | ---: |
| J, control con R y W | 2.559 | 2.544 | 2.484 |
| C corregida | 2.589 | 2.576 | — |
| F, fusión | 2.618 | 2.605 | — |
| B, ambas | — | — | **2.569** |

Los [controles](gpu/profile/follow/control.csv) y las [pasadas con rocprofv3](gpu/profile/follow/trace.csv) se registraron por separado. Los [tiempos por kernel](gpu/profile/follow/kernels.csv) permiten comprobar cuánto aporta cada cambio. Para comparar la fusión se deben sumar `relu_quantize`, `iq_trial::gather<4096>` y `relu_pack`, porque parte del trabajo cambia de nombre.

La convolución pasó de 0,851 a 0,448 s. Las tres operaciones de activación, cuantización y reordenamiento de bajada sumaban 1,362 s y pasaron a 0,810 s, incluyendo otras llamadas a `relu_quantize` que no se fusionaron. Se eliminaron 896 despachos, uno por cada una de las 28 capas MoE y los 32 bloques. La lectura completa ahorró 0,851 s sin perfilador. El prefill instrumentado fue un 0,21 % más lento que la media sin instrumentar en el conjunto final.

## Estado de la estación

La R9700 conservó el límite de 250 W durante ambas reservas. Antes de cada pausa solo estaba cargada la unidad de usuario Qwen4, sin consultas ni conexiones. Se verificaron el UUID, los procesos, el bloqueo y las muestras de carga. El test nativo `nemochonk_hip_test` pasó en las dos reservas. La temperatura de unión máxima muestreada fue de 101 y 100 °C respectivamente, con corte preventivo a 104 °C. El servicio se pausó de 11:45:43 a 11:51:41 y de 11:52:14 a 11:56:59 CET. Se verificaron tras cada restauración la titularidad del bloqueo por Qwen4 y el estado de la API remota y el túnel con `estado.sh --health`. Al terminar se confirmaron las cuatro plazas activas y 260.096 posiciones.

## Qué se midió

Usamos la R9700 del .121 a 250 W, con el mismo DMix-Q2_K de [la prueba anterior](IQ.md#diseño-de-la-prueba-de-extremo-a-extremo), SHA-256 `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0`. La revisión de partida es `c56d8d90`. Se fijó la combinación J de esa prueba. Usa K16 para Q6_K denso e IQ 7 para subida y bajada de los expertos en lotes de 2.048 y 512. Así se elimina la calibración del intervalo perfilado. La entrada de 64.000 contiene 31 bloques de 2.048 y uno de 512.

El [banco de pruebas](bench_profile.cpp) reserva 65.536 posiciones, mantiene los expertos residentes y comprueba 280 búsquedas por posición sin transferencias adicionales de expertos. Se reinicia el estado y se lee de nuevo cada entrada. Los [IDs de entrada](gpu/iq/prompts.txt) coinciden con el estudio anterior. El proceso de control y el de rocprofv3 cargan el modelo por separado. Ambos se calientan con 2.049 tokens y generan con greedy. La lectura del GGUF, la comprobación de paridad y el decode quedan fuera del tiempo de prefill. Los cronómetros de CPU incluyen sincronización del dispositivo al final de cada fase.

En cada serie se midieron los candidatos por separado con dos pasadas en orden espejo sobre código y registros de 8.192. Se sumaron los cuatro tiempos de prefill por candidato. En cada familia se eligió el menor tiempo con ahorro superior al 0,5 % y paridad verificada, incluido el calentamiento. El conjunto resultante se probó en registros de 64.000 en orden control, candidato, candidato, control. Las velocidades se calculan dividiendo la suma de tokens por la suma de segundos sin perfilador. Dos pasadas permiten comprobar estabilidad básica. No bastan para generalizar a otros textos o GPUs.

**Alcance de la paridad.** Se compara el SHA-256 de los 262.144 logits FP32 finales, el estado recurrente y todas las filas KV antes de generar. Se verifican además los IDs completos y la parada. J ya modificaba el redondeo respecto al motor original. Conservar J no demuestra equivalencia de calidad con el motor publicado. Solo se modificó el prefill. En decode se desactivaron los cambios, manteniendo las gráficas HIP.

### Variantes de la primera serie

| Letra | Máscara | Cambio respecto a J |
| --- | ---: | --- |
| J | 0 | Referencia con K16 e IQ7 |
| C | 1 | Convolución paralela por bloques de 16 posiciones. Cada bloque lee las tres muestras anteriores. Solo el primero accede al historial persistente |
| T | 2 | Recurrencia de prefill sin anclajes, dos tokens por iteración y punteros sin alias |
| R | 4 | Como T, con un kernel previo para calcular una vez por cabeza y posición el decaimiento y tres sigmoides, compartidos por 64 columnas |
| U | 8 | Desenrollar dos iteraciones del bucle de ocho subbloques Q6, conservando el orden de las sumas |
| W | 16 | Desenrollar cuatro iteraciones del mismo bucle |
| B | 20 | Selección R + W |

Las tres actualizaciones causales de la recurrencia siguen en su orden original. Se reutilizan las proyecciones de alpha y beta cuando sus valores sin transformar ya no se necesitan. R añade un lanzamiento por capa recurrente y bloque. Medir R contra T ayuda a separar el efecto de las compuertas del de especializar el bucle.

### Lectura de la traza

Se aplicó el protocolo de [profile_hip.py](../../tools/nemochonk/profile_hip.py) al ejecutable de investigación, añadiendo rangos ROCTx para prefill y decode y adaptando los tamaños de bloque. [reduce_profile.py](reduce_profile.py) conserva todos los despachos dentro de esos rangos y delimita cada bloque por `embed`. Deduce la forma de cada proyección K16 de la rejilla del empaquetado inmediatamente anterior. El primer bloque carga el prompt desde posición cero. El último bloque es más corto y se analiza por separado.

- [ranges.csv](gpu/profile/ranges.csv) registra el tiempo de pared de cada rango, la suma de duraciones de kernels, la unión de sus intervalos y las copias fuera de esa unión. Un hueco puede incluir trabajo de CPU, lanzamientos, sincronización o sobrecoste del perfilador.
- [kernels.csv](gpu/profile/kernels.csv) conserva recuentos, duración agregada en ns, forma de K16 y metadatos de registros y scratch. En decode se agrupa la fase completa. [chunks.csv](gpu/profile/chunks.csv) identifica las posiciones de cada bloque de prefill.
- [runtime.csv](gpu/profile/runtime.csv) separa las llamadas a la API HIP y las copias. Las duraciones de sincronización de CPU se solapan con trabajo de GPU y no deben sumarse a los kernels.
- [control.csv](gpu/profile/control.csv) y [trace.csv](gpu/profile/trace.csv) recogen tiempos, hashes, IDs y paradas. Cada serie tiene sus propios controles.


## Reproducción

Los CSV archivados permiten repetir la auditoría sin GPU, red ni pesos.

```bash
study=research/mistral-nano
python3 -B "$study/analyze_profile.py"
python3 -B "$study/analyze_profile.py" --follow "$study/gpu/profile/follow"
```

Para generar las dos copias aisladas se requiere ROCm con rocprofv3 y ROCTx, OpenSSL de desarrollo y el entorno de tokenizer de [NemoChonk](../../tools/nemochonk). Se usó AMD clang 23.0.0git, revisión `8f497e0992fb`. En Bash, desde la raíz de la rama y con la ruta absoluta del modelo en `gguf`, se preparan las entradas y binarios. Los generadores heredan la copia de [stage_iq.py](stage_iq.py). No editan el checkout del motor.

```bash
set -euo pipefail
study=$PWD/research/mistral-nano
out=$(mktemp -d)
python3 -B "$study/iq_inputs.py" "$gguf" > "$out/ids.txt"
for suite in profile follow; do
    dest=$out/$suite
    mkdir "$dest"
    flags=()
    if [[ $suite == follow ]]; then flags=(--follow); fi
    python3 -B "$study/profile_inputs.py" "$out/ids.txt" "$dest" "${flags[@]}"
    python3 -B "$study/stage_$suite.py" "$dest/src"
    cmake -S "$dest/src" -B "$dest/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
        -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
    cmake --build "$dest/build" --target bench_profile nemochonk_hip_test --parallel 3
done
```

Cada serie se ejecuta en una R9700 disponible y reservada para la prueba. En el .121 se aplicó el procedimiento de la estación con comprobación previa del servicio, sus consultas, los clientes y el consumo, unidad transitoria con tiempo máximo y restauración en caso de desconexión, `flock -n` y vigilancia de exclusividad. Los comandos siguientes describen solo la carga dentro de esa reserva, con una única GPU visible por su UUID y `dest` apuntando a la serie correspondiente.

```bash
(
    cd "$dest"
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR NEMO_MTP_B50
    export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    ./build/nemochonk_hip_test
    ./build/bench_profile "$gguf" < control.in > control.csv
    mask=$(awk -F, '$1=="long" && $4=="B" {print $5; exit}' control.csv)
    /opt/rocm/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace --marker-trace \
        -d "$dest/trace" -o nano -f csv -- "$dest/build/bench_profile" "$gguf" "$mask" \
        < trace.in > trace.csv
)
python3 -B "$study/reduce_profile.py" "$dest/trace" "$dest"
```

Para auditar datos nuevos con la misma estructura, copiar los seis CSV de cada serie a dos carpetas anidadas como en el repositorio. [analyze_profile.py](analyze_profile.py) reconstruye la selección y comprueba la estabilidad entre pasadas, las formas, los totales y los IDs de la serie IQ previa. Las máscaras del seguimiento suponen que la primera serie eligió 20. Si cambia el ganador hay que revisar la base de [stage_follow.py](stage_follow.py).

En el .121 se conservan los CSV sin reducir en `/mnt/ai/tintero/benchmarks/nano-profile-c56d8d90.IWTjyCJ8/{trace,follow/trace}`. El perfilador indicó que utilizó una cola de interceptación en memoria de sistema. Se compiló la segunda copia en CPU con prioridad reducida durante parte de la primera captura instrumentada. Los ensayos de velocidad sin instrumentar se ejecutaron sin compilaciones propias simultáneas.
