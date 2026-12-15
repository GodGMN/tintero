// Pick the first supported language, including regional variants, in browser order.
export function preferredLanguage(languages, fallback) {
  for (const tag of [...(languages || []), fallback]) {
    const language = tag?.toLowerCase().split("-")[0];
    if (language === "es" || language === "en") return language;
  }
  return "en";
}

export const language = preferredLanguage(navigator.languages, navigator.language);
const es = {
  "Install Tintero": "Instalar Tintero",
  "Tintero installer": "Instalador de Tintero",
  "Skip to content": "Saltar al contenido",
  "Installer": "Instalador",
  "Connecting": "Conectando",
  "Installation steps": "Pasos de la instalación",
  "Welcome": "Inicio",
  "Hardware": "Equipo",
  "Configure": "Configurar",
  "Install": "Instalar",
  "Finish": "Finalizar",
  "Guided installation": "Instalación guiada",
  "Install Tintero on this machine": "Instala Tintero en este equipo",
  "This assistant checks your hardware, recommends a model profile and installs everything Tintero needs to run locally.": "Este asistente analiza tu equipo, recomienda un perfil de modelo e instala lo necesario para ejecutar Tintero en local.",
  "Check hardware.": "Analizar el equipo.",
  "GPU, drivers, memory and disk space are inspected without changing anything.": "Se comprueban la GPU, los controladores, la memoria y el espacio en disco sin hacer cambios.",
  "Choose a configuration.": "Elegir la configuración.",
  "The recommended profile is preselected. Advanced options are available if you need them.": "El perfil recomendado ya está seleccionado. Puedes ajustar las opciones avanzadas si lo necesitas.",
  "Download and verify.": "Descargar y verificar.",
  "The engine and model files are checked against pinned SHA-256 hashes. Interrupted downloads resume.": "Se verifica la suma SHA-256 del motor y del modelo. Las descargas interrumpidas se reanudan.",
  "Validate.": "Validar.",
  "A short test generation confirms the model works before the configuration is saved.": "El modelo genera un texto breve para comprobar que funciona antes de guardar la configuración.",
  "Nothing is downloaded or installed until you confirm the plan.": "No se descargará ni instalará nada hasta que confirmes el plan.",
  "Exit installer": "Salir del instalador",
  "Get started": "Empezar",
  "Step 2 of 5": "Paso 2 de 5",
  "Your hardware": "Tu equipo",
  "Tintero picks the GPU with the most free VRAM. Close other GPU applications before rescanning if memory looks low.": "Tintero elige la GPU con más VRAM libre. Si queda poca memoria, cierra las aplicaciones que usan la GPU y vuelve a analizar el equipo.",
  "Inspecting hardware…": "Analizando el equipo…",
  "Graphics": "Tarjetas gráficas",
  "Compatibility": "Compatibilidad",
  "Back": "Atrás",
  "Rescan": "Volver a analizar",
  "Continue": "Continuar",
  "Step 3 of 5": "Paso 3 de 5",
  "Configuration": "Configuración",
  "The recommended settings suit most machines. Review the plan below, then install.": "Los ajustes recomendados funcionan en la mayoría de los equipos. Revisa el plan antes de instalar.",
  "Model": "Modelo",
  "Automatic": "Automático",
  "Recommended": "Recomendado",
  "Inkling when a profile fits, otherwise Qwen4.": "Inkling si hay un perfil compatible. En caso contrario, Qwen4.",
  "Default model. IQ4_NL download of about 17.6 GB.": "Modelo predeterminado. Descarga IQ4_NL de unos 17,6 GB.",
  "CUDA only. 33 to 37 GB download depending on profile.": "Solo CUDA. Descarga de 33 a 37 GB según el perfil.",
  "Advanced options": "Opciones avanzadas",
  "Automatic (most free VRAM)": "Automática (más VRAM libre)",
  "Automatic (recommended)": "Automático (recomendado)",
  "Profile": "Perfil",
  "Models directory": "Carpeta de modelos",
  "models (inside the checkout)": "models (en el repositorio)",
  "Reuse existing downloads or store models on another disk. Leave empty for the default.": "Reutiliza las descargas existentes o guarda los modelos en otro disco. Deja el campo vacío para usar la carpeta predeterminada.",
  "Server port": "Puerto del servidor",
  "Tintero listens on 127.0.0.1 at this port.": "Tintero escucha en este puerto de 127.0.0.1.",
  "Build from source": "Compilar desde el código fuente",
  "Compile the engine even if a prebuilt binary fits. Needs a C++20 compiler and GPU SDK.": "Compila el motor aunque haya un binario compatible. Requiere un compilador de C++20 y el SDK de la GPU.",
  "Skip model download": "Omitir la descarga del modelo",
  "Only prepare dependencies and verify the engine.": "Solo prepara las dependencias y verifica el motor.",
  "Don't start Tintero afterwards": "No iniciar Tintero al terminar",
  "Stop after the validation test instead of loading the model again.": "Termina tras la prueba de validación sin volver a cargar el modelo.",
  "All profiles on this machine": "Todos los perfiles para este equipo",
  "Step 4 of 5": "Paso 4 de 5",
  "Installing Tintero": "Instalando Tintero",
  "This can take a while for large model downloads. You can leave this tab open; the installer keeps running in its terminal.": "La descarga de modelos grandes puede tardar. Puedes dejar esta pestaña abierta mientras el instalador sigue funcionando en la terminal.",
  "Starting…": "Iniciando…",
  "Log": "Registro",
  "Installer log": "Registro de instalación",
  "Finished": "Finalizado",
  "Tintero is ready": "Tintero está listo",
  "The model passed its test generation and the configuration was saved.": "El modelo superó la prueba de generación y se guardó la configuración.",
  "Open Tintero": "Abrir Tintero",
  "Start Tintero again later with the saved configuration:": "Para volver a iniciar Tintero con la configuración guardada, ejecuta",
  "on Linux": "en Linux",
  "on Windows": "en Windows",
  "Check the log below and fix the problem before retrying. Verified downloads are reused and partial downloads can resume.": "Revisa el registro y corrige el problema antes de volver a intentarlo. Las descargas verificadas se reutilizan y las parciales se pueden reanudar.",
  "The installer has finished. You can close this tab.": "La instalación ha terminado. Puedes cerrar esta pestaña.",
  "Installer closed": "Instalador cerrado",
  "Nothing was installed. You can close this tab.": "No se ha instalado nada. Puedes cerrar esta pestaña.",
  "Ready": "Listo",
  "Checking…": "Comprobando…",
  "Check failed": "Error en la comprobación",
  "Unknown": "Sin datos",
  "Unknown GPU": "GPU desconocida",
  "Unknown vendor": "Fabricante desconocido",
  "unknown": "desconocida",
  "Selected": "Seleccionada",
  "System": "Sistema",
  "Processor": "Procesador",
  "Memory": "Memoria",
  "Free disk": "Espacio libre",
  "in the Tintero checkout": "en el disco de Tintero",
  "NVIDIA driver": "Controlador NVIDIA",
  "VRAM unknown": "VRAM desconocida",
  "No supported GPU detected": "No se detectó ninguna GPU compatible",
  "Tintero needs an NVIDIA (CUDA) or AMD Radeon (HIP) GPU. Check the driver and device access.": "Tintero necesita una GPU NVIDIA (CUDA) o AMD Radeon (HIP). Comprueba el controlador y los permisos del dispositivo.",
  "Context": "Contexto",
  "Engine": "Motor",
  "Prebuilt binary": "Binario precompilado",
  "Source build": "Compilación local",
  "Download": "Descarga",
  "Skipped": "Omitida",
  "Model files already present": "El modelo ya está en el disco",
  "Disk needed": "Espacio necesario",
  "Address": "Dirección",
  "Ready to install.": "Todo listo para instalar.",
  "Only the engine will be prepared. Run the installer again without “Skip model download” to create a launchable profile.": "Solo se preparará el motor. Para crear un perfil de inicio, vuelve a ejecutar el instalador sin marcar «Omitir la descarga del modelo».",
  "Fits memory and architecture": "Memoria y arquitectura compatibles",
  "Enter a port between 1 and 65535.": "Indica un puerto entre 1 y 65535.",
  "Reconnecting": "Reconectando",
  "Retrying…": "Reintentando…",
  "Working…": "En curso…",
  "Installing": "Instalando",
  "Installation stopped": "Instalación detenida",
  "Installation failed": "Error de instalación",
  "The model passed its test generation, the configuration was saved and Tintero is running.": "El modelo superó la prueba de generación, se guardó la configuración y Tintero está en marcha.",
  "The engine was prepared and verified. Run the installer again without “Skip model download” to create a launchable profile.": "El motor está preparado y verificado. Para crear un perfil de inicio, vuelve a ejecutar el instalador sin marcar «Omitir la descarga del modelo».",
  "The installer stopped with an error. See the log for details.": "La instalación se detuvo por un error. Consulta el registro.",
  "Installed": "Instalado",
  "Failed": "Error",
  "This page's access token is not valid. Open the link printed by the installer in its terminal.": "La clave de acceso no es válida. Abre el enlace que muestra el instalador en la terminal.",
  "No access": "Sin acceso",
  "Disconnected": "Sin conexión",
  "Closed": "Cerrado",
  "This page needs the private link printed by the installer. Run ./install.sh --web (or INSTALL-TINTERO.bat --web) and open the link it shows.": "Necesitas el enlace privado del instalador. Ejecuta ./install.sh --web (o INSTALL-TINTERO.bat --web) y abre el enlace que aparece en la terminal.",
  "Cannot reach the installer. Check that it is still running in its terminal.": "No se puede conectar con el instalador. Comprueba que sigue activo en la terminal.",
  "The installer sent an unexpected response.": "El instalador envió una respuesta inesperada.",
  "Inkling · CUDA 12 GB GPU with 32 GB RAM (tiered experts)": "Inkling · GPU CUDA de 12 GB y 32 GB de RAM (expertos por niveles)",
  "Inkling · CUDA 24 GB GPU": "Inkling · GPU CUDA de 24 GB",
  "Inkling · CUDA 80 GB GPU": "Inkling · GPU CUDA de 80 GB",
  "Inkling · DGX Spark, quality preset with MTP": "Inkling · DGX Spark, perfil de calidad con MTP",
  "Inkling · Radeon gfx1100 (RX 7900 class)": "Inkling · Radeon gfx1100 (serie RX 7900)",
  "Inkling · Radeon gfx1201, experimental staged loading": "Inkling · Radeon gfx1201, carga experimental por etapas",
  "Qwen4 IQ3_XXS · CUDA 12 GB with 32 GB RAM": "Qwen4 IQ3_XXS · CUDA de 12 GB y 32 GB de RAM",
  "Qwen4 Q4_K_M · CUDA 24 GB": "Qwen4 Q4_K_M · CUDA de 24 GB",
  "Starting installation": "Iniciando la instalación",
  "Installing Python dependencies": "Instalando dependencias de Python",
  "Preparing the engine": "Preparando el motor",
  "Building the engine from source": "Compilando el motor desde el código fuente",
  "Exporting the tokenizer": "Exportando el tokenizador",
  "Testing inference": "Probando la inferencia",
  "Starting Tintero": "Iniciando Tintero",
  "Installation complete": "Instalación completada",
  "Install Visual Studio C++ Build Tools and run from Developer PowerShell (x64).": "Instala Visual Studio C++ Build Tools y ejecuta el instalador desde Developer PowerShell (x64).",
  "Install a C++20 compiler (e.g. build-essential).": "Instala un compilador de C++20 (por ejemplo, build-essential).",
  "Install CUDA Toolkit with nvcc on PATH or the CUDA 13 runtime for Linux binaries.": "Instala CUDA Toolkit con nvcc en PATH o el entorno de ejecución CUDA 13 para los binarios de Linux.",
  "Install ROCm with clang++ and hipBLAS or set ROCM_PATH.": "Instala ROCm con clang++ e hipBLAS o configura ROCM_PATH.",
  "Installer supports Windows x64 and Linux x86_64/aarch64.": "El instalador admite Windows x64 y Linux x86_64/aarch64.",
  "Install Python venv with ensurepip (e.g. python3-venv).": "Instala venv de Python con ensurepip (por ejemplo, python3-venv).",
  "No matching GPU detected. Check the driver, device access and --gpu.": "No se encontró la GPU indicada. Comprueba el controlador, los permisos y la selección de GPU.",
  "Cannot identify architecture. Check nvidia-smi or AMD KFD/hipInfo.": "No se pudo identificar la arquitectura. Comprueba nvidia-smi o AMD KFD/hipInfo.",
  "CUDA requires SM 75 (experimental) or SM 80+.": "CUDA requiere SM 75 (experimental) o SM 80 o posterior.",
  "Experimental GPU or platform. Verify the inference test.": "GPU o plataforma experimental. Comprueba el resultado de la prueba de inferencia.",
  "NVIDIA driver version unavailable.": "No se pudo obtener la versión del controlador NVIDIA.",
  "Check read/write access to /dev/kfd and the render group.": "Comprueba los permisos de lectura y escritura en /dev/kfd y la pertenencia al grupo render.",
  "No matching model profile. Use --list-profiles for details.": "No hay ningún perfil compatible. Consulta la lista de perfiles en la configuración.",
  "Insufficient free space. Consider --models-dir on another disk.": "Espacio insuficiente. Selecciona una carpeta de modelos en otro disco.",
  "Unknown model or profile.": "Modelo o perfil desconocido.",
  "Invalid GPU index.": "Índice de GPU no válido.",
  "Port must be between 1 and 65535.": "El puerto debe estar entre 1 y 65535.",
  "Invalid installation flags.": "Parámetros de instalación no válidos.",
  "Invalid model directory.": "Carpeta de modelos no válida.",
  "Session closed.": "Sesión cerrada.",
  "Installation already started.": "La instalación ya ha comenzado.",
  "Invalid installation options.": "Opciones de instalación no válidas.",
  "Review the current plan before installing.": "Revisa el plan actual antes de instalar.",
  "Invalid request.": "Solicitud no válida.",
  "Invalid session.": "Sesión no válida.",
  "Expected a small JSON request.": "Se esperaba una solicitud JSON pequeña.",
  "Expected a JSON object.": "Se esperaba un objeto JSON.",
  "The engine did not generate any text.": "El motor no generó texto.",
  "Cannot lock this checkout. Is another installation running?": "No se puede bloquear el repositorio. ¿Hay otra instalación en curso?",
  "Unexpected server range. Retry the download.": "El servidor devolvió un intervalo inesperado. Reintenta la descarga.",
  "Missing release executable": "Falta el ejecutable de la versión",
};

export function t(text) {
  return language === "es" && Object.hasOwn(es, text) ? es[text] : text;
}

// The CLI and JSON API keep their English diagnostics. Preserve filenames and
// unknown errors from the OS, compiler and other external tools verbatim.
const diagnostics = [
  [/^Downloading (.+)$/, "Descargando $1"],
  [/^Verifying (.+)$/, "Verificando $1"],
  [/^No automatic HIP preset for (.+)\.$/, "No hay un perfil HIP automático para $1."],
  [/^Release binary needs NVIDIA driver (\d+)\+\. Trying the installed toolkit\.$/, "El binario requiere el controlador NVIDIA $1 o posterior. Se probará el kit de desarrollo instalado."],
  [/^requires a (\d+) GB GPU$/, "requiere una GPU de $1 GB"],
  [/^requires (.+)$/, "requiere $1"],
  [/^needs about (\d+) GiB free VRAM$/, "necesita unos $1 GiB de VRAM libre"],
  [/^recommended RAM (\d+) GB$/, "se recomiendan $1 GB de RAM"],
  [/^needs about (\d+) GiB available RAM$/, "necesita unos $1 GiB de RAM disponible"],
  [/^Unexpected size for (.+)\. Move it aside and retry\.$/, "Tamaño inesperado de $1. Mueve el archivo y vuelve a intentarlo."],
  [/^Unexpected SHA-256 for (.+)\. Move it aside and retry\.$/, "SHA-256 inesperado para $1. Mueve el archivo y vuelve a intentarlo."],
  [/^Cannot write models under (.+)\.$/, "No se pueden guardar modelos en $1."],
  [/^Insufficient model space on (.+)\.$/, "No hay espacio suficiente para el modelo en $1."],
  [/^Incomplete download of (.+)\. Run installer again to resume\.$/, "Descarga incompleta de $1. Vuelve a ejecutar el instalador para reanudarla."],
  [/^SHA-256 mismatch for (.+)$/, "La suma SHA-256 no coincide para $1"],
  [/^Engine failed to load \((.+?)\)\. Check runtime libraries and drivers\./, "No se pudo cargar el motor ($1). Comprueba las bibliotecas y los controladores."],
];

export function diagnostic(text) {
  if (language !== "es" || !text) return text;
  const failure = "Installation failed: ";
  if (text.startsWith(failure)) return "Error de instalación: " + diagnostic(text.slice(failure.length));
  for (const [pattern, translation] of diagnostics) {
    if (pattern.test(text)) return text.replace(pattern, translation);
  }
  return t(text);
}

export function localizePage() {
  document.documentElement.lang = language;
  if (language === "en") return;
  // Translate only the initial template, before any user or device data arrives.
  const nodes = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (nodes.nextNode()) {
    const node = nodes.currentNode;
    const key = node.data.trim();
    if (key && Object.hasOwn(es, key)) node.data = node.data.replace(key, es[key]);
  }
  for (const attr of ["aria-label", "placeholder"]) {
    for (const node of document.querySelectorAll("[" + attr + "]")) {
      node.setAttribute(attr, t(node.getAttribute(attr)));
    }
  }
}
