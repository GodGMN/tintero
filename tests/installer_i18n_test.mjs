// Run with node --test tests/installer_i18n_test.mjs (Node 22+).
import assert from "node:assert/strict";
import test from "node:test";

async function load(languages) {
  Object.defineProperty(globalThis, "navigator", {
    configurable: true, value: {languages, language: languages[0]},
  });
  return import(`../installer/web/i18n.js?lang=${languages.join(",")}`);
}

test("use the first supported language, including regional variants", async () => {
  const {preferredLanguage} = await load(["en-GB"]);
  assert.equal(preferredLanguage(["fr", "es-MX", "en"]), "es");
  assert.equal(preferredLanguage(["en-GB", "es-ES"]), "en");
  assert.equal(preferredLanguage([], "ES-es"), "es");
  assert.equal(preferredLanguage(undefined, "fr"), "en");
});

test("translate Spanish messages while preserving filenames and external errors", async () => {
  const {language, t, diagnostic} = await load(["es-ES"]);
  assert.equal(language, "es");
  assert.equal(t("Get started"), "Empezar");
  assert.equal(diagnostic("Downloading Archivo.gguf"), "Descargando Archivo.gguf");
  assert.equal(diagnostic("requires a 24 GB GPU"), "requiere una GPU de 24 GB");
  assert.equal(diagnostic("Installation failed: The engine did not generate any text."),
    "Error de instalación: El motor no generó texto.");
  assert.equal(diagnostic("clang: unknown error"), "clang: unknown error");
});

test("unsupported languages keep English messages", async () => {
  const {language, t, diagnostic} = await load(["fr-FR"]);
  assert.equal(language, "en");
  assert.equal(t("Get started"), "Get started");
  assert.equal(diagnostic("Downloading file"), "Downloading file");
});
