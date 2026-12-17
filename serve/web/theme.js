// Light or dark, before the first paint: the choice kept in this browser, else the system's. A classic script in
// <head> (not a module) so the page never flashes the other theme.
(function () {
  var kept = null;
  try { kept = localStorage.getItem("tintero.theme"); } catch (e) { /* storage off */ }
  var dark = kept ? kept === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();
