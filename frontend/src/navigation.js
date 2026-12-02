const PAGES = ["home", "rules", "alerts"];

export function readRoute(hash) {
  const [name, id] = hash.replace(/^#\/?/, "").split("/");
  const page = PAGES.includes(name) ? name : "home";
  const alertId = page === "alerts" && /^[1-9]\d*$/.test(id || "") && Number.isSafeInteger(Number(id))
    ? Number(id) : null;
  return { page, alertId };
}

export function alertHref(id) {
  return Number.isSafeInteger(id) && id > 0 ? `#/alerts/${id}` : "#/alerts";
}

export function navigateToAlert(id) {
  const href = alertHref(id);
  if (window.location.hash === href) return;
  if (window.location.hash !== "#/alerts") {
    window.history.pushState(null, "", "#/alerts");
  }
  window.location.hash = href;
}
