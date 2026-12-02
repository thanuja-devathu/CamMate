import { test } from "node:test";
import assert from "node:assert/strict";
import { alertHref, navigateToAlert, readRoute } from "../src/navigation.js";

test("alert detail routes retain the Alerts page and reject invalid IDs", () => {
  assert.deepEqual(readRoute("#/alerts/42"), { page: "alerts", alertId: 42 });
  for (const hash of ["#/alerts", "#/alerts/0", "#/alerts/nope", "#/alerts/9007199254740992"]) {
    assert.deepEqual(readRoute(hash), { page: "alerts", alertId: null });
  }
  assert.deepEqual(readRoute("#/"), { page: "home", alertId: null });
  assert.equal(alertHref(42), "#/alerts/42");
});

test("opening an alert from Home or another detail leaves the Alerts list behind it", () => {
  const previous = globalThis.window;
  try {
    for (const initial of ["#/", "#/alerts", "#/alerts/7"]) {
      const entries = [initial];
      globalThis.window = {
        location: {
          get hash() { return entries.at(-1); },
          set hash(value) { entries.push(value); },
        },
        history: { pushState(_state, _title, url) { entries.push(url); } },
      };
      navigateToAlert(42);
      assert.equal(entries.at(-1), "#/alerts/42");
      entries.pop();
      assert.equal(entries.at(-1), "#/alerts");
    }
  } finally {
    globalThis.window = previous;
  }
});
