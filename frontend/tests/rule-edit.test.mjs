import { afterEach, mock, test } from "node:test";
import assert from "node:assert/strict";
import { api } from "../src/api.js";

afterEach(() => mock.restoreAll());

test("editing uses the existing rule ID and serializes reference removal and cooldown", async () => {
  const fetchMock = mock.method(globalThis, "fetch", async () => Response.json({ id: 7 }));
  const result = await api.updateRule(7, {
    instruction: "more than 8 people", actions: ["alarm"], cooldown: 0, removeImage: true,
  });
  const [url, options] = fetchMock.mock.calls[0].arguments;
  assert.equal(url, "/api/rules/7");
  assert.equal(options.method, "PUT");
  assert.equal(options.body.get("cooldown"), "0");
  assert.equal(options.body.get("remove_image"), "true");
  assert.equal(options.body.get("telegram_code"), null);
  assert.equal(options.body.get("instruction"), "more than 8 people");
  assert.equal(result.id, 7);
});

test("failed rule edits surface server validation errors", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ detail: "Describe what to watch for" }, { status: 400 }));
  await assert.rejects(api.updateRule(7, { instruction: "", actions: ["alarm"], cooldown: 120 }),
    /Describe what to watch for/);
});

test("deleting an individual alert targets only its event ID", async () => {
  const fetchMock = mock.method(globalThis, "fetch", async () => Response.json({ ok: true }));
  await api.deleteEvent(9);
  const [url, options] = fetchMock.mock.calls[0].arguments;
  assert.equal(url, "/api/events/9");
  assert.equal(options.method, "DELETE");
});
