import test from "node:test";
import assert from "node:assert/strict";
import { api, connectEvents, fetchMedia, readMjpeg, setAccessToken } from "../src/api.js";

test("login token survives module reload and is removed on sign out", async () => {
  const originalWindow = globalThis.window;
  const values = new Map();
  globalThis.window = { sessionStorage: {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
  } };
  try {
    const first = await import("../src/api.js?session-first");
    assert.equal(first.getAccessToken(), "");
    first.setAccessToken("test.jwt.token");
    const reloaded = await import("../src/api.js?session-reloaded");
    assert.equal(reloaded.getAccessToken(), "test.jwt.token");
    reloaded.setAccessToken("");
    assert.equal(values.size, 0);
    const signedOut = await import("../src/api.js?session-signed-out");
    assert.equal(signedOut.getAccessToken(), "");
  } finally {
    if (originalWindow === undefined) delete globalThis.window;
    else globalThis.window = originalWindow;
  }
});

test("login sends credentials in a no-store POST and returns a token", async () => {
  const original = globalThis.fetch;
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return new Response('{"access_token":"test.jwt.token"}', { status: 200 });
  };
  try {
    setAccessToken("");
    const result = await api.login("admin", "test-password");
    assert.equal(captured.path, "/api/login");
    assert.equal(captured.options.method, "POST");
    assert.equal(captured.options.cache, "no-store");
    assert.deepEqual(JSON.parse(captured.options.body), { username: "admin", password: "test-password" });
    assert.equal(captured.options.headers.has("Authorization"), false);
    assert.equal(result.access_token, "test.jwt.token");
  } finally {
    globalThis.fetch = original;
  }
});

test("authenticated media uses a bearer header and no credential in the URL", async () => {
  const original = globalThis.fetch;
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return new Response("image", { status: 200 });
  };
  try {
    setAccessToken("test.jwt.token");
    await fetchMedia("/api/snapshots/example.jpg");
    assert.equal(captured.path, "/api/snapshots/example.jpg");
    assert.equal(captured.options.headers.get("Authorization"), "Bearer test.jwt.token");
    assert.equal(captured.options.cache, "no-store");
  } finally {
    setAccessToken("");
    globalThis.fetch = original;
  }
});

test("event API requests include the in-memory bearer token", async () => {
  const original = globalThis.fetch;
  let captured;
  globalThis.fetch = async (path, options) => {
    captured = { path, options };
    return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
  };
  try {
    setAccessToken("test.jwt.token");
    assert.deepEqual(await api.events(), []);
    assert.equal(captured.path, "/api/events?limit=100");
    assert.equal(captured.options.headers.get("Authorization"), "Bearer test.jwt.token");
  } finally {
    setAccessToken("");
    globalThis.fetch = original;
  }
});

test("browser WebSocket sends token as a subprotocol, never in the URL", () => {
  const originalLocation = globalThis.location;
  const originalWebSocket = globalThis.WebSocket;
  let socket;
  globalThis.location = { protocol: "https:", host: "example.test" };
  globalThis.WebSocket = class {
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      socket = this;
    }
    close() {}
  };
  try {
    const close = connectEvents("test.jwt.token", () => {});
    assert.equal(socket.url, "wss://example.test/api/ws");
    assert.deepEqual(socket.protocols, ["cammate.jwt", "test.jwt.token"]);
    close();
  } finally {
    globalThis.location = originalLocation;
    globalThis.WebSocket = originalWebSocket;
  }
});

test("multipart JPEG parsing handles split headers and multiple frames", async () => {
  const encoder = new TextEncoder();
  const bytes = encoder.encode(
    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 3\r\n\r\nabc\r\n" +
    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 4\r\n\r\ndefg\r\n",
  );
  const response = new Response(new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7));
      controller.close();
    },
  }));
  const frames = [];
  await readMjpeg(response, (frame) => frames.push(frame));
  assert.deepEqual(await Promise.all(frames.map((frame) => frame.text())), ["abc", "defg"]);
  assert.ok(frames.every((frame) => frame.type === "image/jpeg"));
});

test("multipart JPEG parsing rejects malformed and truncated frames", async () => {
  for (const body of [
    "--frame\r\nContent-Type: image/jpeg\r\n\r\nbad",
    "--frame\r\nContent-Length: 5\r\n\r\nabc",
    "--frame\r\nContent-Length: 20000000\r\n\r\n",
  ]) {
    await assert.rejects(readMjpeg(new Response(body), () => {}));
  }
});
