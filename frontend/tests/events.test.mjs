import { afterEach, mock, test } from "node:test";
import assert from "node:assert/strict";
import { connectEvents } from "../src/api.js";

afterEach(() => mock.restoreAll());

test("reconnect clears old heartbeats, refreshes alerts and teardown cancels reconnect", () => {
  const sockets = [], intervals = new Map(), timeouts = new Map();
  let nextId = 0, opens = 0;
  const original = { WebSocket: globalThis.WebSocket, location: globalThis.location };
  class Socket {
    constructor() { this.readyState = 1; sockets.push(this); }
    send() {}
    close() { this.readyState = 3; this.onclose?.(); }
  }
  globalThis.WebSocket = Socket;
  globalThis.location = { protocol: "http:", host: "test" };
  mock.method(globalThis, "setInterval", (fn) => { intervals.set(++nextId, fn); return nextId; });
  mock.method(globalThis, "clearInterval", (id) => intervals.delete(id));
  mock.method(globalThis, "setTimeout", (fn) => { timeouts.set(++nextId, fn); return nextId; });
  mock.method(globalThis, "clearTimeout", (id) => timeouts.delete(id));
  try {
    const stop = connectEvents("test.jwt.token", () => {}, () => { opens++; });
    sockets[0].onopen();
    assert.equal(intervals.size, 1);
    sockets[0].close();
    assert.equal(intervals.size, 0, "disconnected socket must not leave a heartbeat running");
    const retry = [...timeouts.values()][0];
    timeouts.clear();
    retry();
    sockets[1].onopen();
    assert.equal(opens, 2, "each connection must refresh alerts");
    sockets[1].close();
    stop();
    assert.equal(timeouts.size, 0, "unmount must cancel pending reconnect");
    assert.equal(intervals.size, 0);
  } finally {
    globalThis.WebSocket = original.WebSocket;
    globalThis.location = original.location;
  }
});
