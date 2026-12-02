import { afterEach, mock, test } from "node:test";
import assert from "node:assert/strict";
import { streamChat } from "../src/api.js";

afterEach(() => mock.restoreAll());

function servePackets(packets) {
  const bytes = new TextEncoder().encode(packets);
  mock.method(globalThis, "fetch", async () => new Response(new ReadableStream({
    start(controller) {
      // Exercise JSON lines and multi-byte text split across network chunks.
      for (let i = 0; i < bytes.length; i += 3) controller.enqueue(bytes.slice(i, i + 3));
      controller.close();
    },
  })));
}

test("evidence arrives independently of answer tokens, including a final line without a newline", async () => {
  const evidence = { frames: [{ id: 1, image: "data:image/jpeg;base64,abc", video_seconds: 7.5 }] };
  servePackets(`${JSON.stringify({ evidence })}\n{"delta":"Frame 1: café"}\n{"done":true}`);
  const seen = [];
  await streamChat("What is here?", [], (text) => seen.push(text), (frames) => seen.push(frames));
  assert.deepEqual(seen, [evidence, "Frame 1: café"]);
});

test("model failures leave the captured evidence available but reject the answer", async () => {
  servePackets('{"evidence":{"frames":[{"id":1}]}}\n{"error":"Ollama unavailable"}\n');
  let evidence;
  await assert.rejects(streamChat("What is here?", [], () => {}, (e) => { evidence = e; }), /Ollama unavailable/);
  assert.equal(evidence.frames[0].id, 1);
});

test("a truncated stream cannot masquerade as a complete answer", async () => {
  servePackets('{"delta":"Partial answer"}\n');
  await assert.rejects(streamChat("What is here?", [], () => {}), /ended early/);
});

test("follow-ups send only the server evidence token and conversation, not replacement images", async () => {
  const fetchMock = mock.method(globalThis, "fetch", async () => new Response('{"done":true}\n'));
  const history = [{ role: "assistant", content: "A person holds a dark object." }];
  const token = "a".repeat(32);
  await streamChat("Is that a device?", history, () => {}, () => {}, token);
  assert.deepEqual(JSON.parse(fetchMock.mock.calls[0].arguments[1].body), {
    message: "Is that a device?", history, context_id: token, mode: "fast", reuse_context: false, allow_previous_source: false,
  });
  await streamChat("What is happening now?", history, () => {});
  assert.equal(JSON.parse(fetchMock.mock.calls[1].arguments[1].body).context_id, null);
  assert.equal(JSON.parse(fetchMock.mock.calls[1].arguments[1].body).mode, "fast");
});

test("detailed answers explicitly reuse the original context", async () => {
  const fetchMock = mock.method(globalThis, "fetch", async () => new Response('{"done":true}\n'));
  const token = "b".repeat(32);
  await streamChat("What is happening now?", [], () => {}, () => {}, token, "slow", true);
  assert.deepEqual(JSON.parse(fetchMock.mock.calls[0].arguments[1].body), {
    message: "What is happening now?", history: [], context_id: token, mode: "slow", reuse_context: true, allow_previous_source: false,
  });
});

test("previous-frame follow-ups explicitly allow an older source", async () => {
  const fetchMock = mock.method(globalThis, "fetch", async () => new Response('{"done":true}\n'));
  await streamChat("What is that?", [], () => {}, () => {}, "c".repeat(32), "fast", false, true);
  const body = JSON.parse(fetchMock.mock.calls[0].arguments[1].body);
  assert.equal(body.allow_previous_source, true);
  assert.equal(body.reuse_context, false);
});
