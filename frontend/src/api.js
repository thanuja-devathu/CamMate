const SESSION_KEY = "cammateAccessToken";
let accessToken = typeof window === "undefined" ? "" : window.sessionStorage.getItem(SESSION_KEY) || "";

export function setAccessToken(token) {
  if (typeof window !== "undefined") {
    if (token) window.sessionStorage.setItem(SESSION_KEY, token);
    else window.sessionStorage.removeItem(SESSION_KEY);
  }
  accessToken = token;
}

export function getAccessToken() {
  return accessToken;
}

async function errorDetail(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((issue) => `${issue.loc?.join(".") || "Input"}: ${issue.msg}`).join("; ");
  } catch {
    // Non-JSON errors still need a useful HTTP status.
  }
  return response.statusText || `HTTP ${response.status}`;
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(`/api${path}`, { ...options, headers });
  if (!response.ok) {
    const error = new Error(await errorDetail(response));
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export async function fetchMedia(path, signal) {
  const headers = new Headers();
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(path, { headers, signal, cache: "no-store" });
  if (!response.ok) throw new Error(await errorDetail(response));
  return response;
}

export async function readMjpeg(response, onFrame) {
  if (!response.body) throw new Error("Live stream has no response body.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("ascii");
  let buffer = new Uint8Array();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        if (buffer.length > 2) throw new Error("Live stream ended mid-frame.");
        return;
      }
      const merged = new Uint8Array(buffer.length + value.length);
      merged.set(buffer);
      merged.set(value, buffer.length);
      buffer = merged;
      while (buffer.length) {
        let end = -1;
        for (let i = 0; i <= buffer.length - 4; i++) {
          if (buffer[i] === 13 && buffer[i + 1] === 10 && buffer[i + 2] === 13 && buffer[i + 3] === 10) {
            end = i;
            break;
          }
        }
        if (end < 0) {
          if (buffer.length > 8192) throw new Error("Invalid live-stream headers.");
          break;
        }
        if (end > 8192) throw new Error("Invalid live-stream headers.");
        const header = decoder.decode(buffer.subarray(0, end)).trim();
        const match = /^--frame\r\n[\s\S]*content-length:\s*(\d+)\s*$/im.exec(header);
        if (!match) throw new Error("Invalid live-stream frame.");
        const length = Number(match[1]);
        if (!Number.isSafeInteger(length) || length < 1 || length > 10 * 1024 * 1024) {
          throw new Error("Invalid live-stream frame size.");
        }
        const start = end + 4;
        if (buffer.length < start + length) break;
        onFrame(new Blob([buffer.slice(start, start + length)], { type: "image/jpeg" }));
        buffer = buffer.slice(start + length);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  login: (username, password) => request("/login", { ...json("POST", { username, password }), cache: "no-store" }),
  status: () => request("/status"),
  setSource: (kind, target) => request("/source", json("POST", { kind, target })),
  uploadVideo: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request("/source/upload", { method: "POST", body: fd });
  },
  clearSource: () => request("/source", { method: "DELETE" }),
  rules: () => request("/rules"),
  createRule: (values) => saveRule("POST", "/rules", values),
  updateRule: (id, values) => saveRule("PUT", `/rules/${id}`, values),
  previewRule: (instruction, hasImage, referenceKind = "") =>
    request(`/rules/preview?instruction=${encodeURIComponent(instruction)}&has_image=${hasImage}&reference_kind=${encodeURIComponent(referenceKind)}`),
  toggleRule: (id, enabled) => request(`/rules/${id}?enabled=${enabled}`, { method: "PATCH" }),
  deleteRule: (id) => request(`/rules/${id}`, { method: "DELETE" }),
  referenceCheck: (file) => {
    const fd = new FormData();
    fd.append("image", file);
    return request("/rules/reference-check", { method: "POST", body: fd });
  },
  reviewEvent: (id, decision) => request(`/events/${id}/review`, json("POST", { decision })),
  events: () => request("/events?limit=100"),
  clearEvents: () => request("/events", { method: "DELETE" }),
  deleteEvent: (id) => request(`/events/${id}`, { method: "DELETE" }),
  trigger: (message) => request("/trigger", json("POST", { message })),
  telegramPair: () => request("/telegram/pair", { method: "POST" }),
  telegramPairStatus: (code) => request(`/telegram/pair/${code}`),
  ntfySetup: () => request("/ntfy/setup", { method: "POST" }),
  ntfyStatus: (code) => request(`/ntfy/${code}`),
  ntfyTest: (code) => request(`/ntfy/${code}/test`, { method: "POST" }),
  ntfyRemove: (code) => request(`/ntfy/${code}`, { method: "DELETE" }),
  telegramUnpair: (code) => request(`/telegram/pair/${code}`, { method: "DELETE" }),
};

function saveRule(method, path, { instruction, name, actions, cooldown, image, telegramCode, ntfyCode, removeImage }) {
  const form = new FormData();
  form.append("instruction", instruction);
  form.append("name", name || "");
  form.append("actions", actions.join(","));
  form.append("cooldown", String(cooldown));
  if (telegramCode) form.append("telegram_code", telegramCode);
  if (ntfyCode) form.append("ntfy_code", ntfyCode);
  if (image) form.append("image", image);
  if (removeImage) form.append("remove_image", "true");
  return request(path, { method, body: form });
}

// Receives validated per-frame answers and their evidence (NDJSON).
export async function streamChat(message, history, onDelta, onEvidence, contextId = null, mode = "fast", reuseContext = false, allowPreviousSource = false) {
  const options = json("POST", {
    message, history, context_id: contextId, mode, reuse_context: reuseContext, allow_previous_source: allowPreviousSource,
  });
  if (accessToken) options.headers.Authorization = `Bearer ${accessToken}`;
  const response = await fetch("/api/chat", options);
  if (!response.ok) {
    throw new Error(await errorDetail(response));
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = false;
  const consume = (line) => {
    if (!line.trim()) return;
    const msg = JSON.parse(line);
    if (msg.error) throw new Error(msg.error);
    if (msg.evidence) onEvidence?.(msg.evidence);
    if (msg.delta) onDelta(msg.delta);
    if (msg.done) completed = true;
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        consume(buffer.slice(0, nl));
        buffer = buffer.slice(nl + 1);
      }
    }
    buffer += decoder.decode();
    consume(buffer);
    if (!completed) throw new Error("The answer stream ended early. The captured frames are still shown; please retry.");
  } finally {
    reader.releaseLock();
  }
}

export function connectEvents(token, onMessage, onOpen, onClose) {
  let ws;
  let closed = false;
  let retry;
  let heartbeat;
  const open = () => {
    if (closed) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    let socket;
    try {
      socket = new WebSocket(`${proto}://${location.host}/api/ws`, ["cammate.jwt", token]);
    } catch (error) {
      onClose?.("Invalid token format; enter a JWT.");
      return;
    }
    ws = socket;
    socket.onmessage = (messageEvent) => {
      try {
        onMessage(JSON.parse(messageEvent.data));
      } catch (error) {
        console.error("Invalid monitoring event", error);
      }
    };
    socket.onclose = () => {
      clearInterval(heartbeat);
      if (!closed) onClose?.("Live connection unavailable or token expired.");
      if (!closed) retry = setTimeout(open, 2000);
    };
    // keep proxies from idling the socket out
    socket.onopen = () => {
      if (closed) { socket.close(); return; }
      heartbeat = setInterval(() => socket.readyState === 1 && socket.send("ping"), 25000);
      onOpen?.();
    };
  };
  open();
  return () => {
    closed = true;
    clearInterval(heartbeat);
    clearTimeout(retry);
    ws?.close();
  };
}
