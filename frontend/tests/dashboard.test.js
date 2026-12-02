import test from "node:test";
import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { build } from "esbuild";
import Module from "node:module";
import { fileURLToPath } from "node:url";
test("login page renders username and password without a manual JWT input", async () => {
  const filename = fileURLToPath(new URL("../src/components/Login.jsx", import.meta.url));
  const result = await build({ entryPoints: [filename], bundle: true, platform: "node", format: "cjs",
    external: ["react"], write: false });
  const loaded = new Module(filename);
  loaded.filename = filename;
  loaded.paths = Module._nodeModulePaths(fileURLToPath(new URL("../", import.meta.url)));
  loaded._compile(result.outputFiles[0].text, filename);
  const html = renderToStaticMarkup(React.createElement(loaded.exports.default, {
    username: "admin", password: "", busy: false, error: "",
  }));
  assert.match(html, /Username/);
  assert.match(html, /Password/);
  assert.match(html, /Sign in/);
  assert.match(html, /type="password"/);
  assert.match(html, /autoComplete="username"/);
  assert.match(html, /autoComplete="current-password"/);
  assert.match(html, /aria-label="Show password" aria-pressed="false"/);
  assert.doesNotMatch(html, /Paste JWT|First-time setup|setup-user|not encrypted|trusted private network/);
});

async function loadComponent(name) {
  const filename = fileURLToPath(new URL(`../src/components/${name}.jsx`, import.meta.url));
  const result = await build({ entryPoints: [filename], bundle: true, platform: "node", format: "cjs",
    external: ["react"], write: false });
  const loaded = new Module(filename);
  loaded.filename = filename;
  loaded.paths = Module._nodeModulePaths(fileURLToPath(new URL("../", import.meta.url)));
  loaded._compile(result.outputFiles[0].text, filename);
  return loaded.exports;
}

test("login keeps errors visible and disables credentials while signing in", async () => {
  const Login = (await loadComponent("Login")).default;
  const html = renderToStaticMarkup(React.createElement(Login, {
    username: "admin", password: "", busy: true, error: "Unable to sign in. Please retry.",
  }));
  assert.match(html, /aria-busy="true"/);
  assert.match(html, /role="alert">Unable to sign in\. Please retry\./);
  assert.match(html, /id="login-username"[^>]*disabled=""/);
  assert.match(html, /id="login-password"[^>]*disabled=""/);
  assert.match(html, /type="submit" disabled=""/);
  assert.match(html, /Signing in\.\.\./);
});

test("processing preview is automatic and remains visible while an uploaded queue drains", async () => {
  const VideoPanel = (await loadComponent("VideoPanel")).default;
  const render = (source, monitor = {}) => renderToStaticMarkup(React.createElement(VideoPanel, {
    source, monitor, detector: { ready: true },
  }));
  const html = render(
    { active: true, connected: false, completed: true, kind: "file", label: "demo.mp4" },
    { frame_queue: { pending: 2, processing: 1 }, analysis_frame: { id: 8, state: "processing" } },
  );
  assert.match(html, /Video completed/);
  assert.match(html, /Processing frame/);
  assert.match(html, /class="stage-pane analysis-pane"/);
  assert.doesNotMatch(html, /Show processing frame/);
  assert.doesNotMatch(html, /Connecting to the source|Detection boxes/);
  assert.doesNotMatch(html, /Frame-to-alert flow|analysis-flow/);
  assert.doesNotMatch(render({ active: false, connected: false }), /Processing frame|Last rule analysis/);
  assert.match(render({ active: true, connected: true, kind: "file", label: "demo.mp4" }), /Processing frame/);
  assert.doesNotMatch(
    render({ active: true, connected: false, completed: true, kind: "file", label: "demo.mp4" }),
    /Processing frame/,
  );
  assert.match(render({ active: false, connected: false }, {
    frame_queue: { pending: 1, processing: 1 },
  }), /class="stage-pane analysis-pane"/);
});

test("completed videos return to the empty source panel after analysis drains", async () => {
  const VideoPanel = (await loadComponent("VideoPanel")).default;
  const html = renderToStaticMarkup(React.createElement(VideoPanel, {
    source: { active: true, connected: false, completed: true, kind: "file", label: "demo.mp4" },
    detector: {}, monitor: {
      frame_queue: { pending: 0, processing: 0 }, summary: "Previous video scene.",
      frame_context: { context: "Previous context.", frames_included: 4 },
    },
  }));
  assert.match(html, /No source/);
  assert.match(html, /No video source connected/);
  assert.doesNotMatch(html, /demo\.mp4|Video completed|Processing frame|Queue:|Previous video scene|Previous context/);
  const SourceBar = (await loadComponent("SourceBar")).default;
  const controls = renderToStaticMarkup(React.createElement(SourceBar, {
    source: { active: true, completed: true }, onChange: () => {},
  }));
  assert.doesNotMatch(controls, /Disconnect/);
});

test("processing metadata contains only capture position, frame ID and queue counts", async () => {
  const VideoPanel = (await loadComponent("VideoPanel")).default;
  const html = renderToStaticMarkup(React.createElement(VideoPanel, {
    source: { active: true, connected: false, completed: true, kind: "file" },
    detector: {},
    monitor: {
      analysis_frame: {
        id: 461, captured_at: Date.parse("2026-11-30T07:22:18Z") / 1000, position: 2,
        stage: "Independent components; waiting for required results", workers_active: 37,
        components: { yolo: { ready: true }, ollama: { state: "processing" } },
      },
      frame_queue: { pending: 0, processing: 37, pending_bytes: 300000, oldest_pending_at: 100 },
    },
  }));
  assert.match(html, /Captured 12:52:18 · video 0:02/);
  assert.match(html, /Frame #461/);
  assert.match(html, /Queue: 0 pending · 37 processing/);
  assert.doesNotMatch(html, /Sampled frames|Ollama workers|Independent components|oldest of|yolo:|ollama:| MB|Oldest pending/);
});

test("latest scene description and detector details render on separate rows", async () => {
  const VideoPanel = (await loadComponent("VideoPanel")).default;
  const summary = "People stand in a hallway. YOLO estimates on this frame: person: 8. Reference-face checks: 1; possible matches: 0.";
  const html = renderToStaticMarkup(React.createElement(VideoPanel, {
    source: { active: false, connected: false }, detector: {}, monitor: { summary },
  }));
  assert.match(html, /<p>People stand in a hallway\.<\/p>/);
  assert.match(html, /<p class="scene-details">YOLO estimates on this frame: person: 8\. Reference-face checks: 1; possible matches: 0\.<\/p>/);
});

test("sign out is available in the header", async () => {
  const Header = (await loadComponent("Header")).default;
  const html = renderToStaticMarkup(React.createElement(Header, {
    page: "home", counts: { rules: 0, unread: 0, total: 0 }, status: {}, onSignOut: () => {},
  }));
  assert.match(html, /Sign out/);
  assert.match(html, /Rule analysis/);
});

test("selected alerts open their detail, including alerts without snapshots", async () => {
  const AlertsPanel = (await loadComponent("AlertsPanel")).default;
  const events = [
    { id: 42, rule_name: "Crowd", message: "Eight people", created_at: 100, snapshot: "crowd.jpg" },
    { id: 41, rule_name: "Manual alert", message: "Manual test", created_at: 100, snapshot: null },
  ];
  const render = (selectedId) => renderToStaticMarkup(React.createElement(AlertsPanel, {
    events, selectedId, onOpen: () => {}, onClose: () => {},
  }));
  assert.match(render(42), /role="dialog" aria-modal="true" aria-label="Crowd"/);
  assert.match(render(42), /class="alert-detail-layout"/);
  assert.match(render(42), /class="alert-detail-image"/);
  assert.match(render(42), /class="alert-detail-info"/);
  assert.match(render(41), /role="dialog" aria-modal="true" aria-label="Manual alert"/);
  assert.match(render(41), /class="alert-detail-layout no-snapshot"/);
  assert.match(render(41), /Back to alerts/);
  assert.doesNotMatch(render(null), /role="dialog"/);
  assert.match(render(99), /This alert is unavailable/);
});

test("individual recent alerts link directly to their selected detail", async () => {
  const RecentAlerts = (await loadComponent("RecentAlerts")).default;
  const html = renderToStaticMarkup(React.createElement(RecentAlerts, {
    events: [{ id: 42, rule_name: "Crowd", message: "Eight people", created_at: 100 }],
    seenId: 0, onOpen: () => {},
  }));
  assert.match(html, /href="#\/alerts\/42"/);
  assert.match(html, /href="#\/alerts"/);
});

test("alert details render labelled rows with IST first and UTC second", async () => {
  const AlertDetails = (await loadComponent("AlertDetails")).default;
  const html = renderToStaticMarkup(React.createElement(AlertDetails, {
    event: {
      rule_name: "More than 5 people",
      message: "8 people detected (more than 5 people) [Captured 2026-11-30 07:16:28 UTC; analysis delay 0.2s]",
    },
  }));
  for (const label of ["Frame summary", "Rule", "Capture time", "Analysis delay"]) {
    assert.match(html, new RegExp(`<dt>${label}</dt>`));
  }
  assert.match(html, /<dd>8 people detected<\/dd>/);
  assert.match(html, /0.2 seconds/);
  assert.ok(html.indexOf("12:46:28 (IST)") < html.indexOf("07:16:28 (UTC)"));
  assert.doesNotMatch(html, /\[Captured|analysis delay 0.2s/);
});

test("compact alerts show only the frame summary, retaining the count explanation", async () => {
  const AlertDetails = (await loadComponent("AlertDetails")).default;
  const html = renderToStaticMarkup(React.createElement(AlertDetails, {
    compact: true, showAlertTime: true,
    event: {
      rule_name: "Alert me if there is more than 3 females",
      message: "Estimated in this image: 4 people who appear female-presenting. Alert condition: more than 3 female-presenting people. [Captured 2026-11-30T07:16:28Z; analysis delay 0.2s]",
      captured_at: 1796022988, alert_delay_seconds: 0.2, created_at: 1796022990,
    },
  }));
  assert.match(html, /<dt>Frame summary<\/dt>/);
  assert.match(html, /4 people who appear female-presenting/);
  assert.match(html, /Alert condition: more than 3 female-presenting people/);
  assert.doesNotMatch(html, /<dt>Rule|Capture time|Analysis delay|Alert time|\[Captured|\(IST\)|\(UTC\)/);
});

