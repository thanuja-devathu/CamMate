import { test } from "node:test";
import assert from "node:assert/strict";
import { alertDetails, formatAlertTime } from "../src/alertPresentation.js";

test("alert metadata becomes separate details for both saved message formats", () => {
  for (const captured of ["2026-11-30 07:16:28 UTC", "2026-11-30T07:16:28+00:00"]) {
    const result = alertDetails({
      rule_name: "Alert when more than 5 people are visible",
      message: `8 people detected (more than 5 people) [Captured ${captured}; analysis delay 0.2s]`,
    });
    assert.equal(result.summary, "8 people detected");
    assert.equal(result.rule, "Alert when more than 5 people are visible");
    assert.equal(result.delay, 0.2);
    assert.equal(formatAlertTime(result.capturedAt).ist, "30/11/2026, 12:46:28 (IST)");
    assert.equal(formatAlertTime(result.capturedAt).utc, "30/11/2026, 07:16:28 (UTC)");
  }
});

test("stored timing fields take precedence, including zero delay", () => {
  const result = alertDetails({
    message: "A person holds a possible weapon. [Captured 2026-11-30T07:16:28Z; analysis delay 4.2s]",
    captured_at: 0, alert_delay_seconds: 0,
  });
  assert.equal(result.summary, "A person holds a possible weapon.");
  assert.equal(result.capturedAt, 0);
  assert.equal(result.delay, 0);
});

test("missing capture data is not confused with alert creation time", () => {
  const result = alertDetails({ message: "Manual alarm", created_at: 100 });
  assert.equal(result.summary, "Manual alarm");
  assert.equal(result.capturedAt, null);
  assert.equal(result.delay, null);
  assert.equal(formatAlertTime(null), null);
  assert.equal(formatAlertTime(NaN), null);
});

test("IST date rollover is explicit and independent of browser timezone", () => {
  const time = formatAlertTime(Date.parse("2026-11-30T20:00:00Z") / 1000);
  assert.equal(time.ist, "01/12/2026, 01:30:00 (IST)");
  assert.equal(time.utc, "30/11/2026, 20:00:00 (UTC)");
});
