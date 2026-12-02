const timeOptions = {
  day: "2-digit", month: "2-digit", year: "numeric",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
};
const istFormatter = new Intl.DateTimeFormat("en-GB", { ...timeOptions, timeZone: "Asia/Kolkata" });
const utcFormatter = new Intl.DateTimeFormat("en-GB", { ...timeOptions, timeZone: "UTC" });
const validSeconds = (value) => typeof value === "number" && Number.isFinite(value) && value >= 0;

export function formatAlertTime(seconds) {
  if (!validSeconds(seconds)) return null;
  const date = new Date(seconds * 1000);
  if (!Number.isFinite(date.getTime())) return null;
  return {
    iso: date.toISOString(),
    ist: `${istFormatter.format(date)} (IST)`,
    utc: `${utcFormatter.format(date)} (UTC)`,
  };
}

export function alertDetails(event) {
  const message = event.message || "";
  const metadata = message.match(/\s*\[Captured (.+?); analysis delay (\d+(?:\.\d+)?)s\]\s*$/);
  const description = metadata ? message.slice(0, metadata.index).trim() : message;
  const count = description.match(/^(.* detected) \(([^()]*)\)$/);
  const legacyCapture = metadata
    ? Date.parse(metadata[1].replace(/ UTC$/, "Z").replace(" ", "T")) / 1000 : null;
  return {
    summary: count ? count[1] : description || "No frame summary recorded",
    rule: event.rule_name || count?.[2] || "No rule recorded",
    capturedAt: validSeconds(event.captured_at) ? event.captured_at : legacyCapture,
    delay: validSeconds(event.alert_delay_seconds) ? event.alert_delay_seconds
      : metadata ? Number(metadata[2]) : null,
  };
}
