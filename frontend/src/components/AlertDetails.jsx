import React from "react";
import { alertDetails, formatAlertTime } from "../alertPresentation.js";

export function AlertTime({ seconds }) {
  const time = formatAlertTime(seconds);
  if (!time) return <span>Not recorded</span>;
  return <span className="alert-time">
    <time dateTime={time.iso}>{time.ist}</time>
    <time className="utc-time" dateTime={time.iso}>{time.utc}</time>
  </span>;
}

export default function AlertDetails({ event, compact = false, showAlertTime = false }) {
  const details = alertDetails(event);
  return <dl className={`alert-details${compact ? " compact" : ""}`}>
    <div><dt>Frame summary</dt><dd>{details.summary}</dd></div>
    {!compact && <>
      <div><dt>Rule</dt><dd>{details.rule}</dd></div>
      <div><dt>Capture time</dt><dd><AlertTime seconds={details.capturedAt} /></dd></div>
      <div><dt>Analysis delay</dt><dd>{details.delay != null ? `${details.delay.toFixed(1)} seconds` : "Not recorded"}</dd></div>
      {showAlertTime && <div><dt>Alert time</dt><dd><AlertTime seconds={event.created_at} /></dd></div>}
    </>}
  </dl>;
}
