import React, { useState } from "react";
import { BellRing, CircleCheck, CircleMinus, CircleX, Eraser, ScanFace, Send, Siren, Smartphone, Trash2 } from "lucide-react";
import { api } from "../api.js";
import { Badge, EmptyState, Modal, timeAgo } from "./ui.jsx";
import AuthenticatedImage from "./AuthenticatedImage.jsx";
import AlertDetails, { AlertTime } from "./AlertDetails.jsx";

const CHANNELS = {
  alarm: { label: "Dashboard alarm", icon: BellRing },
  telegram: { label: "Telegram", icon: Send },
  ntfy: { label: "ntfy push", icon: Smartphone },
};

function ReviewBadge({ event }) {
  if (event.kind === "face_match") return <Badge tone="ok" icon={ScanFace}>Face match</Badge>;
  if (event.review === "confirmed") return <Badge tone="ok" icon={CircleCheck}>Confirmed by you</Badge>;
  if (event.review === "rejected") return <Badge tone="neutral" icon={CircleX}>Rejected by you</Badge>;
  if (event.enhanced_crop) return <Badge tone="warn" icon={ScanFace}>Enhanced suggestion: needs review</Badge>;
  return <Badge tone="warn" icon={ScanFace}>Possible match: needs review</Badge>;
}

// Reference photo next to the face seen on camera, with the similarity score and the review buttons.
function FaceReview({ event, onReview, size = "" }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!event.kind?.startsWith("face_")) return null;
  const decide = async (decision) => {
    setBusy(true);
    setError("");
    try {
      onReview(await api.reviewEvent(event.id, decision));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className={`face-review ${size}`}>
      <div className="face-pair">
        {event.ref_image && (
          <figure>
            <AuthenticatedImage src={`/api/snapshots/${event.ref_image}`} alt="Reference face" />
            <figcaption>Reference</figcaption>
          </figure>
        )}
        {event.face_crop && (
          <figure>
            <AuthenticatedImage src={`/api/snapshots/${event.face_crop}`} alt="Face seen on camera" />
            <figcaption>Original camera crop</figcaption>
          </figure>
        )}
        {event.enhanced_crop && (
          <figure>
            <AuthenticatedImage src={`/api/snapshots/${event.enhanced_crop}`} alt="AI-enhanced face suggestion" />
            <figcaption>Enhanced suggestion, not source evidence</figcaption>
          </figure>
        )}
        <div className="face-meta">
          <ReviewBadge event={event} />
          <span className="muted small" title="Cosine similarity of the two face embeddings. This is a score, not a probability.">
            Similarity {Number(event.score).toFixed(2)}
          </span>
          {event.enhanced_crop && <span className="muted small">Enhancement may alter identity; confirm using the original crop.</span>}
          {event.review && event.kind === "face_possible" && (
            <div className="review-actions">
              <button className="btn sm primary" disabled={busy || event.review === "confirmed"} onClick={() => decide("confirmed")}>
                <CircleCheck size={14} /> Same person
              </button>
              <button className="btn sm" disabled={busy || event.review === "rejected"} onClick={() => decide("rejected")}>
                <CircleX size={14} /> Not the same
              </button>
            </div>
          )}
        </div>
      </div>
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}

function DeliveryChip({ channel, result }) {
  const meta = CHANNELS[channel] || { label: channel, icon: BellRing };
  const failed = result.startsWith("failed");
  const skipped = result.startsWith("skipped");
  const Status = failed ? CircleX : skipped ? CircleMinus : CircleCheck;
  const tone = failed ? "bad" : skipped ? "neutral" : "ok";
  return (
    <span className={`delivery ${tone}`} title={result}>
      <meta.icon size={13} /> {meta.label}
      <Status size={13} />
    </span>
  );
}

function DeleteAlert({ event, onDelete }) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const remove = async () => {
    if (!confirming) { setConfirming(true); return; }
    setBusy(true);
    setError("");
    try { await onDelete(event.id); }
    catch (failure) { setError(failure.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="alert-delete">
      <button className={`btn sm ${confirming ? "danger" : "ghost"}`} onClick={remove} disabled={busy}
        aria-label={confirming ? `Confirm delete alert ${event.id}` : `Delete alert ${event.id}`}>
        <Trash2 size={14} /> {busy ? "Deleting..." : confirming ? "Confirm delete" : "Delete alert"}
      </button>
      {confirming && <button className="btn sm ghost" onClick={() => setConfirming(false)} disabled={busy}>Cancel</button>}
      {error && <p className="error-text" role="alert">{error}</p>}
    </div>
  );
}

export default function AlertsPanel({ events, selectedId, onOpen, onClose, onClear, onDelete, onReview, canManage }) {
  const zoom = events.find((event) => event.id === selectedId);
  const [error, setError] = useState("");

  const trigger = async () => {
    setError("");
    try {
      await api.trigger("Manual test alarm triggered by the operator");
    } catch (e) {
      setError(e.message);
    }
  };
  const clear = async () => {
    setError("");
    try { await onClear(); }
    catch (e) { setError(e.message); }
  };

  return (
    <section className="card panel">
      <div className="card-head">
        <div>
          <h2>Alerts</h2>
          <p className="muted">Everything the system has flagged, with a snapshot and delivery status.</p>
        </div>
        {canManage && <div className="head-right">
          <button className="btn" onClick={trigger}>
            <Siren size={15} /> Test alarm
          </button>
          <button className="btn ghost" onClick={clear} disabled={!events.length}>
            <Eraser size={15} /> Clear all
          </button>
        </div>}
      </div>
      {error && <p className="error-text">{error}</p>}
      {selectedId && !zoom && <div role="alert">
        <p>This alert is unavailable. It may have been deleted or be outside the loaded history.</p>
        <button className="btn" onClick={onClose}>Back to alerts</button>
      </div>}

      {events.length === 0 ? (
        <EmptyState icon={BellRing} title="No alerts yet">
          When a rule is triggered it appears here, with the snapshot that caused it.
        </EmptyState>
      ) : (
        <div className="table alerts-table">
          <div className="table-head">
            <span>Snapshot</span>
            <span>Alert</span>
            <span>Delivery</span>
            <span className="right">Time</span>
          </div>
          <ul className="rows">
            {events.map((e, index) => (
              <li key={e.id ?? `${e.created_at}-${index}`} className="row alert-row">
                <div>
                  {e.snapshot ? (
                    <button className="thumb-btn" onClick={(event) => onOpen(event, e.id)} aria-label="View snapshot">
                      <AuthenticatedImage src={`/api/snapshots/${e.snapshot}`} alt="Snapshot" loading="lazy" />
                    </button>
                  ) : (
                    <div className="thumb-btn none">No snapshot</div>
                  )}
                </div>
                <div className="cell-main">
                  <strong>{e.rule_name}</strong>
                  <AlertDetails event={e} compact />
                  <FaceReview event={e} onReview={onReview} />
                </div>
                <div data-label="Delivery" className="badges flat">
                  {Object.entries(e.results || {}).map(([channel, result]) => (
                    <DeliveryChip key={channel} channel={channel} result={result} />
                  ))}
                </div>
                <div className="right cell-time">
                  <strong>{timeAgo(e.created_at)}</strong>
                  <span className="muted small"><AlertTime seconds={e.created_at} /></span>
                  {canManage && <DeleteAlert event={e} onDelete={onDelete} />}
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      <Modal open={!!zoom} onClose={onClose} wide title={zoom?.rule_name || ""}
        className={`alert-dialog${zoom?.snapshot ? "" : " no-snapshot"}`}
        footer={<button className="btn" onClick={onClose}>Back to alerts</button>}>
        {zoom && <div className={`alert-detail-layout${zoom.snapshot ? "" : " no-snapshot"}`}>
          {zoom.snapshot && <div className="alert-detail-image">
            <AuthenticatedImage className="zoom" src={`/api/snapshots/${zoom.snapshot}`} alt="Alert snapshot" />
          </div>}
          <div className="alert-detail-info">
            <AlertDetails event={zoom} showAlertTime />
            <FaceReview event={zoom} onReview={onReview} size="large" />
          </div>
        </div>}
      </Modal>
    </section>
  );
}
