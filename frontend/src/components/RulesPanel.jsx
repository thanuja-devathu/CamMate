import React, { useState } from "react";
import { BellRing, Brain, Clock, Pencil, Plus, ScanFace, Send, ShieldAlert, Smartphone, Trash2, TriangleAlert, Zap } from "lucide-react";
import { api } from "../api.js";
import { Badge, EmptyState, Switch, formatCooldown } from "./ui.jsx";
import RuleModal from "./RuleModal.jsx";
import AuthenticatedImage from "./AuthenticatedImage.jsx";

function channelBadges(rule) {
  return rule.actions.map((a) => {
    if (a === "telegram") return <Badge key={a} icon={Send}>Telegram · {rule.notify_name || "you"}</Badge>;
    if (a === "ntfy") return <Badge key={a} icon={Smartphone}>ntfy push</Badge>;
    return <Badge key={a} icon={BellRing}>Dashboard alarm</Badge>;
  });
}

function RuleRow({ rule, state, refresh, onEdit }) {
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const firing = !!state?.active;
  const tone = firing ? "firing" : rule.enabled ? "watching" : "paused";

  const remove = async () => {
    if (!confirming) {
      setConfirming(true);
      setTimeout(() => setConfirming(false), 3000);
      return;
    }
    await mutate(() => api.deleteRule(rule.id));
  };

  const mutate = async (fn) => {
    setBusy(true);
    setError("");
    try { await fn(); await refresh(); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };

  return (
    <li className={`row rule ${tone}`}>
      <div className="cell-title">
        <span className={`status-dot ${tone}`} title={firing ? "Triggered" : rule.enabled ? "Watching" : "Paused"} />
        {rule.ref_image && <AuthenticatedImage className="ref" src={`/api/refs/${rule.ref_image}`} alt="Reference" />}
        <div className="grow">
          <strong>{rule.instruction}</strong>
          {error && <p className="error-text" role="alert">{error}</p>}
          {firing && (
            <div className="badges flat">
              <Badge tone="bad" icon={ShieldAlert}>Triggered now</Badge>
            </div>
          )}
        </div>
      </div>
      <div data-label="Evaluation" className="badges flat">
        {rule.supported === false ? (
          <Badge tone="bad" icon={ShieldAlert} title={rule.evaluation_reason}>Unsupported condition</Badge>
        ) : rule.mode === "face" ? (
          <Badge tone="ok" icon={ScanFace} title={rule.evaluation_reason}>Face matching</Badge>
        ) : rule.mode === "instant" ? (
          <Badge tone="accent" icon={Zap} title={rule.evaluation_reason}>Detector count</Badge>
        ) : (
          <>
            <Badge tone="violet" icon={Brain} title={rule.evaluation_reason}>Vision model</Badge>
            {rule.approximate_count && <Badge tone="warn" icon={TriangleAlert} title={rule.evaluation_reason}>Estimated count</Badge>}
          </>
        )}
      </div>
      <div data-label="Alerts via" className="badges flat">{channelBadges(rule)}</div>
      <div data-label="Repeat" className="cell-text" title="Minimum time between repeat alerts for this rule">
        <Clock size={13} /> {formatCooldown(rule.cooldown)}
      </div>
      <div data-label="Last check" className="muted small cell-text">{state?.reason || "–"}</div>
      <div className="cell-actions">
        <Switch disabled={busy} checked={rule.enabled} onChange={(v) => mutate(() => api.toggleRule(rule.id, v))} label={rule.enabled ? "Pause rule" : "Resume rule"} />
        <button className="btn icon ghost" onClick={() => onEdit(rule)} disabled={busy} aria-label="Edit rule" title="Edit rule">
          <Pencil size={16} />
        </button>
        <button
          className={`btn icon ${confirming ? "danger" : "ghost"}`}
          onClick={remove}
          disabled={busy}
          aria-label={confirming ? "Confirm delete" : "Delete rule"}
          title={confirming ? "Click again to confirm" : "Delete rule"}
        >
          <Trash2 size={16} />
        </button>
      </div>
    </li>
  );
}

export default function RulesPanel({ rules, monitor, status, refresh }) {
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState(null);
  const create = () => { setEditing(null); setOpen(true); };

  return (
    <section className="card panel">
      <div className="card-head">
        <div>
          <h2>Watch rules</h2>
          <p className="muted">The system checks the feed continuously and alerts you when a rule is met.</p>
        </div>
        <button className="btn primary" onClick={create}>
          <Plus size={16} /> New rule
        </button>
      </div>

      {rules.length === 0 ? (
        <EmptyState
          icon={ShieldAlert}
          title="No rules yet"
          action={
            <button className="btn primary" onClick={create}>
              <Plus size={16} /> Create your first rule
            </button>
          }
        >
          For example “alert me when more than 5 people are visible” or “a helmet is visible”.
        </EmptyState>
      ) : (
        <div className="table rules-table">
          <div className="table-head">
            <span>Rule</span>
            <span>Evaluation</span>
            <span>Alerts via</span>
            <span>Repeat</span>
            <span>Last check</span>
            <span className="right">Active</span>
          </div>
          <ul className="rows">
            {rules.map((r) => (
              <RuleRow key={r.id} rule={r} state={monitor?.rules?.[r.id]} refresh={refresh}
                onEdit={(rule) => { setEditing(rule); setOpen(true); }} />
            ))}
          </ul>
        </div>
      )}

      {open && <RuleModal open onClose={() => setOpen(false)} onCreated={refresh} status={status} rule={editing} />}
    </section>
  );
}
