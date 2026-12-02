import React, { useEffect, useMemo, useRef, useState } from "react";
import { Brain, ImagePlus, ScanFace, TriangleAlert, X, Zap } from "lucide-react";
import { api } from "../api.js";
import { ChannelPicker, useNtfy, useTelegram } from "./ChannelBoxes.jsx";
import { Modal, Spinner } from "./ui.jsx";
import AuthenticatedImage from "./AuthenticatedImage.jsx";

const EXAMPLES = [
  "Alert me when more than 5 people are visible",
  "Someone is carrying a bag",
  "A person is visible near the door",
  "A helmet is visible",
];

const COOLDOWNS = [
  [30, "30 seconds"],
  [60, "1 minute"],
  [120, "2 minutes"],
  [300, "5 minutes"],
  [900, "15 minutes"],
  [1800, "30 minutes"],
  [3600, "1 hour"],
];

export default function RuleModal({ open, onClose, onCreated, status, rule = null }) {
  const [instruction, setInstruction] = useState(rule?.instruction || "");
  const [image, setImage] = useState(null);
  const [removeImage, setRemoveImage] = useState(false);
  const [values, setValues] = useState(() => rule
    ? Object.fromEntries(["alarm", "telegram", "ntfy"].map((channel) => [channel, rule.actions.includes(channel)]))
    : { alarm: true, telegram: false, ntfy: false });
  const [cooldown, setCooldown] = useState(rule?.cooldown ?? 120);
  const [evaluation, setEvaluation] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const [ref, setRef] = useState(null); // how the reference photo will be used: { kind, message } or { checking: true }
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileRef = useRef(null);
  const tg = useTelegram(!!status?.telegram?.configured);
  const nt = useNtfy(!!status?.ntfy?.enabled);
  const preview = useMemo(() => (image ? URL.createObjectURL(image) : null), [image]);
  const retainedImage = !!rule?.ref_image && !removeImage;
  const hasImage = !!image || retainedImage;
  const imagePreview = preview || (retainedImage ? `/api/refs/${rule.ref_image}` : null);
  const referenceKind = ref?.kind || (retainedImage ? rule.ref_kind : "");
  const preservedChannels = rule?.actions || [];

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  // Ask the server how this rule will be evaluated (instant detector count vs vision model).
  useEffect(() => {
    if (!open || (!instruction.trim() && !hasImage)) {
      setEvaluation(null);
      setPreviewError("");
      return undefined;
    }
    let cancelled = false;
    setEvaluation(null);
    setPreviewError("");
    const t = setTimeout(() => {
      api.previewRule(instruction, hasImage, referenceKind)
        .then((r) => { if (!cancelled) setEvaluation(r); })
        .catch((err) => { if (!cancelled) setPreviewError(`Rule preview unavailable: ${err.message}`); });
    }, 350);
    return () => { cancelled = true; clearTimeout(t); };
  }, [open, instruction, hasImage, referenceKind]);

  // Tell the user right away whether the reference photo can be used for face matching.
  useEffect(() => {
    if (!image) {
      setRef(null);
      return undefined;
    }
    let cancelled = false;
    setRef({ checking: true });
    api.referenceCheck(image)
      .then((r) => { if (!cancelled) setRef(r); })
      .catch((err) => { if (!cancelled) setRef({ kind: "invalid", message: err.message }); });
    return () => { cancelled = true; };
  }, [image]);

  const reset = () => {
    setInstruction("");
    setImage(null);
    setError("");
    if (fileRef.current) fileRef.current.value = "";
  };

  const submit = async (e) => {
    e.preventDefault();
    if (ref?.checking) return setError("Wait for the reference photo check to finish.");
    if (ref?.kind === "invalid") return setError(ref.message);
    const actions = Object.keys(values).filter((channel) => values[channel]);
    if (!actions.length) return setError("Choose at least one way to be alerted.");
    if (values.telegram && !tg.paired && !preservedChannels.includes("telegram")) return setError("Connect Telegram first, or switch it off.");
    if (values.ntfy && !nt.ready && !preservedChannels.includes("ntfy")) return setError("Set up ntfy first, or switch it off.");
    setBusy(true);
    setError("");
    try {
      const details = {
        instruction,
        actions,
        cooldown,
        image,
        removeImage: removeImage && !image,
        telegramCode: values.telegram && !preservedChannels.includes("telegram") ? tg.code : "",
        ntfyCode: values.ntfy && !preservedChannels.includes("ntfy") ? nt.code : "",
      };
      if (rule) await api.updateRule(rule.id, details);
      else await api.createRule(details);
      reset();
      onCreated();
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={() => { if (!busy) onClose(); }}
      wide
      title={rule ? "Edit watch rule" : "New watch rule"}
      subtitle="Describe in plain language what the system should watch for."
      footer={
        <>
          <button type="button" className="btn ghost" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button form="rule-form" className="btn primary" disabled={busy || evaluation?.supported === false || !!ref?.checking || ref?.kind === "invalid"}>
            {busy && <Spinner size={15} />} {rule ? "Save changes" : "Create rule"}
          </button>
        </>
      }
    >
      <form id="rule-form" className="rule-form" onSubmit={submit}>
        <div className="field">
          <label htmlFor="rule-text">What should be watched?</label>
          <textarea
            id="rule-text"
            className="input"
            rows={3}
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            placeholder={hasImage ? "Optional: alert me when this person or object is visible" : "e.g. Alert me when more than 5 people are visible"}
            required={!hasImage}
            autoFocus
          />
          <div className="chips">
            {EXAMPLES.map((ex) => (
              <button type="button" key={ex} className="chip" onClick={() => setInstruction(ex)}>
                {ex}
              </button>
            ))}
          </div>
          {evaluation && (!hasImage || evaluation.supported === false) && (
            <div className={`mode-hint ${evaluation.mode}`}>
              {evaluation.mode === "instant" ? <Zap size={15} /> : <Brain size={15} />}
              <span>
                <strong>{evaluation.supported === false ? "Unsupported condition." : evaluation.mode === "instant" ? "Detector count." : "Vision model."}</strong>{" "}
                {evaluation.evaluation_reason}
              </span>
            </div>
          )}
          {previewError && <p className="error-text">{previewError}</p>}
        </div>

        <div className="field">
          <label>Reference image (optional)</label>
          {imagePreview ? (
            <div className="ref-preview">
              <AuthenticatedImage src={imagePreview} alt="Reference" />
              <div className="grow">
                <strong>{image?.name || "Current reference image"}</strong>
                <p className="muted">Used as the person or object to look for. Uncertain matches never alert on their own.</p>
              </div>
              <button
                type="button"
                className="btn icon ghost"
                aria-label="Remove image"
                onClick={() => {
                  setImage(null);
                  setRemoveImage(true);
                  if (fileRef.current) fileRef.current.value = "";
                }}
              >
                <X size={16} />
              </button>
            </div>
          ) : (
            <label className="dropzone">
              <ImagePlus size={20} />
              <span>
                <strong>Upload a photo</strong> of a person or object to look for
              </span>
              <input type="file" accept="image/*" ref={fileRef} onChange={(e) => setImage(e.target.files[0] || null)} />
            </label>
          )}
          {ref && (
            <div className={`mode-hint ${ref.checking ? "vision" : ref.kind}`}>
              {ref.checking ? <Spinner size={15} /> : ref.kind === "face" ? <ScanFace size={15} /> : <TriangleAlert size={15} />}
              <span>
                {ref.checking ? (
                  "Checking the photo for a face…"
                ) : (
                  <>
                    <strong>{ref.kind === "face" ? "Face matching." : ref.kind === "object" ? "Appearance only." : "Cannot use this photo."}</strong>{" "}
                    {ref.message}
                  </>
                )}
              </span>
            </div>
          )}
        </div>

        <div className="field">
          <label>How should you be alerted?</label>
          <ChannelPicker values={values} setValues={setValues} status={status} tg={tg} nt={nt} preservedChannels={preservedChannels} />
        </div>

        <div className="field">
          <label htmlFor="cooldown">Repeat alerts</label>
          <select id="cooldown" className="input" value={cooldown} onChange={(e) => setCooldown(Number(e.target.value))}>
            {!COOLDOWNS.some(([seconds]) => seconds === cooldown) && <option value={cooldown}>At most once every {cooldown} seconds</option>}
            {COOLDOWNS.map(([v, label]) => (
              <option key={v} value={v}>
                At most once every {label}
              </option>
            ))}
          </select>
          <p className="muted small">
            Cooldown: after this rule alerts, it stays quiet for this long even if the condition remains true, so you are not
            flooded with the same alert.
          </p>
        </div>

        {error && <p className="error-text">{error}</p>}
      </form>
    </Modal>
  );
}
