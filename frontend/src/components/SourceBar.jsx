import React, { useEffect, useRef, useState } from "react";
import { Camera, FileVideo, Link2, Unplug } from "lucide-react";
import { api } from "../api.js";
import { Spinner } from "./ui.jsx";

const MODES = [
  { id: "stream", label: "Stream URL", icon: Link2 },
  { id: "webcam", label: "Webcam", icon: Camera },
  { id: "file", label: "Upload", icon: FileVideo },
];

export default function SourceBar({ source, onChange }) {
  const [mode, setMode] = useState("stream");
  const [url, setUrl] = useState("");
  const [cam, setCam] = useState("0");
  const [fileName, setFileName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const fileRef = useRef(null);

  useEffect(() => {
    if (!source?.completed) return;
    setFileName("");
    if (fileRef.current) fileRef.current.value = "";
  }, [source?.completed]);

  const run = async (fn) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await fn();
      onChange();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const submit = (e) => {
    e.preventDefault();
    if (mode === "stream") run(() => api.setSource("stream", url.trim()));
    else if (mode === "webcam") run(() => api.setSource("webcam", cam));
    else if (fileRef.current?.files[0]) run(() => api.uploadVideo(fileRef.current.files[0]));
  };

  const cta = { stream: "Connect", webcam: "Connect", file: "Upload & analyse" }[mode];

  return (
    <section className="card source-bar">
      <div className="segmented" role="tablist" aria-label="Video source type">
        {MODES.map(({ id, label, icon: Icon }) => (
          <button key={id} role="tab" disabled={busy} aria-selected={mode === id} className={mode === id ? "on" : ""} onClick={() => { setMode(id); setFileName(""); }}>
            <Icon size={15} /> {label}
          </button>
        ))}
      </div>

      <form className="source-form" onSubmit={submit}>
        {mode === "stream" && (
          <input
            required
            className="input grow"
            placeholder="rtsp://user:password@192.168.1.20:554/stream1  or  http://host/video"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            aria-label="Stream URL"
          />
        )}
        {mode === "webcam" && (
          <label className="inline-field grow">
            <span className="muted">Camera device index</span>
            <input required className="input narrow" type="number" min="0" value={cam} onChange={(e) => setCam(e.target.value)} />
          </label>
        )}
        {mode === "file" && (
          <label className="file-pick grow">
            <input
              required
              type="file"
              accept="video/*,.mkv"
              ref={fileRef}
              onChange={(e) => setFileName(e.target.files[0]?.name || "")}
            />
            <span className="btn">Choose video…</span>
            <span className={fileName ? "" : "muted"}>{fileName || "mp4, avi, mov, mkv or webm"}</span>
          </label>
        )}
        <button className="btn primary" disabled={busy}>
          {busy && <Spinner size={15} />} {busy ? "Working…" : cta}
        </button>
        {source?.active && !source.completed && (
          <button type="button" className="btn ghost" disabled={busy} onClick={() => run(api.clearSource)}>
            <Unplug size={15} /> Disconnect
          </button>
        )}
      </form>
      {error && <p className="error-text">{error}</p>}
    </section>
  );
}
