import React, { useEffect, useRef, useState } from "react";
import { Maximize2, Shapes, Users, VideoOff } from "lucide-react";
import { Badge, Switch, formatClock } from "./ui.jsx";
import AuthenticatedImage from "./AuthenticatedImage.jsx";

function statusBadge(source) {
  if (!source?.active) return <Badge tone="neutral">No source</Badge>;
  if (source.completed) return <Badge tone="neutral">Video completed</Badge>;
  if (source.connected) {
    return source.kind === "file" ? (
      <Badge tone="info">Playing file</Badge>
    ) : (
      <Badge tone="live">
        <span className="live-dot" /> Live
      </Badge>
    );
  }
  return source.error ? <Badge tone="bad">Offline</Badge> : <Badge tone="warn">Connecting</Badge>;
}

export default function VideoPanel({ source: suppliedSource, monitor, detector }) {
  const [boxes, setBoxes] = useState(true);
  const [frameError, setFrameError] = useState(false);
  const stageRef = useRef(null);
  const analysis = monitor?.analysis_frame;
  const pendingFrames = monitor?.frame_queue?.pending ?? monitor?.queued_samples ?? 0;
  const processingFrames = monitor?.frame_queue?.processing ?? 0;
  const unfinishedAnalysis = !!analysis?.id || pendingFrames > 0 || processingFrames > 0;
  const completed = suppliedSource?.completed && !unfinishedAnalysis;
  const source = completed ? null : suppliedSource;
  const live = !!source?.connected;
  const counts = detector?.counts;
  const people = monitor?.people_count;
  const objectEntries = counts ? Object.entries(counts).filter(([label]) => label !== "person") : [];
  const progress = source?.kind === "file" && source.duration > 0 ? Math.min(100, (source.position / source.duration) * 100) : null;
  const showAnalysisPane = live || source?.active || unfinishedAnalysis;
  const summary = completed ? "" : monitor?.summary || "";
  const detailsIndex = summary.search(/\s+(?:YOLO estimates on this frame:|Reference-face checks:|Profile faces accepted:)/);
  const description = detailsIndex < 0 ? summary : summary.slice(0, detailsIndex);
  const sceneDetails = detailsIndex < 0 ? "" : summary.slice(detailsIndex).trim();
  useEffect(() => setFrameError(false), [analysis?.id]);

  const fullscreen = () => stageRef.current?.requestFullscreen?.();

  return (
    <section className="card video-card">
      <div className="card-head">
        <div className="head-left">
          {statusBadge(source)}
          <div className="title-block">
            <strong>{source?.active ? source.label : "Live feed"}</strong>
            {live && (
              <span className="muted">
                {source.width}×{source.height} · source {source.fps} fps
              </span>
            )}
          </div>
        </div>
        <div className="head-right">
          {live && detector?.ready && (
            <label className="toggle-inline">
              <Switch checked={boxes} onChange={setBoxes} label="Show detection boxes" />
              <span>Detection boxes</span>
            </label>
          )}
          <button className="btn icon ghost" onClick={fullscreen} disabled={!live} aria-label="Fullscreen" title="Fullscreen">
            <Maximize2 size={17} />
          </button>
        </div>
      </div>

      <div className={`stage ${showAnalysisPane ? "stage-split" : ""}`} ref={stageRef}>
        <div className="stage-pane live-pane">
          {showAnalysisPane && <span className="stage-label">Live feed</span>}
          {live ? (
            <AuthenticatedImage
              key={`${source.label}-${source.kind}-${boxes}`}
              src={`/api/stream.mjpg?boxes=${boxes}&src=${encodeURIComponent(source.label)}`}
              stream
              alt="Live camera feed"
            />
          ) : (
            <div className="stage-empty">
              <div className="empty-icon dark">
                <VideoOff size={28} strokeWidth={1.6} />
              </div>
              {source?.completed && <strong>Video completed</strong>}
              {source?.active && !source.error && !source.completed && <strong>Connecting to the source…</strong>}
              {source?.error && (
                <>
                  <strong>Can’t reach the source</strong>
                  <p>{source.error}</p>
                </>
              )}
              {!source?.active && (
                <>
                  <strong>No video source connected</strong>
                  <p>Paste a camera URL above, connect a webcam, or upload a video.</p>
                </>
              )}
            </div>
          )}
          {progress !== null && live && (
            <div className="progress" title={`${formatClock(source.position)} / ${formatClock(source.duration)}`}>
              <div style={{ width: `${progress}%` }} />
            </div>
          )}
        </div>
        {showAnalysisPane && (
          <div className="stage-pane analysis-pane">
            <span className="stage-label">Processing frame</span>
            {analysis?.id && !frameError ? (
              <AuthenticatedImage src={`/api/monitor/frame/${analysis.id}`} alt="VLM monitoring analysis frame" onError={() => setFrameError(true)} />
            ) : (
              <div className="stage-empty">
                <strong>{frameError ? "Frame changed; waiting for update"
                  : pendingFrames > 0 || processingFrames > 0 ? "Waiting for a frame" : "No frame is being analysed"}</strong>
              </div>
            )}
          </div>
        )}
      </div>
      {showAnalysisPane && (
        <div className="analysis-info">
          {analysis?.id && analysis.captured_at != null && (
            <span>Captured {new Date(analysis.captured_at * 1000).toLocaleTimeString("en-GB", { timeZone: "Asia/Kolkata", hourCycle: "h23" })}
              {analysis.position != null ? ` · video ${formatClock(analysis.position)}` : ""}
            </span>
          )}
          {analysis?.id && <span>Frame #{analysis.id}</span>}
          <span>Queue: {pendingFrames} pending · {processingFrames} processing</span>
        </div>
      )}

      <div className="insights">
        <div className="stat">
          <div className="stat-icon">
            <Users size={18} />
          </div>
          <div>
            <span className="muted">People now</span>
            <strong className="big">{live && people != null ? people : "–"}</strong>
          </div>
        </div>
        <div className="stat">
          <div className="stat-icon">
            <Shapes size={18} />
          </div>
          <div>
            <span className="muted" title="All non-person YOLO detections in the current scene, independent of chat questions or rules. Each chip is that label's box count. Objects outside YOLO's labels are not included.">YOLO objects (excluding people)</span>
            <div className="chips">
              {live && objectEntries.length ? (
                objectEntries.map(([label, count]) => (
                  <span key={label} className="chip static">
                    {label} · {count}
                  </span>
                ))
              ) : (
                <strong className="big small">–</strong>
              )}
            </div>
            <span className="muted small">Detected boxes per label, not a count of unknown objects.</span>
          </div>
        </div>
      </div>
      {summary && (
        <div className="scene-summary">
          <span className="muted">Latest scene description</span>
          <p>{description}</p>
          {sceneDetails && <p className="scene-details">{sceneDetails}</p>}
        </div>
      )}
      {!completed && monitor?.frame_context?.context && (
        <details className="scene-context">
          <summary>Rolling one-hour context · {monitor.frame_context.frames_included} analyzed frames</summary>
          <p>{monitor.frame_context.context}</p>
        </details>
      )}
    </section>
  );
}
