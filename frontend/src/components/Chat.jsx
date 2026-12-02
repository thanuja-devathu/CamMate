import React, { useEffect, useRef, useState } from "react";
import { Bot, ChevronDown, Send, TriangleAlert, User } from "lucide-react";
import { Modal, Spinner } from "./ui.jsx";
import { streamChat } from "../api.js";

const SUGGESTIONS = ["What is happening here?", "How many people are there?", "Describe the scene"];
function TypingDots() {
  return (
    <span className="typing" aria-label="Thinking">
      <i />
      <i />
      <i />
    </span>
  );
}

export default function Chat({ connected, sourceGeneration }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [zoom, setZoom] = useState(null);
  const [context, setContext] = useState(null);
  const [usePrevious, setUsePrevious] = useState(false);
  const scrollRef = useRef(null);
  const contextAvailable = !!context?.context_id;

  // Scroll only the message list. (Using scrollIntoView here returns a Promise in current browsers, which React
  // rejects as an effect result, and it can also scroll the whole page.)
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => setUsePrevious(false), [sourceGeneration]);

  const send = async (text, detailOf = null) => {
    const question = text.trim();
    if (!question || busy) return;
    const previous = !detailOf && usePrevious && contextAvailable;
    if (!detailOf && !previous && !connected) return;
    const historyGeneration = previous ? context.source_generation : sourceGeneration;
    const history = detailOf ? detailOf.history : previous ? messages
      .filter((message) => !message.error && message.content && message.sourceGeneration === historyGeneration)
      .map(({ role, content }) => ({ role, content })) : [];
    const questionGeneration = detailOf ? detailOf.sourceGeneration : historyGeneration;
    const contextId = detailOf ? detailOf.evidence.context_id : previous ? context.context_id : null;
    setMessages((m) => [...m,
      ...(!detailOf ? [{ role: "user", content: question, sourceGeneration: questionGeneration }] : []),
      { role: "assistant", content: "", sourceGeneration: questionGeneration, question, history,
        mode: detailOf ? "slow" : "fast", complete: false }]);
    if (!detailOf) setInput("");
    setBusy(true);
    const patchLast = (fn) =>
      setMessages((m) => (m.length ? [...m.slice(0, -1), fn(m[m.length - 1])] : m));
    try {
      await streamChat(
        question,
        history,
        (d) => patchLast((last) => ({ ...last, content: last.content + d })),
        (evidence) => {
          if (detailOf && evidence.context_id !== contextId) {
            throw new Error("The server did not reuse the original frames. Restart the app before requesting a detailed answer.");
          }
          setContext(evidence);
          patchLast((last) => ({ ...last, evidence, sourceGeneration: evidence.source_generation }));
        },
        contextId,
        detailOf ? "slow" : "fast",
        !!detailOf,
        previous,
      );
      patchLast((last) => ({ ...last, complete: true }));
    } catch (e) {
      patchLast((last) => ({ ...last, content: e.message, error: true }));
    } finally {
      setBusy(false);
    }
  };

  const isPending = (i) => busy && i === messages.length - 1 && messages[i].role === "assistant";

  return (
    <section className="card chat">
      <div className="card-head">
        <div className="head-left">
          <div className="avatar bot">
            <Bot size={18} />
          </div>
          <div className="title-block">
            <strong>Ask about the feed</strong>
            <span className="muted">{connected ? "Answers include the exact captured frames" : contextAvailable ? "Select previous frames to ask about them" : "Connect a source to start"}</span>
          </div>
        </div>
      </div>

      <div className="messages" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="chat-welcome">
            <p className="muted">Ask anything about what the camera sees, for example how many people are in view, what they are doing, or what they are wearing.</p>
            <p className="muted small">Questions use the latest feed by default. Select previous analysis frames for follow-ups about the same scene, even after disconnecting. Requests for the current feed or a new time need a connected source. Counts are estimates.</p>
            <div className="chips">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="chip" disabled={!connected} onClick={() => send(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`msg-row ${m.role}`}>
            <div className={`avatar ${m.role === "user" ? "user" : "bot"}`}>{m.role === "user" ? <User size={15} /> : <Bot size={15} />}</div>
            <div className={`bubble ${m.role} ${m.error ? "error" : ""}`}>
              {m.evidence && (
                <div className="chat-evidence">
                  <strong>Analysis {m.evidence.frames.length === 1 ? "frame" : "frames"} · {m.evidence.source}</strong>
                  <p>{m.evidence.note}</p>
                  <div className="evidence-grid">
                    {m.evidence.frames.map((frame) => (
                      <button
                        key={frame.id}
                        type="button"
                        className="evidence-frame"
                        onClick={() => setZoom({ ...frame, source: m.evidence.source })}
                        aria-label={`Enlarge analysis frame ${frame.id}: ${frame.label}`}
                      >
                        <img src={frame.image} alt={`Analysis frame ${frame.id}`} />
                        <span>
                          #{frame.id} · {frame.label}
                          {frame.detected && (
                            <b className="evidence-detected">
                              {Object.keys(frame.detected).length
                                ? Object.entries(frame.detected).map(([label, count]) => `${label} ${count}`).join(" · ")
                                : "no detector objects"}
                            </b>
                          )}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {isPending(i) && (
                <span className="waiting" role="status">
                  <TypingDots />
                  <em>{m.evidence ? "Analysing frames…" : "Preparing analysis frames…"}</em>
                </span>
              )}
              {m.content && (
                <div className="answer-text">
                  {m.error && <TriangleAlert size={15} />}
                  {m.content}
                </div>
              )}
              {m.role === "assistant" && m.complete && m.mode === "fast" && m.evidence?.context_id && (
                <button type="button" className="chat-detail-button"
                  disabled={busy}
                  title="Reanalyse the same frames with the detailed model"
                  onClick={() => send(m.question, m)}>
                  Give more detailed answer
                </button>
              )}
            </div>
          </div>
        ))}
      </div>

      {contextAvailable && (
        <div className="chat-context">
          <label className="chat-select">
            <span>Analyse</span>
            <span className="chat-select-wrap">
              <select className="input" aria-label="Analysis context" disabled={busy}
                value={usePrevious ? "previous" : "latest"} onChange={(event) => setUsePrevious(event.target.value === "previous")}>
                <option value="latest">Latest feed (new capture)</option>
                <option value="previous">Previous analysis frames · {context.source}</option>
              </select>
              <ChevronDown size={16} aria-hidden="true" />
            </span>
          </label>
        </div>
      )}
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <div className="composer-input-shell">
          <input
            className="composer-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={!connected && !(contextAvailable && usePrevious) ? "Connect a source first" : busy ? "Answering… you can type the next question" : "Ask a question about the feed…"}
            disabled={!connected && !(contextAvailable && usePrevious)}
            aria-label="Message"
          />
          <div className="composer-tools">
            <span className="composer-model-label">Fast analysis</span>
            <span className="grow" />
            <button className="btn primary icon composer-send"
              disabled={(!connected && !(contextAvailable && usePrevious)) || busy || !input.trim()} aria-label="Send">
              {busy ? <Spinner size={16} /> : <Send size={17} />}
            </button>
          </div>
        </div>
      </form>
      <Modal open={!!zoom} onClose={() => setZoom(null)} wide title="Analysis frame" subtitle={zoom ? `${zoom.source} · ${zoom.label}` : ""}>
        {zoom && <img className="zoom" src={zoom.image} alt="Exact frame sent to the vision model" />}
        <p className="muted small">This is the exact JPEG used for this answer, not the current playback frame.</p>
      </Modal>
    </section>
  );
}
