import React, { useEffect, useState } from "react";
import { BellRing, Check, Copy, ExternalLink, Send, Smartphone } from "lucide-react";
import { api } from "../api.js";
import { Spinner, Switch } from "./ui.jsx";

// Each channel links THIS browser to the user's own destination; rules made here alert only that destination.
const TG_KEY = "telegramCode";
const NTFY_KEY = "ntfyCode";

export function useTelegram(configured) {
  const [code, setCode] = useState(() => localStorage.getItem(TG_KEY) || "");
  const [state, setState] = useState({ paired: false, name: null, link: null, pending: false, error: "" });

  const check = async (c) => {
    try {
      const r = await api.telegramPairStatus(c);
      if (!r.known) {
        localStorage.removeItem(TG_KEY);
        setCode("");
        setState((s) => ({ ...s, paired: false, pending: false, error: "Pairing expired or disconnected. Connect Telegram again." }));
      } else {
        setState((s) => ({ ...s, paired: r.paired, name: r.name, pending: r.paired ? false : s.pending, error: "" }));
      }
    } catch (e) {
      setState((s) => ({ ...s, error: `Could not check Telegram: ${e.message}` }));
    }
  };

  useEffect(() => {
    if (code && configured) check(code);
  }, [code, configured]);

  useEffect(() => {
    if (!state.pending || !code) return undefined;
    const t = setInterval(() => check(code), 2000);
    return () => clearInterval(t);
  }, [state.pending, code]);

  const connect = async () => {
    setState((s) => ({ ...s, error: "" }));
    try {
      const r = await api.telegramPair();
      if (!r.link) throw new Error("The bot is not reachable yet, try again in a few seconds");
      localStorage.setItem(TG_KEY, r.code);
      setCode(r.code);
      setState({ paired: false, name: null, link: r.link, pending: true, error: "" });
      window.open(r.link, "_blank", "noopener");
    } catch (e) {
      setState((s) => ({ ...s, error: e.message }));
    }
  };

  const disconnect = async () => {
    try {
      if (code) await api.telegramUnpair(code);
      localStorage.removeItem(TG_KEY);
      setCode("");
      setState({ paired: false, name: null, link: null, pending: false, error: "" });
    } catch (e) {
      setState((s) => ({ ...s, error: `Disconnect failed: ${e.message}` }));
    }
  };

  return { code, ...state, connect, disconnect };
}

export function useNtfy(enabled) {
  const [code, setCode] = useState(() => localStorage.getItem(NTFY_KEY) || "");
  const [subscription, setSubscription] = useState(null);
  const [msg, setMsg] = useState({ text: "", bad: false });

  useEffect(() => {
    if (!code || !enabled) return;
    api
      .ntfyStatus(code)
      .then((r) => {
        if (r.known) setSubscription(r);
        else {
          localStorage.removeItem(NTFY_KEY);
          setCode("");
          setSubscription(null);
        }
      })
      .catch((e) => setMsg({ text: `Could not check ntfy: ${e.message}`, bad: true }));
  }, [code, enabled]);

  const setup = async () => {
    setMsg({ text: "", bad: false });
    try {
      const r = await api.ntfySetup();
      localStorage.setItem(NTFY_KEY, r.code);
      setCode(r.code);
      setSubscription({ known: true, ...r });
    } catch (e) {
      setMsg({ text: e.message, bad: true });
    }
  };

  const test = async () => {
    setMsg({ text: "Sending…", bad: false });
    try {
      await api.ntfyTest(code);
      setMsg({ text: "Test sent. Check your phone.", bad: false });
    } catch (e) {
      setMsg({ text: e.message, bad: true });
    }
  };

  const remove = async () => {
    try {
      if (code) await api.ntfyRemove(code);
      localStorage.removeItem(NTFY_KEY);
      setCode("");
      setSubscription(null);
      setMsg({ text: "", bad: false });
    } catch (e) {
      setMsg({ text: `Disconnect failed: ${e.message}`, bad: true });
    }
  };

  const copy = async () => {
    try {
      if (!navigator.clipboard) throw new Error("Copy requires HTTPS or localhost. Select and copy the displayed topic instead.");
      await navigator.clipboard.writeText(subscription.topic);
      setMsg({ text: "Topic copied.", bad: false });
    } catch (e) {
      setMsg({ text: e.message, bad: true });
    }
  };
  return { code, subscription, msg, ready: enabled && !!subscription, setup, test, remove, copy };
}

function ChannelCard({ icon: Icon, title, description, checked, onChange, disabled, note, children }) {
  return (
    <div className={`channel ${checked ? "on" : ""} ${disabled ? "off" : ""}`}>
      <div className="channel-row">
        <div className="channel-icon">
          <Icon size={18} />
        </div>
        <div className="grow">
          <strong>{title}</strong>
          <p className="muted">{note || description}</p>
        </div>
        <Switch checked={checked} onChange={onChange} disabled={disabled} label={title} />
      </div>
      {checked && !disabled && children && <div className="channel-body">{children}</div>}
    </div>
  );
}

export function TelegramSetup({ tg }) {
  if (tg.paired) {
    return (
      <div className="setup-line ok">
        <Check size={15} /> Alerts go only to <strong>{tg.name}</strong> on Telegram.
        <button type="button" className="btn sm ghost" onClick={tg.disconnect} title="Pause rules that use this chat and disconnect">
          Disconnect
        </button>
        {tg.error && <span className="error-text" role="alert">{tg.error}</span>}
      </div>
    );
  }
  if (tg.pending) {
    return (
      <div className="setup-line">
        <Spinner size={15} /> Waiting for you to press <strong>Start</strong> in the bot…
        <a href={tg.link} target="_blank" rel="noreferrer" className="link">
          Open again <ExternalLink size={12} />
        </a>
        {tg.error && <span className="error-text" role="alert">{tg.error}</span>}
      </div>
    );
  }
  return (
    <div className="setup-line">
      Your alerts stay private to your own chat.
      <button type="button" className="btn sm primary" onClick={tg.connect}>
        Connect Telegram
      </button>
      {tg.error && <span className="error-text">{tg.error}</span>}
    </div>
  );
}

export function NtfySetup({ nt }) {
  if (!nt.ready) {
    return (
      <div className="setup-line">
        Free phone push notifications, no account needed.
        <button type="button" className="btn sm primary" onClick={nt.setup}>
          Set up ntfy
        </button>
        {nt.msg.text && <span className={nt.msg.bad ? "error-text" : "muted"}>{nt.msg.text}</span>}
      </div>
    );
  }
  return (
    <div className="ntfy-ready">
      <div className="setup-line ok">
        <Check size={15} /> Your private topic
        <code>{nt.subscription.topic}</code>
        <button type="button" className="btn sm ghost" onClick={nt.copy}>
          <Copy size={13} /> Copy
        </button>
      </div>
      <ol className="steps">
        <li>
          Install the <strong>ntfy</strong> app (Android / iOS).
        </li>
        <li>
          Add the server <code>{nt.subscription.server.replace(/^https?:\/\//, "")}</code> (Use another server) and subscribe to your topic
          {nt.subscription.app_url && (
            <>
              , or{" "}
              <a className="link" href={nt.subscription.app_url}>
                open it in the app
              </a>
            </>
          )}
          .
        </li>
        <li>Send a test to confirm it arrives.</li>
      </ol>
      <div className="setup-line">
        <button type="button" className="btn sm" onClick={nt.test}>
          Send test notification
        </button>
        <button type="button" className="btn sm ghost" onClick={nt.remove} title="Pause rules that use this topic and disconnect">
          Disconnect
        </button>
        {nt.msg.text && <span className={nt.msg.bad ? "error-text" : "muted"}>{nt.msg.text}</span>}
      </div>
      <p className="muted small">Anyone who knows this topic can read your alerts, so keep it private.</p>
    </div>
  );
}

export function ChannelPicker({ values, setValues, status, tg, nt, preservedChannels = [] }) {
  const tgConfigured = !!status?.telegram?.configured;
  const ntfyEnabled = !!status?.ntfy?.enabled;
  const set = (key) => (v) => setValues((p) => ({ ...p, [key]: v }));

  return (
    <div className="channels">
      <ChannelCard
        icon={BellRing}
        title="Dashboard alarm"
        description="Siren and banner for everyone who has the dashboard open."
        checked={values.alarm}
        onChange={set("alarm")}
      />
      <ChannelCard
        icon={Send}
        title="Telegram (only me)"
        description="A private message with the snapshot to your Telegram."
        note={preservedChannels.includes("telegram") ? "The existing Telegram recipient will be kept." : tgConfigured ? undefined : "Not configured on the server (set TELEGRAM_BOT_TOKEN in .env)."}
        checked={values.telegram}
        onChange={set("telegram")}
        disabled={!tgConfigured && !preservedChannels.includes("telegram")}
      >
        {!preservedChannels.includes("telegram") && <TelegramSetup tg={tg} />}
      </ChannelCard>
      <ChannelCard
        icon={Smartphone}
        title="ntfy push (only me)"
        description="Push notification with the snapshot on your phone."
        note={preservedChannels.includes("ntfy") ? "The existing private ntfy destination will be kept." : ntfyEnabled ? undefined : "Disabled on this server."}
        checked={values.ntfy}
        onChange={set("ntfy")}
        disabled={!ntfyEnabled && !preservedChannels.includes("ntfy")}
      >
        {!preservedChannels.includes("ntfy") && <NtfySetup nt={nt} />}
      </ChannelCard>
    </div>
  );
}
