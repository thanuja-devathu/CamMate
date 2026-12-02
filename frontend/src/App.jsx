import React, { useCallback, useEffect, useState } from "react";
import { BellRing, VolumeX } from "lucide-react";
import { api, connectEvents, getAccessToken, setAccessToken } from "./api.js";
import { startAlarm, stopAlarm, unlockAudio } from "./alarm.js";
import ErrorBoundary from "./components/ErrorBoundary.jsx";
import Header from "./components/Header.jsx";
import Login from "./components/Login.jsx";
import Overview from "./components/Overview.jsx";
import SourceBar from "./components/SourceBar.jsx";
import VideoPanel from "./components/VideoPanel.jsx";
import RecentAlerts from "./components/RecentAlerts.jsx";
import RulesPanel from "./components/RulesPanel.jsx";
import AlertsPanel from "./components/AlertsPanel.jsx";
import Chat from "./components/Chat.jsx";
import { alertHref, navigateToAlert, readRoute } from "./navigation.js";
import AlertDetails from "./components/AlertDetails.jsx";
const SEEN_KEY = "alertsSeenId";

export default function App() {
  const [status, setStatus] = useState(null);
  const [rules, setRules] = useState([]);
  const [events, setEvents] = useState([]);
  const [alarm, setAlarm] = useState(null);
  const [{ page, alertId }, setRoute] = useState(() => readRoute(window.location.hash));
  const [seenId, setSeenId] = useState(() => Number(localStorage.getItem(SEEN_KEY) || 0));
  const [offline, setOffline] = useState(false);
  const [syncError, setSyncError] = useState("");
  const [token, setToken] = useState(getAccessToken);
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [loginError, setLoginError] = useState("");
  const [liveError, setLiveError] = useState("");
  const [authVersion, setAuthVersion] = useState(0);
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "dark");

  const refreshRules = useCallback(() => {
    const requestToken = getAccessToken();
    return api.rules().then((list) => {
    if (getAccessToken() !== requestToken) return;
    setRules(list);
    setSyncError((e) => e.startsWith("Rules refresh failed:") ? "" : e);
    }).catch((e) => {
      if (getAccessToken() === requestToken) setSyncError(`Rules refresh failed: ${e.message}`);
    });
  }, []);
  const refreshStatus = useCallback(() => {
    const requestToken = getAccessToken();
    return api.status().then((value) => {
      if (getAccessToken() === requestToken) setStatus(value);
    }).catch(() => {
      if (getAccessToken() === requestToken) setOffline(true);
    });
  }, []);
  const refreshEvents = useCallback(() => {
    const requestToken = getAccessToken();
    return api.events().then((list) => {
    if (getAccessToken() !== requestToken) return;
    setEvents(list);
    setSyncError((e) => e.startsWith("Alerts refresh failed:") ? "" : e);
    if (localStorage.getItem(SEEN_KEY) === null) {
      const max = list.reduce((m, e) => Number.isInteger(e.id) ? Math.max(m, e.id) : m, 0);
      localStorage.setItem(SEEN_KEY, String(max));
      setSeenId(max);
    }
    }).catch((e) => {
      if (getAccessToken() === requestToken) setSyncError(`Alerts refresh failed: ${e.message}`);
    });
  }, []);
  useEffect(() => {
    const onHash = () => setRoute(readRoute(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (!token) return undefined;
    const poll = () => {
      const requestToken = getAccessToken();
      api
        .status()
        .then((s) => {
          if (getAccessToken() !== requestToken) return;
          setStatus(s);
          setOffline(false);
          if (s.role === "admin") refreshRules();
          else setRules([]);
        })
        .catch((error) => {
          if (getAccessToken() !== requestToken) return;
          setOffline(true);
          if (error.status === 401 || error.status === 403 || error.status === 503) {
            setStatus(null);
            setEvents([]);
            setRules([]);
            setAlarm(null);
            stopAlarm();
            if (error.status === 401 || error.status === 403) {
              setAccessToken("");
              setToken("");
              setLoginError("Your session has ended. Please sign in again.");
            }
          }
        });
      refreshEvents();
    };
    poll();
    const t = setInterval(poll, 2000);
    return () => clearInterval(t);
  }, [refreshRules, refreshEvents, token]);

  useEffect(
    () => {
      if (!token) return undefined;
      return connectEvents(token, (msg) => {
        if (msg.event_type) return;
        if (msg.type === "event") {
          setEvents((prev) => [msg.event, ...prev.filter((e) => e.id !== msg.event.id)].slice(0, 100));
          if (msg.event.actions.includes("alarm")) {
            setAlarm(msg.event);
            startAlarm();
          }
        } else if (msg.type === "event_update" && msg.event) {
          setEvents((prev) => prev.map((e) => (e.id === msg.event.id ? msg.event : e)));
        } else if (msg.type === "events_cleared") {
          setEvents([]);
          setAlarm(null);
          stopAlarm();
        } else if (msg.type === "event_deleted") {
          setEvents((prev) => prev.filter((event) => event.id !== msg.event_id));
          setAlarm((current) => {
            if (current?.id !== msg.event_id) return current;
            stopAlarm();
            return null;
          });
        } else if (msg.type === "generic_alert") {
          refreshEvents();
        }
      }, () => { setLiveError(""); refreshEvents(); }, setLiveError);
    },
    [refreshEvents, token]
  );

  // Being on the Alerts page means everything listed there has been seen.
  useEffect(() => {
    if (page !== "alerts" || !events.length) return;
    const max = events.reduce((m, e) => Number.isInteger(e.id) ? Math.max(m, e.id) : m, 0);
    if (max > seenId) {
      localStorage.setItem(SEEN_KEY, String(max));
      setSeenId(max);
    }
  }, [page, events, seenId]);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    setTheme(next);
  };

  const silence = () => {
    stopAlarm();
    setAlarm(null);
  };

  const viewAlert = (event, id) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigateToAlert(id);
  };

  const closeAlert = () => {
    window.history.replaceState(null, "", "#/alerts");
    setRoute(readRoute(window.location.hash));
  };

  const connect = async (event) => {
    event.preventDefault();
    if (loginBusy) return;
    setLoginBusy(true);
    setLoginError("");
    let value;
    try {
      const result = await api.login(username.trim(), password);
      if (typeof result.access_token !== "string" || !result.access_token) throw new Error("Invalid login response");
      value = result.access_token;
      setAccessToken(value);
    } catch (error) {
      setLoginError(error.message);
      return;
    } finally {
      setPassword("");
      setLoginBusy(false);
    }
    setStatus(null);
    setEvents([]);
    setRules([]);
    setAlarm(null);
    stopAlarm();
    setToken(value);
    setAuthVersion((version) => version + 1);
    setLiveError("");
    setSyncError("");
    setLoginError("");
  };
  const disconnect = () => {
    setAccessToken("");
    setToken("");
    setStatus(null);
    setEvents([]);
    setRules([]);
    setAlarm(null);
    stopAlarm();
    setLiveError("");
    setSyncError("");
  };

  const source = status?.source;
  const monitor = status?.monitor;
  const unread = events.filter((e) => Number.isInteger(e.id) && e.id > seenId).length;
  const counts = { rules: rules.length, unread, total: events.length };
  const isAdmin = status?.role === "admin";

  if (!token) {
    return <Login username={username} password={password} busy={loginBusy} error={loginError}
      onUsername={setUsername} onPassword={setPassword} onSubmit={connect} />;
  }

  return (
    <div className="app" onClick={unlockAudio}>
      <Header status={status} offline={offline} theme={theme} onToggleTheme={toggleTheme} onSignOut={disconnect} page={page} counts={counts} />
      {liveError && <div className="sync-error" role="status">{liveError}</div>}
      {syncError && <div className="sync-error" role="alert">{syncError} <button className="btn sm" onClick={() => { setSyncError(""); refreshRules(); refreshEvents(); }}>Retry</button></div>}

      {alarm && (
        <div className="alarm-banner" role="alert">
          <BellRing size={18} />
          <div className="alarm-message">
            <strong>{alarm.rule_name}</strong>
            <AlertDetails event={alarm} compact />
          </div>
          {alertId !== alarm.id && (
            <a className="btn" href={alertHref(alarm.id)} onClick={(event) => viewAlert(event, alarm.id)}>
              View
            </a>
          )}
          <button className="btn" onClick={silence}>
            <VolumeX size={16} /> Silence alarm
          </button>
        </div>
      )}

        <main className="workspace" hidden={page !== "home"}>
          <div className="col-main">
            <ErrorBoundary label="Overview">
              <Overview events={events} unread={unread} rules={rules} monitor={monitor} eventStats={status?.event_stats} />
            </ErrorBoundary>
            {isAdmin && <ErrorBoundary label="Source">
              <SourceBar source={source} onChange={refreshStatus} />
            </ErrorBoundary>}
            {isAdmin && <ErrorBoundary label="Video">
              <VideoPanel key={authVersion} source={source} monitor={monitor} detector={status?.detector} />
            </ErrorBoundary>}
            <ErrorBoundary label="Recent alerts">
              <RecentAlerts events={events} seenId={seenId} onOpen={viewAlert} />
            </ErrorBoundary>
          </div>
          {token && status?.role && <aside className="col-chat">
            {isAdmin && <ErrorBoundary label="Live chat">
              <Chat connected={!!source?.connected} sourceGeneration={source?.generation} />
            </ErrorBoundary>}
          </aside>}
        </main>

      {page === "rules" && (
        <main className="page">
          <div className="page-inner">
            {isAdmin ? <ErrorBoundary label="Rules">
              <RulesPanel rules={rules} monitor={monitor} status={status} refresh={refreshRules} />
            </ErrorBoundary> : <p>Administrator access is required for rules.</p>}
          </div>
        </main>
      )}

      {page === "alerts" && (
        <main className="page">
          <div className="page-inner">
            <ErrorBoundary label="Alerts">
              <AlertsPanel
                events={events}
                selectedId={alertId}
                onOpen={viewAlert}
                onClose={closeAlert}
                canManage={isAdmin}
                onClear={async () => { await api.clearEvents(); setEvents([]); silence(); }}
                onDelete={async (id) => {
                  await api.deleteEvent(id);
                  setEvents((previous) => previous.filter((event) => event.id !== id));
                  if (alarm?.id === id) silence();
                }}
                onReview={(updated) => setEvents((prev) => prev.map((e) => (e.id === updated.id ? updated : e)))}
              />
            </ErrorBoundary>
          </div>
        </main>
      )}
    </div>
  );
}
