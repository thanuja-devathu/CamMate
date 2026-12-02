import React from "react";
import { BellRing, Clock, ListChecks } from "lucide-react";
import { timeAgo } from "./ui.jsx";

function Card({ href, icon: Icon, tone, label, value, sub }) {
  return (
    <a href={href} className={`overview-card ${tone || ""}`}>
      <div className="stat-icon">
        <Icon size={19} />
      </div>
      <div className="grow">
        <span className="muted">{label}</span>
        <strong className="big">{value}</strong>
        <span className="sub">{sub}</span>
      </div>
    </a>
  );
}

export default function Overview({ events, unread, rules, monitor, eventStats }) {
  const dayAgo = Date.now() / 1000 - 86400;
  const last24h = eventStats?.last24h ?? events.filter((e) => e.created_at >= dayAgo).length;
  const active = rules.filter((r) => r.enabled).length;
  const paused = rules.length - active;
  const triggered = rules.filter((r) => monitor?.rules?.[r.id]?.active).length;
  const last = events[0];

  return (
    <div className="overview">
      <Card
        href="#/alerts"
        icon={BellRing}
        tone={unread ? "bad" : ""}
        label="Rule alerts, last 24 hours"
        value={last24h}
        sub={unread ? `${unread} new, not yet viewed` : "Nothing new"}
      />
      <Card
        href="#/rules"
        icon={ListChecks}
        tone={triggered ? "bad" : ""}
        label="Active rules"
        value={active}
        sub={triggered ? `${triggered} triggered right now` : paused ? `${paused} paused` : rules.length ? "All watching" : "No rules yet"}
      />
      <Card
        href="#/alerts"
        icon={Clock}
        label="Last rule alert"
        value={last ? timeAgo(last.created_at) : "–"}
        sub={last ? last.rule_name : "No alerts yet"}
      />
    </div>
  );
}
