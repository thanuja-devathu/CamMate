import React from "react";
import { BellRing, ChevronRight } from "lucide-react";
import { Badge, EmptyState, timeAgo } from "./ui.jsx";
import AuthenticatedImage from "./AuthenticatedImage.jsx";
import { alertHref } from "../navigation.js";
import AlertDetails from "./AlertDetails.jsx";

export default function RecentAlerts({ events, seenId, onOpen }) {
  const recent = events.slice(0, 3);
  return (
    <section className="card panel">
      <div className="card-head">
        <div>
          <h2>Recent rule alerts</h2>
          <p className="muted">The latest things the system flagged.</p>
        </div>
        <a className="btn" href="#/alerts">
          View all <ChevronRight size={15} />
        </a>
      </div>
      {recent.length === 0 ? (
        <EmptyState icon={BellRing} title="No alerts yet">
          Create a rule and the alerts it triggers will show up here.
        </EmptyState>
      ) : (
        <ul className="events compact">
          {recent.map((e, index) => (
            <li key={e.id ?? `${e.created_at}-${index}`}>
              <a href={alertHref(e.id)} onClick={(event) => onOpen(event, e.id)} className="recent-link">
                {e.snapshot ? (
                  <AuthenticatedImage className="mini-thumb" src={`/api/snapshots/${e.snapshot}`} alt="Snapshot" loading="lazy" />
                ) : (
                  <div className="mini-thumb none" />
                )}
                <div className="grow">
                  <div className="event-top">
                    <strong>
                      {e.rule_name}
                      {e.id > seenId && <span className="new-dot" title="New" />}
                    </strong>
                    <span className="muted small">{timeAgo(e.created_at)}</span>
                  </div>
                  <AlertDetails event={e} compact />
                  {e.review === "pending" && <Badge tone="warn">Needs review</Badge>}
                </div>
              </a>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
