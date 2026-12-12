// The MANEB tutor's page: Hopsworks' chat page, plus a viewer for the scanned exam
// page a reply cites. A citation is a link to this app's `api/page/<doc>/<page>`
// route (server.mjs); clicking it shows the scan over the chat instead of leaving it.

import { useEffect, useState } from "react";
import { HopsworksChat, appUrl, mount } from "@hopsworks/agent-chat/react";
import "./theme.css";

const PAGE_LINK = /^api\/page\/([a-z0-9_]+)\/(\d+)$/;

function PageViewer({ page, onClose, onStep }) {
  useEffect(() => {
    const onKey = (event) => {
      if (event.key === "Escape") onClose();
      if (event.key === "ArrowRight") onStep(1);
      if (event.key === "ArrowLeft") onStep(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onStep]);

  const src = appUrl(`api/page/${page.doc}/${page.number}`);
  return (
    <div className="maneb-viewer" role="dialog" aria-label="Exam page" onClick={onClose}>
      <div className="maneb-viewer-panel" onClick={(event) => event.stopPropagation()}>
        <div className="maneb-viewer-bar">
          <button type="button" onClick={() => onStep(-1)} disabled={page.number <= 1}>
            ‹ Previous
          </button>
          <span>Scan page {page.number}</span>
          <button type="button" onClick={() => onStep(1)}>
            Next ›
          </button>
          <a href={src} target="_blank" rel="noreferrer">
            Open in new tab
          </a>
          <button type="button" className="maneb-viewer-close" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>
        <div className="maneb-viewer-scroll">
          <img key={src} src={src} alt={`Scanned exam page ${page.number}`} />
        </div>
      </div>
    </div>
  );
}

function App() {
  const [page, setPage] = useState(null);
  return (
    <>
      <HopsworksChat
        footer={
          <p className="maneb-note">
            Answers are the tutor's own explanations, not the official MANEB marking scheme.
          </p>
        }
        onLinkClick={(event, link) => {
          const match = PAGE_LINK.exec(link.path ?? "");
          if (!match) return; // any other link: the browser follows it
          // someone asking for a new tab or window gets one
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          setPage({ doc: match[1], number: Number(match[2]) });
        }}
      />
      {page && (
        <PageViewer
          page={page}
          onClose={() => setPage(null)}
          onStep={(by) =>
            setPage((current) =>
              current && current.number + by >= 1
                ? { ...current, number: current.number + by }
                : current,
            )
          }
        />
      )}
    </>
  );
}

mount(<App />);
