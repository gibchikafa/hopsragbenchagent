// The MANEB tutor's chat app: Hopsworks' chat server (@hopsworks/agent-chat, from the
// app's image) plus one route of its own, which serves the scan of an exam page.
// The agent cites a page as a link to that route (`api/page/<doc>/<page>`), and the
// page opens it in a viewer beside the answer (web/main.jsx).
//
// deploy.py copies this folder to Resources/chat-apps/<app name>; see AGENTS.md there.

import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import path from "node:path";

import { startChatApp } from "@hopsworks/agent-chat";

// Where ocr_pipeline.py wrote the scans: Resources/maneb, two folders up from
// Resources/chat-apps/<app name>.
const PAGES_DIR =
  process.env.MANEB_PAGES_DIR ?? path.resolve(import.meta.dirname, "..", "..", "maneb");

await startChatApp({
  appDir: import.meta.dirname,
  title: "MANEB past-paper tutor",
  welcome:
    "Moni! Ask me a question from a MANEB past paper (MSCE Biology, Physics or Physical Science), or a topic to revise.",
  accentColor: "#0b6b3a",
  routes: async (req, res, { path: route, sendJson }) => {
    // The exam papers are the same for everyone, so the route does not look at `who`.
    const match = /^\/api\/page\/([a-z0-9_]{1,64})\/(\d{1,4})$/.exec(route);
    if (req.method !== "GET" || !match) return false;
    const file = path.join(PAGES_DIR, match[1], `p${match[2].padStart(4, "0")}.jpg`);
    try {
      const info = await stat(file);
      res.writeHead(200, {
        "Content-Type": "image/jpeg",
        "Content-Length": info.size,
        "Cache-Control": "private, max-age=86400",
      });
      createReadStream(file).pipe(res);
    } catch {
      sendJson(404, { error: "No such page" });
    }
    return true;
  },
});
