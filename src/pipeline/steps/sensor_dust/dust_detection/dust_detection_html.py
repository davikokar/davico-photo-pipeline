"""Self-contained HTML page for reviewing detected dust spots.

Shows every analysed image with its overlay and one crop per spot (original next to a
contrast-stretched copy). Each spot can be confirmed or rejected; the export button
downloads ``dust_detection_NNN.json`` with the decisions, to be placed in the session
directory. Images are referenced by relative path, so the page must stay in the session
directory next to the ``dust_detection/`` folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def generate_review_html(payload: dict, output_path: Path, next_version: int) -> Path:
    """Write the review page for the current ``dust_detection.json`` payload.

    :param dict payload: Content of ``dust_detection.json``
    :param Path output_path: Where to write the HTML file
    :param int next_version: Version number the exported JSON should carry
    :return: Path to the written HTML file
    """
    # Escaping "</" keeps file names from closing the <script> block
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = (
        _TEMPLATE.replace("__SESSION__", _escape(str(payload.get("session_id", ""))))
        .replace("__NEXT_VERSION__", f"{next_version:03d}")
        .replace("__DATA__", data)
    )
    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Dust detection review — __SESSION__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #111; color: #ddd; font: 14px/1.4 system-ui, sans-serif; }
  header { position: sticky; top: 0; z-index: 1; display: flex; gap: 16px; align-items: center;
           padding: 12px 20px; background: #1b1b1b; border-bottom: 1px solid #333; }
  header h1 { font-size: 16px; margin: 0; flex: 1; }
  button { background: #2a2a2a; color: #ddd; border: 1px solid #444; border-radius: 4px;
           padding: 4px 10px; cursor: pointer; }
  button:hover { border-color: #888; }
  button.primary { background: #e8c547; color: #111; border-color: #e8c547; font-weight: 600; }
  main { padding: 16px 20px; }
  h2 { font-size: 15px; margin: 24px 0 8px; color: #e8c547; }
  .image { background: #181818; border: 1px solid #2a2a2a; border-radius: 6px; padding: 12px; margin-bottom: 12px; }
  .image-head { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; margin-bottom: 8px; }
  .image-head .name { font-weight: 600; }
  .muted { color: #888; }
  .overlay { max-width: 480px; width: 100%; display: block; margin-bottom: 10px; border: 1px solid #333; }
  .spots { display: flex; flex-wrap: wrap; gap: 10px; }
  .spot { border: 2px solid #444; border-radius: 6px; padding: 6px; background: #202020; }
  .spot.confirmed { border-color: #3fa34d; }
  .spot.rejected { border-color: #c0392b; opacity: 0.6; }
  .spot img { display: block; height: 160px; }
  .spot .meta { font-size: 12px; margin: 4px 0; }
  .spot .actions { display: flex; gap: 6px; }
</style>
</head>
<body>
<header>
  <h1>Dust detection review — __SESSION__</h1>
  <span id="counts" class="muted"></span>
  <button onclick="setAll('confirmed')">Confirm all</button>
  <button onclick="setAll('rejected')">Reject all</button>
  <button class="primary" onclick="exportJson()">Export dust_detection___NEXT_VERSION__.json</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const NEXT_VERSION = "__NEXT_VERSION__";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function allSpots() {
  return DATA.groups.flatMap(g => g.images.flatMap(i => i.spots));
}

function updateCounts() {
  const spots = allSpots();
  const count = s => spots.filter(x => x.status === s).length;
  document.getElementById("counts").textContent =
    spots.length + " spots: " + count("confirmed") + " confirmed, " +
    count("rejected") + " rejected, " + count("pending") + " pending";
}

function setStatus(spot, card, status) {
  spot.status = spot.status === status ? "pending" : status;
  card.className = "spot " + spot.status;
  updateCounts();
}

function setAll(status) {
  allSpots().forEach(s => s.status = status);
  render();
}

function render() {
  const root = document.getElementById("root");
  root.replaceChildren();
  for (const group of DATA.groups) {
    root.appendChild(el("h2", null, group.id + " · " + group.type));
    for (const image of group.images) {
      const box = el("div", "image");
      const head = el("div", "image-head");
      head.appendChild(el("span", "name", image.filename));
      head.appendChild(el("span", "muted", (image.camera_model || "unknown camera") +
        " · " + image.width + "×" + image.height + " · imgsz " + image.imgsz.join(", ")));
      box.appendChild(head);

      const link = el("a");
      link.href = image.overlay;
      link.target = "_blank";
      const overlay = el("img", "overlay");
      overlay.src = image.overlay;
      overlay.loading = "lazy";
      link.appendChild(overlay);
      box.appendChild(link);

      const spots = el("div", "spots");
      if (image.spots.length === 0) spots.appendChild(el("span", "muted", "No spots detected"));
      image.spots.forEach((spot, index) => {
        const card = el("div", "spot " + spot.status);
        const crop = el("img");
        crop.src = spot.crop;
        crop.loading = "lazy";
        crop.title = "left: original · right: contrast-stretched";
        card.appendChild(crop);
        card.appendChild(el("div", "meta", "#" + (index + 1) + " · conf " + spot.confidence.toFixed(2) +
          " · " + Math.round(spot.width) + " px · found at " + spot.imgsz.join("/")));
        const actions = el("div", "actions");
        const ok = el("button", null, "✓ Dust");
        ok.onclick = () => setStatus(spot, card, "confirmed");
        const ko = el("button", null, "✗ Not dust");
        ko.onclick = () => setStatus(spot, card, "rejected");
        actions.append(ok, ko);
        card.appendChild(actions);
        spots.appendChild(card);
      });
      box.appendChild(spots);
      root.appendChild(box);
    }
  }
  updateCounts();
}

function exportJson() {
  const payload = Object.assign({}, DATA, {
    generated_at: new Date().toISOString(),
    reviewed: true,
  });
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "dust_detection_" + NEXT_VERSION + ".json";
  link.click();
  URL.revokeObjectURL(url);
}

render();
</script>
</body>
</html>
"""
