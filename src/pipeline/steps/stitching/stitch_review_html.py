"""Self-contained HTML page for choosing the projection of every panorama.

Shows one low-resolution preview per projection and group, with the area that the ``crop`` mode keeps
outlined. The export button downloads ``10_stitching_settings_NNN.json``, to be placed in the session
directory. Images are referenced by relative path, so the page must stay in the session directory.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.steps.stitching.stitching_io import STITCH_SETTINGS_BASENAME


def generate_review_html(settings: dict, output_path: Path, next_version: int) -> Path:
    """Write the review page for the current stitch settings.

    :param dict settings: Stitch settings (aggregate with reviewed projections applied)
    :param Path output_path: Where to write the HTML file
    :param int next_version: Version number the exported JSON should carry
    :return: Path to the written HTML file
    :rtype: Path
    """
    # Escaping "</" keeps file names from closing the <script> block
    data = json.dumps(settings, ensure_ascii=False).replace("</", "<\\/")
    html = (
        _TEMPLATE.replace("__SESSION__", _escape(str(settings.get("session_id", ""))))
        .replace("__EXPORT_FILENAME__", f"{STITCH_SETTINGS_BASENAME}_{next_version:03d}.json")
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
<title>Panorama projection review — __SESSION__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #111; color: #ddd; font: 14px/1.4 system-ui, sans-serif; }
  header { position: sticky; top: 0; z-index: 2; display: flex; gap: 16px; align-items: center;
           padding: 12px 20px; background: #1b1b1b; border-bottom: 1px solid #333; }
  header h1 { font-size: 16px; margin: 0; flex: 1; }
  button { background: #2a2a2a; color: #ddd; border: 1px solid #444; border-radius: 4px;
           padding: 4px 10px; cursor: pointer; }
  button:hover { border-color: #888; }
  button.primary { background: #e8c547; color: #111; border-color: #e8c547; font-weight: 600; }
  main { padding: 16px 20px; }
  h2 { font-size: 15px; margin: 24px 0 4px; color: #e8c547; }
  .muted { color: #888; }
  .card { background: #181818; border: 2px solid #2a2a2a; border-radius: 6px; padding: 10px 12px;
          margin: 10px 0; cursor: pointer; }
  .card.selected { border-color: #e8c547; }
  .head { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; margin-bottom: 8px; }
  .head .name { font-weight: 600; }
  .badge { font-size: 12px; color: #111; background: #8fbf6a; border-radius: 3px; padding: 0 6px; }
  .head a { color: #8ab4f8; margin-left: auto; }
  .frame { position: relative; line-height: 0; background: #000; }
  .frame img { width: 100%; height: auto; display: block; }
  .crop { position: absolute; border: 2px dashed #e8c547; pointer-events: none; }
  body.hide-crop .crop { display: none; }
</style>
</head>
<body>
<header>
  <h1>Panorama projection review — __SESSION__</h1>
  <label><input type="checkbox" id="showCrop" checked> outline the cropped area</label>
  <button class="primary" onclick="exportJson()">Export __EXPORT_FILENAME__</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const EXPORT_FILENAME = "__EXPORT_FILENAME__";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function pretty(name) {
  const spaced = name.replace(/^transverse(.+)/, "transverse $1");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function percent(fraction) {
  return (fraction * 100).toFixed(3) + "%";
}

function buildCard(group, preview, cards) {
  const [canvasW, canvasH] = preview.projected_size;
  const [x, y, w, h] = preview.crop_rect;
  const card = el("div", "card");
  cards.push({ card, projection: preview.projection });

  const radio = el("input");
  radio.type = "radio";
  radio.name = group.id;
  radio.checked = group.projection === preview.projection;
  radio.onchange = () => { group.projection = preview.projection; markSelected(group, cards); };
  card.onclick = () => radio.click();

  const head = el("div", "head");
  head.append(radio, el("span", "name", pretty(preview.projection)));
  if (preview.projection === group.default_projection) head.appendChild(el("span", "badge", "ICE default"));
  const kept = Math.round(100 * w * h / (canvasW * canvasH));
  head.appendChild(el("span", "muted", canvasW + " × " + canvasH + " px · crop keeps " + w + " × " + h + " (" + kept + "% of the canvas)"));
  const link = el("a", null, "open preview");
  link.href = preview.relative_path;
  link.target = "_blank";
  link.onclick = event => event.stopPropagation();
  head.appendChild(link);

  const frame = el("div", "frame");
  const image = el("img");
  image.src = preview.relative_path;
  image.alt = preview.projection;
  const crop = el("div", "crop");
  Object.assign(crop.style, {
    left: percent(x / canvasW), top: percent(y / canvasH),
    width: percent(w / canvasW), height: percent(h / canvasH),
  });
  frame.append(image, crop);

  card.append(head, frame);
  return card;
}

function markSelected(group, cards) {
  cards.forEach(entry => entry.card.classList.toggle("selected", entry.projection === group.projection));
}

function render() {
  const root = document.getElementById("root");
  root.replaceChildren();
  for (const group of DATA.groups) {
    root.appendChild(el("h2", null, group.id + " · " + group.type));
    root.appendChild(el("div", "muted", "camera motion: " + group.motion_model + " · ICE default projection: " + pretty(group.default_projection || "none")));
    const cards = [];
    for (const preview of group.previews) root.appendChild(buildCard(group, preview, cards));
    markSelected(group, cards);
  }
}

function exportJson() {
  const payload = Object.assign({}, DATA, { generated_at: new Date().toISOString(), reviewed: true });
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = EXPORT_FILENAME;
  link.click();
  URL.revokeObjectURL(url);
}

document.getElementById("showCrop").onchange = event => document.body.classList.toggle("hide-crop", !event.target.checked);
render();
</script>
</body>
</html>
"""
