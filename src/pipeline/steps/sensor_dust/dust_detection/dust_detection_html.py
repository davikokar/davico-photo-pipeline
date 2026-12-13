"""Self-contained HTML page for reviewing detected dust spots.

Shows every analysed image with its overlay (left-drag right/left zooms in/out around the
pressed point; a slider moves the split between the original and a high-contrast copy)
and, in a scrolling side column, one collapsible card per spot with its crop
(original next to a contrast-stretched copy). Each spot can be confirmed or rejected; the export button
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
  .image-body { display: grid; grid-template-columns: minmax(0, 1fr) 400px; gap: 16px; }
  .viewer-wrap { align-self: start; }
  .viewer { position: relative; overflow: hidden; border: 1px solid #333;
            background: #000; touch-action: none; cursor: zoom-in; }
  .viewer.zooming-out { cursor: zoom-out; }
  .viewer img { display: block; width: 100%; height: 100%; transform-origin: 0 0; user-select: none; }
  .hc-clip { position: absolute; inset: 0; }
  .divider { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: #e8c547;
             pointer-events: none; }
  .compare { display: flex; gap: 8px; align-items: center; margin-top: 6px; font-size: 12px; }
  .compare input { flex: 1; }
  .zoom-level { position: absolute; top: 6px; left: 6px; padding: 1px 6px; font-size: 12px;
                background: rgba(0, 0, 0, 0.65); border-radius: 3px; pointer-events: none; }
  .zoom-reset { position: absolute; top: 6px; right: 6px; cursor: pointer; background: rgba(0, 0, 0, 0.65); }
  .spots-col { position: relative; min-height: 200px; }
  .spots { position: absolute; inset: 0; overflow-y: auto; display: flex; flex-direction: column;
           gap: 8px; padding-right: 4px; }
  .spot { flex-shrink: 0; border: 2px solid #444; border-radius: 6px; background: #202020; }
  .spot.confirmed { border-color: #3fa34d; }
  .spot.rejected { border-color: #c0392b; }
  .spot-head { display: flex; gap: 8px; align-items: center; padding: 6px 8px; cursor: pointer; user-select: none; }
  .spot-head .title { flex: 1; }
  .spot-head .arrow { width: 12px; color: #888; }
  .badge { font-size: 12px; padding: 0 6px; border-radius: 3px; background: #333; }
  .spot.confirmed .badge { background: #3fa34d; color: #111; }
  .spot.rejected .badge { background: #c0392b; color: #fff; }
  .spot-body { padding: 0 8px 8px; }
  .spot.collapsed .spot-body { display: none; }
  .spot-body img { display: block; width: 100%; height: auto; }
  .spot .meta { font-size: 12px; margin: 4px 0; }
  .spot .actions { display: flex; gap: 6px; }
  @media (max-width: 1000px) {
    .image-body { grid-template-columns: 1fr; }
    .spots { position: static; max-height: 60vh; }
  }
</style>
</head>
<body>
<header>
  <h1>Dust detection review — __SESSION__</h1>
  <span class="muted">Click and drag right/left on an image to zoom in/out</span>
  <span id="counts" class="muted"></span>
  <button onclick="setAll('confirmed')">Confirm all</button>
  <button onclick="setAll('rejected')">Reject all</button>
  <button class="primary" onclick="exportJson()">Export dust_detection___NEXT_VERSION__.json</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const NEXT_VERSION = "__NEXT_VERSION__";
const MAX_ZOOM = 16;
const COMPARE_DEFAULT = 50;
const STATUS_LABELS = { pending: "Pending", confirmed: "Dust", rejected: "Not dust" };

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

function setCollapsed(card, collapsed) {
  card.classList.toggle("collapsed", collapsed);
  card.querySelector(".arrow").textContent = collapsed ? "▸" : "▾";
}

function setStatus(spot, card, status) {
  spot.status = spot.status === status ? "pending" : status;
  card.classList.remove("pending", "confirmed", "rejected");
  card.classList.add(spot.status);
  card.querySelector(".badge").textContent = STATUS_LABELS[spot.status];
  if (spot.status !== "pending") setCollapsed(card, true);
  updateCounts();
}

function setAll(status) {
  allSpots().forEach(s => s.status = status);
  render();
}

function attachZoom(viewer, images, label, reset) {
  let scale = 1, tx = 0, ty = 0, drag = null;
  const apply = () => {
    const w = viewer.clientWidth, h = viewer.clientHeight;
    tx = Math.min(0, Math.max(w - w * scale, tx));
    ty = Math.min(0, Math.max(h - h * scale, ty));
    const transform = "translate(" + tx + "px, " + ty + "px) scale(" + scale + ")";
    images.forEach(img => img.style.transform = transform);
    label.textContent = Math.round(scale * 100) + "%";
    label.hidden = reset.hidden = scale === 1;
  };
  // Photoshop-style scrubby zoom: horizontal drag distance sets the zoom around the pressed point
  viewer.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    const rect = viewer.getBoundingClientRect();
    drag = {
      startX: e.clientX, lastX: e.clientX, scale, tx, ty,
      px: e.clientX - rect.left - viewer.clientLeft,
      py: e.clientY - rect.top - viewer.clientTop,
    };
    viewer.setPointerCapture(e.pointerId);
  });
  viewer.addEventListener("pointermove", e => {
    if (!drag) return;
    if (e.clientX !== drag.lastX) viewer.classList.toggle("zooming-out", e.clientX < drag.lastX);
    drag.lastX = e.clientX;
    // 100 px to the right doubles the zoom
    const next = Math.min(MAX_ZOOM, Math.max(1, drag.scale * Math.pow(2, (e.clientX - drag.startX) / 100)));
    tx = drag.px - (drag.px - drag.tx) * next / drag.scale;
    ty = drag.py - (drag.py - drag.ty) * next / drag.scale;
    scale = next;
    apply();
  });
  const endDrag = () => { drag = null; viewer.classList.remove("zooming-out"); };
  viewer.addEventListener("pointerup", endDrag);
  viewer.addEventListener("pointercancel", endDrag);
  reset.addEventListener("pointerdown", e => e.stopPropagation());
  reset.onclick = () => { scale = 1; tx = ty = 0; apply(); };
  apply();
}

function overlayImage(src, alt) {
  const img = el("img");
  img.src = src;
  img.loading = "lazy";
  img.draggable = false;
  img.alt = alt;
  return img;
}

// Original on the left of the split, high-contrast copy on the right
function buildCompareSlider(viewer, image, images) {
  const clip = el("div", "hc-clip");
  const hc = overlayImage(image.high_contrast, image.filename + " (high contrast)");
  clip.appendChild(hc);
  const divider = el("div", "divider");
  viewer.append(clip, divider);
  images.push(hc);

  const row = el("div", "compare");
  const range = el("input");
  range.type = "range"; range.min = 0; range.max = 100; range.step = 0.5;
  range.value = COMPARE_DEFAULT;
  const update = () => {
    const split = Number(range.value);
    // Clipping the untransformed wrapper keeps the split fixed on screen while zooming
    clip.style.clipPath = "inset(0 0 0 " + split + "%)";
    divider.style.left = split + "%";
    divider.hidden = split === 0 || split === 100;
  };
  range.oninput = update;
  update();
  row.append(el("span", "muted", "Original"), range, el("span", "muted", "High contrast"));
  return row;
}

function buildViewer(image) {
  const wrap = el("div", "viewer-wrap");
  const viewer = el("div", "viewer");
  const ratio = image.width / image.height;
  const width = "min(100%, calc(80vh * " + ratio + "))";
  viewer.style.aspectRatio = image.width + " / " + image.height;
  viewer.style.width = width;
  const images = [overlayImage(image.overlay, image.filename)];
  viewer.appendChild(images[0]);
  wrap.appendChild(viewer);
  if (image.high_contrast) {
    const slider = buildCompareSlider(viewer, image, images);
    slider.style.width = width;
    wrap.appendChild(slider);
  }
  const label = el("span", "zoom-level");
  const reset = el("button", "zoom-reset", "Reset zoom");
  viewer.append(label, reset);
  attachZoom(viewer, images, label, reset);
  return wrap;
}

function buildSpotCard(spot, index) {
  const card = el("div", "spot " + spot.status);
  const head = el("div", "spot-head");
  head.append(
    el("span", "arrow"),
    el("span", "title", "#" + (index + 1) + " · conf " + spot.confidence.toFixed(2) +
      " · " + Math.round(spot.width) + " px"),
    el("span", "badge", STATUS_LABELS[spot.status]),
  );
  head.onclick = () => setCollapsed(card, !card.classList.contains("collapsed"));
  card.appendChild(head);

  const body = el("div", "spot-body");
  const crop = el("img");
  crop.src = spot.crop;
  crop.loading = "lazy";
  crop.title = "left: original · right: contrast-stretched";
  body.appendChild(crop);
  body.appendChild(el("div", "meta", "found at " + spot.imgsz.join("/")));
  const actions = el("div", "actions");
  const ok = el("button", null, "✓ Dust");
  ok.onclick = () => setStatus(spot, card, "confirmed");
  const ko = el("button", null, "✗ Not dust");
  ko.onclick = () => setStatus(spot, card, "rejected");
  actions.append(ok, ko);
  body.appendChild(actions);
  card.appendChild(body);

  setCollapsed(card, spot.status !== "pending");
  return card;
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

      const content = el("div", "image-body");
      content.appendChild(buildViewer(image));
      const column = el("div", "spots-col");
      const spots = el("div", "spots");
      if (image.spots.length === 0) spots.appendChild(el("span", "muted", "No spots detected"));
      image.spots.forEach((spot, index) => spots.appendChild(buildSpotCard(spot, index)));
      column.appendChild(spots);
      content.appendChild(column);
      box.appendChild(content);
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
