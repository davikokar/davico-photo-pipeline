"""Self-contained HTML page for reviewing the dust removal results.

Shows every cleaned image at a large size (left-drag right/left zooms in/out around the
pressed point). A draggable line splits the cleaned image from a high-contrast copy of it,
where leftovers of the spots would stand out, and circles mark the removed spots; the
circles can be hidden. Images are referenced by relative path, so the page must stay in
the session directory next to the ``09_dust_removal/`` folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def generate_review_html(payload: dict, output_path: Path) -> Path:
    """Write the review page for the current ``09_dust_removal.json`` payload.

    :param dict payload: Content of ``09_dust_removal.json``
    :param Path output_path: Where to write the HTML file
    :return: Path to the written HTML file
    """
    # Escaping "</" keeps file names from closing the <script> block
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _TEMPLATE.replace("__SESSION__", _escape(str(payload.get("session_id", "")))).replace("__DATA__", data)
    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Dust removal review — __SESSION__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #111; color: #ddd; font: 14px/1.4 system-ui, sans-serif; }
  header { position: sticky; top: 0; z-index: 1; display: flex; gap: 16px; align-items: center;
           padding: 12px 20px; background: #1b1b1b; border-bottom: 1px solid #333; }
  header h1 { font-size: 16px; margin: 0; flex: 1; }
  button { background: #2a2a2a; color: #ddd; border: 1px solid #444; border-radius: 4px;
           padding: 4px 10px; cursor: pointer; }
  button:hover { border-color: #888; }
  button.active { background: #3fa34d; color: #111; border-color: #3fa34d; }
  main { padding: 16px 20px; }
  h2 { font-size: 15px; margin: 24px 0 8px; color: #e8c547; }
  .image { background: #181818; border: 1px solid #2a2a2a; border-radius: 6px; padding: 12px; margin-bottom: 12px; }
  .image-head { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; margin-bottom: 8px; }
  .image-head .name { font-weight: 600; }
  .muted { color: #888; }
  .viewer-wrap { margin: 0 auto; }
  .tools { display: flex; gap: 6px; align-items: center; margin-bottom: 6px; }
  .tools .hint { margin-left: auto; font-size: 12px; }
  .zoom-level { font-size: 12px; color: #aaa; }
  .viewer { position: relative; overflow: hidden; border: 1px solid #333;
            background: #000; touch-action: none; cursor: zoom-in; }
  .viewer.zooming-out { cursor: zoom-out; }
  .viewer img { display: block; width: 100%; height: 100%; transform-origin: 0 0; user-select: none; }
  .hc-clip { position: absolute; inset: 0; }
  .divider { position: absolute; top: 0; bottom: 0; width: 14px; margin-left: -7px; cursor: ew-resize; }
  .divider::before { content: ""; position: absolute; top: 0; bottom: 0; left: 6px; width: 2px; background: #e8c547; }
  .divider:hover::before, .divider.dragging::before { left: 5px; width: 4px; }
  .markers { position: absolute; inset: 0; pointer-events: none; }
  body.hide-markers .markers { display: none; }
  .marker { position: absolute; transform: translate(-50%, -50%); aspect-ratio: 1; min-width: 18px;
            border: 2px solid #3fa34d; border-radius: 50%; box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.6); }
  .marker span { position: absolute; left: 100%; bottom: 100%; color: #3fa34d; font-size: 12px;
                 font-weight: 600; text-shadow: 0 0 2px #000; }
</style>
</head>
<body>
<header>
  <h1>Dust removal review — __SESSION__</h1>
  <span class="muted">Click and drag right/left on an image to zoom in/out</span>
  <span id="counts" class="muted"></span>
  <button id="toggle-markers" class="active" onclick="toggleMarkers()" title="Shortcut: C">Circles: on</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const MAX_ZOOM = 16;
const COMPARE_DEFAULT = 50;
// Circle diameter as a multiple of the retouched core's diameter, and its minimum (image px)
const MARKER_SCALE = 1.6;
const MARKER_MIN_DIAMETER = 24;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function spotLabel(spot) {
  const match = spot.id.match(/_([sm])(\\d+)$/);
  return match ? (match[1] === "m" ? "M" : "#") + Number(match[2]) : spot.id;
}

function toggleMarkers() {
  const hidden = document.body.classList.toggle("hide-markers");
  const button = document.getElementById("toggle-markers");
  button.classList.toggle("active", !hidden);
  button.textContent = "Circles: " + (hidden ? "off" : "on");
}

window.addEventListener("keydown", e => { if (e.key === "c" || e.key === "C") toggleMarkers(); });

class ImageViewer {
  constructor(image) {
    this.image = image;
    this.scale = 1; this.tx = 0; this.ty = 0;
    this.drag = null;
    this.markerNodes = new Map();

    this.wrap = el("div", "viewer-wrap");
    // As large as the window allows: full width, at most 88% of the window height
    const width = "min(100%, calc(88vh * " + image.width / image.height + "))";
    this.wrap.style.width = width;
    this.viewer = el("div", "viewer");
    this.viewer.style.aspectRatio = image.width + " / " + image.height;
    this.images = [viewerImage(image.display, image.output)];
    this.viewer.appendChild(this.images[0]);
    if (image.high_contrast) buildSplitter(this.viewer, image, this.images);

    this.markers = el("div", "markers");
    this.viewer.appendChild(this.markers);
    this.label = el("span", "zoom-level");
    this.reset = el("button", null, "Reset zoom");
    this.reset.onclick = () => { this.scale = 1; this.tx = this.ty = 0; this.apply(); };
    const tools = el("div", "tools");
    tools.append(this.reset, this.label);
    if (image.high_contrast) {
      tools.appendChild(el("span", "muted hint", "◀ cleaned · high contrast ▶ (drag the yellow line)"));
    }
    this.wrap.append(tools, this.viewer);

    this.viewer.addEventListener("pointerdown", e => this.onPointerDown(e));
    this.viewer.addEventListener("pointermove", e => this.onPointerMove(e));
    this.viewer.addEventListener("pointerup", () => this.endDrag());
    this.viewer.addEventListener("pointercancel", () => this.endDrag());

    image.spots.filter(s => s.status === "removed").forEach(spot => this.addMarker(spot));
    this.apply();
  }

  localPoint(e) {
    const rect = this.viewer.getBoundingClientRect();
    return { x: e.clientX - rect.left - this.viewer.clientLeft, y: e.clientY - rect.top - this.viewer.clientTop };
  }

  apply() {
    const w = this.viewer.clientWidth, h = this.viewer.clientHeight;
    this.tx = Math.min(0, Math.max(w - w * this.scale, this.tx));
    this.ty = Math.min(0, Math.max(h - h * this.scale, this.ty));
    const transform = "translate(" + this.tx + "px, " + this.ty + "px) scale(" + this.scale + ")";
    this.images.forEach(img => img.style.transform = transform);
    this.label.textContent = Math.round(this.scale * 100) + "%";
    this.label.hidden = this.reset.hidden = this.scale === 1;
    this.markerNodes.forEach((node, spot) => this.positionMarker(node, spot));
  }

  // Percentages of the viewer size keep markers right before layout and on window resize
  positionMarker(node, spot) {
    const { width, height } = this.image;
    const diameter = Math.max(MARKER_MIN_DIAMETER, 2 * spot.radius * MARKER_SCALE);
    node.style.left = "calc(" + this.tx + "px + " + spot.x / width * 100 * this.scale + "%)";
    node.style.top = "calc(" + this.ty + "px + " + spot.y / height * 100 * this.scale + "%)";
    node.style.width = diameter / width * 100 * this.scale + "%";
  }

  addMarker(spot) {
    const node = el("div", "marker");
    node.title = spot.id + " · darkening " + (spot.darkening_before * 100).toFixed(2) + "% → " +
      (spot.darkening_after * 100).toFixed(2) + "%";
    node.appendChild(el("span", null, spotLabel(spot)));
    this.markers.appendChild(node);
    this.markerNodes.set(spot, node);
  }

  onPointerDown(e) {
    if (e.button !== 0) return;
    this.drag = { startX: e.clientX, lastX: e.clientX, point: this.localPoint(e),
                  scale: this.scale, tx: this.tx, ty: this.ty };
    this.viewer.setPointerCapture(e.pointerId);
  }

  onPointerMove(e) {
    const drag = this.drag;
    if (!drag) return;
    // Photoshop-style scrubby zoom: horizontal drag distance sets the zoom around the pressed point
    if (e.clientX !== drag.lastX) this.viewer.classList.toggle("zooming-out", e.clientX < drag.lastX);
    drag.lastX = e.clientX;
    // 100 px to the right doubles the zoom
    const next = Math.min(MAX_ZOOM, Math.max(1, drag.scale * Math.pow(2, (e.clientX - drag.startX) / 100)));
    this.tx = drag.point.x - (drag.point.x - drag.tx) * next / drag.scale;
    this.ty = drag.point.y - (drag.point.y - drag.ty) * next / drag.scale;
    this.scale = next;
    this.apply();
  }

  endDrag() {
    this.drag = null;
    this.viewer.classList.remove("zooming-out");
  }
}

function viewerImage(src, alt) {
  const img = el("img");
  img.src = src;
  img.loading = "lazy";
  img.draggable = false;
  img.alt = alt;
  return img;
}

// Cleaned image on the left of the split, high-contrast copy on the right; the dividing line is draggable
function buildSplitter(viewer, image, images) {
  const clip = el("div", "hc-clip");
  const hc = viewerImage(image.high_contrast, image.output + " (high contrast)");
  clip.appendChild(hc);
  const divider = el("div", "divider");
  viewer.append(clip, divider);
  images.push(hc);

  const setSplit = split => {
    split = Math.min(100, Math.max(0, split));
    // Clipping the untransformed wrapper keeps the split fixed on screen while zooming
    clip.style.clipPath = "inset(0 0 0 " + split + "%)";
    divider.style.left = split + "%";
  };
  let dragging = false;
  divider.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    // Keep the viewer from starting a zoom drag
    e.stopPropagation();
    dragging = true;
    divider.classList.add("dragging");
    divider.setPointerCapture(e.pointerId);
  });
  divider.addEventListener("pointermove", e => {
    if (!dragging) return;
    const rect = viewer.getBoundingClientRect();
    setSplit((e.clientX - rect.left - viewer.clientLeft) / viewer.clientWidth * 100);
  });
  const endDrag = () => { dragging = false; divider.classList.remove("dragging"); };
  divider.addEventListener("pointerup", endDrag);
  divider.addEventListener("pointercancel", endDrag);
  setSplit(COMPARE_DEFAULT);
}

function render() {
  const root = document.getElementById("root");
  let removed = 0, skipped = 0, images = 0;
  for (const group of DATA.groups) {
    root.appendChild(el("h2", null, group.id + " · " + group.type));
    for (const image of group.images) {
      images++;
      const removedHere = image.spots.filter(s => s.status === "removed").length;
      removed += removedHere;
      skipped += image.spots.length - removedHere;

      const box = el("div", "image");
      const head = el("div", "image-head");
      head.appendChild(el("span", "name", image.output.split("/").pop()));
      head.appendChild(el("span", "muted", image.width + "×" + image.height + " · " + removedHere + " removed" +
        (image.spots.length > removedHere ? ", " + (image.spots.length - removedHere) +
          " skipped (no measurable darkening)" : "") + " · source " + image.source));
      box.appendChild(head);
      box.appendChild(new ImageViewer(image).wrap);
      root.appendChild(box);
    }
  }
  document.getElementById("counts").textContent =
    removed + " spots removed, " + skipped + " skipped in " + images + " image(s)";
}

render();
</script>
</body>
</html>
"""
