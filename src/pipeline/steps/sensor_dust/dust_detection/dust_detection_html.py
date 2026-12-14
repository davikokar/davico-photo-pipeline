"""Self-contained HTML page for reviewing detected dust spots.

Shows every analysed image with its overlay (left-drag right/left zooms in/out around the
pressed point; a draggable line splits the original from a high-contrast copy)
and, in a scrolling side column, one collapsible card per spot with its crop
(original next to a contrast-stretched copy). Each spot can be confirmed or rejected, and
missed spots can be added by hand ("Add spot": drag right/left to size the circle, click
to place; stored with ``source: "manual"``). The export button
downloads ``08_dust_detection_NNN.json`` with the decisions, to be placed in the session
directory. Images are referenced by relative path, so the page must stay in the session
directory next to the ``08_dust_detection/`` folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.artifacts import DUST_DETECTION
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def generate_review_html(payload: dict, output_path: Path, next_version: int) -> Path:
    """Write the review page for the current ``08_dust_detection.json`` payload.

    :param dict payload: Content of ``08_dust_detection.json``
    :param Path output_path: Where to write the HTML file
    :param int next_version: Version number the exported JSON should carry
    :return: Path to the written HTML file
    """
    # Escaping "</" keeps file names from closing the <script> block
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = (
        _TEMPLATE.replace("__SESSION__", _escape(str(payload.get("session_id", ""))))
        .replace("__EXPORT_FILENAME__", f"{DUST_DETECTION}_{next_version:03d}.json")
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
  .divider { position: absolute; top: 0; bottom: 0; width: 14px; margin-left: -7px; cursor: ew-resize; }
  .divider::before { content: ""; position: absolute; top: 0; bottom: 0; left: 6px; width: 2px; background: #e8c547; }
  .divider:hover::before, .divider.dragging::before { left: 5px; width: 4px; }
  .viewer.adding .divider { pointer-events: none; }
  .zoom-level { font-size: 12px; color: #aaa; }
  .tools { display: flex; gap: 6px; align-items: center; margin-bottom: 6px; }
  .tools .hint { margin-left: auto; font-size: 12px; }
  .tools button.active { background: #2fb7d6; color: #111; border-color: #2fb7d6; }
  .viewer.adding { cursor: none; }
  .markers { position: absolute; inset: 0; pointer-events: none; }
  .marker, .add-circle { position: absolute; transform: translate(-50%, -50%); border: 2px solid #2fb7d6;
                         border-radius: 50%; box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.6); pointer-events: none; }
  .marker { aspect-ratio: 1; min-width: 6px; }
  .marker span { position: absolute; left: 100%; bottom: 100%; color: #2fb7d6; font-size: 12px;
                 font-weight: 600; text-shadow: 0 0 2px #000; }
  .add-circle::after { content: ""; position: absolute; left: 50%; top: 50%; width: 4px; height: 4px;
                       margin: -2px 0 0 -2px; border-radius: 50%; background: #2fb7d6; }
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
  .spot-body img, .spot-body canvas { display: block; width: 100%; height: auto; }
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
  <button class="primary" onclick="exportJson()">Export __EXPORT_FILENAME__</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const EXPORT_FILENAME = "__EXPORT_FILENAME__";
const MAX_ZOOM = 16;
const COMPARE_DEFAULT = 50;
const CLICK_TOLERANCE = 3;
const ADD_MIN_DIAMETER = 4;
const ADD_MAX_DIAMETER = 1000;
const CROP_MIN_SIDE = 160;
const CROP_SIZE = 240;
const STATUS_LABELS = { pending: "Pending", confirmed: "Dust", rejected: "Not dust" };
// Diameter (image px) of the add-spot circle, kept between additions
let addDiameter = 60;
let activeAdder = null;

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

function isManual(spot) {
  return spot.source === "manual";
}

function spotLabel(spot, index) {
  const manual = isManual(spot) && spot.id.match(/_m(\\d+)$/);
  return manual ? "M" + Number(manual[1]) : "#" + (index + 1);
}

window.addEventListener("keydown", e => { if (e.key === "Escape" && activeAdder) activeAdder.setAdding(false); });

class ImageViewer {
  constructor(image, onAdd) {
    this.image = image;
    this.onAdd = onAdd;
    this.scale = 1; this.tx = 0; this.ty = 0;
    this.drag = null;
    this.adding = false;
    this.markerNodes = new Map();

    this.wrap = el("div", "viewer-wrap");
    this.viewer = el("div", "viewer");
    const width = "min(100%, calc(80vh * " + image.width / image.height + "))";
    this.viewer.style.aspectRatio = image.width + " / " + image.height;
    this.viewer.style.width = width;
    this.images = [overlayImage(image.overlay, image.filename)];
    this.viewer.appendChild(this.images[0]);
    if (image.high_contrast) buildSplitter(this.viewer, image, this.images);

    this.markers = el("div", "markers");
    this.circle = el("div", "add-circle");
    this.circle.hidden = true;
    this.label = el("span", "zoom-level");
    const tools = el("div", "tools");
    tools.style.width = width;
    this.addButton = el("button", null, "Add spot");
    this.addButton.title = "Drag right/left to resize the circle, click on the spot centre to add it (Esc cancels)";
    this.addButton.onclick = () => this.setAdding(!this.adding);
    this.reset = el("button", null, "Reset zoom");
    this.reset.onclick = () => { this.scale = 1; this.tx = this.ty = 0; this.apply(); };
    tools.append(this.addButton, this.reset, this.label);
    if (image.high_contrast) {
      tools.appendChild(el("span", "muted hint", "◀ original · high contrast ▶ (drag the yellow line)"));
    }
    this.viewer.append(this.markers, this.circle);
    this.wrap.append(tools, this.viewer);

    this.viewer.addEventListener("pointerdown", e => this.onPointerDown(e));
    this.viewer.addEventListener("pointermove", e => this.onPointerMove(e));
    this.viewer.addEventListener("pointerup", () => this.onPointerUp());
    this.viewer.addEventListener("pointercancel", () => this.endDrag());
    this.viewer.addEventListener("pointerleave", () => { if (!this.drag) this.circle.hidden = true; });

    image.spots.forEach(spot => { if (isManual(spot)) this.addMarker(spot); });
    this.apply();
  }

  // Screen px per image px at the current zoom
  get pixelScale() {
    return this.viewer.clientWidth / this.image.width * this.scale;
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
    node.style.left = "calc(" + this.tx + "px + " + spot.x / width * 100 * this.scale + "%)";
    node.style.top = "calc(" + this.ty + "px + " + spot.y / height * 100 * this.scale + "%)";
    node.style.width = spot.width / width * 100 * this.scale + "%";
  }

  addMarker(spot) {
    const node = el("div", "marker");
    node.appendChild(el("span", null, spotLabel(spot)));
    this.markers.appendChild(node);
    this.markerNodes.set(spot, node);
    this.positionMarker(node, spot);
  }

  removeMarker(spot) {
    const node = this.markerNodes.get(spot);
    if (node) node.remove();
    this.markerNodes.delete(spot);
  }

  setAdding(on) {
    if (on && activeAdder && activeAdder !== this) activeAdder.setAdding(false);
    if (on) activeAdder = this;
    else if (activeAdder === this) activeAdder = null;
    this.adding = on;
    this.viewer.classList.toggle("adding", on);
    this.addButton.classList.toggle("active", on);
    this.addButton.textContent = on ? "Cancel" : "Add spot";
    this.circle.hidden = true;
  }

  showCircle(point) {
    const size = addDiameter * this.pixelScale + "px";
    Object.assign(this.circle.style, { left: point.x + "px", top: point.y + "px", width: size, height: size });
    this.circle.hidden = false;
  }

  onPointerDown(e) {
    if (e.button !== 0) return;
    this.drag = {
      startX: e.clientX, lastX: e.clientX, moved: false, point: this.localPoint(e),
      scale: this.scale, tx: this.tx, ty: this.ty, diameter: addDiameter,
    };
    this.viewer.setPointerCapture(e.pointerId);
  }

  onPointerMove(e) {
    const drag = this.drag;
    if (this.adding) {
      if (!drag) { this.showCircle(this.localPoint(e)); return; }
      if (Math.abs(e.clientX - drag.startX) > CLICK_TOLERANCE) drag.moved = true;
      if (!drag.moved) return;
      addDiameter = Math.min(ADD_MAX_DIAMETER,
        Math.max(ADD_MIN_DIAMETER, drag.diameter * Math.pow(2, (e.clientX - drag.startX) / 100)));
      this.showCircle(drag.point);
      return;
    }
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

  onPointerUp() {
    if (this.adding && this.drag && !this.drag.moved) this.placeSpot(this.drag.point);
    this.endDrag();
  }

  endDrag() {
    this.drag = null;
    this.viewer.classList.remove("zooming-out");
  }

  placeSpot(point) {
    const { width, height, filename, spots } = this.image;
    const x = (point.x - this.tx) / this.pixelScale, y = (point.y - this.ty) / this.pixelScale;
    if (x < 0 || y < 0 || x > width || y > height) return;
    const stem = filename.replace(/[.][^.]+$/, "");
    const idFor = n => stem + "_m" + String(n).padStart(2, "0");
    let n = 1;
    while (spots.some(s => s.id === idFor(n))) n++;
    const diameter = Math.round(addDiameter * 10) / 10;
    const spot = {
      id: idFor(n), x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, width: diameter, height: diameter,
      confidence: null, imgsz: [], crop: null, status: "confirmed", source: "manual",
    };
    spots.push(spot);
    this.addMarker(spot);
    this.setAdding(false);
    this.onAdd(spot);
  }

  // Manual spots have no pre-rendered crop: draw one from the full-size overlays (original | high contrast)
  drawCrop(canvas, spot) {
    const { width, height } = this.image;
    const side = Math.min(Math.max(CROP_MIN_SIDE, spot.width * 3), width, height);
    const x0 = Math.min(Math.max(spot.x - side / 2, 0), width - side);
    const y0 = Math.min(Math.max(spot.y - side / 2, 0), height - side);
    canvas.width = CROP_SIZE * this.images.length;
    canvas.height = CROP_SIZE;
    const ctx = canvas.getContext("2d");
    this.images.forEach((img, i) => {
      const draw = () => ctx.drawImage(img, x0, y0, side, side, i * CROP_SIZE, 0, CROP_SIZE, CROP_SIZE);
      if (img.complete && img.naturalWidth) draw();
      else img.addEventListener("load", draw, { once: true });
    });
  }
}

function overlayImage(src, alt) {
  const img = el("img");
  img.src = src;
  img.loading = "lazy";
  img.draggable = false;
  img.alt = alt;
  return img;
}

// Original on the left of the split, high-contrast copy on the right; the dividing line is draggable
function buildSplitter(viewer, image, images) {
  const clip = el("div", "hc-clip");
  const hc = overlayImage(image.high_contrast, image.filename + " (high contrast)");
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

function removeManualSpot(spot, card, viewer) {
  const spots = viewer.image.spots;
  spots.splice(spots.indexOf(spot), 1);
  viewer.removeMarker(spot);
  card.remove();
  updateCounts();
}

function buildSpotCard(spot, index, viewer) {
  const manual = isManual(spot);
  const card = el("div", "spot " + spot.status);
  const head = el("div", "spot-head");
  head.append(
    el("span", "arrow"),
    el("span", "title", spotLabel(spot, index) + " · " +
      (manual ? "manual" : "conf " + spot.confidence.toFixed(2)) + " · " + Math.round(spot.width) + " px"),
    el("span", "badge", STATUS_LABELS[spot.status]),
  );
  head.onclick = () => setCollapsed(card, !card.classList.contains("collapsed"));
  card.appendChild(head);

  const body = el("div", "spot-body");
  if (manual) {
    const canvas = el("canvas");
    canvas.title = "left: original · right: high contrast";
    viewer.drawCrop(canvas, spot);
    body.appendChild(canvas);
    body.appendChild(el("div", "meta", "added manually"));
  } else {
    const crop = el("img");
    crop.src = spot.crop;
    crop.loading = "lazy";
    crop.title = "left: original · right: contrast-stretched";
    body.appendChild(crop);
    body.appendChild(el("div", "meta", "found at " + spot.imgsz.join("/")));
  }
  const actions = el("div", "actions");
  const ok = el("button", null, "✓ Dust");
  ok.onclick = () => setStatus(spot, card, "confirmed");
  const ko = el("button", null, "✗ Not dust");
  if (manual) ko.title = "Removes this manually added spot";
  ko.onclick = () => manual ? removeManualSpot(spot, card, viewer) : setStatus(spot, card, "rejected");
  actions.append(ok, ko);
  body.appendChild(actions);
  card.appendChild(body);

  setCollapsed(card, spot.status !== "pending");
  return card;
}

function render() {
  activeAdder = null;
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
      const column = el("div", "spots-col");
      const spots = el("div", "spots");
      const empty = el("span", "muted", "No spots detected");
      const viewer = new ImageViewer(image, spot => {
        empty.remove();
        const card = buildSpotCard(spot, image.spots.length - 1, viewer);
        setCollapsed(card, false);
        spots.appendChild(card);
        card.scrollIntoView({ block: "nearest" });
        updateCounts();
      });
      content.appendChild(viewer.wrap);
      if (image.spots.length === 0) spots.appendChild(empty);
      image.spots.forEach((spot, index) => spots.appendChild(buildSpotCard(spot, index, viewer)));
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
  link.download = EXPORT_FILENAME;
  link.click();
  URL.revokeObjectURL(url);
}

render();
</script>
</body>
</html>
"""
