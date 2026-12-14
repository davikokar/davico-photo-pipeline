"""Self-contained HTML page for reviewing the HDR mix of every bracket.

Shows a live preview of each bracket's mix (composited in the browser from downscaled
style previews and the sky mask) with ground/sky opacity sliders per style. The export
button downloads ``07_hdr_mixing_settings_NNN.json``, to be placed in the session directory.
Images are referenced by relative path, so the page must stay in the session directory.

Compositing uses canvas operations only (no pixel reads), so it also works from
``file://`` where reading pixels of local images is blocked. For each layer the image
is pre-split into ``L*m`` and ``L*(1-m)``; adding them with weights ``sky`` and
``ground`` ("lighter") gives a premultiplied layer with alpha
``m*sky + (1-m)*ground``, which is then drawn source-over — the same formula as the
full-resolution mixer.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.steps.hdr.hdr_results_mixer.mix_settings_io import HDR_MIX_SETTINGS_BASENAME


def generate_review_html(settings: dict, output_path: Path, next_version: int) -> Path:
    """Write the review page for the current mix settings.

    :param dict settings: Mix settings (aggregate with reviewed opacities applied)
    :param Path output_path: Where to write the HTML file
    :param int next_version: Version number the exported JSON should carry
    :return: Path to the written HTML file
    """
    # Escaping "</" keeps file names from closing the <script> block
    data = json.dumps(settings, ensure_ascii=False).replace("</", "<\\/")
    html = (
        _TEMPLATE.replace("__SESSION__", _escape(str(settings.get("session_id", ""))))
        .replace("__EXPORT_FILENAME__", f"{HDR_MIX_SETTINGS_BASENAME}_{next_version:03d}.json")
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
<title>HDR mix review — __SESSION__</title>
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
  h2 { font-size: 15px; margin: 24px 0 8px; color: #e8c547; }
  .bracket { display: flex; gap: 16px; flex-wrap: wrap; background: #181818; border: 1px solid #2a2a2a;
             border-radius: 6px; padding: 12px; margin-bottom: 12px; }
  .bracket canvas { max-width: min(100%, 1000px); max-height: 80vh; width: auto; height: auto;
                    object-fit: contain; border: 1px solid #333; background: #000; }
  .panel { flex: 1; min-width: 360px; }
  .panel .name { font-weight: 600; }
  .muted { color: #888; }
  table { border-collapse: collapse; margin: 10px 0; width: 100%; }
  th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #262626; }
  th { font-weight: 500; color: #aaa; }
  input[type=range] { width: 140px; vertical-align: middle; }
  input[type=number] { width: 56px; background: #222; color: #ddd; border: 1px solid #444; border-radius: 3px; }
  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
</style>
</head>
<body>
<header>
  <h1>HDR mix review — __SESSION__</h1>
  <span class="muted">Bottom layer is the opaque base; layers above are blended in order.</span>
  <button class="primary" onclick="exportJson()">Export __EXPORT_FILENAME__</button>
</header>
<main id="root"></main>
<script>
const DATA = __DATA__;
const DEFAULTS = JSON.parse(JSON.stringify(DATA));
const EXPORT_FILENAME = "__EXPORT_FILENAME__";
const views = [];
const boxes = new Map();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("cannot load " + src));
    img.src = src;
  });
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

// Layer image restricted to the sky (mask alpha) or to the ground (inverted mask alpha)
function maskedLayer(img, mask, w, h, invert) {
  const c = makeCanvas(w, h);
  const ctx = c.getContext("2d");
  if (invert) {
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = "destination-out";
  }
  ctx.drawImage(mask, 0, 0, w, h);
  ctx.globalCompositeOperation = "source-in";
  ctx.drawImage(img, 0, 0, w, h);
  return c;
}

class BracketView {
  constructor(group, bracket, canvas) {
    this.group = group;
    this.bracket = bracket;
    this.canvas = canvas;
    this.showMask = false;
    this.ready = false;
  }

  async load() {
    const layers = this.bracket.layers;
    const images = await Promise.all(layers.map(l => loadImage(l.preview)));
    const w = images[0].naturalWidth, h = images[0].naturalHeight;
    this.canvas.width = w; this.canvas.height = h;
    this.base = images[0];
    this.scratch = makeCanvas(w, h);

    const maskInfo = this.bracket.sky_mask;
    const mask = maskInfo ? await loadImage(maskInfo.preview) : null;
    this.parts = images.slice(1).map(img => mask
      ? { sky: maskedLayer(img, mask, w, h, false), ground: maskedLayer(img, mask, w, h, true) }
      : { sky: null, ground: img });

    if (mask) {
      this.tint = makeCanvas(w, h);
      const t = this.tint.getContext("2d");
      t.drawImage(mask, 0, 0, w, h);
      t.globalCompositeOperation = "source-in";
      t.fillStyle = "#ff3030";
      t.fillRect(0, 0, w, h);
    }
    this.ready = true;
    this.draw();
  }

  draw() {
    if (!this.ready) return;
    const { width: w, height: h } = this.canvas;
    const ctx = this.canvas.getContext("2d");
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1;
    ctx.drawImage(this.base, 0, 0, w, h);

    const s = this.scratch.getContext("2d");
    this.bracket.layers.slice(1).forEach((layer, i) => {
      const part = this.parts[i];
      s.globalCompositeOperation = "source-over";
      s.globalAlpha = 1;
      s.clearRect(0, 0, w, h);
      s.globalCompositeOperation = "lighter";
      if (part.sky) {
        s.globalAlpha = layer.sky / 100;
        s.drawImage(part.sky, 0, 0, w, h);
      }
      s.globalAlpha = layer.ground / 100;
      s.drawImage(part.ground, 0, 0, w, h);
      ctx.drawImage(this.scratch, 0, 0, w, h);
    });

    if (this.showMask && this.tint) {
      ctx.globalAlpha = 0.4;
      ctx.drawImage(this.tint, 0, 0, w, h);
      ctx.globalAlpha = 1;
    }
  }
}

function sliderCell(layer, field, view, disabled) {
  const td = el("td");
  const range = el("input");
  range.type = "range"; range.min = 0; range.max = 100; range.step = 1;
  const num = el("input");
  num.type = "number"; num.min = 0; num.max = 100; num.step = 1;
  range.value = num.value = layer[field];
  range.disabled = num.disabled = disabled;
  const update = value => {
    const v = Math.max(0, Math.min(100, Math.round(Number(value) || 0)));
    layer[field] = v;
    // Without a sky mask the whole image is ground
    if (!view.bracket.sky_mask && field === "ground") layer.sky = v;
    range.value = num.value = v;
    view.draw();
  };
  range.oninput = () => update(range.value);
  num.onchange = () => update(num.value);
  td.append(range, " ", num);
  return td;
}

function buildBracket(group, bracket) {
  const box = el("div", "bracket");
  boxes.set(bracket, box);
  const canvas = el("canvas");
  box.appendChild(canvas);
  const view = new BracketView(group, bracket, canvas);
  views.push(view);

  const panel = el("div", "panel");
  panel.appendChild(el("div", "name", bracket.reference.filename || ("bracket " + bracket.index)));
  const mask = bracket.sky_mask;
  panel.appendChild(el("div", "muted", "bracket " + bracket.index + " · " + (mask
    ? "sky " + Math.round(mask.sky_fraction * 100) + "% (" + mask.method + ")"
    : "no sky detected — one opacity per layer")));

  const table = el("table");
  const head = el("tr");
  ["Layer (bottom → top)", mask ? "Ground %" : "Opacity %", mask ? "Sky %" : ""].forEach(t => head.appendChild(el("th", null, t)));
  table.appendChild(head);
  bracket.layers.forEach((layer, i) => {
    const row = el("tr");
    const name = el("td");
    name.append(el("span", null, layer.style), " ", el("span", "muted", i === 0 ? "(base)" : "(" + layer.source + ")"));
    row.appendChild(name);
    row.appendChild(sliderCell(layer, "ground", view, i === 0));
    row.appendChild(mask ? sliderCell(layer, "sky", view, i === 0) : el("td"));
    table.appendChild(row);
  });
  panel.appendChild(table);

  const actions = el("div", "actions");
  const toggle = el("label");
  const check = el("input");
  check.type = "checkbox";
  check.disabled = !mask;
  check.onchange = () => { view.showMask = check.checked; view.draw(); };
  toggle.append(check, " show sky mask");
  const reset = el("button", null, "Reset");
  reset.onclick = () => { resetBracket(group, bracket); render(); };
  const copy = el("button", null, "Apply to all images");
  copy.title = "Copy these opacities to every bracket that has the same styles";
  copy.onclick = () => { applyToAll(bracket); render(); };
  const next = nextBracket(bracket);
  const copyNext = el("button", null, "Apply to next");
  copyNext.title = "Copy these opacities to the next image";
  copyNext.disabled = !next;
  copyNext.onclick = () => {
    copyOpacities(bracket, next.bracket);
    boxes.get(next.bracket).replaceWith(buildBracket(next.group, next.bracket));
  };
  actions.append(toggle, reset, copyNext, copy);
  panel.appendChild(actions);

  box.appendChild(panel);
  view.load().catch(err => panel.appendChild(el("div", "muted", "Preview unavailable: " + err.message)));
  return box;
}

function resetBracket(group, bracket) {
  const g = DEFAULTS.groups.find(x => x.id === group.id);
  const b = g.brackets.find(x => x.index === bracket.index);
  bracket.layers.forEach((layer, i) => { layer.ground = b.layers[i].ground; layer.sky = b.layers[i].sky; });
}

function copyOpacities(source, target) {
  const byStyle = Object.fromEntries(source.layers.map(l => [l.style, l]));
  target.layers.slice(1).forEach(layer => {
    const src = byStyle[layer.style];
    if (!src) return;
    layer.ground = src.ground;
    layer.sky = target.sky_mask ? src.sky : src.ground;
  });
}

function applyToAll(source) {
  for (const group of DATA.groups) {
    for (const bracket of group.brackets) copyOpacities(source, bracket);
  }
}

// Next image on the page, crossing group boundaries
function nextBracket(bracket) {
  const all = DATA.groups.flatMap(group => group.brackets.map(b => ({ group, bracket: b })));
  const position = all.findIndex(entry => entry.bracket === bracket);
  return all[position + 1] || null;
}

function render() {
  views.length = 0;
  boxes.clear();
  const root = document.getElementById("root");
  root.replaceChildren();
  for (const group of DATA.groups) {
    root.appendChild(el("h2", null, group.id + " · " + group.type));
    for (const bracket of group.brackets) root.appendChild(buildBracket(group, bracket));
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

render();
</script>
</body>
</html>
"""
