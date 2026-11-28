#!/usr/bin/env python3
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
import xml.etree.ElementTree as ET

OUT_DIR = "dataset"
os.makedirs(OUT_DIR, exist_ok=True)

PROMPTS = []

if os.path.exists("prompts.txt"):
    with open("prompts.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
        if lines:
            PROMPTS = lines

HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Gaomon Cyrillic Stroke Collector</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: sans-serif; background: #1e1e1e; color: #eee; margin: 16px 24px; user-select: none; }
  #prompt-box { font-size: 24px; line-height: 1.4; padding: 14px 18px; background: #2b2b2b; border-radius: 8px; margin-bottom: 10px; }
  #status { font-size: 15px; color: #bbb; margin-bottom: 8px; display: flex; justify-content: space-between; }
  #pad-container { width: 100%; background: #ffffff; border-radius: 8px; border: 2px solid #555; overflow: hidden; }
  canvas { display: block; width: 100%; height: 540px; cursor: crosshair; touch-action: none; }
  .controls { margin-top: 12px; display: flex; gap: 12px; flex-wrap: wrap; }
  button { padding: 12px 20px; font-size: 16px; font-weight: 600; border: none; border-radius: 6px; cursor: pointer; }
  .save { background: #2e7d32; color: white; }
  .undo { background: #ef6c00; color: white; }
  .clear { background: #c62828; color: white; }
  .skip { background: #455a64; color: white; }
  #pen-info { color: #81c784; font-weight: bold; }
</style>
</head>
<body>
  <div id="status">
    <span id="counter">Строка 1 / 10</span>
    <span id="pen-info">Пишите на 1-й строке (и переносите на 2-ю / 3-ю, если не помещается)</span>
  </div>
  <div id="prompt-box">Загрузка...</div>
  <div id="pad-container">
    <canvas id="pad"></canvas>
  </div>
  <div class="controls">
    <button class="save" onclick="saveLine()">Сохранить и далее [Enter / Space]</button>
    <button class="undo" onclick="undoStroke()">Отменить штрих [Z / Ctrl+Z]</button>
    <button class="clear" onclick="clearPad()">Очистить всё [Esc / Backspace]</button>
    <button class="skip" onclick="nextPrompt()">Пропустить [→]</button>
  </div>

<script>
let prompts = [];
let idx = 0;
let strokes = [];
let currentStroke = null;
let drawing = false;

const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');

const ROW_HEIGHT = 180;
const NUM_ROWS = 3;

function syncCanvasResolution() {
  const rect = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
  }
}

function drawHorizontalLine(y, color, dashed, width) {
  ctx.beginPath();
  ctx.setLineDash(dashed ? new Array(6, 6) : new Array());
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.moveTo(0, y);
  ctx.lineTo(canvas.width, y);
  ctx.stroke();
}


function drawGuides() {
  syncCanvasResolution();
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < NUM_ROWS; r++) {
    const top = r * ROW_HEIGHT;
    drawHorizontalLine(top + 35,  '#e3f2fd', true,  1.2);
    drawHorizontalLine(top + 78,  '#bbdefb', true,  1.2);
    drawHorizontalLine(top + 120, '#1e88e5', false, 1.8);
    drawHorizontalLine(top + 160, '#e3f2fd', true,  1.2);

    if (r > 0) {
      drawHorizontalLine(top, '#cfd8dc', false, 1.0);
    }
  }
  ctx.setLineDash([]);
}

function redrawStrokes() {
  drawGuides();
  ctx.strokeStyle = '#111';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const stroke of strokes) {
    if (stroke.length < 2) continue;
    for (let i = 1; i < stroke.length; i++) {
      ctx.beginPath();
      ctx.lineWidth = Math.max(1.8, stroke[i].p * 4.5);
      ctx.moveTo(stroke[i-1].x, stroke[i-1].y);
      ctx.lineTo(stroke[i].x, stroke[i].y);
      ctx.stroke();
    }
  }
}

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: e.clientX - rect.left,
    y: e.clientY - rect.top,
    p: e.pressure || 0.5,
    t: Math.round(e.timeStamp)
  };
}

canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  drawing = true;
  currentStroke = [getPos(e)];
  strokes.push(currentStroke);
  document.getElementById('pen-info').textContent =
    `Устройство: ${e.pointerType} | Давление: ${e.pressure.toFixed(2)} | Штрихов: ${strokes.length}`;
});

canvas.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of events) {
    const pt = getPos(ev);
    currentStroke.push(pt);
    const len = currentStroke.length;
    if (len >= 2) {
      ctx.beginPath();
      ctx.strokeStyle = '#111';
      ctx.lineCap = 'round';
      ctx.lineWidth = Math.max(1.8, pt.p * 4.5);
      ctx.moveTo(currentStroke[len-2].x, currentStroke[len-2].y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
    }
  }
});

canvas.addEventListener('pointerup', () => { drawing = false; currentStroke = null; });
canvas.addEventListener('pointercancel', () => { drawing = false; currentStroke = null; });

window.addEventListener('resize', redrawStrokes);

function undoStroke() {
  if (strokes.length === 0) return;
  strokes.pop();
  redrawStrokes();
  document.getElementById('pen-info').textContent = `Штрихов: ${strokes.length}`;
}

function clearPad() {
  strokes = [];
  redrawStrokes();
}

function updateUI() {
  document.getElementById('counter').textContent = `Строка ${idx + 1} / ${prompts.length}`;
  document.getElementById('prompt-box').textContent = prompts[idx] || "Все строки завершены!";
  clearPad();
}

function nextPrompt() {
  if (idx < prompts.length - 1) { idx++; updateUI(); }
}

async function saveLine() {
  if (strokes.length === 0) return;
  const payload = {
    index: idx,
    text: prompts[idx],
    row_height: ROW_HEIGHT,
    strokes: strokes
  };
  await fetch('/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  nextPrompt();
}

document.addEventListener('keydown', (e) => {
  if (e.code === 'Enter' || e.code === 'Space') { e.preventDefault(); saveLine(); }
  else if (e.code === 'KeyZ') { e.preventDefault(); undoStroke(); }
  else if (e.code === 'Escape' || e.code === 'Backspace') { e.preventDefault(); clearPad(); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); nextPrompt(); }
});

fetch('/init').then(r => r.json()).then(data => {
  prompts = data.prompts;
  idx = data.next_index;
  updateUI();
});
</script>
</body>
</html>
"""

def normalize_multiline_to_single_line(strokes, row_height=180):
    rows = {0: [], 1: [], 2: []}
    for stroke in strokes:
        if not stroke:
            continue
        avg_y = sum(pt["y"] for pt in stroke) / len(stroke)
        r = max(0, min(2, int(avg_y // row_height)))
        rows[r].append(stroke)

    unwrapped = []
    x_cursor = 0.0
    for r in (0, 1, 2):
        row_strokes = rows[r]
        if not row_strokes:
            continue
        min_x = min(pt["x"] for s in row_strokes for pt in s)
        max_x = max(pt["x"] for s in row_strokes for pt in s)
        y_offset = r * row_height
        for s in row_strokes:
            unwrapped.append([
                {
                    "x": round(pt["x"] - min_x + x_cursor, 2),
                    "y": round(pt["y"] - y_offset, 2),
                    "t": pt["t"],
                }
                for pt in s
            ])
        x_cursor += (max_x - min_x) + 45.0
    return unwrapped

def save_iam_xml(filepath, strokes):
    root = ET.Element("WhiteboardCaptureSession")
    stroke_set = ET.SubElement(root, "StrokeSet")
    for stroke in strokes:
        s_el = ET.SubElement(stroke_set, "Stroke")
        for pt in stroke:
            ET.SubElement(s_el, "Point", x=str(pt["x"]), y=str(pt["y"]), time=str(pt["t"]))
    ET.ElementTree(root).write(filepath, encoding="utf-8", xml_declaration=True)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path == "/init":
            existing = [f for f in os.listdir(OUT_DIR) if f.endswith(".json")]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"prompts": PROMPTS, "next_index": len(existing)}).encode("utf-8"))

    def do_POST(self):
        if self.path == "/save":
            length = int(self.headers["Content-Length"])
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            clean_strokes = normalize_multiline_to_single_line(
                data["strokes"], data.get("row_height", 180)
            )
            data["strokes"] = clean_strokes
            base = os.path.join(OUT_DIR, f"line_{data['index']:04d}")
            with open(base + ".json", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            with open(base + ".txt", "w", encoding="utf-8") as f:
                f.write(data["text"] + "\n")
            save_iam_xml(base + ".xml", clean_strokes)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print("Collector running at http://127.0.0.1:8765")
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()

