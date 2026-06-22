from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset" / "stamp_detection"
ROUND2_ROOT = ROOT / "dataset" / "stamp_detection_round2"
YOLOX_ROOT = ROOT / "dataset" / "stamp_detection_yolox"
OUTPUT_ROOT = ROOT / "output" / "yolox_s_initial"
GETI_OUTPUT_ROOT = ROOT / "output" / "intel_geti"
IMAGE_SIZE = 640
GETI_DEFAULT_HOST = "http://localhost:7860"
CLASS_NAME = "stamp"


DATASETS = {
    "starter": DATASET_ROOT,
    "round2": ROUND2_ROOT,
}


HTML = r"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GETI YOLOX-S Demo</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #18202a;
      --muted: #596579;
      --line: #d8dde5;
      --panel: #ffffff;
      --bg: #f5f7f9;
      --accent: #0b7f74;
      --accent-2: #b73554;
      --warn: #a76a00;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", Meiryo, system-ui, sans-serif;
      color: var(--ink);
      background: var(--bg);
      overflow-x: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      padding: 16px 22px;
      border-bottom: 1px solid var(--line);
      background: #fff;
      position: sticky;
      top: 0;
      z-index: 2;
    }
    h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(280px, 360px) minmax(0, 1fr);
      min-height: calc(100vh - 62px);
    }
    aside {
      border-right: 1px solid var(--line);
      background: #fff;
      padding: 18px;
      overflow: auto;
      min-width: 0;
    }
    section.workspace {
      padding: 18px;
      overflow: auto;
      min-width: 0;
    }
    .toolbar, .row, .status-grid, .samples {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }
    .toolbar { justify-content: flex-end; }
    button, select {
      height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--ink);
      padding: 0 12px;
      font: inherit;
    }
    button {
      cursor: pointer;
      font-weight: 600;
    }
    button.primary {
      color: #fff;
      background: var(--accent);
      border-color: var(--accent);
    }
    button.danger {
      color: #fff;
      background: var(--accent-2);
      border-color: var(--accent-2);
    }
    button:disabled { opacity: 0.55; cursor: wait; }
    .status-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      margin-bottom: 18px;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: var(--panel);
      min-height: 74px;
    }
    .metric b {
      display: block;
      font-size: 22px;
      margin-top: 5px;
    }
    .metric span, label, .hint {
      color: var(--muted);
      font-size: 12px;
      overflow-wrap: anywhere;
    }
    .stage {
      border-top: 1px solid var(--line);
      padding: 15px 0;
    }
    .stage h2 {
      font-size: 14px;
      margin: 0 0 10px;
    }
    pre {
      margin: 10px 0 0;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #101820;
      color: #d7f7ef;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      word-break: break-word;
      overflow: auto;
      font-size: 12px;
      line-height: 1.45;
    }
    .samples {
      align-items: flex-start;
      margin-bottom: 14px;
    }
    .thumb {
      width: 86px;
      height: 86px;
      border: 2px solid transparent;
      border-radius: 7px;
      object-fit: cover;
      background: #e8ebef;
      cursor: pointer;
    }
    .thumb.active {
      border-color: var(--accent);
    }
    .editor {
      display: grid;
      grid-template-columns: minmax(320px, 720px) minmax(260px, 1fr);
      gap: 18px;
      align-items: start;
      min-width: 0;
    }
    .canvas-wrap {
      width: 100%;
      max-width: 720px;
      aspect-ratio: 1;
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 8px;
      overflow: hidden;
    }
    canvas {
      width: 100%;
      height: 100%;
      display: block;
      cursor: crosshair;
    }
    .panel {
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 8px;
      padding: 14px;
    }
    .box-list {
      display: grid;
      gap: 8px;
      margin: 12px 0;
    }
    .box-row {
      display: grid;
      grid-template-columns: 28px 1fr 36px;
      align-items: center;
      gap: 8px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
    }
    input[type="number"] {
      width: 100%;
      min-width: 0;
      height: 30px;
      border: 1px solid var(--line);
      border-radius: 5px;
      padding: 0 7px;
    }
    .coords {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .log {
      max-height: 180px;
      overflow: auto;
    }
    @media (max-width: 900px) {
      main, .editor { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
      header { align-items: flex-start; flex-direction: column; }
      .toolbar { justify-content: flex-start; }
    }
  </style>
</head>
<body>
  <header>
    <h1>GETI Demo: Synthetic Data -> YOLOX-S -> Annotation Loop</h1>
    <div class="toolbar">
      <select id="datasetSelect" title="dataset">
        <option value="starter">初回データ</option>
        <option value="round2">追加データ</option>
      </select>
      <button id="refreshBtn">更新</button>
    </div>
  </header>
  <main>
    <aside>
      <div class="status-grid">
        <div class="metric"><span>train</span><b id="trainCount">0</b></div>
        <div class="metric"><span>val / test</span><b id="valTestCount">0</b></div>
        <div class="metric"><span>YOLOX COCO</span><b id="cocoState">-</b></div>
        <div class="metric"><span>初回学習</span><b id="trainState">-</b></div>
        <div class="metric"><span>Intel Geti</span><b id="getiState">-</b></div>
        <div class="metric"><span>推論</span><b id="inferState">-</b></div>
      </div>
      <div class="stage">
        <h2>1. 訓練データを自動生成</h2>
        <div class="row">
          <button class="primary" id="generateInitialBtn">初回生成</button>
          <button id="prepareBtn">YOLOX形式へ変換</button>
        </div>
      </div>
      <div class="stage">
        <h2>2. YOLOX-S 初回トレーニング</h2>
        <div class="row">
          <button class="primary" id="mockTrainBtn">進捗デモ生成</button>
          <button id="getiTrainBtn">Getiで学習</button>
          <button id="getiInferBtn">Geti推論</button>
        </div>
        <pre id="trainCommand">powershell -ExecutionPolicy Bypass -File scripts/run_yolox_demo.ps1 -Epochs 20 -Batch 8</pre>
      </div>
      <div class="stage">
        <h2>3. 追加データ生成と調整</h2>
        <div class="row">
          <button id="generateMoreBtn">追加生成</button>
          <button class="danger" id="saveBtn">ラベル保存</button>
        </div>
        <p class="hint">画像上の矩形はドラッグで移動、角付近をドラッグでサイズ調整できます。</p>
      </div>
      <div class="stage">
        <h2>ログ</h2>
        <pre class="log" id="log"></pre>
      </div>
    </aside>
    <section class="workspace">
      <div class="samples" id="samples"></div>
      <div class="editor">
        <div class="canvas-wrap"><canvas id="canvas" width="640" height="640"></canvas></div>
        <div class="panel">
          <h2 id="sampleName">サンプル未選択</h2>
          <div class="box-list" id="boxList"></div>
          <div class="row">
            <button id="addBoxBtn">矩形追加</button>
            <button id="deleteBoxBtn">選択削除</button>
          </div>
        </div>
      </div>
    </section>
  </main>
<script>
const $ = (id) => document.getElementById(id);
const state = { dataset: "starter", split: "train", samples: [], current: null, boxes: [], predictions: [], selected: 0, drag: null, image: null };
const log = (msg) => { $("log").textContent = `[${new Date().toLocaleTimeString()}] ${msg}\n` + $("log").textContent; };

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "content-type": "application/json" }, ...options });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function refresh() {
  state.dataset = $("datasetSelect").value;
  const status = await api("/api/status");
  const ds = status.datasets[state.dataset] || { train: 0, val: 0, test: 0 };
  $("trainCount").textContent = ds.train;
  $("valTestCount").textContent = `${ds.val} / ${ds.test}`;
  $("cocoState").textContent = status.yolox_ready ? "ready" : "none";
  $("trainState").textContent = status.training_ready ? "ready" : "none";
  $("getiState").textContent = status.geti.mode;
  $("inferState").textContent = status.geti.inference_ready ? "ready" : "none";
  const samples = await api(`/api/samples?dataset=${state.dataset}&split=train`);
  state.samples = samples.items;
  renderSamples();
  if (state.samples.length && !state.current) selectSample(state.samples[0].name);
}

function renderSamples() {
  $("samples").innerHTML = "";
  state.samples.forEach(item => {
    const img = document.createElement("img");
    img.className = "thumb" + (state.current === item.name ? " active" : "");
    img.src = item.image_url;
    img.title = item.name;
    img.onclick = () => selectSample(item.name);
    $("samples").appendChild(img);
  });
}

async function selectSample(name) {
  state.current = name;
  const data = await api(`/api/label?dataset=${state.dataset}&split=train&name=${encodeURIComponent(name)}`);
  state.boxes = data.boxes;
  state.predictions = [];
  state.selected = 0;
  state.image = new Image();
  state.image.onload = draw;
  state.image.src = data.image_url;
  $("sampleName").textContent = name;
  renderSamples();
  renderBoxList();
}

function renderBoxList() {
  const root = $("boxList");
  root.innerHTML = "";
  state.boxes.forEach((box, index) => {
    const row = document.createElement("div");
    row.className = "box-row";
    row.onclick = () => { state.selected = index; renderBoxList(); draw(); };
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.checked = index === state.selected;
    const coords = document.createElement("div");
    coords.className = "coords";
    ["cx", "cy", "w", "h"].forEach(key => {
      const input = document.createElement("input");
      input.type = "number";
      input.step = "0.001";
      input.min = "0";
      input.max = "1";
      input.value = box[key].toFixed(3);
      input.oninput = (ev) => { box[key] = Math.max(0, Math.min(1, Number(ev.target.value))); draw(); };
      coords.appendChild(input);
    });
    const label = document.createElement("b");
    label.textContent = `#${index + 1}`;
    row.append(radio, coords, label);
    root.appendChild(row);
  });
}

function boxToPixels(box) {
  return {
    x: (box.cx - box.w / 2) * 640,
    y: (box.cy - box.h / 2) * 640,
    w: box.w * 640,
    h: box.h * 640
  };
}

function pixelsToBox(rect) {
  const x1 = Math.max(0, Math.min(640, Math.min(rect.x, rect.x + rect.w)));
  const y1 = Math.max(0, Math.min(640, Math.min(rect.y, rect.y + rect.h)));
  const x2 = Math.max(0, Math.min(640, Math.max(rect.x, rect.x + rect.w)));
  const y2 = Math.max(0, Math.min(640, Math.max(rect.y, rect.y + rect.h)));
  const x = Math.min(x1, 632);
  const y = Math.min(y1, 632);
  const w = Math.max(8, Math.min(640 - x, x2 - x1));
  const h = Math.max(8, Math.min(640 - y, y2 - y1));
  return { class_id: 0, cx: (x + w / 2) / 640, cy: (y + h / 2) / 640, w: w / 640, h: h / 640 };
}

function handlesFor(rect) {
  return [
    { name: "nw", x: rect.x, y: rect.y },
    { name: "ne", x: rect.x + rect.w, y: rect.y },
    { name: "sw", x: rect.x, y: rect.y + rect.h },
    { name: "se", x: rect.x + rect.w, y: rect.y + rect.h }
  ];
}

function hitHandle(point, rect) {
  const size = 18;
  return handlesFor(rect).find(handle => Math.abs(point.x - handle.x) <= size && Math.abs(point.y - handle.y) <= size)?.name || null;
}

function draw() {
  const ctx = $("canvas").getContext("2d");
  ctx.clearRect(0, 0, 640, 640);
  if (state.image) ctx.drawImage(state.image, 0, 0, 640, 640);
  state.boxes.forEach((box, index) => {
    const r = boxToPixels(box);
    ctx.lineWidth = index === state.selected ? 4 : 2;
    ctx.strokeStyle = index === state.selected ? "#b73554" : "#0b7f74";
    ctx.fillStyle = index === state.selected ? "rgba(183,53,84,0.10)" : "rgba(11,127,116,0.10)";
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillRect(r.x, Math.max(0, r.y - 22), 78, 22);
    ctx.fillStyle = "#fff";
    ctx.font = "14px Segoe UI";
    ctx.fillText(`stamp ${index + 1}`, r.x + 6, Math.max(15, r.y - 6));
    if (index === state.selected) {
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#b73554";
      ctx.lineWidth = 2;
      handlesFor(r).forEach(handle => {
        ctx.fillRect(handle.x - 6, handle.y - 6, 12, 12);
        ctx.strokeRect(handle.x - 6, handle.y - 6, 12, 12);
      });
    }
  });
  state.predictions.forEach((box, index) => {
    const r = boxToPixels(box);
    ctx.save();
    ctx.setLineDash([10, 7]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#a76a00";
    ctx.fillStyle = "rgba(167,106,0,0.10)";
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.setLineDash([]);
    ctx.fillStyle = "#a76a00";
    ctx.fillRect(r.x, Math.min(618, r.y + r.h + 4), 120, 22);
    ctx.fillStyle = "#fff";
    ctx.font = "14px Segoe UI";
    const score = box.score === undefined ? "" : ` ${(box.score * 100).toFixed(0)}%`;
    ctx.fillText(`Geti stamp${score}`, r.x + 6, Math.min(634, r.y + r.h + 20));
    ctx.restore();
  });
}

function pointerPos(ev) {
  const rect = $("canvas").getBoundingClientRect();
  return { x: (ev.clientX - rect.left) * 640 / rect.width, y: (ev.clientY - rect.top) * 640 / rect.height };
}

$("canvas").addEventListener("pointerdown", (ev) => {
  const p = pointerPos(ev);
  let hit = -1;
  for (let i = state.boxes.length - 1; i >= 0; i--) {
    const r = boxToPixels(state.boxes[i]);
    if (p.x >= r.x && p.y >= r.y && p.x <= r.x + r.w && p.y <= r.y + r.h) { hit = i; break; }
  }
  if (hit < 0) return;
  state.selected = hit;
  const r = boxToPixels(state.boxes[hit]);
  const handle = hitHandle(p, r);
  state.drag = { start: p, rect: r, mode: handle ? "resize" : "move", handle };
  $("canvas").setPointerCapture(ev.pointerId);
  renderBoxList();
  draw();
});

$("canvas").addEventListener("pointermove", (ev) => {
  if (!state.drag) return;
  const p = pointerPos(ev);
  const dx = p.x - state.drag.start.x;
  const dy = p.y - state.drag.start.y;
  const r = { ...state.drag.rect };
  if (state.drag.mode === "resize") {
    if (state.drag.handle.includes("n")) {
      r.y += dy;
      r.h -= dy;
    }
    if (state.drag.handle.includes("s")) {
      r.h += dy;
    }
    if (state.drag.handle.includes("w")) {
      r.x += dx;
      r.w -= dx;
    }
    if (state.drag.handle.includes("e")) {
      r.w += dx;
    }
  } else {
    r.x += dx;
    r.y += dy;
  }
  state.boxes[state.selected] = pixelsToBox(r);
  draw();
});

$("canvas").addEventListener("pointerup", () => {
  if (state.drag) renderBoxList();
  state.drag = null;
});

$("generateInitialBtn").onclick = async () => {
  setBusy(true);
  try { log((await api("/api/generate_initial", { method: "POST", body: "{}" })).message); state.current = null; await refresh(); }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("prepareBtn").onclick = async () => {
  setBusy(true);
  try { log((await api("/api/prepare_yolox", { method: "POST", body: "{}" })).message); await refresh(); }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("mockTrainBtn").onclick = async () => {
  setBusy(true);
  try { const data = await api("/api/mock_train", { method: "POST", body: "{}" }); log(data.message + "\n" + data.tail.join("\n")); await refresh(); }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("getiTrainBtn").onclick = async () => {
  setBusy(true);
  try { const data = await api("/api/geti_train", { method: "POST", body: JSON.stringify({ dataset: state.dataset }) }); log(data.message + (data.detail ? "\n" + data.detail : "")); await refresh(); }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("getiInferBtn").onclick = async () => {
  if (!state.current) return;
  setBusy(true);
  try {
    const data = await api("/api/geti_infer", { method: "POST", body: JSON.stringify({ dataset: state.dataset, split: "train", name: state.current }) });
    state.predictions = data.predictions || [];
    log(data.message + (data.detail ? "\n" + data.detail : ""));
    draw();
    await refresh();
  }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("generateMoreBtn").onclick = async () => {
  setBusy(true);
  try { log((await api("/api/generate_more", { method: "POST", body: "{}" })).message); $("datasetSelect").value = "round2"; state.current = null; await refresh(); }
  catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("saveBtn").onclick = async () => {
  if (!state.current) return;
  setBusy(true);
  try {
    const data = await api("/api/label", { method: "POST", body: JSON.stringify({ dataset: state.dataset, split: "train", name: state.current, boxes: state.boxes }) });
    log(data.message);
  } catch (e) { log(e.message); }
  finally { setBusy(false); }
};
$("addBoxBtn").onclick = () => { state.boxes.push({ class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.32 }); state.selected = state.boxes.length - 1; renderBoxList(); draw(); };
$("deleteBoxBtn").onclick = () => { state.boxes.splice(state.selected, 1); state.selected = Math.max(0, state.selected - 1); renderBoxList(); draw(); };
$("refreshBtn").onclick = refresh;
$("datasetSelect").onchange = () => { state.current = null; refresh(); };

function setBusy(busy) {
  document.querySelectorAll("button").forEach(btn => btn.disabled = busy);
}
refresh().catch(e => log(e.message));
</script>
</body>
</html>
"""


def run_command(args: list[str]) -> str:
    completed = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True)
    return (completed.stdout + completed.stderr).strip()


def count_split(dataset: Path, split: str) -> int:
    return len(list((dataset / "images" / split).glob("*.jpg")))


def dataset_status(dataset: Path) -> dict[str, int]:
    return {split: count_split(dataset, split) for split in ["train", "val", "test"]}


def labels_for(image_name: str, dataset: Path, split: str) -> list[dict[str, float]]:
    label_path = dataset / "labels" / split / f"{Path(image_name).stem}.txt"
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        boxes.append(
            {
                "class_id": int(parts[0]),
                "cx": float(parts[1]),
                "cy": float(parts[2]),
                "w": float(parts[3]),
                "h": float(parts[4]),
            }
        )
    return boxes


def write_labels(image_name: str, dataset: Path, split: str, boxes: list[dict[str, float]]) -> None:
    label_path = dataset / "labels" / split / f"{Path(image_name).stem}.txt"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for box in boxes:
        class_id = int(box.get("class_id", 0))
        values = [max(0.0, min(1.0, float(box[key]))) for key in ["cx", "cy", "w", "h"]]
        lines.append(f"{class_id} {values[0]:.6f} {values[1]:.6f} {values[2]:.6f} {values[3]:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def get_dataset(name: str) -> Path:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    return DATASETS[name]


def geti_host() -> str:
    return os.getenv("GETI_HOST", GETI_DEFAULT_HOST).strip().rstrip("/")


def geti_request(path: str, method: str = "GET", payload: object | None = None, timeout: int = 60) -> object:
    data = None
    headers = {"accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["content-type"] = "application/json"
    request = urllib.request.Request(f"{geti_host()}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            if not body:
                return {}
            return json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Geti API {method} {path} failed: HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach local Geti at {geti_host()}: {exc.reason}") from exc


def geti_upload_file(path: str, file_path: Path, timeout: int = 120) -> object:
    boundary = f"----geti-demo-{int(time.time() * 1000)}"
    file_bytes = file_path.read_bytes()
    body = b"".join(
        [
            f"--{boundary}\r\n".encode("utf-8"),
            f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'.encode("utf-8"),
            b"Content-Type: image/jpeg\r\n\r\n",
            file_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
    )
    request = urllib.request.Request(
        f"{geti_host()}{path}",
        data=body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}", "accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Geti upload failed: HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach local Geti at {geti_host()}: {exc.reason}") from exc


def geti_is_reachable() -> bool:
    try:
        geti_request("/health", timeout=4)
        return True
    except Exception:
        return False


def project_label_id(project: dict) -> str:
    labels = project.get("task", {}).get("labels", [])
    for label in labels:
        if label.get("name") == CLASS_NAME:
            return label["id"]
    if labels:
        return labels[0]["id"]
    raise RuntimeError("Geti project has no labels")


def get_or_create_geti_project() -> dict:
    desired_name = os.getenv("GETI_PROJECT", "").strip()
    projects = geti_request("/api/projects")
    detection_projects = [project for project in projects if project.get("task", {}).get("task_type") == "detection"]
    if desired_name:
        for project in detection_projects:
            if project.get("name") == desired_name:
                return project
    for project in detection_projects:
        if any(label.get("name") == CLASS_NAME for label in project.get("task", {}).get("labels", [])):
            return project
    project_name = desired_name or "stamp_detection_demo"
    try:
        return geti_request(
            "/api/projects",
            method="POST",
            payload={
                "name": project_name,
                "task": {
                    "task_type": "detection",
                    "exclusive_labels": True,
                    "labels": [{"name": CLASS_NAME}],
                },
            },
        )
    except RuntimeError:
        projects = geti_request("/api/projects")
        for project in projects:
            if project.get("name") == project_name:
                return project
        raise


def geti_device(kind: str) -> str:
    devices = geti_request(f"/api/system/devices/{kind}")
    for device in devices:
        if device.get("type") == "xpu":
            return f"xpu-{device.get('index', 0)}"
    return "cpu"


def geti_media_total(project_id: str) -> int:
    media = geti_request(f"/api/projects/{project_id}/dataset/media?limit=1")
    return int(media.get("pagination", {}).get("total", len(media.get("items", []))))


def yolo_box_to_geti_shape(box: dict[str, float]) -> dict[str, int | str]:
    x = max(0, min(IMAGE_SIZE - 1, int(round((box["cx"] - box["w"] / 2) * IMAGE_SIZE))))
    y = max(0, min(IMAGE_SIZE - 1, int(round((box["cy"] - box["h"] / 2) * IMAGE_SIZE))))
    width = max(1, min(IMAGE_SIZE - x, int(round(box["w"] * IMAGE_SIZE))))
    height = max(1, min(IMAGE_SIZE - y, int(round(box["h"] * IMAGE_SIZE))))
    return {"type": "rectangle", "x": x, "y": y, "width": width, "height": height}


def upload_image_with_annotations(project: dict, image_path: Path, boxes: list[dict[str, float]]) -> dict:
    project_id = project["id"]
    label_id = project_label_id(project)
    media = geti_upload_file(f"/api/projects/{project_id}/dataset/media", image_path)
    annotations = [
        {"shape": yolo_box_to_geti_shape(box), "labels": [{"id": label_id}]}
        for box in boxes
    ]
    geti_request(
        f"/api/projects/{project_id}/dataset/media/{media['id']}/annotations",
        method="POST",
        payload={"annotations": annotations},
    )
    return media


def ensure_geti_training_data(project: dict, dataset: Path) -> int:
    project_id = project["id"]
    existing_total = geti_media_total(project_id)
    if existing_total > 0:
        return 0
    limit = int(os.getenv("GETI_UPLOAD_LIMIT", "36"))
    uploaded = 0
    for image_path in sorted((dataset / "images" / "train").glob("*.jpg"))[:limit]:
        boxes = labels_for(image_path.name, dataset, "train")
        upload_image_with_annotations(project, image_path, boxes)
        uploaded += 1
    return uploaded


def geti_model_architecture_id() -> str:
    preferred = os.getenv("GETI_MODEL_ARCHITECTURE", "object-detection-yolox-s").strip()
    architectures = geti_request("/api/model_architectures?task=detection")
    available = architectures.get("model_architectures", [])
    if any(item.get("id") == preferred for item in available):
        return preferred
    top_picks = architectures.get("top_picks", {})
    return top_picks.get("speed") or available[0]["id"]


def latest_geti_model(project_id: str) -> dict:
    models = geti_request(f"/api/projects/{project_id}/models")
    if not models:
        raise RuntimeError("No trained Geti model found. Run Geti training first.")
    successful = [model for model in models if model.get("training_info", {}).get("status") == "successful"]
    candidates = successful or models
    for model in candidates:
        if model.get("architecture") == "object-detection-yolox-s":
            return model
    return candidates[-1]


def parse_geti_predictions(raw: object) -> list[dict[str, float]]:
    predictions: list[dict[str, float]] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            shape = node.get("shape")
            if isinstance(shape, dict) and shape.get("type") == "rectangle":
                labels = node.get("labels") or []
                confidences = node.get("confidences") or []
                score = 0.0
                if confidences:
                    score = float(confidences[0])
                if labels and isinstance(labels[0], dict):
                    score = float(labels[0].get("probability") or labels[0].get("score") or score)
                x = float(shape.get("x", 0))
                y = float(shape.get("y", 0))
                width = float(shape.get("width", 0))
                height = float(shape.get("height", 0))
                predictions.append(
                    {
                        "class_id": 0,
                        "cx": (x + width / 2) / IMAGE_SIZE,
                        "cy": (y + height / 2) / IMAGE_SIZE,
                        "w": width / IMAGE_SIZE,
                        "h": height / IMAGE_SIZE,
                        "score": score,
                    }
                )
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(raw)
    return predictions


def mock_train_log() -> list[str]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = random.Random(7)
    for epoch in range(1, 21):
        loss = 2.4 * (0.86 ** epoch) + rng.uniform(0.015, 0.08)
        ap50 = min(0.94, 0.24 + epoch * 0.036 + rng.uniform(-0.012, 0.014))
        row = {"epoch": epoch, "model": "YOLOX-S", "loss": round(loss, 4), "AP50": round(ap50, 4)}
        rows.append(json.dumps(row))
    (OUTPUT_ROOT / "training_log.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (OUTPUT_ROOT / "best_ckpt.pth.demo.txt").write_text(
        "Demo checkpoint placeholder. Run scripts/run_yolox_demo.ps1 for real YOLOX-S training.\n",
        encoding="utf-8",
    )
    return rows[-5:]


def geti_settings() -> dict[str, str | bool]:
    reachable = geti_is_reachable()
    return {
        "host": geti_host(),
        "project": os.getenv("GETI_PROJECT", "").strip(),
        "configured": reachable,
        "use_sdk": False,
        "mode": "local" if reachable else "demo",
    }


def geti_training() -> dict[str, str]:
    settings = geti_settings()
    GETI_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not settings["configured"]:
        return demo_geti_training(settings)

    project = get_or_create_geti_project()
    uploaded = ensure_geti_training_data(project, DATASET_ROOT)
    device = geti_device("training")
    architecture = geti_model_architecture_id()
    payload = {
        "project_id": project["id"],
        "job_type": "train",
        "parameters": {
            "device": device,
            "model_architecture_id": architecture,
            "parent_model_revision_id": None,
            "dataset_revision_id": None,
        },
    }
    job = geti_request("/api/jobs", method="POST", payload=payload, timeout=30)
    record = {
        "mode": "local-rest",
        "host": settings["host"],
        "project": {"id": project["id"], "name": project["name"]},
        "uploaded_images": uploaded,
        "request": payload,
        "job": job,
    }
    (GETI_OUTPUT_ROOT / "training_job.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    job_id = job.get("job_id", "unknown")
    status = job.get("status", "submitted")
    return {
        "message": f"Local Intel Geti training job submitted: {job_id}",
        "detail": f"Project: {project['name']} / Model: {architecture} / Device: {device} / Uploaded: {uploaded} / Status: {status}",
    }


def demo_geti_training(settings: dict[str, str | bool], failed_sdk: bool = False) -> dict[str, str]:
    GETI_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    job_id = f"demo-geti-{int(time.time())}"
    payload = {
        "mode": "demo",
        "job_id": job_id,
        "status": "submitted",
        "host": settings["host"] or "not configured",
        "project": settings["project"] or "stamp_detection_demo",
        "dataset": str(DATASET_ROOT.relative_to(ROOT)),
        "note": f"Start Intel Geti locally at {GETI_DEFAULT_HOST}, or set GETI_HOST to another Geti base URL.",
    }
    (GETI_OUTPUT_ROOT / "training_job.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    prefix = "Fallback demo job created" if failed_sdk else "Intel Geti demo training job created"
    return {
        "message": f"{prefix}: {job_id}",
        "detail": f"Local Geti was not reachable at {settings['host']}. Start Geti Windows App and retry.",
    }


def demo_geti_predictions(image_name: str, dataset: Path, split: str) -> list[dict[str, float]]:
    seed = f"{dataset.name}:{split}:{image_name}"
    rng = random.Random(seed)
    predictions = []
    source_boxes = labels_for(image_name, dataset, split)
    for box in source_boxes:
        jittered = {
            "class_id": 0,
            "cx": max(0.02, min(0.98, box["cx"] + rng.uniform(-0.012, 0.012))),
            "cy": max(0.02, min(0.98, box["cy"] + rng.uniform(-0.012, 0.012))),
            "w": max(0.02, min(0.98, box["w"] * rng.uniform(0.96, 1.05))),
            "h": max(0.02, min(0.98, box["h"] * rng.uniform(0.96, 1.05))),
            "score": rng.uniform(0.84, 0.97),
        }
        predictions.append(jittered)
    return predictions


def geti_inference(image_name: str, dataset: Path, split: str) -> dict[str, object]:
    settings = geti_settings()
    GETI_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if settings["configured"]:
        project = get_or_create_geti_project()
        model = latest_geti_model(project["id"])
        image_path = dataset / "images" / split / image_name
        media = geti_upload_file(f"/api/projects/{project['id']}/dataset/media", image_path)
        raw = geti_request(
            f"/api/projects/{project['id']}/dataset/media/media:predict",
            method="POST",
            payload={
                "model_id": model["id"],
                "model_variant_id": None,
                "media": [{"media_id": media["id"], "range": None}],
                "device": geti_device("inference"),
            },
            timeout=180,
        )
        predictions = parse_geti_predictions(raw)
        record = {
            "mode": "local-rest",
            "host": settings["host"],
            "project": {"id": project["id"], "name": project["name"]},
            "model": {"id": model["id"], "name": model.get("name"), "architecture": model.get("architecture")},
            "image": image_name,
            "media": media,
            "raw_prediction": raw,
            "predictions": predictions,
        }
        (GETI_OUTPUT_ROOT / "last_inference.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {
            "message": f"Local Intel Geti inference completed for {image_name}",
            "detail": f"Project: {project['name']} / Model: {model.get('name', model['id'])} / Predictions: {len(predictions)}",
            "predictions": predictions,
        }

    predictions = demo_geti_predictions(image_name, dataset, split)
    (GETI_OUTPUT_ROOT / "last_inference.json").write_text(
        json.dumps(
            {
                "mode": "demo",
                "image": image_name,
                "project": settings["project"] or "stamp_detection_demo",
                "predictions": predictions,
                "note": f"Start Intel Geti locally at {GETI_DEFAULT_HOST}, or set GETI_HOST to another Geti base URL.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "message": f"Intel Geti demo inference completed for {image_name}",
        "detail": f"Local Geti was not reachable at {settings['host']}. Showing demo predictions.",
        "predictions": predictions,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, error: Exception, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        self.send_json({"error": str(error)}, status)

    def read_json(self) -> dict:
        length = int(self.headers.get("content-length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                body = HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("content-type", "text/html; charset=utf-8")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/status":
                settings = geti_settings()
                self.send_json(
                    {
                        "datasets": {name: dataset_status(path) for name, path in DATASETS.items()},
                        "yolox_ready": (YOLOX_ROOT / "annotations" / "instances_train2017.json").exists(),
                        "training_ready": (OUTPUT_ROOT / "training_log.jsonl").exists(),
                        "geti": {
                            "configured": bool(settings["configured"]),
                            "mode": str(settings["mode"]),
                            "sdk_enabled": bool(settings["use_sdk"]),
                            "training_ready": (GETI_OUTPUT_ROOT / "training_job.json").exists(),
                            "inference_ready": (GETI_OUTPUT_ROOT / "last_inference.json").exists(),
                        },
                    }
                )
            elif parsed.path == "/api/samples":
                params = parse_qs(parsed.query)
                dataset_name = params.get("dataset", ["starter"])[0]
                split = params.get("split", ["train"])[0]
                dataset = get_dataset(dataset_name)
                items = []
                for image_path in sorted((dataset / "images" / split).glob("*.jpg"))[:36]:
                    items.append(
                        {
                            "name": image_path.name,
                            "image_url": f"/image?dataset={dataset_name}&split={split}&name={image_path.name}",
                            "box_count": len(labels_for(image_path.name, dataset, split)),
                        }
                    )
                self.send_json({"items": items})
            elif parsed.path == "/api/label":
                params = parse_qs(parsed.query)
                dataset_name = params.get("dataset", ["starter"])[0]
                split = params.get("split", ["train"])[0]
                name = params.get("name", [""])[0]
                dataset = get_dataset(dataset_name)
                if not name:
                    raise ValueError("name is required")
                self.send_json(
                    {
                        "name": name,
                        "image_url": f"/image?dataset={dataset_name}&split={split}&name={name}",
                        "boxes": labels_for(name, dataset, split),
                    }
                )
            elif parsed.path == "/image":
                params = parse_qs(parsed.query)
                dataset_name = params.get("dataset", ["starter"])[0]
                split = params.get("split", ["train"])[0]
                name = Path(params.get("name", [""])[0]).name
                dataset = get_dataset(dataset_name)
                image_path = dataset / "images" / split / name
                if not image_path.exists():
                    raise FileNotFoundError(image_path)
                body = image_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("content-type", "image/jpeg")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_error_json(exc)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            payload = self.read_json()
            if parsed.path == "/api/generate_initial":
                output = run_command([sys.executable, "scripts/generate_stamp_dataset.py", "--clean"])
                self.send_json({"message": output})
            elif parsed.path == "/api/prepare_yolox":
                output = run_command([sys.executable, "scripts/prepare_yolox_coco.py", "--copy-images"])
                self.send_json({"message": output})
            elif parsed.path == "/api/mock_train":
                tail = mock_train_log()
                self.send_json({"message": f"Created demo training artifacts in {OUTPUT_ROOT.relative_to(ROOT)}", "tail": tail})
            elif parsed.path == "/api/geti_train":
                self.send_json(geti_training())
            elif parsed.path == "/api/geti_infer":
                dataset_name = payload.get("dataset", "starter")
                split = payload.get("split", "train")
                name = Path(payload.get("name", "")).name
                dataset = get_dataset(dataset_name)
                if not name:
                    raise ValueError("name is required")
                self.send_json(geti_inference(name, dataset, split))
            elif parsed.path == "/api/generate_more":
                seed = int(payload.get("seed", time.time())) % 100000
                output = run_command([sys.executable, "scripts/generate_stamp_dataset.py", "--out", str(ROUND2_ROOT), "--clean", "--seed", str(seed)])
                self.send_json({"message": output})
            elif parsed.path == "/api/label":
                dataset_name = payload.get("dataset", "starter")
                split = payload.get("split", "train")
                name = Path(payload.get("name", "")).name
                dataset = get_dataset(dataset_name)
                if not name:
                    raise ValueError("name is required")
                write_labels(name, dataset, split, payload.get("boxes", []))
                self.send_json({"message": f"Saved labels for {dataset_name}/{split}/{name}"})
            else:
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_error_json(exc)


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"GETI YOLOX-S demo: http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
