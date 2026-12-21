import json
import os
from typing import Dict, List, Optional


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>microRTS Replay</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px; background: #0d1117; color: #c9d1d9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  .header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 12px; margin-bottom: 12px; }
  .header h1 { margin: 0; font-size: 18px; color: #f0f6fc; }
  .badge { padding: 2px 8px; border-radius: 12px; font-size: 12px; background: #21262d; border: 1px solid #30363d; }
  .blue { color: #58a6ff; }
  .red { color: #ff7b72; }
  .layout { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
  .board-col { flex: 0 0 auto; }
  canvas { display: block; background: #161b22; border: 1px solid #30363d; border-radius: 6px; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    margin-top: 10px; max-width: 560px;
  }
  button, select {
    background: #21262d; color: #c9d1d9; border: 1px solid #30363d;
    border-radius: 6px; padding: 5px 10px; font-size: 13px; cursor: pointer;
  }
  button:hover { background: #30363d; }
  input[type=range] { flex: 1 1 200px; accent-color: #58a6ff; }
  .step-label { font-variant-numeric: tabular-nums; font-size: 13px; min-width: 96px; text-align: right; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px;
    font-size: 12px; color: #8b949e; max-width: 560px;
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  .sq { border-radius: 2px; }
  .side-col { flex: 1 1 340px; min-width: 300px; max-width: 560px; display: flex; flex-direction: column; gap: 12px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px; }
  .card h2 { margin: 0 0 8px 0; font-size: 14px; color: #f0f6fc; }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px; }
  .stat-box { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 8px; }
  .llm-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; max-height: 76px; overflow-y: auto; }
  .llm-tab { font-size: 12px; padding: 3px 8px; }
  .llm-tab.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
  pre {
    margin: 6px 0 0 0; padding: 8px; background: #0d1117; border: 1px solid #30363d;
    border-radius: 6px; font-size: 12px; line-height: 1.45; white-space: pre-wrap;
    word-break: break-word; max-height: 300px; overflow-y: auto;
  }
  .tasks-list { margin: 4px 0 8px 0; padding-left: 18px; font-size: 12px; color: #7ee787; }
  .muted { color: #8b949e; font-size: 12px; }
</style>
</head>
<body>
<div class="header">
  <h1 id="title"><span class="blue" id="hBlue">Blue</span> vs <span class="red" id="hRed">Red</span></h1>
  <span class="badge" id="mapBadge"></span>
  <span class="badge" id="winnerBadge"></span>
</div>

<div class="layout">
  <div class="board-col">
    <canvas id="board" width="560" height="560"></canvas>
    <div class="controls">
      <button id="playBtn">Play</button>
      <button id="prevBtn" title="Left Arrow">-1</button>
      <button id="nextBtn" title="Right Arrow">+1</button>
      <select id="speedSel" title="Playback FPS">
        <option value="5">5 fps</option>
        <option value="15" selected>15 fps</option>
        <option value="30">30 fps</option>
        <option value="60">60 fps</option>
      </select>
      <input id="slider" type="range" min="0" value="0">
      <span class="step-label" id="stepLabel">Step 0 / 0</span>
    </div>
    <div class="legend">
      <span><i class="dot sq" style="background:#7ee787"></i>Resource</span>
      <span><i class="dot sq" style="background:#e6edf3;border:2px solid #58a6ff"></i>Base</span>
      <span><i class="dot sq" style="background:#8b949e;border:2px solid #58a6ff"></i>Barrack</span>
      <span><i class="dot" style="background:#9ca3af"></i>Worker (W)</span>
      <span><i class="dot" style="background:#f97316"></i>Light (L)</span>
      <span><i class="dot" style="background:#facc15"></i>Heavy (H)</span>
      <span><i class="dot" style="background:#38bdf8"></i>Ranged (R)</span>
      <span class="muted">Space: play/pause, &larr;/&rarr;: step</span>
    </div>
  </div>

  <div class="side-col">
    <div class="card">
      <h2>Live Status</h2>
      <div class="stats">
        <div class="stat-box"><strong class="blue" id="blueTitle">Blue</strong><div id="blueStats"></div></div>
        <div class="stat-box"><strong class="red" id="redTitle">Red</strong><div id="redStats"></div></div>
      </div>
    </div>

    <div class="card" id="llmCard" style="display:none">
      <h2>LLM Plan Sync</h2>
      <div class="llm-tabs" id="llmTabs"></div>
      <div id="llmMeta" class="muted"></div>
      <ul class="tasks-list" id="llmTasks"></ul>
      <div class="muted">Raw LLM Reply</div>
      <pre id="llmReply"></pre>
    </div>
  </div>
</div>

<script>
const DATA = __REPLAY_DATA__;
const MAX_HP = { base: 10, barrack: 4, worker: 1, light: 4, heavy: 4, ranged: 1 };
const UNIT_FILL = { base: "#e6edf3", barrack: "#8b949e", worker: "#9ca3af", light: "#f97316", heavy: "#facc15", ranged: "#38bdf8" };
const UNIT_TAG = { base: "B", barrack: "K", worker: "W", light: "L", heavy: "H", ranged: "R" };
const ACTION_RING = { attack: "#ff7b72", harvest: "#7ee787", return: "#7ee787", produce: "#d2a8ff" };

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const slider = document.getElementById("slider");
const playBtn = document.getElementById("playBtn");
const speedSel = document.getElementById("speedSel");
const stepLabel = document.getElementById("stepLabel");

const meta = DATA.meta || {};
const frames = DATA.frames || [];
const llmEvents = DATA.llm || [];

document.getElementById("hBlue").textContent = meta.blue || "Blue";
document.getElementById("hRed").textContent = meta.red || "Red";
document.getElementById("mapBadge").textContent = meta.map || `${meta.height}x${meta.width}`;
document.getElementById("winnerBadge").textContent = meta.winner ? `Result: ${meta.winner}` : `Steps: ${frames.length}`;
document.getElementById("blueTitle").textContent = `Blue (${meta.blue || "blue"})`;
document.getElementById("redTitle").textContent = `Red (${meta.red || "red"})`;
slider.max = Math.max(0, frames.length - 1);

let idx = 0;
let playing = false;
let timer = null;
let llmSide = null;  // side whose plans are shown; null = the latest plan of any side

if (llmEvents.length > 0) {
  document.getElementById("llmCard").style.display = "block";
  const tabs = document.getElementById("llmTabs");
  llmEvents.forEach((ev, i) => {
    const b = document.createElement("button");
    b.className = "llm-tab";
    b.dataset.i = i;
    b.textContent = `t=${ev.t} (${ev.side})`;
    b.onclick = () => {
      llmSide = ev.side;
      const target = frames.findIndex(f => f.t >= ev.t);
      if (target >= 0) { idx = target; render(); }
    };
    tabs.appendChild(b);
  });
}

function drawFrame(frame) {
  const W = meta.width || 8;
  const H = meta.height || 8;
  const pad = 28;
  const cell = Math.floor(Math.min((canvas.width - pad * 2) / W, (canvas.height - pad * 2) / H));
  const ox = Math.floor((canvas.width - cell * W) / 2);
  const oy = Math.floor((canvas.height - cell * H) / 2);

  ctx.fillStyle = "#161b22";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Axis coordinates (row, col) matching obs2text
  ctx.fillStyle = "#6e7681";
  ctx.font = "11px monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let c = 0; c < W; c++) ctx.fillText(String(c), ox + c * cell + cell / 2, oy - 12);
  for (let r = 0; r < H; r++) ctx.fillText(String(r), ox - 12, oy + r * cell + cell / 2);

  // Grid lines
  ctx.strokeStyle = "#30363d";
  ctx.lineWidth = 1;
  for (let c = 0; c <= W; c++) {
    ctx.beginPath(); ctx.moveTo(ox + c * cell, oy); ctx.lineTo(ox + c * cell, oy + H * cell); ctx.stroke();
  }
  for (let r = 0; r <= H; r++) {
    ctx.beginPath(); ctx.moveTo(ox, oy + r * cell); ctx.lineTo(ox + W * cell, oy + r * cell); ctx.stroke();
  }

  // Minerals: [row, col, amount]
  for (const [r, c, amt] of frame.m) {
    const x = ox + c * cell, y = oy + r * cell;
    const m = Math.max(2, Math.floor(cell * 0.1));
    ctx.fillStyle = "#3fb950";
    ctx.fillRect(x + m, y + m, cell - m * 2, cell - m * 2);
    ctx.fillStyle = "#0d1117";
    ctx.font = `bold ${Math.max(10, Math.floor(cell * 0.28))}px monospace`;
    ctx.fillText(String(amt), x + cell / 2, y + cell / 2);
  }

  // Units: [owner(0=blue,1=red), type, row, col, hp, carried_res, action]
  for (const [owner, type, r, c, hp, carried, act] of frame.u) {
    const x = ox + c * cell, y = oy + r * cell;
    const outline = owner === 0 ? "#388bfd" : "#f85149";
    const fill = UNIT_FILL[type] || "#c9d1d9";
    const isBld = type === "base" || type === "barrack";
    const m = Math.max(3, Math.floor(cell * (type === "worker" ? 0.22 : isBld ? 0.08 : 0.14)));

    if (ACTION_RING[act]) {
      ctx.strokeStyle = ACTION_RING[act];
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 2, y + 2, cell - 4, cell - 4);
    }

    ctx.fillStyle = fill;
    ctx.strokeStyle = outline;
    ctx.lineWidth = Math.max(2, Math.floor(cell * 0.07));
    if (isBld) {
      ctx.fillRect(x + m, y + m, cell - m * 2, cell - m * 2);
      ctx.strokeRect(x + m, y + m, cell - m * 2, cell - m * 2);
    } else {
      ctx.beginPath();
      ctx.arc(x + cell / 2, y + cell / 2, (cell - m * 2) / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Label (base shows team resources, carried worker shows +res)
    ctx.fillStyle = "#0d1117";
    ctx.font = `bold ${Math.max(10, Math.floor(cell * 0.28))}px monospace`;
    const txt = type === "base" ? String(frame.res[owner]) : (carried > 0 ? `${UNIT_TAG[type]}${carried}` : UNIT_TAG[type]);
    ctx.fillText(txt, x + cell / 2, y + cell / 2 + 1);

    // HP bar if damaged
    const maxHp = MAX_HP[type] || 1;
    if (hp < maxHp) {
      const bw = cell - 6, bh = Math.max(3, Math.floor(cell * 0.1));
      ctx.fillStyle = "#f85149";
      ctx.fillRect(x + 3, y + 3, bw, bh);
      ctx.fillStyle = "#3fb950";
      ctx.fillRect(x + 3, y + 3, Math.max(1, Math.floor(bw * hp / maxHp)), bh);
    }
  }
}

function summarizeTeam(frame, owner) {
  const counts = {};
  let total = 0;
  for (const u of frame.u) {
    if (u[0] === owner) { counts[u[1]] = (counts[u[1]] || 0) + 1; total++; }
  }
  const parts = Object.entries(counts).map(([k, v]) => `${k}: ${v}`).join(", ") || "none";
  return `Res: <b>${frame.res[owner]}</b> | Units: <b>${total}</b><br><span class="muted">${parts}</span>`;
}

function updateLLM(t) {
  if (llmEvents.length === 0) return;
  let active = -1;
  for (let i = 0; i < llmEvents.length; i++) {
    if (llmEvents[i].t <= t && (!llmSide || llmEvents[i].side === llmSide)) active = i;
  }
  document.querySelectorAll(".llm-tab").forEach(el => {
    el.classList.toggle("active", Number(el.dataset.i) === active);
  });
  if (active < 0) return;
  const ev = llmEvents[active];
  document.getElementById("llmMeta").textContent = `Plan from step ${ev.t} (${ev.side})`;
  const ul = document.getElementById("llmTasks");
  ul.innerHTML = "";
  (ev.tasks || []).forEach(tk => {
    const li = document.createElement("li");
    li.textContent = tk;
    ul.appendChild(li);
  });
  if ((ev.tasks || []).length === 0) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "(no valid tasks parsed)";
    ul.appendChild(li);
  }
  document.getElementById("llmReply").textContent = ev.reply || "";
}

function render() {
  if (frames.length === 0) return;
  const f = frames[idx];
  drawFrame(f);
  slider.value = idx;
  stepLabel.textContent = `Step ${f.t} / ${frames[frames.length - 1].t}`;
  document.getElementById("blueStats").innerHTML = summarizeTeam(f, 0);
  document.getElementById("redStats").innerHTML = summarizeTeam(f, 1);
  updateLLM(f.t);
}

function setPlaying(on) {
  playing = on;
  playBtn.textContent = playing ? "Pause" : "Play";
  if (timer) { clearInterval(timer); timer = null; }
  if (playing) {
    timer = setInterval(() => {
      if (idx >= frames.length - 1) { setPlaying(false); return; }
      idx++;
      render();
    }, Math.round(1000 / Number(speedSel.value)));
  }
}

playBtn.onclick = () => {
  if (idx >= frames.length - 1) idx = 0;
  setPlaying(!playing);
};
document.getElementById("prevBtn").onclick = () => { setPlaying(false); idx = Math.max(0, idx - 1); render(); };
document.getElementById("nextBtn").onclick = () => { setPlaying(false); idx = Math.min(frames.length - 1, idx + 1); render(); };
slider.oninput = () => { setPlaying(false); idx = Number(slider.value); render(); };
speedSel.onchange = () => { if (playing) setPlaying(true); };
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
  else if (e.code === "ArrowLeft") { document.getElementById("prevBtn").click(); }
  else if (e.code === "ArrowRight") { document.getElementById("nextBtn").click(); }
});

render();
</script>
</body>
</html>
"""


class ReplayRecorder:
    """Minimal self-contained HTML replay recorder for microRTS matches."""

    def __init__(self, blue: str, red: str, map_path: str) -> None:
        self.meta: Dict = {
            "blue": blue,
            "red": red,
            "map": map_path,
            "width": 0,
            "height": 0,
            "winner": "",
        }
        self.frames: List[Dict] = []
        self.llm_events: List[Dict] = []

    def record_step(self, step: int, obs_dict: dict) -> None:
        if not self.meta["width"]:
            self.meta["width"] = int(obs_dict["env"]["width"])
            self.meta["height"] = int(obs_dict["env"]["height"])

        minerals = [
            [int(m["location"][0]), int(m["location"][1]), int(m["resource_num"])]
            for m in obs_dict["env"]["resource"]
        ]
        units = []
        for owner_idx, owner in enumerate(("blue", "red")):
            for unit in obs_dict[owner].values():
                if isinstance(unit, dict):
                    units.append(
                        [
                            owner_idx,
                            unit["type"],
                            int(unit["location"][0]),
                            int(unit["location"][1]),
                            int(unit["hp"]),
                            int(unit["resource_num"]),
                            unit["action"],
                        ]
                    )

        self.frames.append(
            {
                "t": int(step),
                "res": [
                    int(obs_dict["blue"]["resources"]),
                    int(obs_dict["red"]["resources"]),
                ],
                "m": minerals,
                "u": units,
            }
        )

    def record_llm(
        self, step: int, side: str, reply: str, tasks: Optional[List] = None
    ) -> None:
        formatted_tasks = [f"{t[0]} {t[1]}" for t in (tasks or [])]
        self.llm_events.append(
            {
                "t": int(step),
                "side": side,
                "reply": reply,
                "tasks": formatted_tasks,
            }
        )

    def save(self, run_dir: str, winner: str = "") -> str:
        self.meta["winner"] = winner
        payload = json.dumps(
            {"meta": self.meta, "frames": self.frames, "llm": self.llm_events},
            ensure_ascii=False,
            separators=(",", ":"),
        ).replace("</", "<\\/")
        html = _HTML_TEMPLATE.replace("__REPLAY_DATA__", payload)
        out_path = os.path.join(run_dir, "replay.html")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        return out_path


def _cli() -> None:
    """List or reconstruct replay.html on demand from a packed (or unpacked) runs/<exp> folder.

    Examples:
      python -m benchmark.replay runs/seer_hybrid_8x8 --list
      python -m benchmark.replay runs/seer_hybrid_8x8 <match>/<run> [--out replay.html] [--open]
    """
    import argparse
    import sys
    import webbrowser

    from benchmark.pack_runs import decode_replay_record_html, iter_packed_replays, read_packed_replay

    parser = argparse.ArgumentParser(
        description="List or extract replay.html from packed runs/<exp>/replays.jsonl.xz."
    )
    parser.add_argument("runs_dir", help="runs/<exp> folder")
    parser.add_argument("game", nargs="?", help="<match>/<run> to extract (omit with --list)")
    parser.add_argument("--list", action="store_true", help="List available replays in runs_dir")
    parser.add_argument("--out", default=None, help="Output replay.html path (default: tmp/replays/...)")
    parser.add_argument("--open", action="store_true", help="Open the extracted replay.html in browser")
    opts = parser.parse_args()

    if opts.list or not opts.game:
        seen = set()
        if os.path.isdir(opts.runs_dir):
            for match in sorted(os.listdir(opts.runs_dir)):
                mdir = os.path.join(opts.runs_dir, match)
                if not os.path.isdir(mdir) or "_vs_" not in match:
                    continue
                for run in sorted(os.listdir(mdir)):
                    if os.path.exists(os.path.join(mdir, run, "replay.html")):
                        seen.add((match, run))
        for rec in iter_packed_replays(opts.runs_dir):
            seen.add((rec["match"], rec["run"]))
        for match, run in sorted(seen):
            print(f"{match}/{run}")
        print(f"({len(seen)} replays)")
        return

    match, sep, run = opts.game.partition("/")
    if not sep:
        parser.error("game must be <match>/<run>")

    unpacked = os.path.join(opts.runs_dir, match, run, "replay.html")
    if os.path.exists(unpacked):
        html = open(unpacked, encoding="utf-8").read()
    else:
        rec = read_packed_replay(opts.runs_dir, match, run)
        if rec is None:
            sys.exit(f"Replay not found: {opts.runs_dir}/{match}/{run}")
        html = decode_replay_record_html(rec)

    exp_name = os.path.basename(os.path.normpath(opts.runs_dir))
    out_path = opts.out or os.path.join("tmp", "replays", exp_name, match, run, "replay.html")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"-> {out_path}")
    if opts.open:
        webbrowser.open(f"file://{os.path.abspath(out_path)}")


if __name__ == "__main__":
    _cli()
