"""
silentspeak.py — Drop into your chaplin/ folder.

Run:
    uv run --with-requirements requirements.txt --python 3.12 python silentspeak.py config_filename=./configs/LRS3_V_WER19.1.ini detector=mediapipe

Open: http://localhost:5001
"""

import asyncio, json, os, threading, time, queue
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import hydra
from concurrent.futures import ThreadPoolExecutor
from omegaconf import DictConfig
from ollama import AsyncClient
from pipelines.pipeline import InferencePipeline
from pydantic import BaseModel
from pynput import keyboard

# ══════════════════════════════════════════════════════════════════
#  GLOBAL EVENT QUEUE — all SSE clients get every event
# ══════════════════════════════════════════════════════════════════
_sse_clients  = []          # list of queue.Queue, one per browser tab
_clients_lock = threading.Lock()
_latest_jpg   = None        # latest colour MJPEG frame
_frame_lock   = threading.Lock()

def broadcast(msg: dict):
    """Send a dict to every connected browser tab."""
    data = f"data: {json.dumps(msg)}\n\n".encode()
    with _clients_lock:
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(data)
            except:
                dead.append(q)
        for q in dead:
            _sse_clients.remove(q)

# ══════════════════════════════════════════════════════════════════
#  HTTP SERVER  (serves HTML + SSE stream)
# ══════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SilentSpeak</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#06060e;--sur:#0c0c18;--bor:#17172a;
    --acc:#7c6dfa;--grn:#00f0a0;--red:#ff4060;--yel:#ffc84a;
    --txt:#e8e6ff;--mut:#38365a;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--txt);font-family:'Syne',sans-serif;
       height:100vh;display:grid;grid-template-rows:54px 1fr;overflow:hidden}

  /* HEADER */
  header{display:flex;align-items:center;justify-content:space-between;
         padding:0 26px;background:var(--sur);border-bottom:1px solid var(--bor)}
  .brand{display:flex;align-items:center;gap:11px}
  .brand-icon{width:30px;height:30px;border-radius:8px;
    background:linear-gradient(135deg,var(--acc),#a78bfa);
    display:flex;align-items:center;justify-content:center;font-size:1rem}
  .brand-name{font-size:1rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase}
  .chip{display:flex;align-items:center;gap:7px;padding:5px 13px;border-radius:20px;
        font-family:'JetBrains Mono',monospace;font-size:.66rem;letter-spacing:.08em;
        text-transform:uppercase;border:1px solid var(--bor);background:var(--bg);transition:all .3s}
  .chip .led{width:6px;height:6px;border-radius:50%;background:var(--mut);flex-shrink:0;transition:all .3s}
  .chip.ready .led{background:var(--acc);box-shadow:0 0 8px var(--acc);animation:blink 2s infinite}
  .chip.rec   .led{background:var(--red);box-shadow:0 0 10px var(--red);animation:blink .4s infinite}
  .chip.proc  .led{background:var(--yel);animation:blink .8s infinite}
  @keyframes blink{0%,100%{opacity:1}50%{opacity:.1}}
  .clear-btn{background:none;border:1px solid var(--bor);color:var(--mut);
    padding:5px 13px;border-radius:6px;font-size:.68rem;font-weight:700;
    letter-spacing:.09em;text-transform:uppercase;cursor:pointer;transition:all .2s}
  .clear-btn:hover{border-color:var(--acc);color:var(--acc)}

  /* MAIN — two equal columns */
  main{display:grid;grid-template-columns:1fr 1fr;min-height:0;overflow:hidden}

  /* ── LEFT PANEL ── */
  .left{display:grid;grid-template-rows:320px 1fr 52px;border-right:1px solid var(--bor);min-height:0;overflow:hidden}

  /* Camera */
  .cam-wrap{position:relative;background:#020207;overflow:hidden;border-bottom:1px solid var(--bor)}
  #camImg{width:100%;height:100%;object-fit:cover;transform:scaleX(-1);display:none}
  .cam-no{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
    color:var(--mut);font-size:.75rem;gap:6px;font-family:'JetBrains Mono',monospace}
  .rec-badge{position:absolute;top:10px;left:10px;display:flex;align-items:center;gap:6px;
    background:rgba(6,6,14,.85);border:1px solid var(--red);border-radius:20px;
    padding:4px 10px;opacity:0;transition:opacity .3s}
  .rec-badge.show{opacity:1}
  .rec-badge-dot{width:7px;height:7px;border-radius:50%;background:var(--red);
    box-shadow:0 0 8px var(--red);animation:rp 1s infinite}
  @keyframes rp{0%,100%{transform:scale(1)}50%{transform:scale(1.4)}}
  .rec-badge-txt{font-family:'JetBrains Mono',monospace;font-size:.6rem;
    text-transform:uppercase;letter-spacing:.1em;color:var(--red);font-weight:600}

  /* Word bubbles */
  .words-stream{padding:16px 18px;display:flex;flex-direction:column;justify-content:flex-end;
    overflow:hidden;min-height:0;background:var(--bg);border-bottom:1px solid var(--bor)}
  .stream-label{font-family:'JetBrains Mono',monospace;font-size:.56rem;
    text-transform:uppercase;letter-spacing:.12em;color:var(--mut);margin-bottom:10px;flex-shrink:0}
  #bubbleArea{display:flex;flex-wrap:wrap;gap:7px;align-content:flex-end;overflow:hidden}
  .word-bubble{display:inline-block;padding:5px 12px;border-radius:20px;
    font-family:'JetBrains Mono',monospace;font-size:.95rem;font-weight:600;
    letter-spacing:.05em;animation:bubblein .2s ease;background:var(--sur);
    border:1px solid var(--bor);color:var(--txt);transition:all .25s;flex-shrink:0}
  .word-bubble.new{background:rgba(124,109,250,.18);border-color:var(--acc);color:var(--acc)}
  @keyframes bubblein{from{opacity:0;transform:translateX(-8px)}to{opacity:1;transform:none}}

  /* Status bar */
  .status-bar{padding:0 18px;background:var(--sur);display:flex;align-items:center;
    justify-content:space-between;border-top:1px solid var(--bor);flex-shrink:0}
  .rec-indicator{display:flex;align-items:center;gap:8px}
  .rec-dot{width:8px;height:8px;border-radius:50%;background:var(--mut);transition:all .3s;flex-shrink:0}
  .rec-dot.recording{background:var(--red);box-shadow:0 0 8px var(--red);animation:rp 1s infinite}
  .rec-dot.processing{background:var(--yel)}
  .rec-label{font-family:'JetBrains Mono',monospace;font-size:.65rem;
    text-transform:uppercase;letter-spacing:.08em;color:var(--mut);transition:all .3s}
  .rec-label.recording{color:var(--red)}
  .rec-label.processing{color:var(--yel)}
  .key-hint{font-family:'JetBrains Mono',monospace;font-size:.58rem;color:var(--mut);
    display:flex;align-items:center;gap:6px}
  .key-b{background:var(--bg);border:1px solid var(--bor);border-radius:4px;
    padding:2px 8px;font-size:.6rem;color:var(--txt)}

  /* ── RIGHT PANEL ── */
  .right{display:grid;grid-template-rows:1fr 72px;min-height:0;overflow:hidden;background:var(--sur)}

  /* Sentence history */
  .history{overflow-y:auto;padding:16px;display:flex;flex-direction:column;
    gap:8px;min-height:0}
  .history::-webkit-scrollbar{width:3px}
  .history::-webkit-scrollbar-thumb{background:var(--bor);border-radius:2px}

  .placeholder{display:flex;align-items:center;justify-content:center;
    height:100%;color:var(--mut);font-size:.75rem;font-family:'JetBrains Mono',monospace;
    letter-spacing:.08em;opacity:.4}

  /* Sentence card — clean textbox style */
  .card{background:var(--bg);border:1px solid var(--bor);border-radius:8px;
    padding:12px 15px;animation:cin .3s ease;flex-shrink:0;
    border-left:3px solid var(--acc)}
  .card.pending{opacity:.7;border-left-color:var(--mut)}
  .card.pending .card-text{color:var(--mut)}
  .card-ts{font-family:'JetBrains Mono',monospace;font-size:.55rem;
    color:var(--mut);letter-spacing:.07em;margin-bottom:5px}
  .card-text{font-size:.95rem;font-weight:600;line-height:1.55;
    color:var(--txt);word-break:break-word}
  .card-text .w{display:inline-block;animation:wp .3s ease both}
  @keyframes wp{from{opacity:0;transform:translateY(-3px)}to{opacity:1;transform:none}}
  .card-raw{font-family:'JetBrains Mono',monospace;font-size:.62rem;
    color:var(--mut);margin-top:5px;line-height:1.4;display:none;word-break:break-word}
  .toggle-raw{font-family:'JetBrains Mono',monospace;font-size:.52rem;color:var(--mut);
    cursor:pointer;border:1px solid var(--bor);padding:1px 6px;border-radius:4px;
    display:inline-block;margin-top:5px;transition:all .2s}
  .toggle-raw:hover{color:var(--yel);border-color:var(--yel)}

  /* Live sentence box */
  .livebox{border-top:1px solid var(--bor);padding:0 18px;
    background:rgba(0,0,0,.25);display:flex;flex-direction:column;justify-content:center}
  .live-tag{font-family:'JetBrains Mono',monospace;font-size:.55rem;text-transform:uppercase;
    letter-spacing:.12em;color:var(--grn);margin-bottom:4px;display:flex;align-items:center;gap:5px}
  .live-tag::before{content:'';width:5px;height:5px;border-radius:50%;
    background:var(--grn);animation:blink 1.4s infinite;flex-shrink:0}
  #liveText{font-size:.95rem;font-weight:600;color:var(--txt);line-height:1.4;
    word-break:break-word}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-icon">👄</div>
    <div class="brand-name">SilentSpeak</div>
  </div>  <div class="chip ready" id="chip"><div class="led"></div><span id="chipTxt">Ready</span></div>
  <button class="clear-btn" onclick="clearAll()">Clear</button>
</header>

<main>
  <!-- LEFT -->
  <div class="left">
    <div class="cam-wrap">
      <img id="camImg" alt="">
      <div class="cam-no" id="camNo">Starting camera...</div>
      <div class="rec-badge" id="recBadge">
        <div class="rec-badge-dot"></div>
        <div class="rec-badge-txt">REC</div>
      </div>
    </div>
    <div class="words-stream">
      <div class="stream-label">● Live words</div>
      <div id="bubbleArea"></div>
    </div>
    <div class="status-bar">
      <div class="rec-indicator">
        <div class="rec-dot" id="recDot"></div>
        <div class="rec-label" id="recLabel">Standby</div>
      </div>
      <div class="key-hint"><span class="key-b">⌥ Option</span> hold → mouth → release</div>
    </div>
  </div>

  <!-- RIGHT -->
  <div class="right">
    <div class="history" id="hist">
      <div class="placeholder" id="placeholder">No sentences yet</div>
    </div>
    <div class="livebox">
      <div class="live-tag">Live sentence</div>
      <div id="liveText">Waiting...</div>
    </div>
  </div>
</main>

<script>
const evtSource = new EventSource('/events');
evtSource.onmessage = e => handle(JSON.parse(e.data));
evtSource.onerror   = () => setChip('ready','Reconnecting...');
evtSource.onopen    = () => setChip('ready','Ready');

let currentWords = [];

function handle(m) {
  if (m.type === 'frame') {
    const img = document.getElementById('camImg');
    img.src = 'data:image/jpeg;base64,' + m.data;
    img.style.cssText = 'width:100%;height:100%;object-fit:cover;transform:scaleX(-1);display:block';
    document.getElementById('camNo').style.display = 'none';
    return;
  }
  if (m.type === 'recording') {
    setChip('rec','Recording');
    setRec('recording','Recording');
    document.getElementById('recBadge').classList.add('show');
    clearBubbles(); currentWords = [];
    document.getElementById('liveText').textContent = 'Mouthing words...';
  }
  if (m.type === 'stopped') {
    setChip('proc','Processing');
    setRec('processing','Processing...');
    document.getElementById('recBadge').classList.remove('show');
    document.getElementById('liveText').textContent = 'Transcribing...';
  }
  if (m.type === 'raw') {
    clearBubbles(); currentWords = [];
    const words = m.text.trim().split(/\s+/).filter(Boolean);
    words.forEach((w, i) => setTimeout(() => {
      addBubble(w);
      currentWords.push(w);
      document.getElementById('liveText').textContent = currentWords.join(' ');
    }, i * 80));
  }
  if (m.type === 'corrected') {
    setChip('ready','Ready');
    setRec('','Standby');
    document.getElementById('liveText').textContent = m.text;
    addCard(m.text);
    document.querySelectorAll('.word-bubble').forEach(b => b.classList.remove('new'));
    setTimeout(clearBubbles, 2500);
    currentWords = [];
  }
}

function addBubble(word) {
  const area = document.getElementById('bubbleArea');
  area.querySelectorAll('.word-bubble.new').forEach(b => b.classList.remove('new'));
  const b = document.createElement('div');
  b.className = 'word-bubble new';
  b.textContent = word.toUpperCase();
  area.appendChild(b);
}

function clearBubbles() {
  document.getElementById('bubbleArea').innerHTML = '';
}

function addCard(text) {
  document.getElementById('placeholder')?.remove();
  const hist  = document.getElementById('hist');
  const ts    = new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
  const words = text.split(/\s+/).map((w,i) =>
    `<span class="w" style="animation-delay:${i*55}ms">${esc(w)}</span>`).join(' ');
  const card  = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `<div class="card-ts">${ts}</div><div class="card-text">${words}</div>`;
  hist.insertBefore(card, hist.firstChild);
}

function toggleRaw(id) {
  const el = document.getElementById(id);
  el.style.display = el.style.display === 'block' ? 'none' : 'block';
}

function setChip(state, text) {
  document.getElementById('chip').className = 'chip ' + state;
  document.getElementById('chipTxt').textContent = text;
}

function setRec(state, label) {
  document.getElementById('recDot').className  = 'rec-dot ' + state;
  document.getElementById('recLabel').className = 'rec-label ' + state;
  document.getElementById('recLabel').textContent = label;
}

function clearAll() {
  clearBubbles(); currentWords = [];
  document.getElementById('hist').innerHTML =
    '<div class="placeholder" id="placeholder">No sentences yet</div>';
  document.getElementById('liveText').textContent = 'Waiting...';
}

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
</script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/events':
            # SSE endpoint
            self.send_response(200)
            self.send_header('Content-Type',  'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            q = queue.Queue()
            with _clients_lock:
                _sse_clients.append(q)
            print(f"  Browser connected ({len(_sse_clients)} clients)")
            try:
                while True:
                    data = q.get(timeout=30)
                    self.wfile.write(data)
                    self.wfile.flush()
            except:
                pass
            finally:
                with _clients_lock:
                    if q in _sse_clients:
                        _sse_clients.remove(q)
        elif self.path == '/camera':
            # Redirect to home — camera is now sent via SSE frames
            self.send_response(302)
            self.send_header('Location', '/')
            self.end_headers()
        else:
            # Serve HTML
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode())

    def log_message(self, *args): pass

from socketserver import ThreadingMixIn
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

def _http_thread():
    ThreadedHTTPServer(('localhost', 5001), Handler).serve_forever()

# ══════════════════════════════════════════════════════════════════
#  LLM CORRECTION
# ══════════════════════════════════════════════════════════════════
class VSROutput(BaseModel):
    list_of_changes: str
    corrected_text: str

# ══════════════════════════════════════════════════════════════════
#  SILENTSPEAK CORE
# ══════════════════════════════════════════════════════════════════
class SilentSpeak:
    def __init__(self):
        self.vsr_model = None
        self.recording = False
        self.executor  = ThreadPoolExecutor(max_workers=1)
        self.output_prefix     = "ss_clip_"
        self.res_factor        = 3
        self.fps               = 16
        self.frame_interval    = 1 / self.fps
        self.frame_compression = 25
        self.ollama   = AsyncClient()
        self.llm_loop = asyncio.new_event_loop()
        ThreadPoolExecutor(max_workers=1).submit(self._start_llm_loop)
        self.seq_next = 0
        self.seq_cur  = 0
        self._cond    = None
        asyncio.run_coroutine_threadsafe(self._init_cond(), self.llm_loop).result()
        self.hotkey = keyboard.GlobalHotKeys({'<alt>': self.toggle})
        self.hotkey.start()

    def _start_llm_loop(self):
        asyncio.set_event_loop(self.llm_loop)
        self.llm_loop.run_forever()

    async def _init_cond(self):
        self._cond = asyncio.Condition()

    def toggle(self):
        self.recording = not self.recording
        if self.recording:
            broadcast({"type": "recording"})
        else:
            broadcast({"type": "stopped"})

    async def _correct(self, raw: str, seq: int):
        pass  # infer() already broadcasts raw + corrected immediately

    def infer(self, path: str):
        raw = self.vsr_model(path)
        print(f"  RAW: {raw}")
        if raw.strip():
            broadcast({"type": "raw",       "text": raw})
            broadcast({"type": "corrected", "raw": raw, "text": raw})
        seq = self.seq_cur
        self.seq_cur += 1
        asyncio.run_coroutine_threadsafe(self._correct(raw, seq), self.llm_loop)
        return {"output": raw, "video_path": path}

    def run(self):
        global _latest_jpg
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640 // self.res_factor)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // self.res_factor)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        last_t   = time.time()
        futures  = []
        out_path = ""
        out      = None
        n_frames = 0

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                for f in os.listdir():
                    if f.startswith(self.output_prefix) and f.endswith('.mp4'):
                        try: os.remove(f)
                        except: pass
                break

            now = time.time()
            if now - last_t >= self.frame_interval:
                ret, frame = cap.read()
                if not ret: continue

                ep = [int(cv2.IMWRITE_JPEG_QUALITY), self.frame_compression]
                _, buf = cv2.imencode('.jpg', frame, ep)
                gray   = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

                # Store colour frame for browser preview
                _, cbuf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                with _frame_lock:
                    _latest_jpg = cbuf.tobytes()

                # Push frame to browser every ~100ms (10fps preview)
                if int(now * 10) % 1 == 0:
                    import base64
                    b64 = base64.b64encode(_latest_jpg).decode()
                    broadcast({"type": "frame", "data": b64})

                if self.recording:
                    if out is None:
                        out_path = self.output_prefix + str(time.time_ns()//1_000_000) + '.mp4'
                        out = cv2.VideoWriter(out_path,
                              cv2.VideoWriter_fourcc(*'mp4v'),
                              self.fps, (W, H), False)
                    out.write(gray)
                    n_frames += 1
                elif not self.recording and n_frames > 0:
                    if out: out.release(); out = None
                    if n_frames >= self.fps * 2:
                        futures.append(self.executor.submit(self.infer, out_path))
                    else:
                        try: os.remove(out_path)
                        except: pass
                    out_path = ""; n_frames = 0

                last_t = now

            for fut in futures[:]:
                if fut.done():
                    res = fut.result()
                    try: os.remove(res["video_path"])
                    except: pass
                    futures.remove(fut)
                else:
                    break

        cap.release()
        if out: out.release()
        self.hotkey.stop()
        self.llm_loop.call_soon_threadsafe(self.llm_loop.stop)
        self.executor.shutdown(wait=False)

# ══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════
@hydra.main(version_base=None, config_path="hydra_configs", config_name="default")
def main(cfg: DictConfig) -> None:
    threading.Thread(target=_http_thread, daemon=True).start()
    time.sleep(0.3)

    app = SilentSpeak()
    app.vsr_model = InferencePipeline(
        cfg.config_filename,
        device="cpu",
        face_track=True,
        detector=cfg.detector,
    )

    print("\n" + "━"*46)
    print("  SilentSpeak — Visual Speech Recognition")
    print("━"*46)
    print("  Open:   http://localhost:5001")
    print("  Record: Hold ⌥ Option → mouth words → release")
    print("  Quit:   press Q in terminal")
    print("━"*46 + "\n")

    app.run()

if __name__ == "__main__":
    main()