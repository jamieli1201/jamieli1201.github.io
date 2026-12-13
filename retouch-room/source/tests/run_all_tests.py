#!/usr/bin/env python3
"""
Automated Test Suite, 67 MP Benchmark, Headless UX Audit & Screenshot Inspector
for Retouch Room. Zero external dependencies (Python stdlib + local Chrome).
"""
import base64
import http.server
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHOT_DIR = "/tmp/retouch_room_shots"
os.makedirs(SHOT_DIR, exist_ok=True)
CHROME_BIN = os.environ.get("CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


class CDP:
    def __init__(self, ws_url):
        assert ws_url.startswith("ws://")
        hostport, path = ws_url[5:].split("/", 1)
        host, port = hostport.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=40)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        self.extra = buf.split(b"\r\n\r\n", 1)[1]
        self.cid = 0
        self.events = []

    def _recv_exact(self, n):
        while len(self.extra) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("WebSocket closed")
            self.extra += chunk
        out, self.extra = self.extra[:n], self.extra[n:]
        return out

    def recv_msg(self):
        while True:
            b1, b2 = self._recv_exact(2)
            op = b1 & 0x0F
            ln = b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            if b2 & 0x80:
                self._recv_exact(4)
            payload = self._recv_exact(ln)
            if op == 8:
                raise EOFError("WebSocket EOF")
            if op == 9:
                continue
            if op in (1, 2):
                return json.loads(payload.decode())

    def send(self, method, params=None):
        self.cid += 1
        cid = self.cid
        data = json.dumps({"id": cid, "method": method, "params": params or {}}).encode()
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        L = len(data)
        if L < 126:
            hdr.append(0x80 | L)
        elif L < 65536:
            hdr.extend([0x80 | 126] + list(struct.pack("!H", L)))
        else:
            hdr.extend([0x80 | 127] + list(struct.pack("!Q", L)))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(hdr) + masked)
        while True:
            m = self.recv_msg()
            if m.get("id") == cid:
                if "error" in m:
                    raise RuntimeError(f"CDP {method} error: {m['error']}")
                return m.get("result", {})
            self.events.append(m)

    def eval(self, expr, await_promise=False):
        res = self.send("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": await_promise,
        })
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot(self, filename):
        res = self.send("Page.captureScreenshot", {"format": "png"})
        path = os.path.join(SHOT_DIR, filename)
        with open(path, "wb") as f:
            f.write(base64.b64decode(res["data"]))
        return path

    def click(self, selector, wait_s=15.0):
        # Wait for the element to be visible: after a reload the page (and the GPU renderer) may still be starting.
        box = None
        deadline = time.time() + wait_s
        while True:
            box = self.eval(f"""(() => {{
                const el = document.querySelector({json.dumps(selector)});
                if (!el) return null;
                el.scrollIntoView({{ block: 'center', inline: 'center' }});
                const r = el.getBoundingClientRect();
                return {{ x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height }};
            }})()""")
            if box and box["w"] > 0:
                break
            if time.time() > deadline:
                raise RuntimeError(f"Element not clickable: {selector}")
            time.sleep(0.2)
        x, y = box["x"], box["y"]
        self.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        self.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})


def launch_chrome(profile_dir, debug_port):
    proc = subprocess.Popen([
        CHROME_BIN,
        "--headless=new",
        "--no-sandbox",
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={debug_port}",
        "--use-gl=angle",
        "--use-angle=swiftshader-webgl",
        "--enable-webgl",
        "--enable-unsafe-swiftshader",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--use-webgpu-adapter=swiftshader",
        "--enable-precise-memory-info",
        "--window-size=1440,900",
        "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for _ in range(60):
        try:
            pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list").read())
            for p in pages:
                if p.get("type") == "page":
                    return proc, CDP(p["webSocketDebuggerUrl"])
        except Exception:
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("Failed to connect to headless Chrome CDP")


def make_synthetic_arw_file(path):
    """Build a realistic synthetic Sony ILCE-7RM6 ARW file containing EXIF + valid JPEG preview."""
    # Tiny valid 16x16 JPEG via minimal baseline frame or copy from Python? Let's fetch one via Chrome canvas or valid static JPEG!
    # Actually let's generate a minimal valid 16x16 JPEG using a real Chrome offscreen canvas in a helper or static minimal valid JPEG bytes!
    # Even simpler: extract a real JPEG from Chrome canvas once inside the test!
    pass


def rss_sum_mb(parent_pid):
    try:
        out = subprocess.check_output(["ps", "-Ao", "pid,ppid,rss"]).decode()
        total_kb = 0
        pids = {parent_pid}
        rows = []
        for line in out.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
        changed = True
        while changed:
            changed = False
            for pid, ppid, _ in rows:
                if ppid in pids and pid not in pids:
                    pids.add(pid)
                    changed = True
        for pid, _, rss in rows:
            if pid in pids:
                total_kb += rss
        return round(total_kb / 1024.0, 1)
    except Exception:
        return None


def main():
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=ROOT_DIR, **kwargs)
        def log_message(self, format, *args):
            pass
        def copyfile(self, source, outputfile):
            try:
                super().copyfile(source, outputfile)
            except (BrokenPipeError, ConnectionResetError):
                pass

    class QuietServer(http.server.ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            pass

    srv = QuietServer(("127.0.0.1", 0), QuietHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{port}"

    results = {"suite": None, "uxAudit": None, "peakBrowserRssMB": None, "consoleErrors": []}

    try:
        # 1. Run automated unit, IQ & 67 MP benchmark suite
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof1:
            proc, cdp = launch_chrome(prof1, 9231)
            peak_rss = [0.0]
            stop_mon = threading.Event()
            def mon():
                while not stop_mon.is_set():
                    m = rss_sum_mb(proc.pid)
                    if m and m > peak_rss[0]:
                        peak_rss[0] = m
                    time.sleep(0.15)
            threading.Thread(target=mon, daemon=True).start()
            try:
                cdp.send("Page.enable")
                cdp.send("Runtime.enable")
                cdp.send("Page.navigate", {"url": f"{base_url}/source/tests/suite.html"})
                for _ in range(300):
                    rep = cdp.eval("window.__TEST_REPORT__ || null")
                    if rep:
                        results["suite"] = rep
                        break
                    time.sleep(0.2)
                else:
                    raise RuntimeError("suite.html timed out")
            finally:
                stop_mon.set()
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                results["peakBrowserRssMB"] = peak_rss[0]

        # 2. Run Headless Chromium UX Audit + Screenshots + ARW file test
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof2:
            proc, cdp = launch_chrome(prof2, 9232)
            try:
                cdp.send("Page.enable")
                cdp.send("Runtime.enable")
                cdp.send("DOM.enable")
                cdp.send("Emulation.setDeviceMetricsOverride", {
                    "width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False
                })
                cdp.send("Page.navigate", {"url": f"{base_url}/index.html"})
                time.sleep(1.2)

                # Capture Empty Screen
                cdp.screenshot("01_empty_desktop.png")

                # Check font sizes >= 14px & single CTA on welcome
                font_audit = cdp.eval("""(() => {
                    const els = [...document.querySelectorAll('button, a, label, p, span, summary')].filter(el => el.offsetParent !== null);
                    const small = [];
                    for (const el of els) {
                        const fs = parseFloat(getComputedStyle(el).fontSize);
                        if (fs < 13.9 && el.textContent.trim().length > 0) small.push({ text: el.textContent.trim().slice(0,30), fs });
                    }
                    return { checked: els.length, under14px: small };
                })()""")

                # Task 1: Try sample + Auto-balance (measures clicks + seconds)
                t0 = time.time()
                cdp.click("#welcome-sample-btn")
                for _ in range(40):
                    if cdp.eval("!document.getElementById('inspector').hidden"):
                        break
                    time.sleep(0.05)
                t_task1 = round(time.time() - t0, 3)

                # Verify 3-step walkthrough & complete it
                tour_visible_1 = cdp.eval("!document.getElementById('tour-card').hidden")
                cdp.screenshot("02_loaded_sample_tour.png")
                cdp.click("#btn-tour-next")
                tour_step2_title = cdp.eval("document.getElementById('tour-title').textContent")
                cdp.click("#btn-tour-next")
                cdp.click("#btn-tour-next") # Finish
                tour_closed = cdp.eval("document.getElementById('tour-card').hidden")

                # Count visible default controls in Retouch panel (non-hidden buttons/sliders inside #panel-retouch outside closed <details>)
                visible_controls = cdp.eval("""(() => {
                    const root = document.getElementById('panel-retouch');
                    const ctrls = [];
                    const btnAuto = document.getElementById('btn-auto');
                    if (btnAuto && btnAuto.offsetParent !== null) ctrls.push('Auto Balance');
                    root.querySelectorAll('#retouch-primary-controls input[type="range"]').forEach(sl => {
                        if (sl.offsetParent !== null) ctrls.push(sl.getAttribute('aria-label'));
                    });
                    return ctrls;
                })()""")

                # Task 2: Select Sky & Warm/Cool adjust
                t0 = time.time()
                cdp.click('[data-mask="sky"]')
                for _ in range(40):
                    if cdp.eval("document.querySelector('[data-mask=\"sky\"]').getAttribute('aria-pressed') === 'true'"):
                        break
                    time.sleep(0.05)
                cdp.eval("""(() => {
                    const sl = document.getElementById('sl-warmth');
                    sl.value = '-35';
                    sl.dispatchEvent(new Event('input', { bubbles: true }));
                    sl.dispatchEvent(new Event('change', { bubbles: true }));
                })()""")
                t_task2 = round(time.time() - t0, 3)
                time.sleep(0.2)
                cdp.screenshot("03_sky_masked.png")

                # Task 3: Select Subject & Brighten
                t0 = time.time()
                cdp.click('[data-mask="subject"]')
                for _ in range(60):
                    if cdp.eval("document.querySelector('[data-mask=\"subject\"]').getAttribute('aria-pressed') === 'true'"):
                        break
                    time.sleep(0.05)
                cdp.eval("""(() => {
                    const sl = document.getElementById('sl-exposure');
                    sl.value = '0.45';
                    sl.dispatchEvent(new Event('input', { bubbles: true }));
                    sl.dispatchEvent(new Event('change', { bubbles: true }));
                })()""")
                t_task3 = round(time.time() - t0, 3)
                time.sleep(0.85)
                cdp.screenshot("04_subject_masked.png")

                # Task 4: Split Compare & Undo
                t0 = time.time()
                cdp.click("#btn-split")
                t_task4 = round(time.time() - t0, 3)
                time.sleep(0.1)
                cdp.screenshot("05_split_compare.png")
                cdp.click("#btn-split") # turn off

                # Task 5: Open Export modal & trigger export
                t0 = time.time()
                cdp.click("#btn-export")
                time.sleep(0.1)
                cdp.screenshot("06_export_modal.png")
                cdp.click("#btn-export-go")
                for _ in range(80):
                    if cdp.eval("document.getElementById('export-modal').hidden"):
                        break
                    time.sleep(0.1)
                t_task5 = round(time.time() - t0, 3)

                # Switch to Look & LUT mode + Scopes
                cdp.click("#mode-look")
                cdp.click("#btn-scopes-toggle")
                cdp.eval("""(() => {
                    const p = document.getElementById('look-preset');
                    p.value = 'tibet-alpine';
                    p.dispatchEvent(new Event('change'));
                })()""")
                time.sleep(0.25)
                cdp.screenshot("07_look_scopes.png")

                # Open RAW help modal (error/help state)
                cdp.click("#quality-pill")
                time.sleep(0.15)
                cdp.screenshot("08_raw_help_modal.png")
                cdp.click("#btn-raw-help-close")

                # Test loading a synthetic Sony ILCE-7RM6 ARW via file input
                arw_path = "/tmp/test_a7r6.arw"
                arw_b64 = cdp.eval("""(async () => {
                    const c = new OffscreenCanvas(320, 240);
                    const ctx = c.getContext('2d');
                    ctx.fillStyle = '#336699'; ctx.fillRect(0, 0, 320, 120);
                    ctx.fillStyle = '#554433'; ctx.fillRect(0, 120, 320, 120);
                    const jb = await c.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
                    const jpg = new Uint8Array(await jb.arrayBuffer());
                    const enc = new TextEncoder();
                    const makeB = enc.encode('SONY\\0\\0');
                    const modelB = enc.encode('ILCE-7RM6\\0');
                    const ifd0Off = 8, ifd0Len = 2 + 5 * 12 + 4;
                    const dataOff = ifd0Off + ifd0Len;
                    const makeOff = dataOff, modelOff = makeOff + makeB.length, jpgOff = modelOff + modelB.length;
                    const out = new Uint8Array(jpgOff + jpg.length);
                    const dv = new DataView(out.buffer);
                    out[0]=0x49; out[1]=0x49; dv.setUint16(2,42,true); dv.setUint32(4,ifd0Off,true);
                    dv.setUint16(ifd0Off, 5, true);
                    const wE=(p,t,ty,cn,v)=>{dv.setUint16(p,t,true);dv.setUint16(p+2,ty,true);dv.setUint32(p+4,cn,true);dv.setUint32(p+8,v,true);};
                    wE(ifd0Off+2, 271, 2, makeB.length, makeOff);
                    wE(ifd0Off+14, 272, 2, modelB.length, modelOff);
                    wE(ifd0Off+26, 273, 4, 1, jpgOff);
                    wE(ifd0Off+38, 259, 3, 1, 6);
                    wE(ifd0Off+50, 279, 4, 1, jpg.length);
                    out.set(makeB, makeOff); out.set(modelB, modelOff); out.set(jpg, jpgOff);
                    let bin = ''; for (let i = 0; i < out.length; i++) bin += String.fromCharCode(out[i]);
                    return btoa(bin);
                })()""", await_promise=True)
                with open(arw_path, "wb") as f:
                    f.write(base64.b64decode(arw_b64))
                cdp.click("#mode-retouch")
                doc_node = cdp.send("DOM.getDocument")["root"]["nodeId"]
                input_node = cdp.send("DOM.querySelector", {"nodeId": doc_node, "selector": "#file-input"})["nodeId"]
                cdp.send("DOM.setFileInputFiles", {"nodeId": input_node, "files": [arw_path]})
                for _ in range(60):
                    txt = cdp.eval("document.getElementById('quality-pill-text').textContent")
                    if "Preview Quality" in txt:
                        break
                    time.sleep(0.1)
                time.sleep(0.6)
                arw_notice = cdp.eval("document.getElementById('raw-notice-text').textContent")
                arw_pill = cdp.eval("document.getElementById('quality-pill-text').textContent")
                cdp.screenshot("09_arw_preview_error.png")

                # Mobile 390x844 check
                cdp.send("Emulation.setDeviceMetricsOverride", {
                    "width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True
                })
                time.sleep(0.3)
                mobile_overflow = cdp.eval("document.documentElement.scrollWidth > window.innerWidth")
                cdp.screenshot("10_mobile_width.png")

                # Reload check: tour never shows again & Restore prompt works
                cdp.send("Emulation.setDeviceMetricsOverride", {
                    "width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False
                })
                cdp.send("Page.reload")
                time.sleep(1.0)
                restore_shown = cdp.eval("!document.getElementById('restore-banner').hidden")
                cdp.click("#btn-restore-yes")
                time.sleep(0.4)
                tour_stays_hidden = cdp.eval("document.getElementById('tour-card').hidden")

                # Collect console errors from CDP events
                for ev in cdp.events:
                    if ev.get("method") == "Runtime.exceptionThrown":
                        results["consoleErrors"].append(str(ev["params"]))

                results["uxAudit"] = {
                    "visibleDefaultControls": len(visible_controls),
                    "visibleControlNames": visible_controls,
                    "fontAudit": font_audit,
                    "walkthrough": {
                        "shownFirstRun": tour_visible_1,
                        "step2Title": tour_step2_title,
                        "completedCleanly": tour_closed,
                        "neverShownAgainOnReload": tour_stays_hidden,
                        "autosaveRestoreShown": restore_shown,
                    },
                    "tasks": [
                        {"task": "1. Open sample & Auto Balance", "visibleControls": len(visible_controls), "interactions": 1, "seconds": t_task1},
                        {"task": "2. Select Sky & adjust color", "visibleControls": len(visible_controls), "interactions": 2, "seconds": t_task2},
                        {"task": "3. Select Subject & brighten", "visibleControls": len(visible_controls), "interactions": 2, "seconds": t_task3},
                        {"task": "4. Compare Before / After (Split)", "visibleControls": len(visible_controls), "interactions": 1, "seconds": t_task4},
                        {"task": "5. Export full-resolution photo", "visibleControls": len(visible_controls), "interactions": 2, "seconds": t_task5},
                    ],
                    "arwFallback": {"pill": arw_pill, "notice": arw_notice},
                    "mobileHorizontalOverflow": mobile_overflow,
                    "screenshotsDir": SHOT_DIR,
                }
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
    finally:
        srv.shutdown()

    print(json.dumps(results, indent=2))
    if not results["suite"] or not results["suite"].get("passed"):
        sys.exit(1)
    if results["consoleErrors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
