"""Captures docs/img screenshots and GIFs of the mockups using the installed Edge (no browser download).
Run: .venv\\Scripts\\python scripts\\capture_mockups.py
"""
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1500, 900
GIF_W = 900


class Cam:
    def __init__(self, page):
        self.page, self.frames, self.last = page, [], None

    def snap(self):
        now = time.time()
        img = Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")
        img = img.resize((GIF_W, int(img.height * GIF_W / img.width)), Image.LANCZOS)
        if self.last is not None:
            self.frames[-1][1] = int((now - self.last) * 1000)
        self.frames.append([img, 500])
        self.last = now

    def hold(self, seconds, every=0.3):
        end = time.time() + seconds
        while time.time() < end:
            self.snap()
            time.sleep(every)

    def save(self, name):
        frames = [f for f, _ in self.frames]
        durs = [max(60, d) for _, d in self.frames]
        pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
        pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True, disposal=2)
        print(name, len(frames), "frames", round((OUT / name).stat().st_size / 1e6, 2), "MB")


def url(name):
    return (ROOT / "mockup" / name).as_uri()


with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    page = b.new_page(viewport={"width": W, "height": H})

    # ---- verdict screen
    page.goto(url("index.html"))
    cam = Cam(page)
    cam.hold(1.5, 0.15)  # deliberating flicker
    for state in ("yes", "conditional", "no", "error"):
        page.click(f'button[data-d="{state}"]')
        cam.hold(1.2, 0.4)
    page.click(".wise-man.casper")
    cam.hold(1.5, 0.5)
    cam.save("verdict.gif")
    page.click('button[data-d="conditional"]')
    page.screenshot(path=str(OUT / "verdict.png"))

    # ---- quota timer
    page.goto(url("timer.html"))
    cam = Cam(page)
    cam.hold(3, 0.1)
    cam.save("timer.gif")
    page.screenshot(path=str(OUT / "timer.png"))

    # ---- delegation trees: drive the whole flow incl. gates and a failure
    page.goto(url("trees.html"))
    cam = Cam(page)
    shots = {"gate": False, "fail": False}
    start = time.time()
    while time.time() - start < 150:
        cam.snap()
        if page.locator("#drawer.open").count() == 0:
            gate = page.locator(".tree.alert-y .trunk")
            fail = page.locator(".tree.alert-r:not(.root) .trunk")
            target, kind = (gate, "gate") if gate.count() else (fail, "fail") if fail.count() else (None, None)
            if target:
                time.sleep(1.0); cam.snap()
                target.first.click()
                page.fill("#d-in", "keep it simple") if kind == "fail" else None
                if kind == "fail":
                    page.click("#d-send")
                cam.hold(1.5, 0.4)
                if not shots[kind]:
                    page.screenshot(path=str(OUT / f"trees-{kind}.png")); shots[kind] = True
                opt = "Approve" if kind == "gate" else "Retry with hint"
                page.click(f'#d-opts button[data-opt="{opt}"]')
                cam.hold(0.6, 0.3)
                page.click("#d-close")
        if "MERGED" in page.locator(".tree.root").first.inner_text():
            cam.hold(2, 0.4)
            break
        time.sleep(0.25)
    page.screenshot(path=str(OUT / "trees-final.png"))
    cam.save("trees.gif")
    b.close()
