import base64
import hashlib
import io
import math
import tempfile
import warnings
import weakref
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass  # JPG, PNG in TIFF delujejo tudi brez dodatka za HEIC.

STANDARDNA_DOLZINA_MM = 76.0
STANDARDNA_SIRINA_MM = 26.0
STANDARDNA_POVRSINA_CM2 = STANDARDNA_DOLZINA_MM * STANDARDNA_SIRINA_MM / 100.0
MIN_PREMER_STANDARD_UM = 50.0
PRIVZETA_OBCUTLJIVOST_STANDARD = 75.0
MIN_PX_MM, MAX_PX_MM = 20.0, 40.0
TOLERANCA_RAZMERJA = 0.12
NACINI = {
    "standard": "Standardni listič (76 × 26 mm)",
    "dolzina": "Samo standardna dolžina (76 mm)",
    "sirina": "Samo standardna širina (26 mm)",
    "poljubno": "Nestandardni (poljubno)",
}


def je_standardni(daljsa_px, krajsa_px):
    razmerje = max(daljsa_px, krajsa_px) / max(1, min(daljsa_px, krajsa_px))
    return (
        abs(razmerje / (STANDARDNA_DOLZINA_MM / STANDARDNA_SIRINA_MM) - 1) <= TOLERANCA_RAZMERJA + 1e-9
    )


@dataclass(frozen=True)
class Umeritev:
    # Vrstni red je povsod daljša, krajša stranica. Merili sta iz izvirnega izreza.
    nacin: str
    daljsa_mm: float
    krajsa_mm: float
    povrsina_cm2: float
    izvirna_x: float
    izvirna_y: float
    sirina_daljsa: bool = False

    @property
    def okvir_cm2(self):
        return self.daljsa_mm * self.krajsa_mm / 100.0

    def glede_na_masko(self, slika):
        # Isti veljavni piksli kot pri štetju in pri izračunu pokritosti.
        veljavni = cv2.countNonZero(_veljavna_maska(slika))
        if not veljavni:
            raise ValueError("Maska izreza je prazna.")
        h, w = slika.shape[:2]
        return replace(self, povrsina_cm2=self.okvir_cm2 * (veljavni / (h * w)))

    @property
    def izvirna_px_mm(self):
        # Za opozorilo je odločilna slabše vzorčena smer.
        return min(self.izvirna_x, self.izvirna_y)

    def merilo(self, oblika):
        h, w = oblika[:2]
        return max(w, h) / self.daljsa_mm, min(w, h) / self.krajsa_mm


def _veljavna_maska(slika):
    if slika.shape[2] == 3:
        return np.full(slika.shape[:2], 255, dtype=np.uint8)
    return cv2.compare(slika[:, :, 3], 128, cv2.CMP_GT)


def umeri_listic(izvirnik, nacin, sirina_daljsa=False):
    """Merilo in površina pred vzorčenjem. V enostranskih načinih so piksli kvadratni."""
    if nacin == "poljubno":
        return None
    h, w = izvirnik.shape[:2]
    d, k = max(w, h), min(w, h)
    if nacin == "standard":
        return Umeritev(
            nacin,
            STANDARDNA_DOLZINA_MM,
            STANDARDNA_SIRINA_MM,
            STANDARDNA_POVRSINA_CM2,
            d / STANDARDNA_DOLZINA_MM,
            k / STANDARDNA_SIRINA_MM,
        ).glede_na_masko(izvirnik)
    if nacin == "dolzina":
        px_na_mm = d / STANDARDNA_DOLZINA_MM
    elif nacin == "sirina":
        px_na_mm = (d if sirina_daljsa else k) / STANDARDNA_SIRINA_MM
    else:
        raise ValueError("Neznan način umerjanja.")
    veljavni = cv2.countNonZero(_veljavna_maska(izvirnik))
    if not veljavni:
        raise ValueError("Maska izreza je prazna.")
    return Umeritev(
        nacin,
        d / px_na_mm,
        k / px_na_mm,
        veljavni / (100.0 * px_na_mm**2),
        px_na_mm,
        px_na_mm,
        sirina_daljsa,
    )


def _prilagodi_locljivost_listica(poravnan_listic, umeritev):
    """Prilagodi samo delovno kopijo. Izhodišče je merilo fizičnih stranic."""
    h, w = poravnan_listic.shape[:2]
    if umeritev is None:
        # Brez znane mere ne pripisujemo merila. Omejimo le velikost delovne slike.
        faktor = min(1.0, 3040 / max(h, w))
        nw, nh = round(w * faktor), round(h * faktor)
    else:
        px_d, px_k = umeritev.merilo((h, w))
        d = round(umeritev.daljsa_mm * np.clip(px_d, MIN_PX_MM, MAX_PX_MM))
        k = round(umeritev.krajsa_mm * np.clip(px_k, MIN_PX_MM, MAX_PX_MM))
        nw, nh = (d, k) if w >= h else (k, d)
        # Pri nenavadno dolgem izrezu na zgornji meji znižamo merilo proti 20 px/mm.
        if nw * nh > 4_000_000:
            faktor = math.sqrt(4_000_000 / (nw * nh))
            if min(px_d, px_k, MAX_PX_MM) * faktor < MIN_PX_MM:
                raise ValueError("Prevelik izrez za to merilo. Preverite stranico in oglišča.")
            nw, nh = round(nw * faktor), round(nh * faktor)
    nw, nh = max(1, nw), max(1, nh)
    if (nw, nh) == (w, h):
        return poravnan_listic
    metoda = cv2.INTER_AREA if nw * nh < w * h else cv2.INTER_LINEAR
    if poravnan_listic.shape[2] == 4:
        # Zunanja senca pri interpolaciji ne sme več vplivati na barvo robnih pikslov.
        premnozeno = cv2.cvtColor(poravnan_listic, cv2.COLOR_RGBA2mRGBA)
        vzorec = cv2.resize(premnozeno, (nw, nh), interpolation=metoda)
        rezultat = cv2.cvtColor(vzorec, cv2.COLOR_mRGBA2RGBA)
        rezultat[:, :, 3] = cv2.compare(rezultat[:, :, 3], 128, cv2.CMP_GT)
        return rezultat
    return cv2.resize(poravnan_listic, (nw, nh), interpolation=metoda)


@st.cache_resource(show_spinner=False)
def _pridobi_rembg_sejo():
    try:
        from rembg import new_session

        return new_session("u2net"), None
    except Exception as napaka:
        return None, str(napaka)


def nalozi_sliko_rgb(kljuc_slike, _surovi_bajti):
    """EXIF pred vsemi izrezi. Velik sken prepišemo po pasovih v začasno datoteko."""
    with warnings.catch_warnings():
        # A4 pri 1200 DPI preseže prag opozorila Pillow. Trda omejitev ostane vključena.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(_surovi_bajti)) as img:
            ImageOps.exif_transpose(img, in_place=True)
            w, h = img.size
            if min(w, h) < 4:
                raise ValueError("Slika je premajhna.")
            velika_globina = img.mode.startswith("I;16") or img.mode == "I"
            if velika_globina:
                vrh = max(255, img.getextrema()[1])
            # Zapis po pasovih zniža vrh porabe med dekodiranjem velikega skena.
            with ExitStack() as cleanup:
                tmp = cleanup.enter_context(tempfile.TemporaryFile()) if w * h > 16_000_000 else None
                if tmp is None:
                    rgb = np.empty((h, w, 3), dtype=np.uint8)
                for y in range(0, h, 256):
                    pas = img.crop((0, y, w, min(h, y + 256)))
                    if velika_globina:
                        a = np.asarray(pas, dtype=np.float32)
                        sivine = np.clip(a * (255.0 / vrh), 0, 255).astype(np.uint8)
                        pas = Image.fromarray(sivine)
                    if pas.mode != "RGB":
                        pas = pas.convert("RGB")
                    if tmp is None:
                        rgb[y : y + 256] = np.asarray(pas)
                    else:
                        tmp.write(pas.tobytes())
                if tmp is not None:
                    tmp.flush()
                    rgb = np.memmap(tmp, dtype=np.uint8, mode="r", shape=(h, w, 3))
                    # Pogledi na sken si delijo osnovni mmap. Ročaj datoteke na
                    # Windows ostane živ do sprostitve zadnjega pogleda.
                    weakref.finalize(rgb.base, tmp.close)
                    cleanup.pop_all()
                return rgb


# =====================================================================
# INTERAKTIVNA KOMPONENTA ZA ROČNI IZREZ (PRILAGOJENA TELEFONU + LUPA NA ROBU)
# =====================================================================

HTML_KODA_IZREZA = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; max-width: 100%;
    overflow-x: hidden; font-family: sans-serif;
    background: transparent; user-select: none; -webkit-user-select: none;
  }
  .wrapper {
    display: flex; flex-direction: column; align-items: center;
    width: 100%; max-width: 100%; gap: 6px;
  }
  .canvas-box {
    width: 100%; max-width: 100%; display: flex; justify-content: center;
    border-radius: 8px; overflow: hidden; border: 1px solid #d0d7de; background: #141414;
  }
  canvas {
    display: block; max-width: 100%; cursor: crosshair; outline: none;
    touch-action: none; -webkit-touch-callout: none;
  }
  .hint {
    width: 100%; font-size: 12px; color: #7a828e;
    line-height: 1.35; text-align: left;
  }
</style>
</head>
<body>
<div class="wrapper" id="wrapper">
  <div class="canvas-box" id="canvasBox">
    <canvas id="mainCanvas" tabindex="0"></canvas>
  </div>
  <div class="hint">Pritisni in povleci oglišče ali katerikoli rob – med držanjem se prikaže lupa.</div>
</div>

<script>
const wrapperEl = document.getElementById("wrapper");
const mainCanvas = document.getElementById("mainCanvas");
const ctx = mainCanvas.getContext("2d");

let img = new Image();
let currentB64 = "";
let currentResetVersion = -1;
let corners = [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]];
let activeIdx = 0;
let dragMode = null;
let draggingIdx = -1;
let dragEdgeT = 0.5;
let dragStartPos = [0, 0];
let dragStartCorners = null;
let isTouchDrag = false;
let keyLoupeTimer = null;
let showKeyLoupe = false;

const PAD_BASE = 14;
let padX = PAD_BASE;
let padY = PAD_BASE;
let imgW = 280;
let imgH = 200;
let displayW = 308;
let displayH = 228;

function sendMessage(type, data) {
  window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data), "*");
}

function updateHeight() {
  const h = Math.ceil(wrapperEl.getBoundingClientRect().height) + 8;
  sendMessage("streamlit:setFrameHeight", { height: Math.max(120, h) });
}

function clamp01(v) { return Math.max(0, Math.min(1, v)); }

function normToCanvas(nx, ny) {
  return [padX + nx * imgW, padY + ny * imgH];
}

function getAvailableWidth() {
  const vals = [
    document.documentElement ? document.documentElement.clientWidth : 0,
    window.innerWidth || 0,
    wrapperEl ? Math.floor(wrapperEl.getBoundingClientRect().width) : 0
  ].filter(v => v > 120);
  const w = vals.length ? Math.min.apply(null, vals) : 320;
  return Math.max(220, Math.min(580, w - 2));
}

function resizeCanvas() {
  if (!img.naturalWidth) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const availW = getAvailableWidth();
  const maxImgW = Math.max(160, availW - 2 * PAD_BASE);
  const maxImgH = Math.round(Math.min(540, Math.max(300, availW * 1.45)));
  const scale = Math.min(maxImgW / img.naturalWidth, maxImgH / img.naturalHeight, 1);

  imgW = Math.max(100, Math.round(img.naturalWidth * scale));
  imgH = Math.max(60, Math.round(img.naturalHeight * scale));

  displayW = availW;
  displayH = Math.max(imgH + 2 * PAD_BASE, 210);
  padX = Math.floor((displayW - imgW) / 2);
  padY = Math.floor((displayH - imgH) / 2);

  mainCanvas.style.width = displayW + "px";
  mainCanvas.style.height = displayH + "px";
  mainCanvas.width = Math.round(displayW * dpr);
  mainCanvas.height = Math.round(displayH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  draw();
  updateHeight();
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const len2 = vx * vx + vy * vy;
  let t = len2 > 0 ? ((px - x1) * vx + (py - y1) * vy) / len2 : 0.5;
  t = Math.max(0, Math.min(1, t));
  const cx = x1 + t * vx;
  const cy = y1 + t * vy;
  return { dist: Math.hypot(px - cx, py - cy), t: t };
}

function drawLoupe(fx, fy) {
  const [px, py] = normToCanvas(fx, fy);
  const R = Math.round(Math.min(62, Math.max(44, displayW * 0.175)));
  const offset = R + (isTouchDrag ? 36 : 16);

  let lx = px;
  let ly = py - offset;
  if (ly - R < 4) {
    ly = py + offset;
  }
  ly = Math.max(R + 4, Math.min(displayH - R - 4, ly));
  lx = Math.max(R + 4, Math.min(displayW - R - 4, lx));

  if (Math.hypot(lx - px, ly - py) < R + 10) {
    const shiftX = R + (isTouchDrag ? 34 : 16);
    if (px + shiftX + R <= displayW - 4) lx = px + shiftX;
    else if (px - shiftX - R >= 4) lx = px - shiftX;
  }

  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(px, py);
  ctx.lineTo(lx, ly);
  ctx.stroke();
  ctx.restore();

  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.60)";
  ctx.shadowBlur = 12;
  ctx.shadowOffsetY = 3;
  ctx.beginPath();
  ctx.arc(lx, ly, R, 0, Math.PI * 2);
  ctx.fillStyle = "#111";
  ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.arc(lx, ly, R, 0, Math.PI * 2);
  ctx.clip();

  ctx.fillStyle = "#111";
  ctx.fillRect(lx - R, ly - R, 2 * R, 2 * R);

  const zoomFactor = 4.5;
  const srcW = (2 * R / zoomFactor) * (img.naturalWidth / imgW);
  const srcH = (2 * R / zoomFactor) * (img.naturalHeight / imgH);
  const srcX = fx * img.naturalWidth - srcW / 2;
  const srcY = fy * img.naturalHeight - srcH / 2;

  ctx.drawImage(img, srcX, srcY, srcW, srcH, lx - R, ly - R, 2 * R, 2 * R);

  ctx.strokeStyle = "#00e676";
  ctx.lineWidth = 2;
  ctx.beginPath();
  corners.forEach((pt, i) => {
    const ux = lx + (pt[0] - fx) * imgW * zoomFactor;
    const uy = ly + (pt[1] - fy) * imgH * zoomFactor;
    if (i === 0) ctx.moveTo(ux, uy);
    else ctx.lineTo(ux, uy);
  });
  ctx.closePath();
  ctx.stroke();

  ctx.strokeStyle = "#ff1744";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(lx - 13, ly);
  ctx.lineTo(lx + 13, ly);
  ctx.moveTo(lx, ly - 13);
  ctx.lineTo(lx, ly + 13);
  ctx.stroke();

  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.arc(lx, ly, R, 0, Math.PI * 2);
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#00e676";
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(lx, ly, R - 2, 0, Math.PI * 2);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.stroke();
  ctx.restore();
}

function draw() {
  if (!img.naturalWidth) return;
  ctx.clearRect(0, 0, displayW, displayH);
  ctx.fillStyle = "#141414";
  ctx.fillRect(0, 0, displayW, displayH);
  ctx.drawImage(img, padX, padY, imgW, imgH);

  ctx.save();
  ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
  ctx.beginPath();
  ctx.rect(padX, padY, imgW, imgH);
  const [x0, y0] = normToCanvas(corners[0][0], corners[0][1]);
  ctx.moveTo(x0, y0);
  for (let i = 1; i < 4; i++) {
    const [xi, yi] = normToCanvas(corners[i][0], corners[i][1]);
    ctx.lineTo(xi, yi);
  }
  ctx.closePath();
  ctx.fill("evenodd");
  ctx.restore();

  ctx.strokeStyle = "#00e676";
  ctx.lineWidth = 2;
  ctx.beginPath();
  corners.forEach((pt, i) => {
    const [x, y] = normToCanvas(pt[0], pt[1]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.stroke();

  for (let i = 0; i < 4; i++) {
    const p1 = corners[i];
    const p2 = corners[(i + 1) % 4];
    const [mx, my] = normToCanvas(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]));
    ctx.beginPath();
    ctx.rect(mx - 5, my - 5, 10, 10);
    ctx.fillStyle = (dragMode === "edge" && draggingIdx === i) ? "#ffab00" : "#ffffff";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#00c853";
    ctx.stroke();
  }

  corners.forEach((pt, i) => {
    const [x, y] = normToCanvas(pt[0], pt[1]);
    const r = (i === activeIdx) ? 8.5 : 7;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = (i === activeIdx) ? "#ff1744" : "#00e676";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  });

  if (draggingIdx >= 0) {
    if (dragMode === "corner") {
      drawLoupe(corners[draggingIdx][0], corners[draggingIdx][1]);
    } else if (dragMode === "edge") {
      const p1 = corners[draggingIdx];
      const p2 = corners[(draggingIdx + 1) % 4];
      const fx = p1[0] + dragEdgeT * (p2[0] - p1[0]);
      const fy = p1[1] + dragEdgeT * (p2[1] - p1[1]);
      drawLoupe(fx, fy);
    }
  } else if (showKeyLoupe && activeIdx >= 0) {
    drawLoupe(corners[activeIdx][0], corners[activeIdx][1]);
  }
}

function getEventCanvasPos(e) {
  const rect = mainCanvas.getBoundingClientRect();
  const src = (e.touches && e.touches.length) ? e.touches[0] : e;
  return [
    (src.clientX - rect.left) * (displayW / Math.max(1, rect.width)),
    (src.clientY - rect.top) * (displayH / Math.max(1, rect.height))
  ];
}

function canvasToNorm(cx, cy) {
  return [
    clamp01((cx - padX) / Math.max(1, imgW)),
    clamp01((cy - padY) / Math.max(1, imgH))
  ];
}

function onDown(e) {
  isTouchDrag = Boolean(e.touches && e.touches.length);
  const [cx, cy] = getEventCanvasPos(e);
  const [nx, ny] = canvasToNorm(cx, cy);
  mainCanvas.focus();

  const hitCorner = isTouchDrag ? 36 : 24;
  const hitEdge = isTouchDrag ? 26 : 16;

  let bestDist = 9999;
  let bestIdx = -1;
  corners.forEach((pt, i) => {
    const [px, py] = normToCanvas(pt[0], pt[1]);
    const d = Math.hypot(px - cx, py - cy);
    if (d < bestDist) { bestDist = d; bestIdx = i; }
  });
  if (bestDist < hitCorner) {
    activeIdx = bestIdx;
    dragMode = "corner";
    draggingIdx = bestIdx;
    e.preventDefault();
    draw();
    return;
  }

  let bestEdgeDist = 9999;
  let bestEdgeIdx = -1;
  let bestEdgeT = 0.5;
  for (let i = 0; i < 4; i++) {
    const [x1, y1] = normToCanvas(corners[i][0], corners[i][1]);
    const [x2, y2] = normToCanvas(corners[(i + 1) % 4][0], corners[(i + 1) % 4][1]);
    const seg = distToSegment(cx, cy, x1, y1, x2, y2);
    if (seg.dist < bestEdgeDist) {
      bestEdgeDist = seg.dist;
      bestEdgeIdx = i;
      bestEdgeT = seg.t;
    }
  }
  if (bestEdgeDist < hitEdge) {
    dragMode = "edge";
    draggingIdx = bestEdgeIdx;
    dragEdgeT = bestEdgeT;
    dragStartPos = [nx, ny];
    dragStartCorners = corners.map(pt => [pt[0], pt[1]]);
    activeIdx = bestEdgeIdx;
    e.preventDefault();
    draw();
  }
}

function onMove(e) {
  if (draggingIdx < 0) return;
  e.preventDefault();
  const [cx, cy] = getEventCanvasPos(e);
  const [nx, ny] = canvasToNorm(cx, cy);
  if (dragMode === "corner") {
    corners[draggingIdx] = [nx, ny];
  } else if (dragMode === "edge" && dragStartCorners) {
    const dx = nx - dragStartPos[0];
    const dy = ny - dragStartPos[1];
    const i1 = draggingIdx;
    const i2 = (draggingIdx + 1) % 4;
    corners[i1] = [clamp01(dragStartCorners[i1][0] + dx), clamp01(dragStartCorners[i1][1] + dy)];
    corners[i2] = [clamp01(dragStartCorners[i2][0] + dx), clamp01(dragStartCorners[i2][1] + dy)];
  }
  draw();
}

function onUp() {
  if (draggingIdx >= 0) {
    draggingIdx = -1;
    dragMode = null;
    dragStartCorners = null;
    draw();
    sendMessage("streamlit:setComponentValue", { value: corners });
  }
}

mainCanvas.addEventListener("keydown", (e) => {
  if (activeIdx < 0) return;
  const stepPx = e.shiftKey ? 5.0 : 1.0;
  const dx = stepPx / Math.max(1, img.naturalWidth);
  const dy = stepPx / Math.max(1, img.naturalHeight);
  let moved = true;
  if (e.key === "ArrowLeft") corners[activeIdx][0] = clamp01(corners[activeIdx][0] - dx);
  else if (e.key === "ArrowRight") corners[activeIdx][0] = clamp01(corners[activeIdx][0] + dx);
  else if (e.key === "ArrowUp") corners[activeIdx][1] = clamp01(corners[activeIdx][1] - dy);
  else if (e.key === "ArrowDown") corners[activeIdx][1] = clamp01(corners[activeIdx][1] + dy);
  else moved = false;

  if (moved) {
    e.preventDefault();
    isTouchDrag = false;
    showKeyLoupe = true;
    if (keyLoupeTimer) clearTimeout(keyLoupeTimer);
    keyLoupeTimer = setTimeout(() => { showKeyLoupe = false; draw(); }, 1000);
    draw();
    sendMessage("streamlit:setComponentValue", { value: corners });
  }
});

mainCanvas.addEventListener("mousedown", onDown);
window.addEventListener("mousemove", onMove);
window.addEventListener("mouseup", onUp);
mainCanvas.addEventListener("touchstart", onDown, { passive: false });
window.addEventListener("touchmove", onMove, { passive: false });
window.addEventListener("touchend", onUp);
window.addEventListener("touchcancel", onUp);
window.addEventListener("resize", resizeCanvas);

if (typeof ResizeObserver !== "undefined") {
  const ro = new ResizeObserver(() => resizeCanvas());
  ro.observe(wrapperEl);
}

window.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "streamlit:render") return;
  const args = event.data.args;
  const needImageReload = args.image_b64 !== currentB64;
  const needCornerReset = (args.reset_version !== undefined && args.reset_version !== currentResetVersion);

  if (needCornerReset && args.initial_corners) {
    currentResetVersion = args.reset_version;
    corners = args.initial_corners.map(pt => [pt[0], pt[1]]);
    if (!needImageReload) draw();
  }

  if (needImageReload) {
    currentB64 = args.image_b64;
    if (args.reset_version !== undefined) currentResetVersion = args.reset_version;
    if (args.initial_corners) corners = args.initial_corners.map(pt => [pt[0], pt[1]]);
    img.onload = () => {
      resizeCanvas();
      setTimeout(resizeCanvas, 150);
    };
    img.src = "data:image/jpeg;base64," + currentB64;
  } else {
    resizeCanvas();
  }
});

sendMessage("streamlit:componentReady", { apiVersion: 1 });
</script>
</body>
</html>
"""


@st.cache_resource(show_spinner=False)
def _imenik_komponente(ime, vsebina):
    mapa = tempfile.TemporaryDirectory(prefix="wsp_" + ime + "_")
    (Path(mapa.name) / "index.html").write_text(vsebina, encoding="utf-8")
    return mapa


@st.cache_resource(show_spinner=False)
def _pridobi_komponento_izreza():
    mapa = _imenik_komponente("izrez", HTML_KODA_IZREZA)
    return components.declare_component("stirikotnik_izrez_v2", path=mapa.name)


def uredi_oglisca(tocke_pravokotnika):
    """Uredi 4 oglišča: zgoraj levo, zgoraj desno, spodaj desno, spodaj levo."""
    pts = np.array(tocke_pravokotnika, dtype=np.float32).reshape(4, 2)
    vsota = pts.sum(axis=1)
    razlika = np.diff(pts, axis=1)

    idx = [
        int(np.argmin(vsota)),
        int(np.argmin(razlika)),
        int(np.argmax(vsota)),
        int(np.argmax(razlika)),
    ]
    if len(set(idx)) == 4:
        return pts[idx].astype(np.float32)

    center = np.mean(pts, axis=0)
    koti = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    urejene = pts[np.argsort(koti)]
    zacetni_idx = int(np.argmin(urejene[:, 0] + urejene[:, 1]))
    return np.roll(urejene, -zacetni_idx, axis=0).astype(np.float32)


def _je_sken(rgb):
    """Svetel ali siv rob skena. Na barvitem ozadju zahtevamo strožje dokaze za papir."""
    h, w = rgb.shape[:2]
    r = max(1, round(0.035 * min(w, h)))
    rob = np.concatenate([a.reshape(-1, 3) for a in (rgb[:r], rgb[-r:], rgb[:, :r], rgb[:, -r:])])
    return np.mean((np.ptp(rob, axis=1) < 26) & (rob.max(axis=1) > 76)) > 0.58


def _ozek_rob_skena(rgb, vzorec):
    """Pri ozkem robu lahko že prvi korak vzorčenja preskoči vso sivo podlago."""
    # Preverimo dejanski zunanji vrstici in stolpca pred pomanjšanjem.
    strani = (rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])
    svetle = [np.mean((np.ptp(a, axis=1) < 26) & (a.max(axis=1) > 76)) for a in strani]
    if max(svetle) < 0.55:
        return False
    # Sam svetel rob na fotografiji še ni dokaz za tesno kadriran papir.
    rumena, modra = _barve(vzorec, True)
    return cv2.countNonZero(rumena | modra) >= 0.63 * rumena.size


def _barve(rgb, foto):
    """Rumeni papir, vijolično-modri odtisi in posebej še temna modra na robu."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    a, b = lab[:, :, 1], lab[:, :, 2]
    r, g, modra = cv2.split(rgb)
    if foto:
        # Hrast, koža in dlan imajo pogosto velik presežek rdeče nad zeleno.
        rumena = cv2.inRange(hsv, (19, 52, 48), (46, 255, 255))
        # Izloči tudi zeleno travo. Za potrditev modre uporabimo dovolj
        # nasičen odtenek, da hladne sence na koži ne postanejo papir.
        rumena[
            (a > 134)
            | (b < 142)
            | (cv2.subtract(g, modra) < 25)
            | (cv2.subtract(g, r) > 13)
            | (r < 82)
            | (hsv[:, :, 0] > 34)
        ] = 0
    else:
        rumena = cv2.inRange(hsv, (9, 29, 33), (49, 255, 255))
        rumena[b < 135] = 0
    odtisi = cv2.inRange(hsv, (86, 28, 12), (164, 255, 255))
    odtisi[(b > 125) & (cv2.subtract(modra, g) < 10)] = 0
    temni = (
        (modra > g)
        & (cv2.subtract(modra, r) >= 5)
        & (modra < 108)
        & (cv2.subtract(modra, g) >= 4)
        & (b <= 125)
    )
    odtisi[temni] = 255
    if foto:
        odtisi[
            (modra < 58)
            | (cv2.subtract(modra, g) < 24)
            | (cv2.subtract(modra, r) < 9)
            | (hsv[:, :, 1] < 50)
        ] = 0
    return rumena, odtisi


def _sledi_odtisov(odtisi):
    """Združi modre skupine za iskanje papirja, brez širjenja dejanskih odtisov."""
    # Upoštevamo tudi manj gosto poškropljene konce istega lističa.
    k = max(7, min(125, round(min(odtisi.shape) * 0.034) | 1))
    gostota = cv2.blur(odtisi, (k, k))
    podpora = cv2.compare(gostota, 21, cv2.CMP_GT)
    podpora = cv2.morphologyEx(podpora, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    rezultat = np.zeros_like(odtisi)
    for skupina in _zunanje_konture(podpora):
        x, y, w, h = cv2.boundingRect(skupina)
        if w * h < 0.002 * odtisi.size or min(w, h) < 7:
            continue
        okno = np.zeros((h, w), np.uint8)
        cv2.drawContours(okno, [skupina], -1, 255, -1, offset=(-x, -y))
        okno &= odtisi[y : y + h, x : x + w]
        # Ne privežemo ovoja na osamljene piksle barvnega šuma.
        okno = cv2.morphologyEx(okno, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        deli = _zunanje_konture(okno)
        if deli and cv2.countNonZero(okno) > 0.16 * w * h:
            ovoj = cv2.convexHull(np.concatenate(deli)) + np.int32([x, y])
            cv2.fillConvexPoly(rezultat, ovoj, 255)
    return rezultat


def _zelo_temen_odtis(r, g, b):
    # Pri skoraj črnem jedru je tudi razlika enega ali dveh nivojev
    # lahko edini preostanek modrine. Uporablja se samo znotraj ovoja.
    return (b <= 42) & (b >= r) & (b >= g)


def _odstrani_senco_po_konturi(rgb, glavni_obris):
    """Obnovi obod papirja iz podpornih točk, brez enakomernega odreza robov.

    Ovoj premosti zareze ob temnih odtisih in ohrani poševno rezane stranice.
    Na obodu zavrnemo le s podlago povezana nevtralna področja. Modra,
    vijolična in zatemnjena rumena znotraj ovoja ostanejo del papirja.
    """
    ovoj = cv2.convexHull(glavni_obris)
    polna = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(polna, ovoj, 255)
    if min(cv2.minAreaRect(ovoj)[1]) < 12:
        return polna
    # Senca pod papirjem je običajno nevtralna. Lokalnih temnih zaplat
    # znotraj lističa ne odstranjujemo niti pri zelo majhni nasičenosti.
    r, g, b = cv2.split(rgb)
    vrh = cv2.max(cv2.max(r, g), b)
    razpon = cv2.subtract(vrh, cv2.min(cv2.min(r, g), b))
    modro = ((cv2.subtract(b, g) >= 4) & (b >= r)) | (cv2.subtract(b, r) >= 11)
    rumeno = (cv2.subtract(g, b) >= 8) & (cv2.subtract(r, b) >= 8)
    nevtralno = (razpon < 21) & ~modro & ~rumeno & ~_zelo_temen_odtis(r, g, b)
    # Ohranimo tudi majhne črne dele odtisa. Za senco mora obstajati pas ozadja.
    nevtralno = cv2.morphologyEx(nevtralno.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    zunaj = cv2.copyMakeBorder(
        ((polna == 0) | (nevtralno > 0)).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1
    )
    cv2.floodFill(zunaj, None, (0, 0), 2)
    cista = polna.copy()
    cista[zunaj[1:-1, 1:-1] == 2] = 0
    # Omejitev vdorov v papir. Zapiranje s pravokotnim jedrom je hitro tudi pri 1200 DPI.
    kratka = min(cv2.minAreaRect(ovoj)[1])
    k = max(3, min(101, round(0.095 * kratka) | 1))
    gladka = cv2.morphologyEx(
        cista, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    # Na zunanjem robu slike ne sme priti do umetne erozije.
    cista = cv2.bitwise_or(cista, cv2.bitwise_and(gladka, polna))
    konture = _zunanje_konture(cista)
    if not konture:
        raise ValueError("Omejite papir z ročnim izrezom.")
    rob = max(konture, key=cv2.contourArea)
    cista.fill(0)
    cv2.drawContours(cista, [rob], -1, 255, -1)
    return cista


def _pomanjsaj(slika, meja):
    h, w = slika.shape[:2]
    faktor = min(1.0, meja / max(w, h))
    if faktor == 1:
        return slika
    return cv2.resize(
        slika, (max(1, round(w * faktor)), max(1, round(h * faktor))), interpolation=cv2.INTER_AREA
    )


def _zunanje_konture(m):
    return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def _velikost(pts):
    robovi = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    return (int(round(max(robovi[0], robovi[2]))) + 1, int(round(max(robovi[1], robovi[3]))) + 1)


def _norm(pts, w, h):
    return np.clip(pts / np.float32([w - 1, h - 1]), 0, 1).tolist()


def _razvrsti_po_vrsticah(najdbe):
    """Združimo prekrivajoče se višinske pasove, upoštevamo različno velike izreze."""
    vrstice = []
    for najdba in sorted(najdbe, key=lambda a: a["okvir"][1]):
        _, y, _, h = najdba["okvir"]
        kandidati = []
        for vrstica in vrstice:
            _, y0, _, h0 = vrstica[0]["okvir"]
            presek = min(y + h, y0 + h0) - max(y, y0)
            if presek >= 0.50 * min(h0, h):
                kandidati.append((abs(y + h / 2 - y0 - h0 / 2), vrstica))
        if kandidati:
            min(kandidati, key=lambda a: a[0])[1].append(najdba)
        else:
            vrstice.append([najdba])
    return [n for vrstica in vrstice for n in sorted(vrstica, key=lambda a: a["okvir"][0])]


def _kandidati(maska, metoda, w, h):
    mh, mw = maska.shape
    # Odpiranje odstrani ozke povezave. Zapiranje čez presledke bi združilo soseda.
    odprta = cv2.morphologyEx(maska, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    najmanjsa = max(80, mw * mh * 0.00012)
    najdbe = []
    for kontura in _zunanje_konture(odprta):
        povrsina = cv2.contourArea(kontura)
        if povrsina < najmanjsa:
            continue
        prav = cv2.minAreaRect(kontura)
        a, b = sorted(prav[1])
        if a < 6 or b > 16 * a or povrsina < 0.62 * a * b:
            continue
        if metoda == "wsp" and povrsina < 0.82 * a * b:
            # Zavrni predvsem zaobljene barvne madeže zunaj papirja.
            aproks = cv2.approxPolyDP(kontura, 0.025 * cv2.arcLength(kontura, True), True)
            if len(aproks) != 4 and b < 1.4 * a:
                continue
        kontura = cv2.approxPolyDP(kontura, 0.65, True).reshape(-1, 2)
        tocke = (kontura.astype(np.float32) + 0.5) * np.float32([w / mw, h / mh]) - 0.5
        pts = uredi_oglisca(cv2.boxPoints(cv2.minAreaRect(tocke)))
        najdbe.append(
            dict(
                metoda=metoda,
                oglisca=_norm(pts, w, h),
                kontura=np.rint(tocke).astype(np.int32),
                obris=_norm(cv2.convexHull(tocke).reshape(-1, 2), w, h),
                okvir=cv2.boundingRect(tocke),
                velikost=_velikost(pts),
                povrsina=povrsina,
            )
        )
    if najdbe:
        meja = max(n["povrsina"] for n in najdbe) * 0.015
        najdbe = [n for n in najdbe if n["povrsina"] >= meja]
    return _razvrsti_po_vrsticah(najdbe)


def _oceni_najdbo(n, rumena, modra, w, h, foto, cist_papir=False):
    """Preveri barvno podporo znotraj in tik ob obrisu. Pravokotnost sama ni dovolj."""
    mh, mw = rumena.shape
    tocke = np.rint((n["kontura"] + 0.5) * [mw / w, mh / h] - 0.5).astype(np.int32)
    x, y, dx, dy = cv2.boundingRect(tocke)
    a, b = sorted(cv2.minAreaRect(tocke)[1])
    if a < 4:
        return 0.0
    zasedba = n["povrsina"] / (mw * mh)
    polnost = min(1.0, n["povrsina"] / max(1.0, a * b))
    dotiki = int(x <= 1) + int(y <= 1) + int(x + dx >= mw - 1) + int(y + dy >= mh - 1)
    rob = max(4, round(a * 0.07))
    x0, y0 = max(0, x - rob), max(0, y - rob)
    okno = np.s_[y0 : min(mh, y + dy + rob), x0 : min(mw, x + dx + rob)]
    rr, mm = rumena[okno], modra[okno]
    m = np.zeros(rr.shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(tocke - np.int32([x0, y0])), 255)
    velikost = max(1, cv2.countNonZero(m))
    delez_r = cv2.countNonZero(cv2.bitwise_and(rr, m)) / velikost
    delez_m = cv2.countNonZero(cv2.bitwise_and(mm, m)) / velikost
    delez = delez_r + delez_m
    # Izjema za že obrezan izvirnik, če papir res sega do robov.
    zapolnjen = (
        zasedba > 0.93
        and delez > 0.68
        and (delez_m > 0.015 or (delez_r > 0.95 and (cist_papir or je_standardni(b, a))))
    )
    if zapolnjen and foto and delez_m > 0.015:
        # Na obarvani mizi lahko barvna maska doseže vse štiri vogale,
        # modra pa se pojavlja le na majhnem predmetu v sredini.
        obroba = max(2, min(mh, mw) // 10)
        robne_lise = sum(
            cv2.countNonZero(izsek)
            for izsek in (modra[:obroba], modra[-obroba:], modra[:, :obroba], modra[:, -obroba:])
        )
        if robne_lise < 0.025 * cv2.countNonZero(modra) and not je_standardni(b, a):
            zapolnjen = False
    # Pri tesnem skenu je lahko na vsaki strani viden samo piksel podlage.
    # Ne zahtevamo standardnega razmerja, saj je papir lahko odrezan.
    tesen_sken = not foto and zasedba >= 0.60 and polnost >= 0.76 and delez >= 0.65
    if (dotiki >= 3 or zasedba > 0.83) and not (zapolnjen or tesen_sken):
        return 0.0
    preveri_ozadje = foto and not zapolnjen
    if preveri_ozadje or (delez_m > delez_r and zasedba < 0.60):
        pas = cv2.subtract(cv2.dilate(m, np.ones((2 * rob + 1, 2 * rob + 1), np.uint8)), m)
        velikost_pasu = max(1, cv2.countNonZero(pas))
        # Modra lisa, ki jo obdaja rumeni papir, je odtis. To preverimo
        # tudi pri predlogih modela in pri obrisih modrih skupin.
        if delez_m > delez_r and cv2.countNonZero(rr & pas) > 0.55 * velikost_pasu:
            return 0.0
    if (
        not foto
        and not (zapolnjen or tesen_sken)
        and zasedba > 0.28
        and delez_m < 0.01
        and polnost < 0.85
    ):
        return 0.0
    if preveri_ozadje:
        if zasedba < 0.0015 or polnost < 0.65 or b / a > 8.5:
            return 0.0
        if delez < 0.18 or (delez_r < 0.018 and delez_m < 0.34):
            return 0.0
        if delez_m < 0.01 and (delez_r < 0.60 or polnost < 0.83 or b / a < 1.24):
            return 0.0
        zunanji = cv2.countNonZero((rr | mm) & pas) / velikost_pasu
        if delez - zunanji < 0.13 and delez_m < 0.18:
            return 0.0
    if not foto and delez < 0.18:
        return 0.0
    if not foto and delez_r < 0.012 and delez_m < 0.35:
        return 0.0
    return (
        0.43 * min(1.0, delez / 0.75)
        + 0.32 * polnost
        + 0.15 * min(1.0, delez_m / 0.06)
        + 0.10 * min(1.0, zasedba / 0.04)
    )


def _izlocanje_prekrivanj(najdbe):
    izbrane = []
    for n in sorted(najdbe, key=lambda a: a["ocena"], reverse=True):
        ovoj = cv2.convexHull(n["kontura"])
        velikost = cv2.contourArea(ovoj)
        for druga in izbrane:
            drugi = cv2.convexHull(druga["kontura"])
            presek, _ = cv2.intersectConvexConvex(ovoj, drugi)
            if presek > 0.55 * min(velikost, cv2.contourArea(drugi)):
                break
        else:
            izbrane.append(n)
    return _razvrsti_po_vrsticah(izbrane)


def _maska_modela(mala):
    seja, napaka = _pridobi_rembg_sejo()
    if seja is None:
        return None, napaka or "Model ni na voljo."
    try:
        from rembg import remove

        predogled = _pomanjsaj(mala, 1024)
        alpha = np.asarray(remove(Image.fromarray(predogled), session=seja, only_mask=True))
        alpha = cv2.resize(alpha, (mala.shape[1], mala.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.compare(alpha, 128, cv2.CMP_GT), None
    except Exception as exc:
        return None, str(exc)


def _temni_listici(mala, w, h, rumena):
    """Rezervna pot za podosvetljen moder listič, tudi ob toplem barvnem odklonu."""
    r, g, b = cv2.split(mala)
    modrikasto = (b >= 18) & (b >= r) & (cv2.subtract(b, g) >= np.maximum(7, b // 5))
    if np.mean(modrikasto) < 0.001:
        return []
    kratka = min(mala.shape[:2])
    k = max(3, round(kratka * 0.015) | 1)
    sivine = cv2.blur(cv2.cvtColor(mala, cv2.COLOR_RGB2GRAY), (k, k))
    gostota = cv2.blur(modrikasto.astype(np.float32), (3 * k, 3 * k))
    # Podpora v okolici odstrani temne robove fotografije in nepovezane sence.
    blizu = cv2.dilate((gostota > 0.12).astype(np.uint8), np.ones((7 * k, 7 * k), np.uint8))
    najdbe = []
    mh, mw = sivine.shape
    jedro = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    for prag in (60, 85, 112):
        maska = cv2.morphologyEx(
            ((sivine < prag) & (blizu != 0)).astype(np.uint8) * 255, cv2.MORPH_CLOSE, jedro
        )
        maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, jedro)
        for n in _kandidati(maska, "temna", w, h):
            if not 0.005 < n["povrsina"] / (mh * mw) < 0.82:
                continue
            kont = np.rint((n["kontura"] + 0.5) * [mw / w, mh / h] - 0.5).astype(np.int32)
            a, b = sorted(cv2.minAreaRect(kont)[1])
            polnost = n["povrsina"] / max(1, a * b)
            if polnost < 0.77 or not 1.15 * a < b < 7 * a:
                continue
            notranja = np.zeros_like(sivine)
            cv2.fillConvexPoly(notranja, cv2.convexHull(kont), 255)
            pas = cv2.subtract(cv2.dilate(notranja, jedro), notranja)
            if cv2.countNonZero(rumena & pas) > 0.55 * cv2.countNonZero(pas):
                continue  # Tudi zadnja rezervna pot mora zavrniti lise na rumenem papirju.
            kontrast = cv2.mean(sivine, mask=pas)[0] - cv2.mean(sivine, mask=notranja)[0]
            podpora = cv2.mean(gostota, mask=notranja)[0] - cv2.mean(gostota, mask=pas)[0]
            if kontrast >= 13 and podpora > 0.12:
                n.update(
                    foto=True,
                    ocena=0.33
                    + 0.18 * min(1, polnost)
                    + 0.13 * min(1, podpora / 0.4)
                    + 0.1 * min(1, kontrast / 40),
                )
                najdbe.append(n)
    return najdbe


def poisci_listice(slika_rgb, diagnostika=None):
    """Odloči o izrezu na pregledni kopiji. Tudi pri najdbi preveri njeno zanesljivost."""
    h, w = slika_rgb.shape[:2]
    # Vzorčenje roba v nizki ločljivosti ne prebere celotnega velikega skena.
    korak = max(1, max(h, w) // 520)
    vzorec_roba = slika_rgb[::korak, ::korak]
    foto = not (_je_sken(vzorec_roba) or _ozek_rob_skena(slika_rgb, vzorec_roba))
    mala = _pomanjsaj(slika_rgb, 1650 if foto else 2600)
    rumena, modra = _barve(mala, foto)
    osnovna = cv2.bitwise_or(rumena, modra)
    # Že obrezan, izrazito rumen listič je lahko tudi krajši od 26 mm.
    vzorec = mala[::8, ::8]
    r, g, b = cv2.split(vzorec)
    cist_papir = np.mean((cv2.subtract(g, b) >= 75) & (cv2.subtract(r, g) < 38) & (g >= 145)) > 0.90
    predlogi = []

    def preveri(maska, metoda):
        for n in _kandidati(maska, metoda, w, h):
            n["foto"] = foto
            n["ocena"] = _oceni_najdbo(n, rumena, modra, w, h, foto, cist_papir)
            if metoda == "modra" and n["ocena"] > 0:
                # Pri redkih ali lokalno zgoščenih odtisih imajo prednost vidni
                # robovi papirja pred manjšim obrisom samih modrih lis.
                znotraj = False
                ovoj = cv2.convexHull(n["kontura"])
                for drugi in predlogi:
                    if (
                        drugi["metoda"] == "wsp"
                        and drugi["ocena"] > 0.82
                        and drugi["povrsina"] > 1.06 * n["povrsina"]
                    ):
                        presek, _ = cv2.intersectConvexConvex(ovoj, cv2.convexHull(drugi["kontura"]))
                        if presek > 0.8 * cv2.contourArea(ovoj):
                            znotraj = True
                            break
                if znotraj:
                    continue
                n["ocena"] += 0.025
            if n["ocena"] > 0:
                predlogi.append(n)

    if not foto:
        preveri(osnovna, "wsp")
        if not predlogi:
            foto = True
            rumena, modra = _barve(mala, True)
            osnovna = cv2.bitwise_or(rumena, modra)

    # Za fotografijo ima prednost predmet, ki ga izolira U²-Net.
    # Na skenih je iskanje več ločenih lističev še vedno neodvisno od mreže.
    ze_izrezan = foto and cist_papir and cv2.countNonZero(osnovna) > 0.97 * osnovna.size
    uporabi_model = foto and not ze_izrezan
    napaka = None
    if uporabi_model:
        maska, napaka = _maska_modela(mala)
        if maska is not None:
            preveri(maska, "rembg")
            if not predlogi:
                preveri(cv2.bitwise_and(maska, osnovna), "rembg")
    if foto and (not predlogi or max(n["ocena"] for n in predlogi) < 0.76):
        # Rezervna pot tudi brez omrežja ali če je model zajel celo dlan.
        preveri(osnovna, "wsp")
        if cv2.countNonZero(modra) > 0.001 * modra.size:
            preveri(_sledi_odtisov(modra), "modra")
        if not predlogi or max(n["ocena"] for n in predlogi) < 0.78:
            k = max(5, round(min(mala.shape[:2]) * 0.009) | 1)
            preveri(cv2.morphologyEx(osnovna, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), "wsp")
    if foto and not predlogi:
        predlogi.extend(_temni_listici(mala, w, h, rumena))
    if diagnostika is not None:
        diagnostika.update(foto=foto, model=uporabi_model, napaka_modela=bool(napaka))
    najdbe = _izlocanje_prekrivanj(predlogi)
    if foto and najdbe:
        # Majhnih barvnih predmetov na mizi ne sprejmemo kot dodatne lističe.
        vodilna = max(najdbe, key=lambda n: n["ocena"] * math.sqrt(n["povrsina"]))
        najdbe = [
            n
            for n in najdbe
            if n is vodilna or (n["povrsina"] >= 0.14 * vodilna["povrsina"] and n["ocena"] > 0.79)
        ]
    if najdbe:
        if napaka:
            return najdbe, "U²-Net ni na voljo. Uporabljen je barvni izrez. Preverite robove lističa."
        return najdbe, (
            "Preverite obris. Zaznava papirja je negotova."
            if foto and min(n["ocena"] for n in najdbe) < 0.76
            else None
        )
    opozorilo = "Lističa ni bilo mogoče zanesljivo ločiti od podlage. Označite ga ročno."
    if napaka:
        opozorilo += " Dodatna zaznava U²-Net ni na voljo."
    return [], opozorilo


def _podpora_papirja(rgb, groba, veljavno, kratka):
    """Ocenimo barve posameznega lističa in njegove okolice iz istega posnetka."""
    k = max(3, round(kratka * 0.16) | 1)
    jedro = cv2.erode(groba, np.ones((k, k), np.uint8)) > 0
    rob = max(3, round(kratka * 0.05) | 1)
    zunaj = (cv2.dilate(groba, np.ones((rob, rob), np.uint8)) == 0) & veljavno
    if np.count_nonzero(zunaj) < 0.01 * np.count_nonzero(jedro):
        zunaj = (groba == 0) & veljavno
    if not jedro.any() or not zunaj.any():
        return None
    # Barvna histograma LAB. Zgladimo le sosednje predale brez prenosa čez meje.
    luma, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    indeks = ((luma.astype(np.int32) // 16) * 32 + a // 8) * 32 + b // 8

    def verjetnost(izbor):
        hist = np.bincount(indeks[izbor], minlength=16 * 32 * 32).astype(np.float32).reshape(16, 32, 32)
        hist /= hist.sum()
        for os in range(3):
            pogled = np.moveaxis(hist, os, 0)
            sosed = pogled.copy()
            pogled[1:] += 0.38 * sosed[:-1]
            pogled[:-1] += 0.38 * sosed[1:]
        return hist.ravel()

    papir, ozadje = verjetnost(jedro), verjetnost(zunaj)
    prag = 0.00055
    podpora = ((papir - ozadje - prag) / (papir + ozadje + prag))[indeks]
    # Koža, les in bilke imajo lahko podobno svetlost kot moker papir.
    # Upoštevamo razmerje kanalov, razen če je takšna že notranjost.
    r, g, modra = cv2.split(rgb)
    topla = (cv2.subtract(r, g) > np.maximum(14, r // 6)) & (cv2.subtract(r, modra) > r // 8)
    zelena = (cv2.subtract(g, r) > 16) & (g > modra)
    if np.mean(topla[jedro]) < 0.015:
        podpora[topla] = -0.95
    if np.mean(zelena[jedro]) < 0.015:
        podpora[zelena] = -0.95
    rumena = (cv2.subtract(g, modra) > 40) & (g > 125)
    if np.mean(rumena[jedro]) > 0.55:
        mediana = np.median(g[jedro & rumena])
        podpora[(g < 0.74 * mediana) & (modra < g)] = -0.85
    # Moder ali počrnel odtis je lahko samo na robu in ga v učnem jedru ni.
    # Zaščitimo ga, kadar ista barva ni značilna za okolico.
    moder = (cv2.subtract(modra, g) >= 8) & (modra >= r)
    temen = (cv2.max(cv2.max(r, g), modra) < 70) & (cv2.absdiff(r, g) < 7) & (cv2.absdiff(g, modra) < 7)
    odtis = (moder | temen) & (ozadje[indeks] < 0.00055)
    np.maximum(podpora, 0.65, out=podpora, where=odtis)
    podpora += np.where(groba > 0, np.float32(0.06), np.float32(-0.06))
    podpora[~veljavno] = -1.0
    return podpora


def _pot_roba(podpora, pas, kratka):
    """Vzdolž ene stranice poiščemo zvezno mejo med podlago in papirjem."""
    globina = pas + round(0.26 * kratka)
    dolzina = podpora.shape[1]
    sirina = max(3, round(0.041 * kratka) | 1)
    pod = cv2.blur(podpora[:globina], (sirina, 1))
    # Strošek reza pade, kadar je nad njim ozadje, pod njim pa papir.
    cena = np.cumsum(pod, axis=0, dtype=np.float32)
    cena += (np.abs(np.arange(globina) + 1 - pas) * 0.035).astype(np.float32)[:, None]
    # Pri ogliščih manjkajočih vzorcev ne obravnavaj kot vdolbine.
    zanesljivo = pod[-max(3, round(0.07 * kratka)) :].mean(axis=0) > 0.05
    zanesljivo[:pas] = zanesljivo[-pas:] = False
    if np.count_nonzero(zanesljivo) < 0.25 * (dolzina - 2 * pas):
        return None
    cena[:, ~zanesljivo] = 0
    # Dinamično programiranje omeji naklon in kaznuje hitre zasuke roba.
    cena = np.ascontiguousarray(cena.T)
    smer = np.zeros(cena.shape, np.int8)
    for x in range(1, dolzina):
        prejsnja = cena[x - 1]
        levo = prejsnja[:-1] + 3.0
        desno = prejsnja[1:] + 3.0
        najboljsa = prejsnja.copy()
        smer[x, 1:][levo < najboljsa[1:]] = -1
        np.minimum(najboljsa[1:], levo, out=najboljsa[1:])
        smer[x, :-1][desno < najboljsa[:-1]] = 1
        np.minimum(najboljsa[:-1], desno, out=najboljsa[:-1])
        cena[x] += najboljsa
    y = int(np.argmin(cena[-1]))
    pot = np.empty(dolzina, np.float32)
    for x in range(dolzina - 1, -1, -1):
        pot[x] = y + 1
        y += int(smer[x, y])
    return np.rint(cv2.GaussianBlur(pot[None, :], (0, 1), max(0.9, kratka * 0.021))[0]).astype(np.int32)


def _obris_fotografije(rgb, groba, kontura):
    """Poravnava je samo za oceno roba. Meritev se opravi na izvirnih pikslih."""
    pts = _okvir_papirja(kontura, True)
    w, h = _velikost(pts)
    if min(w, h) < 22:
        return groba
    merilo = min(1.0, 1550 / max(w, h))
    w, h = round(w * merilo), round(h * merilo)
    kratka = min(w, h)
    pas = max(6, round(kratka * 0.16))
    velikost = (w + 2 * pas, h + 2 * pas)
    cilj = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]) + pas
    mat = cv2.getPerspectiveTransform(pts, cilj)
    poravnana = cv2.warpPerspective(rgb, mat, velikost)
    ocena = cv2.warpPerspective(groba, mat, velikost, flags=cv2.INTER_NEAREST, borderValue=127)
    veljavno = ocena != 127
    ocena[~veljavno] = 0
    podpora = _podpora_papirja(poravnana, ocena, veljavno, kratka)
    if podpora is None:
        return groba
    nova = veljavno.copy()
    for slika, izbor in (
        (podpora, nova),
        (podpora[::-1], nova[::-1]),
        (podpora.T, nova.T),
        (podpora.T[::-1], nova.T[::-1]),
    ):
        pot = _pot_roba(slika, pas, kratka)
        if pot is None:
            return groba
        izbor &= np.arange(izbor.shape[0])[:, None] >= pot[None, :]
    presek = np.count_nonzero(nova & (ocena > 0))
    if presek == 0 or presek < 0.64 * np.count_nonzero(nova | (ocena > 0)):
        return groba
    meja = max(_zunanje_konture(nova.astype(np.uint8)), key=cv2.contourArea)
    tocke = cv2.perspectiveTransform(meja.astype(np.float32), np.linalg.inv(mat))
    maska = np.zeros_like(groba)
    cv2.fillPoly(maska, [np.rint(tocke).astype(np.int32)], 255)
    return maska


def _ravni_rob(zacetek, meja, sled, temna, kratka):
    """Meja sence v koordinatah slike, tudi če začetna maska vzdolž nje niha."""
    # Uporabimo prehod iz res temnega pasu na papir. Pri stiku s skoraj
    # črnim odtisom je prehod lahko globlje v papirju. Takih meritev ne
    # uporabimo za določitev premice.
    x = np.arange(len(meja))
    y = zacetek + meja
    tocke = np.flatnonzero(sled & temna)
    najmanj = max(12, 0.16 * kratka, 0.28 * len(x))
    if tocke.size < najmanj:
        return None
    odmik = max(1.5, 0.004 * kratka)
    for _ in range(2):
        pts = np.column_stack((tocke, y[tocke])).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_WELSCH, 0, 0.01, 0.001).ravel()
        if abs(vx) < 0.55:
            return None
        premica = y0 + (x - x0) * (vy / vx)
        tocke = np.flatnonzero(sled & (np.abs(y - premica) <= odmik))
        if tocke.size < najmanj or np.ptp(tocke) < 0.60 * len(x):
            return None
    # Na dobro vidnem robu uporabimo dejanski prehod. Pri temnih lisah
    # upoštevamo sosednja prehoda, pri ogliščih pa naklon cele stranice.
    odmiki = (y - premica)[tocke]
    if np.percentile(np.abs(odmiki), 85) < 0.45:
        # Na ravnem robu celo en piksel globok skok lahko pripada odtisu.
        razlika = np.median(odmiki)
    else:
        razlika = np.interp(x, tocke, odmiki)
    rez = np.rint(premica + razlika).astype(int) - zacetek
    return np.minimum(meja, np.maximum(0, rez))


def _senca_ob_stranici(rgb, papir, cilj, kratka, svetlost, samo_ravni):
    """Sledi kratkim prečnim profilom od prvega veljavnega piksla proti papirju."""
    h, w = papir.shape
    globina = min(h - 1, max(6, min(96, round(0.038 * kratka))))
    zacetek = papir.argmax(axis=0)
    x = np.arange(w)
    d = np.arange(globina + 1)[:, None]
    y = np.minimum(h - 1, zacetek + d)
    r, g, b = rgb[y, x].astype(np.int16).transpose(2, 0, 1)
    # Senca pokrova je lahko črna, rjava ali rahlo hladno obarvana.
    # Odločna modrina ob robu je samostojen dokaz za odtis na papirju.
    modro = (b >= 32) & (b - np.maximum(r, g) >= np.maximum(18, b // 5))
    rg = np.minimum(r, g)
    rumeno = (rg >= 0.66 * svetlost) & (rg - b >= np.maximum(18, rg // 5))
    opora = (rumeno | modro) & (papir[y, x] > 0)
    meja = np.where(opora.any(axis=0), opora.argmax(axis=0), globina + 1)
    vrh = np.maximum(np.maximum(r, g), b)
    temno = (vrh < 0.57 * svetlost) & ~modro & (d < meja)
    sled = (meja <= globina) & np.any(temno, axis=0)
    crna = np.any(temno & (vrh < 0.38 * svetlost), axis=0)
    # Kratki odseki ne zadoščajo. Večje skoraj črne lise sežejo globlje
    # od pregledanega pasu in same ne morejo določiti meje sence.
    najmanj = max(15, round(0.23 * kratka))
    if np.count_nonzero(sled) < 0.45 * najmanj:
        return
    vrzel = max(5, round(0.085 * kratka) | 1)
    pasovi = cv2.morphologyEx(
        sled[None].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, vrzel), np.uint8)
    )[0]
    robovi = np.flatnonzero(np.diff(pasovi, prepend=0, append=0))
    for od, do in robovi.reshape(-1, 2):
        podpora = np.mean(sled[od:do])
        if do - od < najmanj or podpora < 0.28:
            continue
        # Zaključek sence v oglišču je lahko pomešan s svetlo podlago.
        podaljsek = max(2, round(0.012 * kratka))
        od, do = max(0, od - podaljsek), min(w, do + podaljsek)
        rez = _ravni_rob(zacetek[od:do], meja[od:do], sled[od:do], crna[od:do], kratka)
        if rez is None:
            if samo_ravni or podpora < 0.45:
                continue
            # Izloči posamezne globoke vdore v temen odtis. Upoštevaj tudi
            # mesta, kjer je bil rob že pravilen in se papir začne takoj.
            k = max(5, round(0.13 * kratka) | 1)
            debelina = meja[None, od:do].astype(np.uint8)
            vodilo = cv2.morphologyEx(
                cv2.medianBlur(debelina, 5), cv2.MORPH_OPEN, np.ones((1, k), np.uint8)
            )[0].astype(int)
            # Interpoliramo med izmerjenimi robovi papirja čez temne odtise.
            tocke = np.flatnonzero(sled[od:do] & (meja[od:do] <= np.maximum(2, vodilo))) + od
            if tocke.size < 0.24 * (do - od):
                continue
            polozaj = zacetek[tocke] + meja[tocke]
            ciljna = np.interp(x[od:do], tocke, polozaj)
            globine = np.rint(ciljna).astype(int) - zacetek[od:do]
            rez = np.minimum(meja[od:do], np.minimum(globine, vodilo + 2))
        izbrisi = (d < rez) & ~modro[:, od:do]
        i, j = np.nonzero(izbrisi)
        cilj[y[i, j + od], j + od] = 0


def _izloci_senco_skenerja(rgb, papir, cilj, samo_ravni=False):
    """Obravnava le dolge, ozke pasove na zunanjem robu dejanske maske."""
    kratka = min(papir.shape)
    if kratka < 32:
        return
    korak = max(1, max(papir.shape) // 400)
    vzorec = rgb[::korak, ::korak][papir[::korak, ::korak] > 0]
    if not vzorec.size:
        return
    svetlost = float(np.clip(np.percentile(vzorec[:, 1], 90), 110, 230))
    for obrni in range(4):
        _senca_ob_stranici(
            np.rot90(rgb, obrni),
            np.rot90(papir, obrni),
            np.rot90(cilj, obrni),
            kratka,
            svetlost,
            samo_ravni,
        )


def _lokalna_maska(rgb, kontura, najdba):
    """Poišče obris samo v bližini izbrane najdbe. Sosednji lističi ostanejo ločeni."""
    groba = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(groba, [kontura], 255)
    if najdba["foto"]:
        maska = _obris_fotografije(rgb, groba, kontura)
        # Zelo tesen sken s temno podlago lahko pride po poti fotografije.
        _izloci_senco_skenerja(rgb, maska, maska, samo_ravni=True)
        return maska
    rumena, modra = _barve(rgb, False)
    barva = cv2.bitwise_or(rumena, modra)
    odprta = cv2.morphologyEx(barva, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    velikost = cv2.countNonZero(groba)
    najboljse = 0.45
    izbrana = kontura
    for kont in _zunanje_konture(odprta):
        if not 0.48 * velikost <= cv2.contourArea(kont) <= 1.38 * velikost:
            continue
        kandidat = np.zeros_like(groba)
        cv2.drawContours(kandidat, [kont], -1, 255, -1)
        presek = cv2.countNonZero(cv2.bitwise_and(kandidat, groba))
        ujemanje = presek / max(1, velikost + cv2.countNonZero(kandidat) - presek)
        if ujemanje > najboljse:
            najboljse, izbrana = ujemanje, kont
    maska = _odstrani_senco_po_konturi(rgb, izbrana)
    # Na poševni stranici ostane med ovojem in papirjem do dva piksla
    # podlage. Zavrni samo tako podlago in zaščiti še skoraj črne modre lise.
    pas = cv2.subtract(maska, cv2.erode(maska, np.ones((5, 5), np.uint8)))
    r, g, b = cv2.split(rgb)
    modrikasto = (b >= g) & (b >= r) & ((b > r) | (b > g))
    podlaga = (cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)) < 22
    maska[
        (pas > 0) & (modra == 0) & (rumena == 0) & ~modrikasto & ~_zelo_temen_odtis(r, g, b) & podlaga
    ] = 0
    _izloci_senco_skenerja(rgb, maska, maska)
    return maska


def _okvir_papirja(glavna, foto):
    pts = uredi_oglisca(cv2.boxPoints(cv2.minAreaRect(glavna)))
    if foto:
        # Perspektivna poravnava fotografije. Poševni rez na skenu ostane v alfi.
        ovoj = cv2.convexHull(glavna)
        pribl = cv2.approxPolyDP(ovoj, 0.021 * cv2.arcLength(ovoj, True), True)
        if len(pribl) == 4 and cv2.contourArea(pribl) > 0.90 * cv2.contourArea(ovoj):
            oglisca = uredi_oglisca(pribl)
            stranice = np.linalg.norm(np.roll(oglisca, -1, axis=0) - oglisca, axis=1)
            if np.all(stranice > 0.68 * np.roll(stranice, 2)):
                # Poenostavljen štirikotnik je včrtan. Vsako stranico pomaknemo
                # do zunanje podporne točke, da poravnava ne odreže robnih lis.
                robovi = np.roll(oglisca, -1, axis=0) - oglisca
                normale = np.column_stack((robovi[:, 1], -robovi[:, 0])) / stranice[:, None]
                meje = np.max(ovoj.reshape(-1, 2) @ normale.T, axis=0)
                par = np.array([[3, 0], [0, 1], [1, 2], [2, 3]])
                sistem = normale[par]
                if np.all(np.abs(np.linalg.det(sistem)) > 0.45):
                    zunanja = np.linalg.solve(sistem, meje[par, None]).reshape(4, 2).astype(np.float32)
                    if cv2.contourArea(zunanja) < 1.10 * cv2.contourArea(ovoj):
                        pts = zunanja
    return pts


def izrezi_najdbo(slika_rgb, najdba):
    """Natančno omeji en listič. Pri velikih virih se pred analizo bere le njegova okolica."""
    h, w = slika_rgb.shape[:2]
    x, y, dx, dy = najdba["okvir"]
    rob = max(12, round((0.16 if najdba["foto"] else 0.08) * min(dx, dy)))
    x0, y0 = max(x - rob, 0), max(y - rob, 0)
    rgb = slika_rgb[y0 : min(y + dy + rob, h), x0 : min(x + dx + rob, w)]
    rh, rw = rgb.shape[:2]
    meja = min(3900, max(rh, rw) * math.sqrt(5_800_000 / (rh * rw)))
    loc = _pomanjsaj(rgb, meja)
    lh, lw = loc.shape[:2]
    kontura = np.rint((najdba["kontura"] - [x0, y0]) * [lw / rw, lh / rh]).astype(np.int32)
    veljavna = _lokalna_maska(loc, kontura, najdba)
    if (lw, lh) != (rw, rh):
        veljavna = cv2.resize(veljavna, (rw, rh), interpolation=cv2.INTER_NEAREST)
    glavna = max(_zunanje_konture(veljavna), key=cv2.contourArea)
    pts = _okvir_papirja(glavna, najdba["foto"])
    rgba = _poravnaj(rgb, pts, veljavna)
    oglisca = _norm(pts + np.float32([x0, y0]), w, h)
    # Shranimo le točke obrisa, ne celotne maske na vsak listič.
    obris = cv2.approxPolyDP(glavna, 0.65, True).reshape(-1, 2)
    najdba["obris"] = _norm(obris + np.float32([x0, y0]), w, h)
    pregled = narisi_predogled_izreza(rgb, _norm(pts, rw, rh), veljavna)
    return rgba, oglisca, pregled


def _poravnaj(rgb, pts, maska=None):
    w, h = _velikost(pts)
    if min(w, h) < 3 or cv2.contourArea(pts) < 16 or not cv2.isContourConvex(pts):
        raise ValueError("Preverite položaj vseh štirih oglišč.")
    cilj = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrika = cv2.getPerspectiveTransform(pts, cilj)
    if maska is None:
        slika = cv2.warpPerspective(
            rgb, matrika, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        rgba = cv2.cvtColor(slika, cv2.COLOR_RGB2RGBA)
    else:
        # Pred interpolacijo izključimo podlago. S tem ohranimo modri odtis
        # do roba in preprečimo mešanje sive sence z veljavnim papirjem.
        vir = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
        vir[:, :, 3] = maska
        vir[maska == 0] = 0
        rgba = cv2.warpPerspective(vir, matrika, (w, h), flags=cv2.INTER_LINEAR)
        del vir
        cv2.cvtColor(rgba, cv2.COLOR_mRGBA2RGBA, dst=rgba)
        rgba[:, :, 3] = cv2.compare(rgba[:, :, 3], 127, cv2.CMP_GT)
    if h > w:
        rgba = cv2.rotate(rgba, cv2.ROTATE_90_CLOCKWISE)
    return rgba


def izrezi_listic_rocno(slika_rgb, norm_oglisca):
    h, w = slika_rgb.shape[:2]
    pts = np.asarray(norm_oglisca, dtype=np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("Neveljavne koordinate oglišč.")
    return _poravnaj(slika_rgb, uredi_oglisca(np.clip(pts, 0, 1) * [w - 1, h - 1]))


def narisi_pregled(slika_rgb, oznake, izbrana):
    """Označi obrise in trajne številke. Oglišča so uporabljena le pri ročnem izrezu."""
    slika = _pomanjsaj(slika_rgb, 1560).copy()
    h, w = slika.shape[:2]
    for stevilka, oglisca in oznake:
        pts = np.rint(np.array(oglisca) * [w - 1, h - 1]).astype(np.int32)
        barva = (0, 118, 94) if stevilka != izbrana else (201, 49, 18)
        cv2.polylines(slika, [pts], True, barva, max(2, round(max(w, h) / 460)), cv2.LINE_AA)
        x, y = np.rint(cv2.minAreaRect(pts)[0]).astype(int)
        font = cv2.FONT_HERSHEY_SIMPLEX
        faktor = min(1.55, max(0.46, max(w, h) / 1150))
        napis = str(stevilka)
        (tw, th), _ = cv2.getTextSize(napis, font, faktor, 2)
        r = int(max(tw * 0.58, th * 0.85) + 5)
        cv2.circle(slika, (x, y), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(slika, (x, y), r, barva, -1, cv2.LINE_AA)
        cv2.putText(
            slika, napis, (x - tw // 2, y + th // 2), font, faktor, (255, 255, 255), 2, cv2.LINE_AA
        )
    return slika


def narisi_predogled_izreza(slika_rgb, norm_oglisca, dejanska_maska=None):
    """
    Nariše točen predogled avtomatskega izreza na izvirni sliki:
    zatemni ozadje zunaj dejanske maske in obkroži izrezan listič z zeleno črto.
    """
    h, w = slika_rgb.shape[:2]
    max_dim = 1000.0
    merilo = min(1.0, max_dim / float(max(w, h)))
    pw, ph = int(round(w * merilo)), int(round(h * merilo))
    predogled = (
        cv2.resize(slika_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        if merilo < 1.0
        else slika_rgb.copy()
    )

    zatemnjena = (predogled.astype(np.float32) * 0.42).astype(np.uint8)
    debelina = max(2, int(round(min(pw, ph) * 0.004)))

    if dejanska_maska is not None:
        maska_p = (
            cv2.resize(dejanska_maska, (pw, ph), interpolation=cv2.INTER_NEAREST)
            if merilo < 1.0
            else dejanska_maska
        )
        rezultat = np.where(maska_p[:, :, None] > 127, predogled, zatemnjena)
        konture, _ = cv2.findContours(
            (maska_p > 127).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if konture:
            cv2.drawContours(
                rezultat, konture, -1, (0, 230, 118), thickness=debelina, lineType=cv2.LINE_AA
            )
        return rezultat

    pts = uredi_oglisca(np.array([[pt[0] * pw, pt[1] * ph] for pt in norm_oglisca], dtype=np.float32))
    pts_int = np.int32(np.round(pts))

    maska = np.zeros((ph, pw), dtype=np.uint8)
    cv2.fillPoly(maska, [pts_int], 255)
    rezultat = np.where(maska[:, :, None] > 0, predogled, zatemnjena)
    cv2.polylines(
        rezultat,
        [pts_int],
        isClosed=True,
        color=(0, 230, 118),
        thickness=debelina,
        lineType=cv2.LINE_AA,
    )
    return rezultat


@st.cache_data(max_entries=2, show_spinner=False)
def _pripravi_predogled_b64(kljuc_slike, _slika_rgb):
    h, w = _slika_rgb.shape[:2]
    max_dim = 1800
    merilo = min(1.0, max_dim / max(w, h))
    predogled = (
        cv2.resize(
            _slika_rgb, (max(1, int(w * merilo)), max(1, int(h * merilo))), interpolation=cv2.INTER_AREA
        )
        if merilo < 1.0
        else _slika_rgb
    )

    pil_img = Image.fromarray(predogled)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def prikazi_rocni_izrez(slika_rgb, zacetna_oglisca, kljuc, reset_version=0, kljuc_slike=None):
    if kljuc_slike is None:
        kljuc_slike = hashlib.md5(slika_rgb.tobytes()).hexdigest()

    b64_str = _pripravi_predogled_b64(kljuc_slike, slika_rgb)
    komponenta_izrez = _pridobi_komponento_izreza()

    rezultat = komponenta_izrez(
        image_b64=b64_str,
        initial_corners=zacetna_oglisca,
        reset_version=int(reset_version),
        key=f"{kljuc}_v{int(reset_version)}",
    )
    if isinstance(rezultat, list) and len(rezultat) == 4:
        return rezultat
    return zacetna_oglisca


# =====================================================================
# ANALIZA KAPLJIC (POLNA ZAZNAVA VSE DO DEJANSKE KONTURE LISTIČA)
# =====================================================================


def _oceni_lokalno_ozadje(kanal, maska_cisto_ozadje, veljavni_indeksi, faktor_loc=None):
    """
    Z normalizirano konvolucijo oceni gladko 2D površino lokalnega čistega ozadja samo iz
    nepoškropljenih rumenih pikslov, zato velike kapljice ne potegnejo ozadja navzdol.
    """
    h, w = kanal.shape
    # Enaka fizična okolica tudi pri prečno skrajšanem lističu.
    referencni_razpon = (
        STANDARDNA_DOLZINA_MM * MIN_PX_MM * faktor_loc if faktor_loc is not None else max(h, w)
    )
    ds = max(8, round(referencni_razpon / 200.0))
    w_s = max(16, w // ds)
    h_s = max(16, h // ds)

    kanal_s = cv2.resize(kanal, (w_s, h_s), interpolation=cv2.INTER_AREA)
    utez_s = cv2.resize(maska_cisto_ozadje.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_AREA)
    utez_s = (utez_s > 0.75).astype(np.float32)

    if np.sum(utez_s) < 12:
        utez_s = cv2.resize(
            maska_cisto_ozadje.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_AREA
        )

    globalna_ref = float(
        np.median(kanal[maska_cisto_ozadje])
        if np.any(maska_cisto_ozadje)
        else np.percentile(kanal[veljavni_indeksi], 85)
    )

    stevec_1 = cv2.GaussianBlur(kanal_s * utez_s, (0, 0), sigmaX=10.0)
    imenov_1 = cv2.GaussianBlur(utez_s, (0, 0), sigmaX=10.0)

    stevec_2 = cv2.GaussianBlur(kanal_s * utez_s, (0, 0), sigmaX=32.0)
    imenov_2 = cv2.GaussianBlur(utez_s, (0, 0), sigmaX=32.0)

    ozadje_s = np.where(
        imenov_1 > 0.05,
        stevec_1 / np.maximum(imenov_1, 1e-5),
        np.where(
            imenov_2 > 0.01,
            stevec_2 / np.maximum(imenov_2, 1e-5),
            globalna_ref,
        ),
    ).astype(np.float32)

    return cv2.resize(ozadje_s, (w, h), interpolation=cv2.INTER_LINEAR)


def _razsiri_rob_signala(signal, veljavni_indeksi, sigma_razsiritev=4.0):
    """
    Zunanje neveljavne piksle okoli ukrivljene konture gladko zapolni s sosednjimi
    vrednostmi signala, da na robu konture ne nastane umeten skok na 0.
    """
    if np.all(veljavni_indeksi):
        return signal
    sig = signal.copy()
    sig[~veljavni_indeksi] = 0.0
    utez = veljavni_indeksi.astype(np.float32)
    stevec = cv2.GaussianBlur(sig, (0, 0), sigmaX=sigma_razsiritev)
    imenov = cv2.GaussianBlur(utez, (0, 0), sigmaX=sigma_razsiritev)
    zunaj_blizu = (~veljavni_indeksi) & (imenov > 1e-4)
    sig[zunaj_blizu] = stevec[zunaj_blizu] / imenov[zunaj_blizu]
    return sig


def _smerni_tophat_za_podolgovate(signal, dolzina=9):
    """Poudari tanke podolgovate odtise v 4 smereh brez morfološkega širjenja robov."""
    dolzina = max(5, int(dolzina) | 1)

    k_vodoravno = np.ones((1, dolzina), dtype=np.uint8)
    k_navpicno = np.ones((dolzina, 1), dtype=np.uint8)
    k_diag1 = np.eye(dolzina, dtype=np.uint8)
    k_diag2 = np.fliplr(k_diag1)

    th_v = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, k_navpicno, borderType=cv2.BORDER_REPLICATE)
    th_h = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, k_vodoravno, borderType=cv2.BORDER_REPLICATE)
    th_d1 = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, k_diag1, borderType=cv2.BORDER_REPLICATE)
    th_d2 = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, k_diag2, borderType=cv2.BORDER_REPLICATE)

    return np.maximum(np.maximum(th_v, th_h), np.maximum(th_d1, th_d2))


def _smerni_blackhat_za_doline(signal, dolzina=13):
    """Zazna ozke rumene doline in sedla med dvema sosednjima kapljicama v 4 smereh."""
    dolzina = max(5, int(dolzina) | 1)

    k_vodoravno = np.ones((1, dolzina), dtype=np.uint8)
    k_navpicno = np.ones((dolzina, 1), dtype=np.uint8)
    k_diag1 = np.eye(dolzina, dtype=np.uint8)
    k_diag2 = np.fliplr(k_diag1)

    bh_v = cv2.morphologyEx(signal, cv2.MORPH_BLACKHAT, k_navpicno, borderType=cv2.BORDER_REPLICATE)
    bh_h = cv2.morphologyEx(signal, cv2.MORPH_BLACKHAT, k_vodoravno, borderType=cv2.BORDER_REPLICATE)
    bh_d1 = cv2.morphologyEx(signal, cv2.MORPH_BLACKHAT, k_diag1, borderType=cv2.BORDER_REPLICATE)
    bh_d2 = cv2.morphologyEx(signal, cv2.MORPH_BLACKHAT, k_diag2, borderType=cv2.BORDER_REPLICATE)

    return np.maximum(np.maximum(bh_v, bh_h), np.maximum(bh_d1, bh_d2))


def prag_50_um(px_na_mm_x, px_na_mm_y):
    """Minimalna ploščina kroga z ekvivalentnim premerom 50 µm v delovnih pikslih."""
    return math.pi * (MIN_PREMER_STANDARD_UM / 2000.0) ** 2 * px_na_mm_x * px_na_mm_y


def _izloci_senco_rumenega_roba(signal, rgb, b_lab, maska_listica):
    """Preskoči širok zasenčen pas rumene barve, ne da bi zmanjšali merilno površino."""
    h, w = signal.shape
    k = min(h, w)
    globina = max(3, round(0.16 * k))
    rob = cv2.erode(
        maska_listica,
        np.ones((2 * globina + 1, 2 * globina + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Pri senci pade svetlost, barva papirja ostane rumena. Pikslov z
    # modrim, vijoličnim ali skoraj nevtralnim odtenkom ne spreminjamo.
    rg = cv2.min(rgb[:, :, 0], rgb[:, :, 1])
    rumena = (b_lab >= 141) & (cv2.subtract(rg, rgb[:, :, 2]) > np.maximum(20, rg * 0.27))
    sledi = ((rob == 0) & rumena & (signal >= 3.0)).astype(np.uint8)
    if cv2.countNonZero(sledi) < 0.001 * k * k:
        return
    stik = max(2, round(k * 0.012))
    notranjost = cv2.erode(
        maska_listica,
        np.ones((2 * stik + 1, 2 * stik + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Barvna sprememba mora biti široka in povezana z robom.
    n, oznake, mere, _ = cv2.connectedComponentsWithStats(sledi)
    izloceni = np.zeros(n, bool)
    for i in np.flatnonzero(mere[:, cv2.CC_STAT_AREA] >= max(32, 0.001 * k * k)):
        if not i:
            continue
        x, y, dx, dy, _ = mere[i]
        if max(dx, dy) < 0.18 * k:
            continue
        okno = np.s_[y : y + dy, x : x + dx]
        if np.any((oznake[okno] == i) & (notranjost[okno] == 0)):
            izloceni[i] = True
    signal[izloceni[oznake]] = 0.0


def _tanke_blede_sledi(podpora, notranjost, blizu, merilo):
    """Ohrani zvezno barvno sled, ki je po pomanjšanju skena široka le še 1–2 px."""
    jedro = podpora & ~blizu & (notranjost > 0)
    dolzina = round(10 * merilo)
    if np.count_nonzero(jedro) < dolzina:
        return None
    n, ozn, mere, _ = cv2.connectedComponentsWithStats(jedro.astype(np.uint8))
    # Preverimo ravnost in širino same barvne sledi. Ne zapolnjujemo
    # vrzeli, saj bi tak postopek združil tudi dve ločeni kapljici.
    kandidati = (mere[:, 4] >= dolzina) & (np.maximum(mere[:, 2], mere[:, 3]) >= 0.7 * dolzina)
    kandidati[0] = False
    izbrani = np.zeros(n, bool)
    for i in np.flatnonzero(kandidati):
        x, y, w, h, st = mere[i]
        if max(w, h) > 0.4 * max(jedro.shape) or st > 4 * max(w, h):
            continue
        kos = (ozn[y : y + h, x : x + w] == i).astype(np.uint8)
        a, d = sorted(cv2.minAreaRect(cv2.findNonZero(kos))[1])
        if d >= dolzina and a <= 1.2 * merilo and st >= 0.9 * d:
            izbrani[i] = True
    return izbrani[ozn] if izbrani.any() else None


def _svetli_razmazi(rgb, cisto, veljavni, b_lab, med_b, padec, barva, faktor, povecava):
    """Iščemo sklenjene spremembe odtenka na sicer še rumenem papirju."""
    if med_b < 150:
        return None
    vzorec = rgb[::6, ::6][cisto[::6, ::6]]
    if len(vzorec) < 32:
        return None
    r0, g0, _ = np.median(vzorec, axis=0)
    if min(r0, g0) < 90:
        return None
    # Pri senci se R in G običajno znižata v podobnem razmerju.
    # Pri zelenkastem razmazu pade R močneje. Pri zelo svetli sledi
    # lahko prevlada izguba rumene barve brez znatne potemnitve.
    r, g, b = cv2.split(rgb)
    zelen = (g.astype(np.float32) - r * np.float32(g0 / r0)) >= 7
    bled = (b >= 95) & (barva >= 25) & (barva > 1.32 * padec)
    podpora = (
        veljavni
        & (r >= 78)
        & (g >= 77)
        & (b_lab <= med_b - 8)
        & (barva >= 16)
        & (padec >= 5)
        & (zelen | bled)
    )
    # Sled mora biti vidna tudi v izvirni ločljivosti. Ne širimo je v
    # okolico in ne zapiramo rumenih vrzeli med sosednjimi odtisi.
    merilo = max(faktor, math.sqrt(povecava))
    dolzina = max(9, round(10 * merilo))
    najmanj = max(20, round(19 * merilo**2))
    tanke = faktor >= 1.5 and povecava <= 1.01
    if np.count_nonzero(podpora) < (dolzina if tanke else najmanj):
        return None
    # Tanke obrobe zaradi ostrenja in stiskanja slike nimajo lastnega
    # jedra stran od temne kapljice. Stik na enem koncu je dopusten.
    k = max(3, round(3 * merilo) | 1)
    temno = (r < 78) | (g < 77)
    blizu = cv2.dilate(temno.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    maska = podpora.astype(np.uint8) * 255
    gostota = cv2.blur(maska, (k, k))
    maska[gostota < 75] = 0
    n, ozn, mere, _ = cv2.connectedComponentsWithStats(maska)
    # Svetel prehod papirja v podlago po zasuku ni razmaz. Zahtevamo
    # lastno jedro v notranjosti, pri štetju pa ohranimo tudi njegov rob.
    rob = max(3, math.ceil(2.5 * merilo))
    notranjost = cv2.erode(
        veljavni.astype(np.uint8),
        np.ones((2 * rob + 1, 2 * rob + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    jedra = np.bincount(ozn[(gostota >= 165) & ~blizu & podpora & (notranjost > 0)], minlength=n)
    izbrani = np.zeros(n, bool)
    kandidati = (
        (mere[:, 4] >= najmanj)
        & (np.maximum(mere[:, 2], mere[:, 3]) >= dolzina)
        & (jedra >= np.maximum(0.18 * mere[:, 4], merilo**2 * 4))
    )
    kandidati[0] = False
    for i in np.flatnonzero(kandidati):
        x, y, w, h, st = mere[i]
        okno = np.s_[y : y + h, x : x + w]
        delcek = (ozn[okno] == i).astype(np.uint8)
        a, d = sorted(cv2.minAreaRect(cv2.findNonZero(delcek))[1])
        if d > 0.40 * max(rgb.shape[:2]):
            continue
        if d < 1.6 * max(1, a) and (jedra[i] < 0.38 * st or st < 2 * najmanj):
            continue
        if st < 0.20 * (a + 1) * (d + 1) or st < 1.55 * merilo * d:
            continue
        izbrani[i] = True
    rezultat = izbrani[ozn] if izbrani.any() else None
    if tanke:
        del ozn
        tanka = _tanke_blede_sledi(podpora & bled & (r >= 150) & (g >= 120), notranjost, blizu, merilo)
        if tanka is not None:
            return tanka if rezultat is None else rezultat | tanka
    return rezultat


def _izloci_svetle_vrzeli(maska, b_lab, med_b, signal, barva, referenca, merilo):
    """Ohrani rumeno sredino obročastega odtisa in vrzeli, ki jih lahko prekrije obnova bledih sledi."""
    if med_b < 150 or referenca < 90:
        return
    jedro = (
        (maska > 0)
        & (b_lab <= min(130, med_b - 26))
        & (signal >= 0.4 * referenca)
        & (barva >= 0.34 * referenca)
    )
    if np.count_nonzero(jedro) < 15 * merilo**2:
        return
    # Ločimo sklenjene modre obroče od sledi, ki le ležijo blizu temne lise.
    modro = jedro.astype(np.uint8) * 255
    zunaj = cv2.copyMakeBorder(modro, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(zunaj, None, (0, 0), 255)
    znotraj = zunaj[1:-1, 1:-1] == 0
    del zunaj
    # Razpona 0,5 in 1,6 mm. Širša okolica zajame tudi delno odprte obroče.
    ozko = max(5, round(10 * merilo) | 1)
    siroko = max(15, round(32 * merilo) | 1)
    okolica = cv2.blur(modro, (ozko, ozko))
    znotraj |= cv2.blur(modro, (siroko, siroko)) >= 94
    bledo = (b_lab >= 136) & (signal < 0.43 * referenca) & (barva < 0.42 * referenca)
    # Ne režemo zgolj vmesnega pasu, ker bi šibek zunanji rob ostal
    # kot samostojen lok. Preverimo celoten povezan del šibke obrobe.
    obrobje = (b_lab >= 146) & (signal < 0.28 * referenca) & (barva < 0.28 * referenca)
    kandidati = (maska > 0) & ((znotraj & bledo) | obrobje)
    if not kandidati.any():
        return
    # Samostojnih bledih odtisov ne odstranimo zgolj zaradi bližine.
    n, oznake = cv2.connectedComponents(maska)
    vsebuje_modro = np.bincount(oznake[jedro], minlength=n) >= 5 * merilo**2
    povezani = vsebuje_modro[oznake]
    kandidati &= povezani
    if not kandidati.any():
        return
    del oznake
    n, deli = cv2.connectedComponents(kandidati.astype(np.uint8))
    stik = np.bincount(deli[kandidati & ((okolica >= 22) | znotraj)], minlength=n)
    izven = cv2.dilate(modro, np.ones((ozko * 2 + 1, ozko * 2 + 1), np.uint8)) == 0
    samostojni = np.bincount(deli[kandidati & izven & ~znotraj], minlength=n)
    odstrani = (stik > 0) & (samostojni < 15 * merilo**2)
    odstrani[0] = False
    rez = odstrani[deli]
    maska[rez] = 0
    # Označi stik z rezom samo za prej povezane dele iste lise.
    return povezani & (cv2.dilate(rez.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)


def _obnovi_blede_odtise(maska, rgb, b_lab, padec_barva, med_b, veljavni, faktor):
    """Obnovi večje enotne svetle lise po barvi, če se je svetlostni signal razdrobil.

    Pogoji veljajo po posameznih povezanih območjih. Med seboj ločenih
    barvnih območij ne povezujemo in ne širimo čez rumene vmesne piksle.
    """
    if med_b < 148:
        return
    r, g, b = cv2.split(rgb)
    svetla = (
        (b_lab <= min(155.0, med_b - 21.0))
        & (padec_barva > 23.0)
        & (b >= 110)
        & (r >= 104)
        & (g >= 91)
        & veljavni
    )
    # Ploščina jedra nakazuje prostorsko razsežen odtis. Posamične pikice,
    # tudi 50 µm, ostanejo v prvotnem postopku zaznave.
    k = max(5, round(5 * faktor) | 1)
    if np.count_nonzero(svetla) < k * k:
        return
    podpora = svetla.astype(np.uint8) * 255
    jedro = cv2.blur(podpora, (k, k), borderType=cv2.BORDER_REPLICATE) >= 222
    if not jedro.any():
        return
    n, ozn, stat, _ = cv2.connectedComponentsWithStats(podpora, connectivity=8)
    st_jeder = np.bincount(ozn[jedro], minlength=n)
    for i in np.flatnonzero(st_jeder >= k * k // 2):
        if not i:
            continue
        x, y, w, h, vel = stat[i]
        if min(w, h) < k or vel < k * k or vel < 0.20 * w * h:
            continue
        okno = np.s_[y : y + h, x : x + w]
        delcek = ozn[okno] == i
        zaznane = maska[okno]
        manjkajoce = delcek & (zaznane == 0)
        if np.count_nonzero(manjkajoce) < max(3, vel * 0.035):
            continue
        # Zavrnemo redke svetle obroče ob zlitih temnih lisah in osamljene
        # poškodbe papirja. Zapolni se samo obstoječi enotni barvni odtis.
        if st_jeder[i] < vel * 0.26 or np.mean(r[okno][delcek]) < 132:
            continue
        zaznane[delcek] = 255


def _izloci_robne_crte(maska, rgb, papir, faktor):
    """Odstrani dolge nevtralne ali rjavkaste črte tik ob robu.

    Obravnavaj samo del tanke lise v zunanjem pasu. Barvni odtis ob
    črti je neodvisen od nje, prav tako temno okroglo jedro odtisa.
    """
    k = max(5, round(8 * faktor))
    pas = (
        cv2.erode(
            papir,
            np.ones((2 * k + 1, 2 * k + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        == 0
    )
    r, g, b = cv2.split(rgb)
    brez_modre = (cv2.subtract(b, g) < 4) & (cv2.subtract(b, r) < 5)
    ostanek = ((maska > 0) & brez_modre).astype(np.uint8)
    if not np.any(pas & (ostanek > 0)):
        return
    # Črta se lahko na poševnem robu prekine za en piksel.
    povezano = cv2.morphologyEx(ostanek, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, ozn, stat, _ = cv2.connectedComponentsWithStats(povezano, connectivity=8)
    dolzina = np.maximum(stat[:, 2], stat[:, 3])
    crte = (dolzina >= max(8 * k, 0.14 * min(papir.shape))) & (stat[:, 4] <= dolzina * (4 * k + 6))
    # Preveri celotno komponento. Če sega v notranjost, je to lahko
    # velik, skoraj črn odtis, ki se dotika roba, in ga ne smemo porezati.
    crte[ozn[(ostanek > 0) & ~pas]] = False
    crte[0] = False
    maska[crte[ozn] & (ostanek > 0)] = 0


def _sum_na_papirju(kanal, cisto, razmik):
    """Robustna ocena šuma na papirju pred rezanjem negativnih odmikov na nič."""
    # Upoštevamo le okolice brez velikih barvnih prehodov. Skupni premik
    # svetlosti (senca) ne vpliva na razliko med sosednjima piksloma.
    # Po interpolaciji so sosedi med seboj odvisni. Uporabimo razmik
    # najmanj enega izvirnega piksla.
    par = cisto[::3, razmik:] & cisto[::3, :-razmik]
    if np.count_nonzero(par) < 64:
        return 0.0
    razlika = (kanal[::3, razmik:] - kanal[::3, :-razmik])[par]
    sigma = float(np.median(np.abs(razlika - np.median(razlika)))) * 1.4826 / math.sqrt(2.0)
    # Bilinearna povečava zgladi razlike. Pri dveh enakomerno vzorčenih
    # oseh znaša pričakovani faktor za neodvisen šum približno 2/3.
    return sigma if razmik == 1 else 1.5 * sigma


def _preveri_drobne(
    oznake,
    statistika,
    signal,
    padec_barva,
    b_lab,
    med_b,
    referenca,
    sum_papirja,
    faktor,
    povecava,
    majhen_prag,
):
    """Izloči šum in šibke spremljevalne lise. Ohranimo celotno potrjeno komponento."""
    st = len(statistika)
    povrsine = statistika[:, cv2.CC_STAT_AREA]
    majhne = povrsine <= 36 * max(faktor**2, povecava)
    majhne[0] = False
    zavrni = np.zeros(st, dtype=bool)
    if not np.any(majhne):
        return zavrni
    # Površina je izražena v delovnih pikslih. Pri povečavi lahko en
    # vzorec tipala zavzame več pikslov, tudi v tanki podolgovati lisi.
    y, x = np.nonzero(majhne[oznake])
    ozn = oznake[y, x]
    sig = signal[y, x]
    barva = padec_barva[y, x]
    rumenost = b_lab[y, x]
    moder = (rumenost <= min(145, med_b - 19)) & (barva >= 0.15 * referenca)
    meja = min(0.30 * referenca, max(0.105 * referenca, 6 * sum_papirja))
    izrazit = (sig >= meja) | moder | (barva >= max(0.18 * referenca, 7.0 * sum_papirja))
    neopazne = np.bincount(ozn[izrazit], minlength=st) == 0
    zavrni |= majhne & neopazne
    if majhen_prag:
        # Motnje JPEG so pogosto razpotegnjene in segajo več izvirnih pikslov
        # od močnega jedra. Barvno samostojnih lis ne združujemo s sosedom.
        k = min(64, max(3, round(8 * math.sqrt(povecava))))
        mocna = cv2.compare(signal, float(0.46 * referenca), cv2.CMP_GE)
        blizu = cv2.dilate(mocna, np.ones((2 * k + 1, 2 * k + 1), np.uint8))[y, x] != 0
        ob_jedru = np.bincount(ozn[blizu], minlength=st) > 0
        dovolj_vzorcev = povrsine[ozn] >= 1.5 * povecava
        svoje_jedro = (sig >= 0.39 * referenca) | (rumenost <= 125) | (dovolj_vzorcev & moder)
        # Več sosednjih vzorcev s skladno spremembo obeh kanalov lahko
        # tvori pravi bled odtis tudi v neposredni bližini temnejšega.
        skladno = (sig >= 0.145 * referenca) & (barva >= 0.14 * referenca)
        podpora = np.bincount(ozn[skladno], minlength=st)
        # Posamezna barvna konica tik ob večjem odtisu je lahko posledica
        # podvzorčenja JPEG. Barvna sprememba mora imeti prostorsko oporo.
        izrazita_barva = np.bincount(ozn[barva >= 0.35 * referenca], minlength=st)
        bledi = podpora >= np.maximum(3.5 * povecava, 0.35 * povrsine)
        bledi |= izrazita_barva >= 1.5 * povecava
        brez_jedra = (np.bincount(ozn[svoje_jedro], minlength=st) == 0) & ~bledi
        zavrni |= majhne & ob_jedru & brez_jedra & (povrsine <= 36 * povecava)
    return zavrni


def analiziraj_kapljice(izoliran_rgba, umeritev, obcutljivost=None):
    """Ohrani večstopenjsko zaznavo. Merilo izračuna po dejanskem vzorčenju obeh osi."""
    slika_rgb = izoliran_rgba[:, :, :3]
    h, w = slika_rgb.shape[:2]
    umerjeno = umeritev is not None
    if umerjeno:
        px_na_mm_x, px_na_mm_y = umeritev.merilo((h, w))
        faktor_loc = math.sqrt(px_na_mm_x * px_na_mm_y) / MIN_PX_MM
    else:
        faktor_loc = float(np.clip(max(h, w) / 1520.0, 1, 2))

    # Ista pravila veljavnosti kot pri merjenju površine. Ne zapolnjuj lukenj v alfi.
    maska_listica = _veljavna_maska(izoliran_rgba)
    veljavni_indeksi = maska_listica > 0
    skupni_piksli = cv2.countNonZero(maska_listica)
    if skupni_piksli < 1:
        raise ValueError("Maska izreza je prazna.")

    # 2. Oster kanal (brez JPEG barvnega razmazanja) in barvni kanal rumenosti
    r = slika_rgb[:, :, 0].astype(np.float32)
    g = slika_rgb[:, :, 1].astype(np.float32)
    b = slika_rgb[:, :, 2].astype(np.float32)
    lab = cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2LAB)
    b_lab = lab[:, :, 2].astype(np.float32)

    oster_kanal = 0.75 * r + 0.25 * g
    barvni_kanal = 0.55 * b_lab + 0.45 * (r - b)

    del r, g, b, lab

    # 3. Identifikacija čistega rumenega ozadja za lokalno referenco
    ref_maska = veljavni_indeksi
    b_veljavni = b_lab[ref_maska]
    oster_veljavni = oster_kanal[ref_maska]
    ima_barvni_kontrast = (float(np.percentile(b_veljavni, 90)) > 136.0) or (
        (float(np.percentile(b_veljavni, 95)) - float(np.percentile(b_veljavni, 1))) > 8.0
    )

    # Pri skoraj povsem modrem papirju bi percentil modre piksle
    # zamenjal za čisto ozadje. Pri običajnih lističih ohranimo prvotni postopek.
    redka_rumena = np.mean(b_veljavni < 126) > 0.87 and np.mean(b_veljavni >= 138) < 0.10
    if redka_rumena:
        maska_cisto = ref_maska & (b_lab >= 138) & (oster_kanal >= 78)
    else:
        if ima_barvni_kontrast:
            p90_b = float(np.percentile(b_veljavni, 90))
            maska_cisto = ref_maska & (b_lab >= (p90_b - 18.0))
        else:
            p80_o = float(np.percentile(oster_veljavni, 75))
            maska_cisto = ref_maska & (oster_kanal >= p80_o)
        if np.sum(maska_cisto) < 0.05 * float(np.sum(ref_maska)):
            p75_b = float(np.percentile(barvni_kanal[ref_maska], 75))
            maska_cisto = ref_maska & (barvni_kanal >= p75_b)
    med_b_cisto = float(np.median(b_lab[maska_cisto])) if np.any(maska_cisto) else 165.0
    del b_veljavni, oster_veljavni
    if redka_rumena:
        # Pri razpršenih rumenih ostankih je globalna robustna ocena stabilnejša.
        # Brez rumene reference lahko ocenimo le obseg modrega območja.
        dovolj = np.count_nonzero(maska_cisto) >= max(20, skupni_piksli * 0.0001)
        ozadje_oster = np.float32(np.median(oster_kanal[maska_cisto]) if dovolj else 210.0)
        ozadje_barva = np.float32(np.median(barvni_kanal[maska_cisto]) if dovolj else 164.0)
        ima_barvni_kontrast = True
    else:
        ozadje_oster = _oceni_lokalno_ozadje(
            oster_kanal, maska_cisto, ref_maska, faktor_loc if umerjeno else None
        )
        ozadje_barva = _oceni_lokalno_ozadje(
            barvni_kanal, maska_cisto, ref_maska, faktor_loc if umerjeno else None
        )

    padec_oster = np.clip(ozadje_oster - oster_kanal, 0.0, 255.0)
    padec_barva = np.clip(ozadje_barva - barvni_kanal, 0.0, 255.0)

    povecava_povrsine = 1.0
    if umerjeno:
        povecava_povrsine = max(
            1.0, px_na_mm_x * px_na_mm_y / (umeritev.izvirna_x * umeritev.izvirna_y)
        )
    # Ločimo fizični prag od najmanjše možne binarne oznake (en piksel).
    # Pri 600 DPI znaša prag približno 1,10 px², pri 20 px/mm le 0,785 px².
    prag_fizicni = prag_50_um(px_na_mm_x, px_na_mm_y) if umerjeno else 0.0
    min_povrsina_px = max(1.0, prag_fizicni)
    majhen_prag = umerjeno and prag_fizicni <= 1.5
    razmik = math.ceil(math.sqrt(povecava_povrsine))
    sum_papirja = _sum_na_papirju(oster_kanal, maska_cisto, razmik) if umerjeno else 0.0
    del ozadje_barva, barvni_kanal, oster_kanal
    padec_oster[~veljavni_indeksi] = 0.0
    padec_barva[~veljavni_indeksi] = 0.0

    # Omejitev barvnega prispevka z ostrim kanalom prepreči JPEG prelivanje barve v vmesne prostore
    signal = 0.65 * padec_oster + 0.35 * np.minimum(padec_barva, padec_oster * 1.65)
    signal[~veljavni_indeksi] = 0.0

    # Gladko podaljšanje signala čez rob konture prepreči umetne robne artefakte pri filtrih
    razmazi = None
    if ima_barvni_kontrast and not redka_rumena:
        razmazi = _svetli_razmazi(
            slika_rgb, maska_cisto, veljavni_indeksi, b_lab, med_b_cisto, padec_oster,
            padec_barva, faktor_loc, povecava_povrsine
        )
        if razmazi is not None:
            prvotni = signal[razmazi]
        _izloci_senco_rumenega_roba(signal, slika_rgb, b_lab, maska_listica)
        if razmazi is not None:
            signal[razmazi] = prvotni
            del prvotni
    signal_pad = _razsiri_rob_signala(signal, veljavni_indeksi, sigma_razsiritev=4.0 * faktor_loc)

    # 4. Robustna ocena šuma ozadja (MAD za svetlostni in barvni kanal na čistih rumenih pikslih)
    visokofrekvencni_sum = np.abs(padec_oster - cv2.GaussianBlur(padec_oster, (3, 3), 0))
    visokofrekvencni_sum_barva = np.abs(padec_barva - cv2.GaussianBlur(padec_barva, (3, 3), 0))
    p70_sig = float(np.percentile(signal[ref_maska], 70))
    ozadje_za_sum = ref_maska & (signal <= max(p70_sig, 8.0))
    if np.sum(ozadje_za_sum) > 50:
        sigma_sum = max(1.0, 1.4826 * float(np.median(visokofrekvencni_sum[ozadje_za_sum])))
        sigma_barva = max(1.0, 1.4826 * float(np.median(visokofrekvencni_sum_barva[ozadje_za_sum])))
    else:
        sigma_sum = 2.0
        sigma_barva = 2.0

    referenca = ozadje_oster if redka_rumena else np.median(ozadje_oster[ref_maska])
    skala = float(np.clip(referenca / 200.0, 0.45, 1.25))

    del ozadje_oster, visokofrekvencni_sum, visokofrekvencni_sum_barva

    # Enotna kalibracija za oba načina: pri občutljivosti 75 % so pragovi identični standardnemu načinu
    obc_efektivna = (
        PRIVZETA_OBCUTLJIVOST_STANDARD
        if (umerjeno or obcutljivost is None)
        else float(np.clip(obcutljivost, 1.0, 100.0))
    )
    if obc_efektivna >= PRIVZETA_OBCUTLJIVOST_STANDARD:
        delez = (obc_efektivna - PRIVZETA_OBCUTLJIVOST_STANDARD) / (
            100.0 - PRIVZETA_OBCUTLJIVOST_STANDARD
        )
        f_obc = 1.0 - 0.45 * delez
        f_sum = 1.0 - 0.25 * delez
    else:
        delez = (PRIVZETA_OBCUTLJIVOST_STANDARD - obc_efektivna) / (PRIVZETA_OBCUTLJIVOST_STANDARD - 1.0)
        f_obc = 1.0 + 1.80 * delez
        f_sum = 1.0 + 1.20 * delez

    prag_jedro = max(3.6 * f_sum * sigma_sum, 17.5 * f_obc * skala)
    prag_drobni = max(2.4 * f_sum * sigma_sum, 7.5 * f_obc * skala)
    prag_dog = max(1.8 * f_sum * sigma_sum, 4.2 * f_obc * skala)
    prag_podolgovati = max(2.1 * f_sum * sigma_sum, 5.5 * f_obc * skala)
    prag_barva_komp = max(1.6 * f_sum * sigma_barva, 4.0 * f_obc * skala)
    prag_barva_drobni = max(1.25 * f_sum * sigma_barva, 2.8 * f_obc * skala)

    # Samo dejansko modro/temno jedro kapljice (nikoli zasenčen rumeni prostor med kapljicami)
    prag_absolutno_moder = max(prag_jedro * 3.0, 95.0 * skala)
    prag_b_moder = min(134.0, med_b_cisto - 25.0)
    if ima_barvni_kontrast:
        je_absolutno_moder = (
            (signal >= prag_absolutno_moder)
            & (padec_barva >= prag_absolutno_moder * 0.70)
            & (b_lab <= prag_b_moder)
        )
    else:
        je_absolutno_moder = signal >= prag_absolutno_moder

    # 5. Anti-halo večstopenjska detekcija brez prelivanja v vmesne doline in sedla
    okolica_vel = max(11, int(round(13 * faktor_loc)) | 1)
    jedro_okolica = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (okolica_vel, okolica_vel))
    lokalni_vrh = cv2.dilate(signal_pad, jedro_okolica, borderType=cv2.BORDER_REPLICATE)
    jedro_drobni = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lokalni_vrh_drobni = cv2.dilate(signal_pad, jedro_drobni, borderType=cv2.BORDER_REPLICATE)
    gladko_ozko = cv2.GaussianBlur(signal_pad, (0, 0), sigmaX=1.1 * faktor_loc)
    gladko_rob = cv2.GaussianBlur(signal_pad, (0, 0), sigmaX=1.3 * faktor_loc)

    # Rob na 56 % lokalnega maksimuma odreže zunanjo avro in prepreči mostičke med kapljicami
    ni_zunanji_halo = (signal >= 0.56 * lokalni_vrh) | je_absolutno_moder
    # Nežen lokalni rez (35 % vrha v oknu 5x5) prepreči napihovanje drobnih pik ob interpolaciji
    ni_halo_drobni = (signal >= 0.35 * lokalni_vrh_drobni) | je_absolutno_moder
    maska_jedra = np.where((signal >= prag_jedro) & ni_zunanji_halo, 255, 0).astype(np.uint8)

    del lokalni_vrh, lokalni_vrh_drobni, ni_zunanji_halo

    # Drobni odtisi morajo biti pravi lokalni vrhovi (signal > gladko_ozko)
    dog_drobni = signal_pad - cv2.GaussianBlur(signal_pad, (0, 0), sigmaX=1.4 * faktor_loc)
    dog_srednji = signal_pad - cv2.GaussianBlur(signal_pad, (0, 0), sigmaX=3.0 * faktor_loc)
    maska_drobna = np.where(
        (signal >= prag_drobni)
        & (signal >= gladko_ozko * 1.01)
        & ((dog_drobni >= prag_dog) | (dog_srednji >= (prag_dog * 1.45)))
        & ni_halo_drobni,
        255,
        0,
    ).astype(np.uint8)

    # Podolgovati tanki odtisi
    smerni_odziv = _smerni_tophat_za_podolgovate(signal_pad, dolzina=int(round(9 * faktor_loc)) | 1)
    maska_podolgovata = np.where(
        (smerni_odziv >= prag_podolgovati)
        & (signal >= prag_drobni)
        & (signal >= gladko_rob * 1.00)
        & ni_halo_drobni,
        255,
        0,
    ).astype(np.uint8)

    surova_maska = cv2.bitwise_or(maska_jedra, maska_drobna)
    surova_maska = cv2.bitwise_or(surova_maska, maska_podolgovata)
    surova_maska = cv2.bitwise_and(surova_maska, maska_listica)
    # Pri zasuku in interpolaciji nastanejo tudi svetli, skoraj nevtralni
    # ostanki podlage. Upoštevaj konturo alfe, vključno s poševnimi rezi.
    # Odstrani le sumljivo zaznavo. Merilna površina se pri tem ne spremeni.
    rob_px = min(12, max(2, math.ceil(2.25 * max(faktor_loc, math.sqrt(povecava_povrsine)))))
    jedro_roba = np.ones((2 * rob_px + 1, 2 * rob_px + 1), np.uint8)
    pas_roba = cv2.erode(maska_listica, jedro_roba, borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0
    r, g, b = cv2.split(slika_rgb)
    rumen_rob = (b_lab >= 146) & (g > b)
    primes = (b_lab >= 126) & (cv2.min(r, g) >= b) & (cv2.min(r, g) >= 32)
    # Na poševnem robu lahko po poravnavi ostanejo še kratki rjavi
    # ali sivi odseki debeline enega piksla brez opore v notranjosti.
    skrajni_rob = cv2.erode(
        maska_listica, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ) == 0
    primes |= skrajni_rob & (
        ((cv2.subtract(r, b) >= 16) & (cv2.subtract(g, b) >= 5))
        | ((cv2.min(r, g) >= 32) & (cv2.subtract(b, cv2.min(r, g)) <= 9))
    )
    del skrajni_rob
    # Skoraj črna ali siva lisa, ki seže s papirja do roba, ima v
    # notranjosti oporo. Ohranimo njen rob tudi pri nizki nasičenosti.
    opora = surova_maska.copy()
    opora[pas_roba | (signal < 1.6 * prag_jedro)] = 0
    cv2.dilate(opora, jedro_roba, dst=opora)
    surova_maska[pas_roba & (rumen_rob | (primes & (opora == 0)))] = 0
    del opora
    del pas_roba, rumen_rob, primes, r, g, b

    del smerni_odziv, dog_srednji, gladko_rob, ni_halo_drobni

    # Ciljno čiščenje rumenih vmesnih dolin in sedel med dvema bližnjima kapljicama
    dolina_vel = max(11, int(round(13 * faktor_loc)) | 1)
    dolina_odziv = _smerni_blackhat_za_doline(signal_pad, dolzina=dolina_vel)
    je_oster_vrh = (dog_drobni >= prag_dog * 1.35) & (signal >= gladko_ozko * 1.04)
    je_vmesna_dolina = (
        (~je_absolutno_moder)
        & (~je_oster_vrh)
        & (dolina_odziv >= np.maximum(prag_dog * 2.0, signal * 0.35))
    )
    surova_maska[je_vmesna_dolina] = 0

    del dolina_odziv, dog_drobni, gladko_ozko, signal_pad, je_vmesna_dolina

    # Zapolnimo samo drobne modre/temne odbleske znotraj kapljic, nikoli rumenih žepkov med njimi
    max_luknja = 8.0 * (faktor_loc**2)
    konture, hierarhija = cv2.findContours(surova_maska, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarhija is not None:
        for idx, kontura in enumerate(konture):
            if hierarhija[0][idx][3] != -1 and cv2.contourArea(kontura) <= max_luknja:
                x_l, y_l, w_l, h_l = cv2.boundingRect(kontura)
                luknja_m = np.zeros((h_l, w_l), dtype=np.uint8)
                pomaknjena = kontura - np.array([[[x_l, y_l]]], dtype=kontura.dtype)
                cv2.drawContours(luknja_m, [pomaknjena], -1, 255, thickness=-1)
                luknja_sig = signal[y_l : y_l + h_l, x_l : x_l + w_l][luknja_m > 0]
                luknja_b = b_lab[y_l : y_l + h_l, x_l : x_l + w_l][luknja_m > 0]
                je_temna_luknja = (
                    luknja_sig.size > 0
                    and float(np.median(luknja_sig)) >= (prag_jedro * 2.0)
                    and (
                        (not ima_barvni_kontrast) or float(np.median(luknja_b)) <= (prag_b_moder + 3.0)
                    )
                )
                if je_temna_luknja:
                    cv2.drawContours(surova_maska, konture, idx, 255, thickness=-1)

    if ima_barvni_kontrast and not redka_rumena:
        _obnovi_blede_odtise(
            surova_maska, slika_rgb, b_lab, padec_barva, med_b_cisto, veljavni_indeksi, faktor_loc
        )
    if razmazi is not None:
        surova_maska[razmazi] = 255
    ob_rezu = None
    # Pri več kot dvakratni linearni povečavi imajo šibki robovi premalo izvirnih vzorcev.
    if ima_barvni_kontrast and not redka_rumena and povecava_povrsine <= 4.0:
        ob_rezu = _izloci_svetle_vrzeli(
            surova_maska, b_lab, med_b_cisto, signal, padec_barva, referenca, faktor_loc
        )
    _izloci_senco_skenerja(slika_rgb, maska_listica, surova_maska)
    _izloci_robne_crte(surova_maska, slika_rgb, maska_listica, faktor_loc)

    ref_jedro_sig = None
    if umerjeno:
        mocni_piksli = signal[veljavni_indeksi & (signal >= (prag_jedro * 2.5))]
        if mocni_piksli.size >= 40:
            ref_jedro_sig = float(np.clip(np.percentile(mocni_piksli, 90), 110 * skala, 220 * skala))
        del mocni_piksli
        if majhen_prag:
            # Na skoraj praznem lističu jakosti nekaj šibkih pik ne smemo
            # uporabiti kot jakost polnega jedra. Izhajamo iz svetlosti papirja.
            ref_jedro_sig = float(
                np.clip(ref_jedro_sig or 0.89 * referenca, 0.88 * referenca, 0.96 * referenca)
            )

    prag_vecji_komp = int(round(12.0 * (faktor_loc**2)))
    min_dolzina_podolgovat = max(3, int(round(2.0 * faktor_loc)))
    jedro_razsiritve = np.ones((3, 3), dtype=np.uint8)
    st_oznak, oznake, statistika, _ = cv2.connectedComponentsWithStats(surova_maska, connectivity=8)

    zavrni = np.zeros(st_oznak, dtype=bool)
    if umerjeno and not redka_rumena and (majhen_prag or referenca < 150):
        zavrni = _preveri_drobne(
            oznake,
            statistika,
            signal,
            padec_barva,
            b_lab,
            med_b_cisto,
            referenca,
            sum_papirja,
            faktor_loc,
            povecava_povrsine,
            majhen_prag,
        )
    if umerjeno and razmazi is not None and not majhen_prag:
        # Na prehodu v bledi razmaz se lahko zaradi šuma odcepi droben
        # rob brez lastnega jedra. Ne posegamo v sosednje močne odtise.
        rob = cv2.dilate(razmazi.astype(np.uint8), np.ones((5, 5), np.uint8))
        stiki = np.unique(oznake[(rob > 0) & ~razmazi])
        for i in stiki:
            if not i or statistika[i, cv2.CC_STAT_AREA] > 1.6 * prag_fizicni:
                continue
            x, y, dx, dy, _ = statistika[i]
            okno = np.s_[y : y + dy, x : x + dx]
            pike = oznake[okno] == i
            if (
                np.max(signal[okno][pike]) < 0.10 * referenca
                and np.max(padec_barva[okno][pike]) < 0.15 * referenca
            ):
                zavrni[i] = True
        del rob
    del razmazi
    if ob_rezu is not None:
        # Izloči le drobce pravkar odcepljene šibke obrobe brez lastnega
        # izrazitega barvnega ali svetlostnega vrha.
        for i in np.unique(oznake[ob_rezu]):
            if not i or statistika[i, cv2.CC_STAT_AREA] > 18 * faktor_loc**2:
                continue
            x, y, dx, dy, _ = statistika[i]
            okno = np.s_[y : y + dy, x : x + dx]
            pike = oznake[okno] == i
            if (
                np.max(signal[okno][pike]) < 0.42 * referenca
                and np.max(padec_barva[okno][pike]) < 0.38 * referenca
                and np.min(b_lab[okno][pike]) > 136
            ):
                zavrni[i] = True
        del ob_rezu
    veljavne_oznake = np.zeros(st_oznak, dtype=bool)
    stevilo_odtisov = 0
    povrsina_kapljic_px = 0

    for i in range(1, st_oznak):
        if zavrni[i]:
            continue
        povrsina = int(statistika[i, cv2.CC_STAT_AREA])
        x0 = int(statistika[i, cv2.CC_STAT_LEFT])
        y0 = int(statistika[i, cv2.CC_STAT_TOP])
        sirina_komp = int(statistika[i, cv2.CC_STAT_WIDTH])
        visina_komp = int(statistika[i, cv2.CC_STAT_HEIGHT])

        daljsa_k = max(sirina_komp, visina_komp)
        krajsa_k = max(1, min(sirina_komp, visina_komp))
        je_podolgovat = (daljsa_k >= min_dolzina_podolgovat) and ((daljsa_k / float(krajsa_k)) >= 2.2)

        # Pri pragu malo nad enim pikslom lahko osrednja točka sega
        # v delno prekrite sosede pod pragom binarizacije.
        if povrsina < min_povrsina_px and not majhen_prag:
            continue
        komp_maska = oznake[y0 : y0 + visina_komp, x0 : x0 + sirina_komp] == i

        if (
            umerjeno
            and (majhen_prag or not je_podolgovat)
            and povrsina < max(prag_vecji_komp, 6 * povecava_povrsine)
            and ref_jedro_sig is not None
        ):
            y1_e = max(0, y0 - 1)
            y2_e = min(h, y0 + visina_komp + 1)
            x1_e = max(0, x0 - 1)
            x2_e = min(w, x0 + sirina_komp + 1)
            oz_okno = oznake[y1_e:y2_e, x1_e:x2_e]
            sig_okno = signal[y1_e:y2_e, x1_e:x2_e]
            komp_v_oknu = (oz_okno == i).astype(np.uint8)
            razsirjena = (cv2.dilate(komp_v_oknu, jedro_razsiritve) > 0) & (
                (oz_okno == 0) | (oz_okno == i)
            )
            if majhen_prag:
                # Iz okolice vštej le šibkejši prehod naše lise. Močan sosed
                # ali vrzel med dvema lisama ne smeta prispevati k njeni površini.
                vrh_komp = float(np.max(sig_okno[komp_v_oknu > 0]))
                robni_prag = max(0.28 * prag_drobni, 2.5 * sum_papirja)
                okolica = razsirjena & (oz_okno == 0) & (sig_okno >= robni_prag) & (sig_okno < vrh_komp)
                if (
                    povrsina < min_povrsina_px
                    and np.sum(sig_okno[okolica]) < (prag_fizicni - povrsina) * ref_jedro_sig
                ):
                    continue
                sig_polni = sig_okno[okolica | (komp_v_oknu > 0)]
                fwhm_px = np.count_nonzero(sig_okno[komp_v_oknu > 0] >= 0.50 * vrh_komp)
                dovolj_sirok = krajsa_k >= 3 and fwhm_px >= max(6, 5 * povecava_povrsine)
                dovolj_dolg = je_podolgovat and fwhm_px >= max(4, 4 * povecava_povrsine)
                # En piksel lahko prispeva največ eno enoto. Majhna toleranca
                # zajame izgube na robu signala pri vzorčenju drobnih odtisov.
                efektivna = float(np.sum(np.minimum(sig_polni, ref_jedro_sig))) / ref_jedro_sig
                if efektivna < (0.95 if povecava_povrsine > 1.05 else 0.92) * prag_fizicni and not (
                    dovolj_sirok or dovolj_dolg
                ):
                    continue
            else:
                sig_polni = sig_okno[razsirjena & (sig_okno >= prag_drobni)]
                efektivna_povrsina = float(np.sum(sig_polni)) / ref_jedro_sig
                vrh_komp = float(np.max(sig_polni)) if sig_polni.size else 0.0
                fwhm_px = int(np.sum(sig_polni >= (0.50 * vrh_komp)))
                je_sirok_bled_odtis = (
                    fwhm_px >= max(4, int(math.ceil(min_povrsina_px * 1.4)))
                    and daljsa_k >= 3
                    and krajsa_k >= 3
                )
                if efektivna_povrsina < (min_povrsina_px * 0.90) and not je_sirok_bled_odtis:
                    continue

        if ima_barvni_kontrast:
            barva_izsek = padec_barva[y0 : y0 + visina_komp, x0 : x0 + sirina_komp]
            if povrsina >= prag_vecji_komp:
                if float(np.mean(barva_izsek[komp_maska])) < prag_barva_komp:
                    continue
            else:
                # Drobni 50–150 μm odtisi: potrdi modri odtenek (tudi ob JPEG podvzorčenju) ali močan temen odtis
                y1_o = max(0, y0 - 1)
                y2_o = min(h, y0 + visina_komp + 1)
                x1_o = max(0, x0 - 1)
                x2_o = min(w, x0 + sirina_komp + 1)
                max_barva_okolica = float(np.max(padec_barva[y1_o:y2_o, x1_o:x2_o]))
                max_oster = float(
                    np.max(padec_oster[y0 : y0 + visina_komp, x0 : x0 + sirina_komp][komp_maska])
                )
                if max_barva_okolica < prag_barva_drobni and max_oster < (prag_jedro * 1.25):
                    continue

        veljavne_oznake[i] = True
        stevilo_odtisov += 1
        povrsina_kapljic_px += povrsina

    filtrirana_maska = np.where(veljavne_oznake[oznake], 255, 0).astype(np.uint8)
    pokritost_proc = round((povrsina_kapljic_px / skupni_piksli) * 100.0, 2)
    odtisi_na_cm2 = round(stevilo_odtisov / umeritev.povrsina_cm2, 2) if umerjeno else None
    return filtrirana_maska, stevilo_odtisov, odtisi_na_cm2, pokritost_proc


def obdelaj_listic(izvirnik, nacin, sirina_daljsa=False, obcutljivost=75):
    """Skupna pot za posamično in paketno obdelavo."""
    umeritev = umeri_listic(izvirnik, nacin, sirina_daljsa)
    slika = _prilagodi_locljivost_listica(izvirnik, umeritev)
    if umeritev:
        umeritev = umeritev.glede_na_masko(slika)
    maska, stevilo, gostota, pokritost = analiziraj_kapljice(slika, umeritev, obcutljivost)
    return slika, maska, umeritev, stevilo, gostota, pokritost


def preveri_poteze(poteze):
    """Koordinate so deleži poravnanega izreza, premer je delež krajše stranice."""
    if not isinstance(poteze, (tuple, list)) or len(poteze) > 160:
        raise ValueError("Preveč potez v izločitvi.")
    zapis = []
    for p in poteze:
        if not isinstance(p, (tuple, list)) or len(p) != 3 or p[0] not in ("oval", "izloci", "povrni"):
            raise ValueError("Neveljavna poteza.")
        tip, premer, xy = p
        if not isinstance(xy, (tuple, list)) or len(xy) % 2 or not 2 <= len(xy) <= 4000:
            raise ValueError("Neveljavne koordinate izločitve.")
        if tip == "oval" and len(xy) != 4:
            raise ValueError("Označite obe skrajni točki elipse.")
        if not all(isinstance(t, (int, float)) and 0 <= t <= 1 for t in (premer, *xy)):
            raise ValueError("Koordinate so zunaj lističa.")
        if not 0.005 <= premer <= 0.4:
            raise ValueError("Neveljavna velikost čopiča.")
        zapis.append((tip, premer, tuple(xy)))
    return tuple(zapis)


def _maska_izlocitve(slika, poteze):
    h, w = slika.shape[:2]
    izloceno = np.zeros((h, w), np.uint8)
    for tip, premer, xy in preveri_poteze(poteze):
        tocke = np.asarray(xy).reshape(-1, 2) * [w - 1, h - 1]
        if tip == "oval":
            sredina = tuple(tocke.mean(axis=0))
            osi = tuple(np.abs(tocke[1] - tocke[0]))
            if min(osi) >= 1:
                cv2.ellipse(izloceno, (sredina, osi, 0), 255, -1)
        else:
            barva = 255 if tip == "izloci" else 0
            r = max(1, round(0.5 * premer * min(h, w)))
            pts = np.rint(tocke).astype(np.int32)
            if len(pts) == 1:
                cv2.circle(izloceno, tuple(pts[0]), r, barva, -1)
            else:
                cv2.polylines(izloceno, [pts], False, barva, 2 * r)
    return cv2.bitwise_and(izloceno, _veljavna_maska(slika))


def upostevaj_izlocitev(rezultat, poteze):
    """Uporabi ročno označeno območje na že izmerjenem lističu, brez novega roba pri zaznavi."""
    slika, maska, u, n, g, p = rezultat
    podatki = {
        "Izločeno (%)": 0.0,
        "Izločeno (cm²)": 0.0 if u else None,
        "Št. odtisov pred izločitvijo": n,
        "Odtisi / cm² pred izločitvijo": g,
        "Pokritost pred izločitvijo (%)": p,
    }
    if not poteze:
        return rezultat, podatki, None
    izloceno = _maska_izlocitve(slika, poteze)
    manj = cv2.countNonZero(izloceno)
    if manj == 0:
        return rezultat, podatki, None
    prej = cv2.countNonZero(_veljavna_maska(slika))
    ostane = prej - manj
    if ostane <= 0:
        raise ValueError("Izločili ste celoten listič. Razveljavite zadnjo potezo ali počistite izbor.")

    # V preostanku enega odtisa po izločitvi lahko nastane več delov.
    # Ohranimo njegovo prvotno oznako, da se ne prišteje večkrat.
    st, oznake = cv2.connectedComponents(maska, connectivity=8)
    prizadeti = np.unique(oznake[izloceno > 0])
    oznake[izloceno > 0] = 0
    velikosti = np.bincount(oznake.ravel(), minlength=st)
    obdrzi = velikosti > 0
    obdrzi[0] = False
    if u:
        # Ne spreminjamo prvotne presoje praga pri nedotaknjenih odtisih.
        prag = prag_50_um(*u.merilo(slika.shape))
        obdrzi[prizadeti] &= velikosti[prizadeti] >= prag
        podatki["Izločeno (cm²)"] = u.povrsina_cm2 * manj / prej
        u = replace(u, povrsina_cm2=u.povrsina_cm2 * ostane / prej)
    nova_maska = obdrzi[oznake].astype(np.uint8) * 255
    podatki["Izločeno (%)"] = 100.0 * manj / prej
    n = int(np.count_nonzero(obdrzi))
    g = round(n / u.povrsina_cm2, 2) if u else None
    p = round(100.0 * cv2.countNonZero(nova_maska) / ostane, 2)
    return (slika, nova_maska, u, n, g, p), podatki, izloceno


def oznaci_izlocitev(prikaz, izloceno):
    """Turkizne črte označujejo izločeno površino tudi pri izvozu PNG."""
    if izloceno is None:
        return
    h, w = izloceno.shape
    y, x = np.ogrid[:h, :w]
    razmik = max(8, round(min(h, w) / 38))
    crte = ((x.astype(np.int32) + y.astype(np.int32)) % razmik) < max(2, razmik // 4)
    rob = cv2.subtract(izloceno, cv2.erode(izloceno, np.ones((3, 3), np.uint8)))
    prikaz[((izloceno > 0) & crte) | (rob > 0), :3] = [0, 230, 219]


def obarvaj_kapljice_rdece(izoliran_rgba, maska, prosojnost_proc):
    prosojnost_rdece = float(np.clip(prosojnost_proc / 100.0, 0.0, 1.0))
    rezultat = izoliran_rgba.copy()
    if prosojnost_rdece <= 0.0:
        return rezultat

    idx = maska > 0
    if not np.any(idx):
        return rezultat

    if rezultat.shape[2] == 4:
        rdeca_barva = np.array([255.0, 0.0, 0.0, 255.0], dtype=np.float32)
    else:
        rdeca_barva = np.array([255.0, 0.0, 0.0], dtype=np.float32)

    obarvani = (
        rezultat[idx].astype(np.float32) * (1.0 - prosojnost_rdece) + rdeca_barva * prosojnost_rdece
    )
    rezultat[idx] = np.clip(obarvani, 0.0, 255.0).astype(np.uint8)
    return rezultat


def prikaz_umerjanja(rgba, u):
    """Merilne črte so zunaj slike na zaslonu. Preneseni PNG nima oznak merila."""
    if u is None:
        return rgba
    # Delovni izrez je vedno poravnan z daljšo stranico vodoravno.
    slika = rgba
    h, w = slika.shape[:2]
    daljsa = u.nacin in ("standard", "dolzina") or u.sirina_daljsa
    krajsa = u.nacin == "standard" or (u.nacin == "sirina" and not u.sirina_daljsa)
    rob = max(36, round(w * 0.059))
    levo = 10
    vrh = rob if daljsa else 9
    # Tudi med merskimi črtami in papirjem ohranimo prosojnost in izvirno
    # ločljivost delovne slike. Bela obroba skena je tako vidna v celoti.
    podlaga = np.zeros((vrh + h + 9, levo + w + (rob if krajsa else 10), 4), np.uint8)
    podlaga[vrh : vrh + h, levo : levo + w] = slika

    def mera(pas, napis):
        visina, dolzina = pas.shape[:2]
        modra = (19, 146, 216, 255)
        d = max(1, round(visina / 28))
        y = visina - max(8, d + 3)
        cv2.line(pas, (0, y), (dolzina - 1, y), modra, d, cv2.LINE_AA)
        for x in (d, dolzina - d - 1):
            cv2.line(pas, (x, y - 6), (x, y + 6), modra, d, cv2.LINE_AA)
        velikost = min(visina / 60, dolzina / 146)
        (tw, _), _ = cv2.getTextSize(napis, cv2.FONT_HERSHEY_SIMPLEX, velikost, d)
        cv2.putText(
            pas,
            napis,
            ((dolzina - tw) // 2, visina - max(17, visina // 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            velikost,
            modra,
            d,
            cv2.LINE_AA,
        )

    if daljsa:
        mera(podlaga[:vrh, levo : levo + w], "26 mm" if u.sirina_daljsa else "76 mm")
    if krajsa:
        pas = podlaga[vrh : vrh + h, levo + w :]
        vodoravno = cv2.rotate(pas, cv2.ROTATE_90_COUNTERCLOCKWISE)
        mera(vodoravno, "26 mm")
        pas[:] = cv2.rotate(vodoravno, cv2.ROTATE_90_CLOCKWISE)
    return podlaga


@st.cache_data(max_entries=2, show_spinner=False)
def pripravi_png_slike(kljuc_analize, prosojnost_proc, _slika_z_odtisom):
    """Hitro ustvari bajte PNG za prenos kontrolne slike z označenimi odtisi."""
    buf = io.BytesIO()
    Image.fromarray(_slika_z_odtisom).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()
