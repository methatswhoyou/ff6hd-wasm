/* ff6hd-wasm — Touch Screen Controls & Screenshot/Save-State Bug Report Wrapper
 * Zero external dependencies. Loaded by both shell_mt.html (GitHub Pages) and shell.html.
 * Never captures or exports ROM bytes (only ROM title + CRC32 + save state + screenshot + metadata).
 */
(function () {
  'use strict';

  const REPO_ISSUES_URL = 'https://github.com/methatswhoyou/ff6hd-wasm/issues/new';

  // LakeSnes emu::Button bit indices (src/emu/snes_emulator.hpp)
  const BTN = {
    B: 0, Y: 1, Select: 2, Start: 3,
    Up: 4, Down: 5, Left: 6, Right: 7,
    A: 8, X: 9, L: 10, R: 11,
  };

  const CATEGORIES = [
    '3D / Geometry',
    'Opening / Intro',
    'Lighting / Colors',
    'Sprites',
    'Touch Controls',
    'Audio / Perf',
    'Other',
  ];

  // ---------------------------------------------------------------------------
  // 1. Console / Error Ring Buffer (last 60 entries for bug reports)
  // ---------------------------------------------------------------------------
  const logBuffer = [];
  function recordLog(level, args) {
    try {
      const msg = Array.from(args).map((a) => {
        if (typeof a === 'string') return a;
        if (a && a.message) return a.message;
        try { return JSON.stringify(a); } catch { return String(a); }
      }).join(' ');
      logBuffer.push({ t: new Date().toISOString(), level, msg: msg.slice(0, 400) });
      if (logBuffer.length > 60) logBuffer.shift();
    } catch (_) {}
  }

  const origError = console.error.bind(console);
  const origWarn = console.warn.bind(console);
  console.error = function () { recordLog('error', arguments); origError.apply(console, arguments); };
  console.warn = function () { recordLog('warn', arguments); origWarn.apply(console, arguments); };
  window.addEventListener('error', (e) => recordLog('pageerror', [e.message || String(e)]));
  window.addEventListener('unhandledrejection', (e) => recordLog('rejection', [e.reason ? (e.reason.message || String(e.reason)) : 'unknown']));

  // ---------------------------------------------------------------------------
  // 2. Pure-JS CRC32 + Uncompressed ZIP Builder (STORE method, zero deps)
  // ---------------------------------------------------------------------------
  const CRC_TABLE = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    CRC_TABLE[i] = c >>> 0;
  }

  function crc32(bytes) {
    let c = 0xFFFFFFFF;
    for (let i = 0; i < bytes.length; i++) {
      c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
    }
    return (c ^ 0xFFFFFFFF) >>> 0;
  }

  function u16(v, arr, o) { arr[o] = v & 0xFF; arr[o + 1] = (v >>> 8) & 0xFF; }
  function u32(v, arr, o) {
    arr[o] = v & 0xFF; arr[o + 1] = (v >>> 8) & 0xFF;
    arr[o + 2] = (v >>> 16) & 0xFF; arr[o + 3] = (v >>> 24) & 0xFF;
  }

  function buildZipBlob(files) {
    const enc = new TextEncoder();
    const parts = [];
    const central = [];
    let offset = 0;

    for (const f of files) {
      const nameBytes = enc.encode(f.name);
      const data = f.data instanceof Uint8Array ? f.data : enc.encode(String(f.data));
      const crc = crc32(data);

      // Local file header (30 bytes + name)
      const lh = new Uint8Array(30 + nameBytes.length);
      u32(0x04034B50, lh, 0);
      u16(20, lh, 4);           // version needed
      u16(0x0800, lh, 6);       // UTF-8 flag
      u16(0, lh, 8);            // STORE (no compression)
      u16(0, lh, 10); u16(0, lh, 12);
      u32(crc, lh, 14);
      u32(data.length, lh, 18);
      u32(data.length, lh, 22);
      u16(nameBytes.length, lh, 26);
      u16(0, lh, 28);
      lh.set(nameBytes, 30);

      parts.push(lh, data);

      // Central directory header (46 bytes + name)
      const ch = new Uint8Array(46 + nameBytes.length);
      u32(0x02014B50, ch, 0);
      u16(20, ch, 4); u16(20, ch, 6);
      u16(0x0800, ch, 8);
      u16(0, ch, 10);
      u16(0, ch, 12); u16(0, ch, 14);
      u32(crc, ch, 16);
      u32(data.length, ch, 20);
      u32(data.length, ch, 24);
      u16(nameBytes.length, ch, 28);
      u16(0, ch, 30); u16(0, ch, 32);
      u16(0, ch, 34); u16(0, ch, 36);
      u32(0, ch, 38);
      u32(offset, ch, 42);
      ch.set(nameBytes, 46);
      central.push(ch);

      offset += lh.length + data.length;
    }

    let cdSize = 0;
    for (const ch of central) cdSize += ch.length;
    const eocd = new Uint8Array(22);
    u32(0x06054B50, eocd, 0);
    u16(0, eocd, 4); u16(0, eocd, 6);
    u16(files.length, eocd, 8);
    u16(files.length, eocd, 10);
    u32(cdSize, eocd, 12);
    u32(offset, eocd, 16);
    u16(0, eocd, 20);

    return new Blob([...parts, ...central, eocd], { type: 'application/zip' });
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { a.remove(); URL.revokeObjectURL(url); }, 1000);
  }

  // ---------------------------------------------------------------------------
  // 3. Input Forwarding (Direct WASM atomic bitmask with keyboard fallback)
  // ---------------------------------------------------------------------------
  const buttonRefCounts = new Int32Array(12);
  const KEY_FALLBACK = {
    [BTN.Up]: 'ArrowUp', [BTN.Down]: 'ArrowDown', [BTN.Left]: 'ArrowLeft', [BTN.Right]: 'ArrowRight',
    [BTN.B]: 'z', [BTN.A]: 'x', [BTN.Y]: 'a', [BTN.X]: 's',
    [BTN.L]: 'd', [BTN.R]: 'c', [BTN.Start]: 'Enter', [BTN.Select]: 'Shift',
  };

  function sendButton(btn, pressed) {
    if (btn < 0 || btn > 11) return;
    if (typeof window.Module !== 'undefined' && typeof window.Module._ff6_player_set_button === 'function') {
      window.Module._ff6_player_set_button(btn, pressed ? 1 : 0);
    } else {
      const key = KEY_FALLBACK[btn];
      if (key) {
        window.dispatchEvent(new KeyboardEvent(pressed ? 'keydown' : 'keyup', { key }));
      }
    }
  }

  function setPointerButtons(activeMap, pointerId, nextBtns) {
    const prev = activeMap.get(pointerId) || [];
    const nextSet = new Set(nextBtns);
    const prevSet = new Set(prev);

    let changed = false;
    for (const b of prev) {
      if (!nextSet.has(b)) {
        buttonRefCounts[b] = Math.max(0, buttonRefCounts[b] - 1);
        if (buttonRefCounts[b] === 0) sendButton(b, false);
        changed = true;
      }
    }
    for (const b of nextBtns) {
      if (!prevSet.has(b)) {
        if (buttonRefCounts[b] === 0) {
          sendButton(b, true);
          if (navigator.vibrate) try { navigator.vibrate(8); } catch (_) {}
        }
        buttonRefCounts[b]++;
        changed = true;
      }
    }
    if (nextBtns.length > 0) activeMap.set(pointerId, nextBtns);
    else activeMap.delete(pointerId);
    if (changed) syncVisuals();
  }

  const buttonEls = {};
  function syncVisuals() {
    for (const [bStr, el] of Object.entries(buttonEls)) {
      const b = Number(bStr);
      el.classList.toggle('is-pressed', buttonRefCounts[b] > 0);
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Styles (mobile-first, touch-safe, unobtrusive dark glass aesthetic)
  // ---------------------------------------------------------------------------
  function injectStyles() {
    if (document.getElementById('ff6-wrapper-styles')) return;
    const style = document.createElement('style');
    style.id = 'ff6-wrapper-styles';
    style.textContent = `
      .ff6-btn-report {
        background: #2b1d2f !important;
        border-color: #9d4edd !important;
        color: #f3e8ff !important;
      }
      .ff6-btn-report:hover { border-color: #c77dff !important; }
      .ff6-btn-active {
        border-color: #4c8dff !important;
        background: #1a2d4f !important;
        color: #dbeafe !important;
      }

      /* Floating quick-capture button inside canvas wrapper */
      .canvas-wrap { position: relative; }
      #ff6-fab-report {
        position: absolute;
        top: 16px;
        right: 16px;
        z-index: 20;
        padding: 6px 10px;
        font-size: 12px;
        border-radius: 999px;
        background: rgba(23, 27, 36, 0.78);
        border: 1px solid rgba(199, 125, 255, 0.55);
        color: #f3e8ff;
        backdrop-filter: blur(6px);
        -webkit-backdrop-filter: blur(6px);
        touch-action: manipulation;
      }
      #ff6-fab-report:active { transform: scale(0.95); }

      /* Touch gamepad container */
      #ff6-touch-pad {
        display: none;
        user-select: none;
        -webkit-user-select: none;
        -webkit-touch-callout: none;
        touch-action: none;
        padding: 12px 10px 14px;
        background: #11151d;
        border: 1px solid #283042;
        border-radius: 12px;
        gap: 12px;
        flex-direction: column;
      }
      #ff6-touch-pad.is-visible { display: flex; }

      .ff6-tp-shoulders {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
      }
      .ff6-tp-mid-pills {
        display: flex;
        gap: 8px;
      }
      .ff6-tp-main {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding: 2px 4px;
      }

      .ff6-tp-pill {
        min-width: 58px;
        padding: 8px 14px;
        border-radius: 999px;
        border: 1px solid rgba(143, 155, 179, 0.4);
        background: rgba(32, 39, 54, 0.85);
        color: #e6ecf5;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-align: center;
        touch-action: none;
      }
      .ff6-tp-pill.is-pressed {
        background: #4c8dff;
        border-color: #93c5fd;
        color: #0b1120;
      }

      /* 8-way D-Pad */
      #ff6-dpad {
        position: relative;
        width: 144px;
        height: 144px;
        flex: 0 0 144px;
        touch-action: none;
      }
      .ff6-dpad-arm {
        position: absolute;
        background: rgba(32, 39, 54, 0.9);
        border: 1px solid rgba(143, 155, 179, 0.35);
        border-radius: 10px;
        pointer-events: none;
      }
      .ff6-dpad-h { left: 0; top: 48px; width: 144px; height: 48px; }
      .ff6-dpad-v { left: 48px; top: 0; width: 48px; height: 144px; }
      .ff6-dpad-dir {
        position: absolute;
        width: 48px;
        height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #cbd5e1;
        font-size: 16px;
        pointer-events: none;
        border-radius: 8px;
      }
      .ff6-dpad-dir.is-pressed {
        background: rgba(76, 141, 255, 0.88);
        color: #0b1120;
      }
      .ff6-dpad-up { left: 48px; top: 0; }
      .ff6-dpad-down { left: 48px; top: 96px; }
      .ff6-dpad-left { left: 0; top: 48px; }
      .ff6-dpad-right { left: 96px; top: 48px; }
      .ff6-dpad-hub {
        position: absolute;
        left: 56px; top: 56px;
        width: 32px; height: 32px;
        border-radius: 50%;
        background: #171b24;
        border: 1px solid rgba(143, 155, 179, 0.25);
        pointer-events: none;
      }

      /* ABXY Diamond */
      #ff6-abxy {
        position: relative;
        width: 148px;
        height: 148px;
        flex: 0 0 148px;
        touch-action: none;
      }
      .ff6-face-btn {
        position: absolute;
        width: 50px;
        height: 50px;
        border-radius: 50%;
        border: 1px solid rgba(226, 232, 240, 0.38);
        background: rgba(38, 46, 66, 0.92);
        color: #f8fafc;
        font-weight: 700;
        font-size: 15px;
        display: flex;
        align-items: center;
        justify-content: center;
        pointer-events: none;
        transition: transform 0.05s ease, background 0.05s ease;
      }
      .ff6-face-btn[data-btn="8"] { right: 0; top: 49px; border-color: rgba(248, 113, 113, 0.65); }   /* A */
      .ff6-face-btn[data-btn="0"] { left: 49px; bottom: 0; border-color: rgba(250, 204, 21, 0.65); } /* B */
      .ff6-face-btn[data-btn="9"] { left: 49px; top: 0; border-color: rgba(96, 165, 250, 0.65); }    /* X */
      .ff6-face-btn[data-btn="1"] { left: 0; top: 49px; border-color: rgba(52, 211, 153, 0.65); }    /* Y */
      .ff6-face-btn.is-pressed {
        transform: scale(0.92);
        background: #4c8dff;
        border-color: #dbeafe;
        color: #0b1120;
      }

      /* Fullscreen / wide landscape overlay mode */
      .shell.is-fullscreen {
        max-width: none !important;
        width: 100vw;
        height: 100dvh;
        padding: 0;
        margin: 0;
        background: #000;
        position: relative;
        gap: 0;
        justify-content: center;
      }
      .shell.is-fullscreen header,
      .shell.is-fullscreen .toolbar,
      .shell.is-fullscreen .controls-legend,
      .shell.is-fullscreen textarea#output {
        display: none !important;
      }
      .shell.is-fullscreen .canvas-wrap {
        flex: 1;
        border: none;
        border-radius: 0;
        padding: 0;
        align-items: center;
        background: #000;
      }
      .shell.is-fullscreen canvas {
        max-width: 100vw;
        max-height: 100dvh;
        width: auto;
        height: 100%;
      }
      .shell.is-fullscreen #ff6-touch-pad.is-visible {
        position: fixed;
        inset: auto 0 0 0;
        background: transparent;
        border: none;
        padding: 12px 18px 18px;
        z-index: 30;
        pointer-events: none;
      }
      .shell.is-fullscreen #ff6-touch-pad.is-visible > * > * { pointer-events: auto; }
      .shell.is-fullscreen .ff6-dpad-arm,
      .shell.is-fullscreen .ff6-face-btn,
      .shell.is-fullscreen .ff6-tp-pill {
        opacity: 0.72;
      }
      #ff6-fs-exit {
        display: none;
        position: fixed;
        top: 12px;
        left: 12px;
        z-index: 35;
        padding: 6px 12px;
        font-size: 12px;
        border-radius: 999px;
        background: rgba(23, 27, 36, 0.78);
        border: 1px solid rgba(143, 155, 179, 0.45);
        color: #e6ecf5;
      }
      .shell.is-fullscreen #ff6-fs-exit { display: inline-flex; }

      /* Bug Report Modal */
      #ff6-bug-backdrop {
        display: none;
        position: fixed;
        inset: 0;
        z-index: 1000;
        background: rgba(5, 8, 14, 0.78);
        backdrop-filter: blur(4px);
        -webkit-backdrop-filter: blur(4px);
        align-items: center;
        justify-content: center;
        padding: 12px;
      }
      #ff6-bug-backdrop.is-open { display: flex; }
      .ff6-bug-modal {
        width: 100%;
        max-width: 620px;
        max-height: 92dvh;
        overflow-y: auto;
        background: #141923;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px;
        display: flex;
        flex-direction: column;
        gap: 12px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.6);
      }
      .ff6-bug-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
      }
      .ff6-bug-header h2 {
        margin: 0;
        font-size: 16px;
        color: #f8fafc;
      }
      .ff6-bug-preview-wrap {
        background: #07090d;
        border: 1px solid #283042;
        border-radius: 10px;
        padding: 8px;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 6px;
      }
      #ff6-bug-preview {
        max-width: 100%;
        max-height: 240px;
        width: auto;
        height: auto;
        image-rendering: pixelated;
        border-radius: 4px;
        background: #000;
      }
      .ff6-bug-meta-line {
        font-size: 11px;
        color: #94a3b8;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        text-align: center;
        word-break: break-word;
      }
      .ff6-bug-cats {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
      }
      .ff6-bug-cat {
        padding: 5px 10px;
        font-size: 12px;
        border-radius: 999px;
        background: #1e293b;
        border: 1px solid #334155;
        color: #cbd5e1;
      }
      .ff6-bug-cat.is-selected {
        background: #4c1d95;
        border-color: #c084fc;
        color: #f5f3ff;
      }
      #ff6-bug-comment {
        width: 100%;
        min-height: 82px;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #334155;
        background: #0b0e14;
        color: #f1f5f9;
        font-family: inherit;
        font-size: 14px;
        resize: vertical;
      }
      .ff6-bug-check {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13px;
        color: #e2e8f0;
      }
      .ff6-bug-actions {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
      }
      .ff6-bug-actions button {
        flex: 1 1 160px;
        padding: 9px 12px;
        font-weight: 600;
      }
      .ff6-btn-primary {
        background: #2563eb !important;
        border-color: #60a5fa !important;
        color: #fff !important;
      }
      .ff6-btn-github {
        background: #1f2937 !important;
        border-color: #9ca3af !important;
        color: #f9fafb !important;
      }
      #ff6-bug-json {
        background: #0b0e14;
        border: 1px solid #283042;
        border-radius: 8px;
        padding: 8px;
        font-size: 11px;
        color: #a5f3fc;
        overflow-x: auto;
        max-height: 150px;
        margin: 0;
        white-space: pre-wrap;
        word-break: break-word;
      }
      .ff6-bug-toast {
        font-size: 12px;
        color: #34d399;
        min-height: 16px;
      }

      #ff6-bug-preview { display: none; }
      #ff6-bug-preview[src] { display: block; }

      @media (max-width: 640px) {
        body { padding: 6px; }
        .shell { gap: 6px; }
        header { padding: 6px 10px; gap: 6px; }
        h1 { font-size: 13px; }
        .toolbar {
          flex-wrap: nowrap !important;
          overflow-x: auto;
          -webkit-overflow-scrolling: touch;
          padding-bottom: 2px;
        }
        .toolbar button {
          flex: 0 0 auto;
          padding: 6px 10px;
          font-size: 12px;
          white-space: nowrap;
        }
        .canvas-wrap { padding: 4px; }
        #ff6-touch-pad { padding: 8px 8px 10px; gap: 8px; }
        #ff6-dpad { width: 132px; height: 132px; flex: 0 0 132px; }
        .ff6-dpad-h { top: 44px; width: 132px; height: 44px; }
        .ff6-dpad-v { left: 44px; width: 44px; height: 132px; }
        .ff6-dpad-dir { width: 44px; height: 44px; }
        .ff6-dpad-up { left: 44px; top: 0; }
        .ff6-dpad-down { left: 44px; top: 88px; }
        .ff6-dpad-left { left: 0; top: 44px; }
        .ff6-dpad-right { left: 88px; top: 44px; }
        .ff6-dpad-hub { left: 52px; top: 52px; width: 28px; height: 28px; }
        #ff6-abxy { width: 136px; height: 136px; flex: 0 0 136px; }
        .ff6-face-btn { width: 46px; height: 46px; font-size: 14px; }
        .ff6-face-btn[data-btn="8"] { right: 0; top: 45px; }
        .ff6-face-btn[data-btn="0"] { left: 45px; bottom: 0; }
        .ff6-face-btn[data-btn="9"] { left: 45px; top: 0; }
        .ff6-face-btn[data-btn="1"] { left: 0; top: 45px; }
      }
    `;
    document.head.appendChild(style);
  }

  // ---------------------------------------------------------------------------
  // 5. Build Touch Gamepad & Wire Multi-Touch Events
  // ---------------------------------------------------------------------------
  function buildTouchPad(shell, canvasWrap) {
    const pad = document.createElement('div');
    pad.id = 'ff6-touch-pad';
    pad.setAttribute('aria-label', 'Touch screen game controls');
    pad.innerHTML = `
      <div class="ff6-tp-shoulders">
        <button type="button" class="ff6-tp-pill" data-pill-btn="${BTN.L}">L</button>
        <div class="ff6-tp-mid-pills">
          <button type="button" class="ff6-tp-pill" data-pill-btn="${BTN.Select}">SELECT</button>
          <button type="button" class="ff6-tp-pill" data-pill-btn="${BTN.Start}">START</button>
        </div>
        <button type="button" class="ff6-tp-pill" data-pill-btn="${BTN.R}">R</button>
      </div>
      <div class="ff6-tp-main">
        <div id="ff6-dpad" role="group" aria-label="D-Pad">
          <div class="ff6-dpad-arm ff6-dpad-h"></div>
          <div class="ff6-dpad-arm ff6-dpad-v"></div>
          <div class="ff6-dpad-dir ff6-dpad-up" data-dir-btn="${BTN.Up}">&#9650;</div>
          <div class="ff6-dpad-dir ff6-dpad-down" data-dir-btn="${BTN.Down}">&#9660;</div>
          <div class="ff6-dpad-dir ff6-dpad-left" data-dir-btn="${BTN.Left}">&#9664;</div>
          <div class="ff6-dpad-dir ff6-dpad-right" data-dir-btn="${BTN.Right}">&#9654;</div>
          <div class="ff6-dpad-hub"></div>
        </div>
        <div id="ff6-abxy" role="group" aria-label="Action buttons">
          <div class="ff6-face-btn" data-btn="${BTN.X}">X</div>
          <div class="ff6-face-btn" data-btn="${BTN.Y}">Y</div>
          <div class="ff6-face-btn" data-btn="${BTN.A}">A</div>
          <div class="ff6-face-btn" data-btn="${BTN.B}">B</div>
        </div>
      </div>
    `;
    canvasWrap.insertAdjacentElement('afterend', pad);

    pad.querySelectorAll('[data-dir-btn]').forEach((el) => { buttonEls[el.dataset.dirBtn] = el; });
    pad.querySelectorAll('[data-btn]').forEach((el) => { buttonEls[el.dataset.btn] = el; });
    pad.querySelectorAll('[data-pill-btn]').forEach((el) => { buttonEls[el.dataset.pillBtn] = el; });

    // Multi-touch 8-way D-Pad
    const dpad = pad.querySelector('#ff6-dpad');
    const dpadPointers = new Map();
    function dpadButtonsAt(clientX, clientY) {
      const r = dpad.getBoundingClientRect();
      const dx = (clientX - (r.left + r.width / 2)) / (r.width / 2);
      const dy = (clientY - (r.top + r.height / 2)) / (r.height / 2);
      const dist = Math.hypot(dx, dy);
      if (dist < 0.22) return [];
      const angle = Math.atan2(dy, dx) * (180 / Math.PI);
      const btns = [];
      if (angle > -67.5 && angle < 67.5) btns.push(BTN.Right);
      if (angle > 112.5 || angle < -112.5) btns.push(BTN.Left);
      if (angle > 22.5 && angle < 157.5) btns.push(BTN.Down);
      if (angle < -22.5 && angle > -157.5) btns.push(BTN.Up);
      return btns;
    }
    dpad.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      try { dpad.setPointerCapture(e.pointerId); } catch (_) {}
      setPointerButtons(dpadPointers, e.pointerId, dpadButtonsAt(e.clientX, e.clientY));
    });
    dpad.addEventListener('pointermove', (e) => {
      if (!dpadPointers.has(e.pointerId)) return;
      e.preventDefault();
      setPointerButtons(dpadPointers, e.pointerId, dpadButtonsAt(e.clientX, e.clientY));
    });
    const dpadRelease = (e) => { setPointerButtons(dpadPointers, e.pointerId, []); };
    dpad.addEventListener('pointerup', dpadRelease);
    dpad.addEventListener('pointercancel', dpadRelease);

    // Multi-touch ABXY diamond (supports sliding between buttons!)
    const abxy = pad.querySelector('#ff6-abxy');
    const abxyPointers = new Map();
    const faceNodes = Array.from(abxy.querySelectorAll('.ff6-face-btn'));
    function abxyButtonsAt(clientX, clientY) {
      const hits = [];
      for (const node of faceNodes) {
        const r = node.getBoundingClientRect();
        const cx = r.left + r.width / 2;
        const cy = r.top + r.height / 2;
        if (Math.hypot(clientX - cx, clientY - cy) <= r.width * 0.68) {
          hits.push(Number(node.dataset.btn));
        }
      }
      return hits;
    }
    abxy.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      try { abxy.setPointerCapture(e.pointerId); } catch (_) {}
      setPointerButtons(abxyPointers, e.pointerId, abxyButtonsAt(e.clientX, e.clientY));
    });
    abxy.addEventListener('pointermove', (e) => {
      if (!abxyPointers.has(e.pointerId)) return;
      e.preventDefault();
      setPointerButtons(abxyPointers, e.pointerId, abxyButtonsAt(e.clientX, e.clientY));
    });
    const abxyRelease = (e) => { setPointerButtons(abxyPointers, e.pointerId, []); };
    abxy.addEventListener('pointerup', abxyRelease);
    abxy.addEventListener('pointercancel', abxyRelease);

    // L / R / Select / Start pills
    const pillPointers = new Map();
    pad.querySelectorAll('[data-pill-btn]').forEach((el) => {
      const btn = Number(el.dataset.pillBtn);
      el.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        try { el.setPointerCapture(e.pointerId); } catch (_) {}
        setPointerButtons(pillPointers, e.pointerId, [btn]);
      });
      const rel = (e) => { setPointerButtons(pillPointers, e.pointerId, []); };
      el.addEventListener('pointerup', rel);
      el.addEventListener('pointercancel', rel);
    });

    // Auto-show on touch devices, respect manual toggle stored in localStorage
    const isTouchDevice = () =>
      (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
      ('ontouchstart' in window) ||
      (navigator.maxTouchPoints > 0);
    let visible = isTouchDevice();
    try {
      const saved = localStorage.getItem('ff6_touch_pad');
      if (saved === '1') visible = true;
      else if (saved === '0') visible = false;
    } catch (_) {}

    const setVisible = (v) => {
      visible = !!v;
      pad.classList.toggle('is-visible', visible);
      const toggleBtn = document.getElementById('btn-touch-toggle');
      if (toggleBtn) toggleBtn.classList.toggle('ff6-btn-active', visible);
      try { localStorage.setItem('ff6_touch_pad', visible ? '1' : '0'); } catch (_) {}
    };
    setVisible(visible);

    return { toggle: () => setVisible(!visible), setVisible, isVisible: () => visible };
  }

  // ---------------------------------------------------------------------------
  // 6. Bug Report Modal (Screenshot + Comment + Save State + Metadata Bundle)
  // ---------------------------------------------------------------------------
  const captureState = {
    meta: null,
    stateBytes: null,
    pngBlob: null,
    pngWidth: 0,
    pngHeight: 0,
    gotMeta: false,
    gotState: false,
    gotPixels: false,
    selectedCategory: CATEGORIES[0],
    timeoutId: null,
  };

  let modalEls = null;

  function buildBugModal() {
    const backdrop = document.createElement('div');
    backdrop.id = 'ff6-bug-backdrop';
    backdrop.innerHTML = `
      <div class="ff6-bug-modal" role="dialog" aria-modal="true" aria-labelledby="ff6-bug-title">
        <div class="ff6-bug-header">
          <h2 id="ff6-bug-title">Capture Screenshot &amp; Bug Report</h2>
          <button type="button" id="ff6-bug-close">Close</button>
        </div>
        <div class="ff6-bug-preview-wrap">
          <img id="ff6-bug-preview" alt="Captured screenshot preview" />
          <div id="ff6-bug-meta-line" class="ff6-bug-meta-line">Capturing current frame &amp; save state...</div>
        </div>
        <div id="ff6-bug-cats" class="ff6-bug-cats"></div>
        <textarea id="ff6-bug-comment" placeholder="Describe what looks wrong or what you expected (e.g. 'Roof is flat on the right house', 'Intro lighting too dark')..."></textarea>
        <label class="ff6-bug-check">
          <input type="checkbox" id="ff6-bug-inc-state" checked />
          <span id="ff6-bug-state-label">Include Save State (.state) for exact 1:1 reproduction (no ROM data included)</span>
        </label>
        <div class="ff6-bug-actions">
          <button type="button" id="ff6-bug-download" class="ff6-btn-primary">Download Report (.zip)</button>
          <button type="button" id="ff6-bug-copy">Copy Summary</button>
          <button type="button" id="ff6-bug-github" class="ff6-btn-github">Open GitHub Issue</button>
        </div>
        <div id="ff6-bug-toast" class="ff6-bug-toast"></div>
        <details>
          <summary style="cursor:pointer;font-size:12px;color:#94a3b8;">Inspect captured diagnostic metadata</summary>
          <pre id="ff6-bug-json"></pre>
        </details>
      </div>
    `;
    document.body.appendChild(backdrop);

    const catsWrap = backdrop.querySelector('#ff6-bug-cats');
    CATEGORIES.forEach((cat) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ff6-bug-cat' + (cat === captureState.selectedCategory ? ' is-selected' : '');
      b.textContent = cat;
      b.addEventListener('click', () => {
        captureState.selectedCategory = cat;
        catsWrap.querySelectorAll('.ff6-bug-cat').forEach((n) => n.classList.toggle('is-selected', n === b));
      });
      catsWrap.appendChild(b);
    });

    modalEls = {
      backdrop,
      preview: backdrop.querySelector('#ff6-bug-preview'),
      metaLine: backdrop.querySelector('#ff6-bug-meta-line'),
      comment: backdrop.querySelector('#ff6-bug-comment'),
      incState: backdrop.querySelector('#ff6-bug-inc-state'),
      stateLabel: backdrop.querySelector('#ff6-bug-state-label'),
      jsonPre: backdrop.querySelector('#ff6-bug-json'),
      toast: backdrop.querySelector('#ff6-bug-toast'),
    };

    const close = () => backdrop.classList.remove('is-open');
    backdrop.querySelector('#ff6-bug-close').addEventListener('click', close);
    backdrop.addEventListener('click', (e) => { if (e.target === backdrop) close(); });

    backdrop.querySelector('#ff6-bug-download').addEventListener('click', async () => {
      const bundle = buildReportData();
      const files = [
        { name: 'report.json', data: JSON.stringify(bundle.json, null, 2) },
        { name: 'report.md', data: bundle.markdown },
      ];
      if (captureState.pngBlob) {
        files.push({ name: 'screenshot.png', data: new Uint8Array(await captureState.pngBlob.arrayBuffer()) });
      }
      if (modalEls.incState.checked && captureState.stateBytes && captureState.stateBytes.length > 0) {
        files.push({ name: 'savestate.state', data: captureState.stateBytes });
      }
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const mapTag = (bundle.json.snes && bundle.json.snes.mapId) ? bundle.json.snes.mapId : (bundle.json.snes?.sceneMode || 'frame');
      const fname = `ff6hd-bug-${mapTag}-${stamp}.zip`;
      triggerDownload(buildZipBlob(files), fname);
      modalEls.toast.textContent = `Downloaded ${fname} (${files.length} files — attach or upload it in chat / GitHub!)`;
    });

    backdrop.querySelector('#ff6-bug-copy').addEventListener('click', async () => {
      const bundle = buildReportData();
      try {
        await navigator.clipboard.writeText(bundle.markdown);
        modalEls.toast.textContent = 'Copied Markdown report summary to clipboard.';
      } catch (_) {
        modalEls.comment.focus();
        modalEls.toast.textContent = 'Clipboard unavailable — download the .zip bundle instead.';
      }
    });

    backdrop.querySelector('#ff6-bug-github').addEventListener('click', () => {
      const bundle = buildReportData();
      const mapTag = (bundle.json.snes && bundle.json.snes.mapId) ? ` ${bundle.json.snes.mapId}` : '';
      const modeTag = bundle.json.snes?.sceneMode || 'Unknown';
      const firstLine = (modalEls.comment.value || '').trim().split('\n')[0].slice(0, 60);
      const title = `[${captureState.selectedCategory}] ${modeTag}${mapTag}${firstLine ? ': ' + firstLine : ''}`;
      const body = bundle.markdown + '\n\n> Attach your downloaded `ff6hd-bug-*.zip` (contains `screenshot.png` + `savestate.state`).';
      const url = `${REPO_ISSUES_URL}?title=${encodeURIComponent(title)}&body=${encodeURIComponent(body.slice(0, 5000))}`;
      window.open(url, '_blank', 'noopener,noreferrer');
      modalEls.toast.textContent = 'Opened GitHub Issue form — drag in the downloaded .zip bundle!';
    });
  }

  function buildReportData() {
    const comment = (modalEls?.comment?.value || '').trim();
    const snes = captureState.meta || (window.__ff6PlayerStats ? { ...window.__ff6PlayerStats } : {});
    const includeState = !!(modalEls?.incState?.checked && captureState.stateBytes && captureState.stateBytes.length > 0);
    const json = {
      schemaVersion: 1,
      timestamp: new Date().toISOString(),
      category: captureState.selectedCategory,
      comment,
      pageUrl: location.href,
      userAgent: navigator.userAgent,
      viewport: { width: window.innerWidth, height: window.innerHeight, dpr: window.devicePixelRatio || 1 },
      hasScreenshot: !!captureState.pngBlob,
      screenshotSize: captureState.pngBlob ? `${captureState.pngWidth}x${captureState.pngHeight}` : null,
      saveStateIncluded: includeState,
      saveStateBytes: includeState ? captureState.stateBytes.length : 0,
      snes,
      recentLogs: logBuffer.slice(-25),
    };

    const mdLines = [
      `## FF6 HD-2D Bug Report`,
      `- **Category:** ${captureState.selectedCategory}`,
      `- **Scene:** \`${snes.sceneMode || 'unknown'}\` | **Map:** \`${snes.mapId || 'n/a'}\` | **Frame:** \`${snes.emuFrames ?? snes.frames ?? 0}\``,
      `- **ROM:** \`${snes.romTitle || 'none'}\` (CRC32: \`${snes.romCrc32 || '00000000'}\`, no ROM bytes included)`,
      `- **Mode:** HD-2D=\`${snes.hd2d}\`, MT=\`${snes.threaded}\`, COI=\`${window.crossOriginIsolated}\`, FPS=\`${Number(snes.fps || 0).toFixed(1)}\`, wgpuErrors=\`${snes.wgpuErrors || 0}\``,
      `- **Save State:** ${includeState ? `included (\`${captureState.stateBytes.length}\` bytes)` : 'not included'}`,
      `- **Screenshot:** ${captureState.pngBlob ? `\`screenshot.png\` (${captureState.pngWidth}x${captureState.pngHeight})` : 'unavailable'}`,
      ``,
      `### Comment`,
      comment || '_(no comment provided)_',
      ``,
      `### Repro Metadata`,
      '```json',
      JSON.stringify(snes, null, 2),
      '```',
    ];
    if (logBuffer.length > 0) {
      mdLines.push('', '### Recent Warnings / Errors', '```');
      for (const l of logBuffer.slice(-10)) {
        mdLines.push(`[${l.level}] ${l.msg}`);
      }
      mdLines.push('```');
    }
    return { json, markdown: mdLines.join('\n') };
  }

  function refreshBugModalMeta() {
    if (!modalEls) return;
    const s = captureState.meta || {};
    const stateLen = captureState.stateBytes ? captureState.stateBytes.length : 0;
    const parts = [
      `mode=${s.sceneMode || '?'}`,
      s.mapId ? `map=${s.mapId}` : null,
      `f=${s.emuFrames ?? s.frames ?? 0}`,
      s.scrollX1 !== undefined ? `s1=(${s.scrollX1},${s.scrollY1})` : null,
      s.bg1tm ? `tm=(${s.bg1tm},${s.bg2tm})` : null,
      stateLen > 0 ? `state=${Math.round(stateLen / 1024)}KB` : 'state=none',
      (captureState.gotPixels && !captureState.pngBlob) ? 'screenshot unavailable on this GPU driver' : null,
    ].filter(Boolean);
    modalEls.metaLine.textContent = parts.join(' | ');
    if (stateLen > 0) {
      modalEls.stateLabel.textContent = `Include Save State (.state, ${Math.round(stateLen / 1024)} KB) for exact 1:1 reproduction (no ROM data)`;
      modalEls.incState.disabled = false;
    } else {
      modalEls.stateLabel.textContent = 'Save State unavailable (load a ROM first)';
      modalEls.incState.disabled = true;
      modalEls.incState.checked = false;
    }
    modalEls.jsonPre.textContent = JSON.stringify(buildReportData().json, null, 2);
  }

  function rgbaToPngBlob(rgba, w, h) {
    return new Promise((resolve) => {
      try {
        if (!rgba || rgba.length !== w * h * 4) { resolve(null); return; }
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        const ctx = c.getContext('2d');
        const clamped = new Uint8ClampedArray(rgba);
        const img = new ImageData(clamped, w, h);
        ctx.putImageData(img, 0, 0);
        c.toBlob((blob) => resolve(blob), 'image/png');
      } catch (e) {
        console.error('rgbaToPngBlob failed:', e);
        resolve(null);
      }
    });
  }

  function startBugCapture() {
    if (!modalEls) buildBugModal();
    captureState.meta = null;
    captureState.stateBytes = null;
    captureState.pngBlob = null;
    captureState.gotMeta = false;
    captureState.gotState = false;
    captureState.gotPixels = false;
    modalEls.toast.textContent = '';
    modalEls.preview.removeAttribute('src');
    modalEls.metaLine.textContent = 'Capturing WebGPU frame, metadata & save state...';
    modalEls.backdrop.classList.add('is-open');

    if (typeof window.Module !== 'undefined' && typeof window.Module._ff6_player_request_bug_capture === 'function') {
      window.Module._ff6_player_request_bug_capture();
      if (captureState.timeoutId) clearTimeout(captureState.timeoutId);
      captureState.timeoutId = setTimeout(() => {
        if (!captureState.gotPixels) {
          modalEls.metaLine.textContent = 'Frame capture timed out — metadata & comment can still be exported.';
          refreshBugModalMeta();
        }
      }, 4000);
    } else {
      // Fallback before WASM finishes initializing
      captureState.meta = window.__ff6PlayerStats || { sceneMode: 'Initializing' };
      refreshBugModalMeta();
    }
  }

  // Callbacks invoked from C++ EM_JS
  window.__ff6OpenBugReport = startBugCapture;
  window.__ff6OnBugMeta = (jsonStr) => {
    try { captureState.meta = JSON.parse(jsonStr); } catch (_) { captureState.meta = { raw: jsonStr }; }
    captureState.gotMeta = true;
    refreshBugModalMeta();
  };
  window.__ff6OnBugState = (bytes) => {
    captureState.stateBytes = (bytes && bytes.length > 0) ? bytes : null;
    captureState.gotState = true;
    if (modalEls && captureState.stateBytes) modalEls.incState.checked = true;
    refreshBugModalMeta();
  };
  window.__ff6OnBugPixels = async (rgba, w, h) => {
    if (captureState.timeoutId) { clearTimeout(captureState.timeoutId); captureState.timeoutId = null; }
    captureState.pngWidth = w;
    captureState.pngHeight = h;
    const blob = await rgbaToPngBlob(rgba, w, h);
    captureState.pngBlob = blob;
    captureState.gotPixels = true;
    if (blob && modalEls) {
      if (modalEls.preview.dataset.url) URL.revokeObjectURL(modalEls.preview.dataset.url);
      const url = URL.createObjectURL(blob);
      modalEls.preview.dataset.url = url;
      modalEls.preview.src = url;
      refreshBugModalMeta();
    } else if (modalEls) {
      refreshBugModalMeta();
    }
  };

  // Expose helper for automated tests & console debugging
  window.__ff6BugCapture = { open: startBugCapture, getState: () => captureState, buildReportData };

  // ---------------------------------------------------------------------------
  // 7. Wire Toolbar Buttons, Drag/Drop .state Files & Fullscreen Exit
  // ---------------------------------------------------------------------------
  function initWrapper() {
    injectStyles();
    const shell = document.querySelector('.shell');
    const toolbar = document.querySelector('.toolbar');
    const canvasWrap = document.querySelector('.canvas-wrap');
    if (!shell || !toolbar || !canvasWrap) return;

    const touch = buildTouchPad(shell, canvasWrap);

    const addBtn = (id, text, cls, onClick) => {
      let b = document.getElementById(id);
      if (!b) {
        b = document.createElement('button');
        b.id = id;
        b.type = 'button';
        b.textContent = text;
        if (cls) b.className = cls;
        toolbar.appendChild(b);
      }
      b.addEventListener('click', onClick);
      return b;
    };

    const touchBtn = addBtn('btn-touch-toggle', 'Touch Pad', touch.isVisible() ? 'ff6-btn-active' : '', () => {
      touch.toggle();
    });
    touchBtn.classList.toggle('ff6-btn-active', touch.isVisible());

    addBtn('btn-load-state-file', 'Load .state', '', () => {
      if (typeof window.Module !== 'undefined' && typeof window.Module._ff6_player_open_state === 'function') {
        window.Module.ccall('ff6_player_open_state', null, [], []);
      }
    });

    addBtn('btn-fullscreen', 'Fullscreen', '', () => {
      const entering = !shell.classList.contains('is-fullscreen');
      shell.classList.toggle('is-fullscreen', entering);
      if (entering) {
        touch.setVisible(true);
        if (shell.requestFullscreen) shell.requestFullscreen().catch(() => {});
      } else if (document.fullscreenElement && document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      }
    });

    addBtn('btn-report-bug', 'Report Bug (F8)', 'ff6-btn-report', startBugCapture);

    // Floating quick-capture & exit-fullscreen buttons for touch/fullscreen play
    const fabReport = document.createElement('button');
    fabReport.id = 'ff6-fab-report';
    fabReport.type = 'button';
    fabReport.textContent = 'Bug / Shot';
    fabReport.title = 'Capture screenshot + save state bug report (F8)';
    fabReport.addEventListener('click', startBugCapture);
    canvasWrap.appendChild(fabReport);

    const exitFs = document.createElement('button');
    exitFs.id = 'ff6-fs-exit';
    exitFs.type = 'button';
    exitFs.textContent = 'Exit Fullscreen';
    exitFs.addEventListener('click', () => {
      shell.classList.remove('is-fullscreen');
      if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
    });
    shell.appendChild(exitFs);

    document.addEventListener('fullscreenchange', () => {
      if (!document.fullscreenElement) shell.classList.remove('is-fullscreen');
    });

    // Support dragging & dropping a .state file onto the canvas to reproduce a bug report
    canvasWrap.addEventListener('drop', async (e) => {
      const files = e.dataTransfer ? Array.from(e.dataTransfer.files) : [];
      const stateFile = files.find((f) => /\.state$/i.test(f.name));
      if (!stateFile) return;
      e.preventDefault();
      e.stopPropagation();
      if (typeof window.Module === 'undefined' ||
          typeof window.Module._ff6_player_load_state_bytes !== 'function' ||
          typeof window.Module._malloc !== 'function') {
        return;
      }
      const bytes = new Uint8Array(await stateFile.arrayBuffer());
      const heap = (window.Module && window.Module.HEAPU8) || (typeof HEAPU8 !== 'undefined' ? HEAPU8 : null);
      if (!heap) {
        if (window.Module && typeof window.Module.printErr === 'function') {
          window.Module.printErr('Wasm heap is not ready for loading .state files.');
        }
        return;
      }
      const ptr = window.Module._malloc(bytes.length);
      heap.set(bytes, ptr);
      window.Module.ccall('ff6_player_load_state_bytes', null, ['number', 'number'], [ptr, bytes.length]);
      window.Module._free(ptr);
    }, true);

    // Build modal eagerly so F8/button feels instant
    buildBugModal();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initWrapper);
  } else {
    initWrapper();
  }
})();
