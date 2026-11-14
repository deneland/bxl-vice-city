// Postcards: the view painted in watercolour, on a paper card with a caption. The painting does not stop at a
// hard edge: it runs out in an irregular wash (a ragged boundary with blooms, pigment pooled darker just
// inside it, as a drying wash does) and a few splatters on the margin. Composed in a 2D canvas from one
// rendered frame (main.ts renders it at a higher resolution first).

export interface PostcardText {
  title: string;      // e.g. "Avenue Louis Bertrand, Schaerbeek"
  subtitle: string;   // e.g. "14 November 2026 · 19:00"
  credits: string;
}

const PAPER = '#f6f1e4', INK = '#3b3226';

// --- noise: value noise on a lattice, a few octaves (only for the card: speed is not critical) ---
function valueNoise(seed: number) {
  const perm = new Uint8Array(512), vals = new Float32Array(256);
  let s = (seed * 2654435761) >>> 0;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < 256; i++) { perm[i] = i; vals[i] = rnd() * 2 - 1; }
  for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
  for (let i = 0; i < 256; i++) perm[256 + i] = perm[i];
  const at = (x: number, y: number) => vals[perm[(perm[x & 255] + y) & 511]];
  const n = (x: number, y: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0;
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const a = at(x0, y0), b = at(x0 + 1, y0), c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
  };
  /** fractal sum, about -1..1; x, y in units of the largest feature */
  return (x: number, y: number, octaves = 4) => {
    let v = 0, w = 1, f = 1, total = 0;
    for (let o = 0; o < octaves; o++) { v += n(x * f + o * 17.3, y * f - o * 9.1) * w; total += w; w *= 0.5; f *= 2.1; }
    return v / total;
  };
}

/** The wash's coverage (alpha) and where its pigment pooled (rim), at 1/4 resolution. */
function washMasks(w: number, h: number, seed: number) {
  const mw = Math.ceil(w / 4), mh = Math.ceil(h / 4), s = Math.min(mw, mh);
  const fbm = valueNoise(seed), fine = valueNoise(seed + 1), mood = valueNoise(seed + 2);
  const cover = new ImageData(mw, mh), rim = new ImageData(mw, mh);
  for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
    // distance to the nearest edge, in units of the short side; the boundary wanders in and out
    // (large lobes and small blooms), more in some places than others
    const d = Math.min(x, y, mw - 1 - x, mh - 1 - y) / s;
    const u = x / s, v = y / s;
    // the boundary wanders in and out: big lobes, smaller bays, a little fine raggedness
    const wander = fbm(u * 1.4, v * 1.4, 3) * 0.06 + fbm(u * 4.5 + 9, v * 4.5 + 9, 3) * 0.022 + fine(u * 16, v * 16, 2) * 0.006;
    const e = d + wander - 0.075;                    // < 0: bare paper
    // by place, the edge dried hard (a crisp line, pigment pooled along it) or was dragged dry (feathered,
    // broken up by the paper's tooth)
    const dry = Math.min(1, Math.max(0, mood(u * 2.2 + 3, v * 2.2 + 3, 2) * 1.6 + 0.2));
    const soft = 0.004 + 0.045 * dry;
    const tooth = fine(u * 70, v * 70, 2) * 0.6 * dry;
    const a = Math.min(1, Math.max(0, e / soft + tooth));
    // pigment pools just inside a hard edge, fading inwards over ~1.5 % of the card
    const pool = a * Math.exp(-Math.max(0, e) / 0.014) * (1 - dry) * (0.75 + 0.25 * fine(u * 6, v * 6, 2));
    const i = (y * mw + x) * 4;
    cover.data[i + 3] = Math.round(a * 255);
    rim.data[i + 3] = Math.round(Math.min(1, Math.max(0, pool)) * 255);
  }
  return { cover, rim, mw, mh };
}

const canvasOf = (w: number, h: number) => Object.assign(document.createElement('canvas'), { width: w, height: h });
const ctxOf = (c: HTMLCanvasElement) => c.getContext('2d', { willReadFrequently: false })!;

/** a card from a rendered frame (any size: cropped to 3:2 around its centre) */
export async function composePostcard(frame: HTMLCanvasElement, text: PostcardText): Promise<Blob> {
  const seed = Math.floor(Math.random() * 1e9), rnd = Math.random;
  // the painting: the frame's centre at 3:2
  const fw = frame.width, fh = frame.height;
  const pw = Math.min(fw, Math.round(fh * 1.5)), ph = Math.round(pw / 1.5);
  const painting = canvasOf(pw, ph);
  ctxOf(painting).drawImage(frame, (fw - pw) / 2, (fh - ph) / 2, pw, ph, 0, 0, pw, ph);

  // the wash: coverage and pooled rim (upscaled smoothly from 1/4 resolution)
  const { cover, rim, mw, mh } = washMasks(pw, ph, seed);
  const toCanvas = (img: ImageData) => { const c = canvasOf(mw, mh); ctxOf(c).putImageData(img, 0, 0); return c; };
  const coverC = toCanvas(cover), rimC = toCanvas(rim);
  const wash = canvasOf(pw, ph), wx = ctxOf(wash);
  wx.drawImage(painting, 0, 0);
  wx.globalCompositeOperation = 'destination-in';
  wx.imageSmoothingQuality = 'high';
  wx.drawImage(coverC, 0, 0, pw, ph);
  // pooled pigment: the painting multiplied by itself (denser pigment: darker and more saturated, the same
  // model as the shader's pow(T, 1 + d)), through the rim mask
  const pooled = canvasOf(pw, ph), px = ctxOf(pooled);
  px.drawImage(painting, 0, 0);
  px.globalCompositeOperation = 'destination-in';
  px.drawImage(rimC, 0, 0, pw, ph);
  wx.globalCompositeOperation = 'multiply';
  wx.globalAlpha = 1;
  wx.drawImage(pooled, 0, 0);
  wx.drawImage(pooled, 0, 0);   // (twice: pigment pooled thickly)
  wx.globalAlpha = 1;
  wx.globalCompositeOperation = 'source-over';

  // the card: margins, room for the caption below
  const m = Math.round(pw * 0.055), cap = Math.round(ph * 0.13);
  const cw = pw + 2 * m, ch = ph + 2 * m + cap;
  const card = canvasOf(cw, ch), c = ctxOf(card);
  c.fillStyle = PAPER;
  c.fillRect(0, 0, cw, ch);
  // the paint goes on the paper: multiplied, so the paper's colour and grain show through light washes
  c.globalCompositeOperation = 'multiply';
  c.drawImage(wash, m, m);

  // splatters: drops flicked off the brush near the painting's edge, in its colours
  const pctx = ctxOf(painting);
  const drops = 6 + Math.floor(rnd() * 10), unit = pw / 1000;
  for (let k = 0; k < drops; k++) {
    // a spot around the wash's boundary (~5.5 % of the short side inside the painting's rectangle), most
    // of them flung out onto the margin; coloured like the painting a little further in
    const short = Math.min(pw, ph), side = Math.floor(rnd() * 4), t = 0.05 + rnd() * 0.9;
    const inset = (0.075 - (rnd() * 0.1 - 0.01)) * short;           // from the rectangle's edge, inwards
    const at = (k: number) => (side === 0 ? [t * pw, k] : side === 1 ? [t * pw, ph - k] : side === 2 ? [k, t * ph] : [pw - k, t * ph]);
    const [x, y] = at(inset);
    const [sx, sy] = at(0.12 * short).map(Math.round);
    // (diluted: a flicked drop carries more water than pigment, so it dries lighter than the wash)
    const [r, g, b] = Array.from(pctx.getImageData(sx, sy, 1, 1).data.slice(0, 3), (v) => Math.round(v + (240 - v) * 0.4));
    const radius = unit * (1.5 + rnd() ** 3 * 9);
    // a drop: a few overlapping blobs (not a perfect circle), evenly coloured, its edge a touch darker
    const drop = (dx: number, dy: number, rr: number, alpha: number) => {
      const blobs = rr > unit * 3 ? 3 : 1;
      for (let j = 0; j < blobs; j++) {
        const ox = j ? (rnd() - 0.5) * rr * 0.7 : 0, oy = j ? (rnd() - 0.5) * rr * 0.7 : 0, br = j ? rr * (0.55 + rnd() * 0.3) : rr;
        const gx = c.createRadialGradient(m + dx + ox, m + dy + oy, 0, m + dx + ox, m + dy + oy, br);
        gx.addColorStop(0, `rgba(${r},${g},${b},${alpha * 0.8})`);
        gx.addColorStop(0.88, `rgba(${r},${g},${b},${alpha * 0.85})`);
        gx.addColorStop(0.97, `rgba(${Math.round(r * 0.85)},${Math.round(g * 0.85)},${Math.round(b * 0.85)},${alpha})`);
        gx.addColorStop(1, `rgba(${r},${g},${b},0)`);
        c.fillStyle = gx;
        c.beginPath(); c.arc(m + dx + ox, m + dy + oy, br, 0, Math.PI * 2); c.fill();
      }
    };
    drop(x, y, radius, 0.85);
    // satellite droplets, flung the same way
    const ang = rnd() * Math.PI * 2, sats = Math.floor(rnd() * 4);
    for (let j = 0; j < sats; j++) {
      const dist = radius * (1.8 + rnd() * 3);
      drop(x + Math.cos(ang + (rnd() - 0.5) * 0.6) * dist, y + Math.sin(ang + (rnd() - 0.5) * 0.6) * dist,
        radius * (0.15 + rnd() * 0.3), 0.8);
    }
  }

  // paper grain over everything (fine, faint)
  const grain = canvasOf(256, 256), gx = ctxOf(grain), gd = gx.createImageData(256, 256);
  const gn = valueNoise(seed + 7);
  for (let i = 0; i < 256 * 256; i++) {
    const x = i % 256, y = (i / 256) | 0;
    const v = 236 + 19 * (0.6 * gn(x / 3, y / 3, 2) + 0.4 * (Math.random() * 2 - 1));
    gd.data[i * 4] = gd.data[i * 4 + 1] = gd.data[i * 4 + 2] = Math.max(0, Math.min(255, v));
    gd.data[i * 4 + 3] = 255;
  }
  gx.putImageData(gd, 0, 0);
  c.fillStyle = c.createPattern(grain, 'repeat')!;
  c.fillRect(0, 0, cw, ch);
  c.globalCompositeOperation = 'source-over';

  // caption: place and time, handwritten-ish; credits small on the right
  const fs = Math.round(ph * 0.042);
  c.fillStyle = INK;
  c.textBaseline = 'alphabetic';
  c.font = `italic ${fs}px Georgia, 'Times New Roman', serif`;
  const base = m + ph + m * 0.55 + fs;
  c.fillText(text.title, m * 1.1, base);
  c.globalAlpha = 0.75;
  c.font = `italic ${Math.round(fs * 0.72)}px Georgia, 'Times New Roman', serif`;
  c.fillText(text.subtitle, m * 1.1, base + fs * 1.15);
  c.globalAlpha = 0.5;
  c.font = `${Math.round(fs * 0.42)}px ui-sans-serif, system-ui, sans-serif`;
  c.textAlign = 'right';
  c.fillText(text.credits, cw - m * 1.1, base + fs * 1.15);
  c.globalAlpha = 1;

  return new Promise((done, fail) => card.toBlob((b) => (b ? done(b) : fail(new Error('toBlob'))), 'image/jpeg', 0.92));
}

/** the finished card, to look at, save or share */
export function showPostcard(blob: Blob, filename: string, onClose: () => void) {
  const url = URL.createObjectURL(blob);
  const box = document.createElement('div');
  box.id = 'postcard';
  const img = Object.assign(document.createElement('img'), { src: url, alt: 'postcard' });
  const bar = document.createElement('div');
  const button = (label: string, fn: () => void) => {
    const b = Object.assign(document.createElement('button'), { textContent: label });
    b.addEventListener('click', fn);
    bar.append(b);
  };
  const close = () => { box.remove(); URL.revokeObjectURL(url); window.removeEventListener('keydown', esc); onClose(); };
  const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); };
  button('⬇ save', () => Object.assign(document.createElement('a'), { href: url, download: filename }).click());
  const file = new File([blob], filename, { type: blob.type });
  if (navigator.canShare?.({ files: [file] })) {
    button('share', () => { navigator.share({ files: [file] }).catch(() => { /* (cancelled) */ }); });
  }
  button('✕', close);
  box.addEventListener('click', (e) => { if (e.target === box) close(); });
  window.addEventListener('keydown', esc);
  box.append(img, bar);
  document.body.append(box);
}
