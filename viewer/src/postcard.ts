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

const canvasOf = (w: number, h: number) => Object.assign(document.createElement('canvas'), { width: w, height: h });
const ctxOf = (c: HTMLCanvasElement) => c.getContext('2d', { willReadFrequently: false })!;

/**
 * Where the painting is, as brushwork (alpha masks the size of the painting):
 *  cover  a rounded core, and along its boundary 50-80 broad wash strokes: blunt, a little curved, with
 *         wobbling sides, laid along the edge and overlapping, so the edge of the painting is the edge of
 *         the strokes (scalloped, not cut). Semi-transparent: where they overlap the paint is denser
 *         (glazing). Some run dry at the end and break up into bristle streaks.
 *  rim    where pigment pooled: just inside the outer edge of the whole wash (not between strokes)
 *  edge   a point on the core's boundary (angle, scale: 1 = on it)
 */
function brushwork(w: number, h: number, rnd: () => number) {
  const cover = canvasOf(w, h), cx = ctxOf(cover);
  const U = w / 1000;                                    // (sizes below are per mille of the width)
  // the core: a superellipse (rounded corners), its boundary wobbling gently
  const ox = w * (0.5 + (rnd() - 0.5) * 0.03), oy = h * (0.5 + (rnd() - 0.5) * 0.03);
  const A = w * 0.41, B = h * 0.39, N = 3.5;
  const waves = Array.from({ length: 6 }, (_, i) => ({ k: i + 2, a: (rnd() * 2 - 1) * 0.04 / (1 + i * 0.6), p: rnd() * 6.283 }));
  const radius = (t: number) => {
    const r = ((Math.abs(Math.cos(t)) / A) ** N + (Math.abs(Math.sin(t)) / B) ** N) ** (-1 / N);
    return r * (1 + waves.reduce((acc, v) => acc + v.a * Math.sin(v.k * t + v.p), 0));
  };
  const edge = (t: number, k: number): [number, number] => [ox + Math.cos(t) * radius(t) * k, oy + Math.sin(t) * radius(t) * k];
  const core = new Path2D();
  for (let i = 0; i <= 360; i++) { const [x, y] = edge((i / 360) * Math.PI * 2, 0.86); if (i) core.lineTo(x, y); else core.moveTo(x, y); }
  core.closePath();
  // (soft: the core melts into the strokes around it instead of showing its outline through them)
  cx.filter = `blur(${Math.max(4, 22 * U)}px)`;
  cx.fill(core);
  cx.fill(core);
  cx.filter = 'none';

  cx.lineCap = 'round';
  const strokes = 50 + Math.floor(rnd() * 30);
  for (let i = 0; i < strokes; i++) {
    // spread evenly round the edge (jittered), so there are no gaps down to the core
    const t = ((i + rnd() * 0.8) / strokes) * Math.PI * 2;
    const [ax, ay] = edge(t - 0.01, 1), [bx, by] = edge(t + 0.01, 1);
    const tl = Math.hypot(bx - ax, by - ay), tx = (bx - ax) / tl, ty = (by - ay) / tl;
    const [px, py] = edge(t, 0.9 + rnd() * 0.1);
    const out = (px - ox) * ty - (py - oy) * tx > 0 ? 1 : -1;    // which normal points away from the centre
    const nx = ty * out, ny = -tx * out;
    // along the edge, either way, tilted a little in or out
    const sign = rnd() < 0.5 ? -1 : 1, tilt = (rnd() - 0.4) * 0.5;
    let dx = tx * sign + nx * tilt, dy = ty * sign + ny * tilt;
    const dl = Math.hypot(dx, dy); dx /= dl; dy /= dl;
    const W = (35 + rnd() * 55) * U, L = W * (1.6 + rnd() * 2.2);
    const bend = (rnd() - 0.5) * 0.25 * L;
    const x0 = px - dx * L * 0.5, y0 = py - dy * L * 0.5, x2 = x0 + dx * L, y2 = y0 + dy * L;
    const x1 = (x0 + x2) / 2 - dy * bend, y1 = (y0 + y2) / 2 + dx * bend;
    const at = (u: number) => {
      const v = 1 - u;
      const x = v * v * x0 + 2 * v * u * x1 + u * u * x2, y = v * v * y0 + 2 * v * u * y1 + u * u * y2;
      const gx = 2 * v * (x1 - x0) + 2 * u * (x2 - x1), gy = 2 * v * (y1 - y0) + 2 * u * (y2 - y1), gl = Math.hypot(gx, gy) || 1;
      return { x, y, nx: -gy / gl, ny: gx / gl };
    };
    // width along the stroke: full almost all the way, blunt (rounded) ends; each side wobbles on its own
    const p1 = rnd() * 6, p2 = rnd() * 6, p3 = rnd() * 6;
    const ends = (u: number) => Math.sqrt(Math.max(0, 1 - ((2 * u - 1) ** 6)));
    const side = (u: number, p: number) => 1 + 0.09 * Math.sin(u * 9 + p) + 0.05 * Math.sin(u * 23 + p * 2) + 0.03 * Math.sin(u * 51 + p3);
    const dry = rnd() < 0.35, alpha = 0.4 + rnd() * 0.3;   // (thin washes: they glaze where they overlap)
    const solidTo = dry ? 0.55 + rnd() * 0.25 : 1;
    const body = new Path2D(), STEPS = 40, back: [number, number][] = [];
    for (let k = 0; k <= STEPS; k++) {
      const u = (k / STEPS) * solidTo, q = at(u), hw = (W / 2) * ends(u);
      const l = hw * side(u, p1), r = hw * side(u, p2);
      if (k) body.lineTo(q.x + q.nx * l, q.y + q.ny * l); else body.moveTo(q.x + q.nx * l, q.y + q.ny * l);
      back.push([q.x - q.nx * r, q.y - q.ny * r]);
    }
    for (const [x, y] of back.reverse()) body.lineTo(x, y);
    body.closePath();
    // the paint along the stroke: loaded at the start, thinning out, the end fading off
    const grad = cx.createLinearGradient(x0, y0, x2, y2);
    grad.addColorStop(0, `rgba(0,0,0,${alpha * 0.6})`);
    grad.addColorStop(0.15, `rgba(0,0,0,${alpha})`);
    grad.addColorStop(0.7, `rgba(0,0,0,${alpha * 0.75})`);
    grad.addColorStop(1, `rgba(0,0,0,${alpha * 0.15})`);
    cx.globalAlpha = 1;
    cx.fillStyle = grad;
    cx.fill(body);
    cx.fillStyle = '#000';
    if (dry) {
      // dry brush: the paint runs out and the bristles leave separate streaks, broken by the paper's tooth
      const K = 18 + Math.floor(rnd() * 14);
      cx.lineCap = 'butt';
      for (let k = 0; k < K; k++) {
        const o = (k + rnd() * 0.6) / K - 0.5, end = solidTo + (1 - solidTo) * (0.3 + rnd() * 0.7);
        cx.globalAlpha = alpha * (0.25 + rnd() * 0.4);
        cx.lineWidth = (W / K) * (0.3 + rnd() * 0.7);
        cx.setLineDash([L * (0.01 + rnd() * 0.06), L * rnd() * 0.02]);
        cx.beginPath();
        for (let j = 0; j <= 12; j++) {
          const u = solidTo - 0.05 + (end - solidTo + 0.05) * (j / 12), q = at(u), off = o * W * ends(Math.min(u, 0.9));
          if (j) cx.lineTo(q.x + q.nx * off, q.y + q.ny * off); else cx.moveTo(q.x + q.nx * off, q.y + q.ny * off);
        }
        cx.stroke();
      }
      cx.setLineDash([]);
    }
  }
  cx.globalAlpha = 1;
  // The paint thins out towards the outside (the brush running out of water and pigment): the strokes'
  // coverage times a falloff from the core (full inside, ~55 % at the outer reach)
  const thin = canvasOf(w, h), tx2 = ctxOf(thin);
  tx2.fillStyle = 'rgba(0,0,0,0.55)';
  tx2.fillRect(0, 0, w, h);
  tx2.filter = `blur(${Math.max(4, 30 * U)}px)`;
  tx2.fill(core);
  tx2.fill(core);
  cx.globalCompositeOperation = 'destination-in';
  cx.drawImage(thin, 0, 0);
  cx.globalCompositeOperation = 'source-over';
  // and its edges are crisp, but not cut: a slight softening
  const crisp = canvasOf(w, h), kx = ctxOf(crisp);
  kx.filter = `blur(${Math.max(0.7, 1.1 * U)}px)`;
  kx.drawImage(cover, 0, 0);
  cx.clearRect(0, 0, w, h);
  cx.drawImage(crisp, 0, 0);
  // pooled pigment: the wash minus a blurred copy of itself = a band just inside its outer edge
  const rim = canvasOf(w, h), rx = ctxOf(rim);
  rx.drawImage(cover, 0, 0);
  const soft = canvasOf(w, h), sx = ctxOf(soft);
  sx.filter = `blur(${Math.max(2, 7 * U)}px)`;
  sx.drawImage(cover, 0, 0);
  rx.globalCompositeOperation = 'destination-out';
  rx.drawImage(soft, 0, 0);
  return { cover, rim, edge };
}

/** a card from a rendered frame (any size: cropped to 3:2 around its centre) */
export async function composePostcard(frame: HTMLCanvasElement, text: PostcardText): Promise<Blob> {
  const seed = Math.floor(Math.random() * 1e9), rnd = Math.random;   // (every card its own brushwork)
  // the painting: the frame's centre at 3:2
  const fw = frame.width, fh = frame.height;
  const pw = Math.min(fw, Math.round(fh * 1.5)), ph = Math.round(pw / 1.5);
  const painting = canvasOf(pw, ph);
  ctxOf(painting).drawImage(frame, (fw - pw) / 2, (fh - ph) / 2, pw, ph, 0, 0, pw, ph);

  // the brushwork: where the paint is, and where its pigment pooled
  const { cover: coverC, rim: rimC, edge } = brushwork(pw, ph, rnd);
  const wash = canvasOf(pw, ph), wx = ctxOf(wash);
  wx.drawImage(painting, 0, 0);
  wx.globalCompositeOperation = 'destination-in';
  wx.drawImage(coverC, 0, 0);
  // pooled pigment: the painting multiplied by itself (denser pigment: darker and more saturated, the same
  // model as the shader's pow(T, 1 + d)), through the rim mask
  const pooled = canvasOf(pw, ph), px = ctxOf(pooled);
  px.drawImage(painting, 0, 0);
  px.globalCompositeOperation = 'destination-in';
  px.drawImage(rimC, 0, 0);
  wx.globalCompositeOperation = 'multiply';
  wx.globalAlpha = 0.6;
  wx.drawImage(pooled, 0, 0);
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
    // a spot beyond the brushwork, flung off the brush; coloured like the painting further in
    const t = rnd() * Math.PI * 2;
    const [x, y] = edge(t, 1.12 + rnd() * 0.25);
    const [sx, sy] = edge(t, 0.8).map((v, i) => Math.max(0, Math.min((i ? ph : pw) - 1, Math.round(v))));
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
