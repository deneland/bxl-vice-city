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
/**
 * What is worth painting, from the painting itself: local contrast (detail: streets, facades, trees) and
 * colour, smoothed over ~5 % of the width, with a gentle pull towards the centre and away from the frame.
 * Flat sky, a dull foreground or a wall up close score low and are left as paper. At 1/8 resolution.
 */
function interest(painting: HTMLCanvasElement) {
  const fw = Math.max(16, Math.round(painting.width / 8)), fh = Math.max(16, Math.round(painting.height / 8));
  const small = canvasOf(fw, fh), sc = ctxOf(small);
  sc.drawImage(painting, 0, 0, fw, fh);
  const px = sc.getImageData(0, 0, fw, fh).data;
  const lum = new Float32Array(fw * fh), sat = new Float32Array(fw * fh);
  for (let i = 0; i < fw * fh; i++) {
    const r = px[i * 4] / 255, g = px[i * 4 + 1] / 255, b = px[i * 4 + 2] / 255;
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    sat[i] = Math.max(r, g, b) - Math.min(r, g, b);
  }
  const at = (a: Float32Array, x: number, y: number) => a[Math.min(fh - 1, Math.max(0, y)) * fw + Math.min(fw - 1, Math.max(0, x))];
  let f = new Float32Array(fw * fh);
  for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
    const gx = at(lum, x + 1, y) - at(lum, x - 1, y), gy = at(lum, x, y + 1) - at(lum, x, y - 1);
    f[y * fw + x] = Math.hypot(gx, gy) + 0.35 * sat[y * fw + x];
  }
  // smooth: three box blurs (~ a Gaussian), radius ~2.5 % of the width each
  const R = Math.max(2, Math.round(fw * 0.025));
  const box = (src: Float32Array, dx: number, dy: number) => {
    const out = new Float32Array(fw * fh);
    for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
      let acc = 0;
      for (let k = -R; k <= R; k++) acc += at(src, x + k * dx, y + k * dy);
      out[y * fw + x] = acc / (2 * R + 1);
    }
    return out;
  };
  for (let k = 0; k < 3; k++) f = box(box(f, 1, 0), 0, 1);
  // normalise (95th percentile = 1), then the centre pull and the frame's margin
  const sorted = Float32Array.from(f).sort();
  const p95 = sorted[Math.floor(sorted.length * 0.95)] || 1;
  for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
    const u = x / (fw - 1) - 0.5, v = y / (fh - 1) - 0.5;
    const centre = Math.exp(-((u / 0.42) ** 2 + (v / 0.4) ** 2));
    const border = Math.min(x / fw, y / fh, (fw - 1 - x) / fw, (fh - 1 - y) / fh);
    const frame = Math.min(1, Math.max(0, (border - 0.04) / 0.1));
    f[y * fw + x] = (Math.min(1.5, f[y * fw + x] / p95) * 0.85 + centre * 0.35) * frame;
  }
  // paint what scores at least ~40 % of the best, but between 40 % and 75 % of the card: a view with a big
  // empty sky leaves it as paper, the strokes following the skyline
  const ranked = Float32Array.from(f).sort(), q = (p: number) => ranked[Math.floor(ranked.length * p)];
  const thr = Math.min(q(0.6), Math.max(q(0.25), 0.4 * q(0.98)));
  return { f, fw, fh, thr };
}

function brushwork(painting: HTMLCanvasElement, rnd: () => number) {
  const w = painting.width, h = painting.height;
  const cover = canvasOf(w, h), cx = ctxOf(cover);
  const U = w / 1000;                                    // (sizes below are per mille of the width)
  // the core: where the interest field is above the threshold (soft-edged, upscaled smoothly)
  const { f, fw, fh, thr } = interest(painting);
  const coreImg = new ImageData(fw, fh);
  for (let i = 0; i < fw * fh; i++) coreImg.data[i * 4 + 3] = Math.round(255 * Math.min(1, Math.max(0, (f[i] - thr) / 0.12 + 0.3)));
  const coreSmall = canvasOf(fw, fh);
  ctxOf(coreSmall).putImageData(coreImg, 0, 0);
  const core = canvasOf(w, h), kc = ctxOf(core);
  kc.imageSmoothingQuality = 'high';
  kc.filter = `blur(${Math.max(4, 18 * U)}px)`;          // (the core melts into the strokes around it)
  kc.drawImage(coreSmall, 0, 0, w, h);
  cx.drawImage(core, 0, 0);
  cx.drawImage(core, 0, 0);
  // its boundary: cells where the field crosses the threshold, with the direction inwards (up the field)
  const fat = (x: number, y: number) => f[Math.min(fh - 1, Math.max(0, y)) * fw + Math.min(fw - 1, Math.max(0, x))];
  const boundary: { x: number; y: number; ix: number; iy: number }[] = [];
  let cxm = 0, cym = 0, n = 0;
  for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
    const v = fat(x, y);
    if (v > thr) { cxm += x; cym += y; n++; }
    const crosses = (v > thr) !== (fat(x + 1, y) > thr) || (v > thr) !== (fat(x, y + 1) > thr);
    if (!crosses) continue;
    const gx = fat(x + 1, y) - fat(x - 1, y), gy = fat(x, y + 1) - fat(x, y - 1), gl = Math.hypot(gx, gy) || 1;
    boundary.push({ x: (x + 0.5) * (w / fw), y: (y + 0.5) * (h / fh), ix: gx / gl, iy: gy / gl });
  }
  // (in order round the painted region, so the strokes can be spread evenly along it)
  const ocx = (cxm / Math.max(1, n) + 0.5) * (w / fw), ocy = (cym / Math.max(1, n) + 0.5) * (h / fh);
  boundary.sort((a, b) => Math.atan2(a.y - ocy, a.x - ocx) - Math.atan2(b.y - ocy, b.x - ocx));

  cx.lineCap = 'round';
  const strokes = boundary.length ? 50 + Math.floor(rnd() * 30) : 0;
  for (let i = 0; i < strokes; i++) {
    const b = boundary[Math.floor(((i + rnd() * 0.8) / strokes) * boundary.length) % boundary.length];
    const tx = -b.iy, ty = b.ix, nx = -b.ix, ny = -b.iy;   // along the boundary; outwards
    const W0 = (35 + rnd() * 55) * U;
    const px = b.x - nx * W0 * (0.1 + rnd() * 0.5), py = b.y - ny * W0 * (0.1 + rnd() * 0.5);   // (a little inside)
    // along the edge, either way, tilted a little in or out
    const sign = rnd() < 0.5 ? -1 : 1, tilt = (rnd() - 0.4) * 0.5;
    let dx = tx * sign + nx * tilt, dy = ty * sign + ny * tilt;
    const dl = Math.hypot(dx, dy); dx /= dl; dy /= dl;
    const W = W0, L = W * (1.6 + rnd() * 2.2);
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
  tx2.filter = `blur(${Math.max(4, 25 * U)}px)`;
  tx2.drawImage(core, 0, 0);
  tx2.drawImage(core, 0, 0);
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
  // a spot beyond the brushwork (k: distance outwards, in stroke widths) for the splatters, and the
  // painting's colour a little inside it
  const beyond = (k: number) => {
    const b = boundary[Math.floor(rnd() * boundary.length)];
    const o = k * 60 * U;
    return { x: b.x - b.ix * o, y: b.y - b.iy * o, sx: b.x + b.ix * 40 * U, sy: b.y + b.iy * 40 * U };
  };
  return { cover, rim, core, beyond: boundary.length ? beyond : null };
}

/** a card from a rendered frame (any size: cropped to 3:2 around its centre) */
export async function composePostcard(frame: HTMLCanvasElement, text: PostcardText, night = 0): Promise<Blob> {
  const seed = Math.floor(Math.random() * 1e9), rnd = Math.random;   // (every card its own brushwork)
  // the painting: the frame's centre at 3:2
  const fw = frame.width, fh = frame.height;
  const pw = Math.min(fw, Math.round(fh * 1.5)), ph = Math.round(pw / 1.5);
  const painting = canvasOf(pw, ph);
  ctxOf(painting).drawImage(frame, (fw - pw) / 2, (fh - ph) / 2, pw, ph, 0, 0, pw, ph);

  // the brushwork: where the paint is, and where its pigment pooled
  const { cover: coverC, rim: rimC, core, beyond } = brushwork(painting, rnd);
  // The thin washes towards the edge keep the painting's hue, more saturated (a thin wash of pigment keeps
  // its colour, it does not go grey); after dark they lean to indigo. The core is the painting itself.
  const wash = canvasOf(pw, ph), wx = ctxOf(wash);
  wx.filter = `saturate(${1.6 + night * 0.4}) brightness(${1 + night * 0.25})`;
  wx.drawImage(painting, 0, 0);
  wx.filter = 'none';
  if (night > 0) {
    wx.globalCompositeOperation = 'color';
    wx.fillStyle = `rgba(52, 60, 128, ${0.75 * night})`;
    wx.fillRect(0, 0, pw, ph);
  }
  const inner = canvasOf(pw, ph), ix = ctxOf(inner);
  ix.drawImage(painting, 0, 0);
  ix.globalCompositeOperation = 'destination-in';
  ix.drawImage(core, 0, 0);
  wx.globalCompositeOperation = 'source-over';
  wx.drawImage(inner, 0, 0);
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
  for (let k = 0; k < (beyond ? drops : 0); k++) {
    // a spot beyond the brushwork, flung off the brush; coloured like the painting further in
    const spot = beyond!(0.3 + rnd() * 1.5), x = spot.x, y = spot.y;
    const sx = Math.max(0, Math.min(pw - 1, Math.round(spot.sx))), sy = Math.max(0, Math.min(ph - 1, Math.round(spot.sy)));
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
