// Watercolour look (spike, ?look=wc). The city is painted as transparent washes on paper:
//
//  abstraction  (half res, only when the city G-buffer changes) a Kuwahara filter on the albedo merges the
//               per-voxel LiDAR speckle into flat washes; an edge map from the washes' colour and depth
//               marks where pigment pools
//  resolve      lighting compressed into a lit wash and a cool shadow glaze; pigment density from edges,
//               world-fixed turbulence and paper granulation; distance fades to unpainted paper
//  final        the image is shifted a pixel or two along the paper's relief (hand-made edges)
//
// Pigment model (Bousseau et al. 2006; MNPR, Montesdeoca et al. 2017-18, MIT): with transmittance T (paper
// = 1) and density d, the paint is pow(T, 1 + d): more pigment is darker *and* more saturated. Granulation
// adds density in the paper's valleys: 1 + k (1 - height).
//
// wcVox: how much of the voxels shows through. 0: the abstraction replaces the voxel colours and only
// colour / depth boundaries pool pigment; 1: raw colours, and every voxel step (a normal change) pools too.
import * as THREE from 'three/webgpu';
import { cityGlow } from './nightlights';
import { Fn, If, dot, float, log2, max, mix, perspectiveDepthToViewZ, sqrt, texture, uniform, uv, vec2, vec3, vec4, abs } from 'three/tsl';

export const WC_DEFAULTS = { abstraction: 1, edge: 1, granulation: 1, turbulence: 1, distortion: 1, vox: 0.3, exposure: 2.5, lights: 1 };
/** effect strengths (0 = off): the 🎨 sliders, or the console: __viewer.deferred.wc.edge.value = 2 */
const num = (v: number) => uniform(v);
export const wc = Object.fromEntries(Object.entries(WC_DEFAULTS).map(([k, v]) => [k, num(v)])) as
  { [K in keyof typeof WC_DEFAULTS]: ReturnType<typeof num> };

// --- paper: one tileable 512² texture. r, g: relief normal (x 0.5 + 0.5); b: height (fine grain);
// a: low-frequency turbulence (pigment blotches, mapped onto the world) ---
export const PAPER_PX = 512;
export function paperTexture(): THREE.DataTexture {
  const N = PAPER_PX;
  // periodic value noise: lattice of `period` cells over the tile, smooth interpolation
  const layer = (period: number, seed: number) => {
    const g = new Float32Array(period * period);
    let s = seed * 9301 + 49297;
    for (let i = 0; i < g.length; i++) { s = (s * 16807) % 2147483647; g[i] = s / 2147483647; }
    const out = new Float32Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const fx = (x / N) * period, fy = (y / N) * period;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
      const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
      const at = (i: number, j: number) => g[((j % period) * period) + (i % period)];
      const a = at(x0, y0), b = at(x0 + 1, y0), c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
      out[y * N + x] = a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
    }
    return out;
  };
  const fbm = (periods: number[], seed: number) => {
    const acc = new Float32Array(N * N);
    let w = 1, total = 0;
    periods.forEach((p, i) => {
      const l = layer(p, seed + i);
      for (let k = 0; k < acc.length; k++) acc[k] += l[k] * w;
      total += w; w *= 0.55;
    });
    for (let k = 0; k < acc.length; k++) acc[k] /= total;
    return acc;
  };
  const height = fbm([128, 256, 64, 32], 1);       // grain a few px across, with some larger cockling
  const turb = fbm([4, 8, 16], 7);
  const data = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x;
    const hx = height[y * N + ((x + 1) % N)] - height[y * N + ((x + N - 1) % N)];
    const hy = height[((y + 1) % N) * N + x] - height[((y + N - 1) % N) * N + x];
    const k = 6, nx = -hx * k, ny = -hy * k, inv = 1 / Math.hypot(nx, ny, 1);
    data[i * 4] = Math.round((nx * inv * 0.5 + 0.5) * 255);
    data[i * 4 + 1] = Math.round((ny * inv * 0.5 + 0.5) * 255);
    data[i * 4 + 2] = Math.round(Math.min(1, Math.max(0, (height[i] - 0.5) * 2.2 + 0.5)) * 255);
    data[i * 4 + 3] = Math.round(Math.min(1, Math.max(0, (turb[i] - 0.5) * 2 + 0.5)) * 255);
  }
  const t = new THREE.DataTexture(data, N, N, THREE.RGBAFormat);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

const LUM = vec3(0.299, 0.587, 0.114);

/** Half-resolution abstraction of the city albedo plus its edge map. Rendered after each city G-buffer
 *  draw (deferred.ts renderCity), so a frame where only vehicles move does not pay for it. */
export class Abstraction {
  readonly washes: THREE.RenderTarget;   // premultiplied albedo (alpha: coverage; the sky is 0)
  private base: THREE.RenderTarget;      // the albedo at half res, mip-mapped: the filter's taps read areas
  private glow: THREE.RenderTarget;      // city lights after dark, half res, mip-mapped: blurred = bleeding
  private basePass: THREE.QuadMesh;
  private glowPass: THREE.QuadMesh;
  readonly edges: THREE.RenderTarget;    // r: how much pigment pools here
  private kuwaharaPass: THREE.QuadMesh;
  private edgePass: THREE.QuadMesh;
  private texel = uniform(new THREE.Vector2());       // one full-res pixel, in uv
  private halfTexel = uniform(new THREE.Vector2());   // one half-res pixel, in uv
  /** px per metre at 1 m from the camera (drawing buffer height / (2 tan(fov / 2))): sizes the filter in metres */
  readonly pxPerM = uniform(1000);

  /** albedo, depth: the city G-buffer; near, far: camera uniforms; radius: Kuwahara sector size (half-res px) */
  constructor(albedo: THREE.Texture, emissive: THREE.Texture, normal: THREE.Texture, depth: THREE.Texture,
    near: any, far: any, radius: number) {
    const opts = { type: THREE.HalfFloatType, depthBuffer: false };
    this.washes = new THREE.RenderTarget(1, 1, opts);
    const mipped = { ...opts, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter };
    this.base = new THREE.RenderTarget(1, 1, mipped);
    this.glow = new THREE.RenderTarget(1, 1, mipped);
    (this.base as any).label = 'wcBase'; (this.glow as any).label = 'wcGlow';
    const bm = new THREE.NodeMaterial();
    bm.fragmentNode = Fn(() => texture(albedo, uv()))();                     // (2×2 average: pixel corners)
    this.basePass = new THREE.QuadMesh(bm);
    const gm = new THREE.NodeMaterial();
    gm.fragmentNode = Fn(() => vec4(cityGlow(texture(emissive, uv()), texture(normal, uv()).w), 1))();
    this.glowPass = new THREE.QuadMesh(gm);
    this.edges = new THREE.RenderTarget(1, 1, { type: THREE.UnsignedByteType, depthBuffer: false });
    (this.washes as any).label = 'wcWashes'; (this.edges as any).label = 'wcEdges';

    // Kuwahara: of the four quadrants around the pixel, the mean of the one with the least variance (so
    // noise is smoothed but boundaries kept). Sized in metres, not pixels: up close a voxel is 10-100 px,
    // and a filter smaller than that leaves every voxel standing. The taps read the mip level matching
    // their spacing, so a wide filter averages areas instead of skipping between single pixels. wcVox shrinks it (0: ~1.6 m, voxels merge
    // into washes; 1: a few px, voxels stay). A quadrant reaching into the sky is penalised, so building
    // edges keep their colour.
    const n = (radius + 1) ** 2;
    const kuwahara = Fn(() => {
      const c = uv();
      const dist = perspectiveDepthToViewZ(texture(depth, c).x, near, far).negate();
      const metres = mix(float(1.6), float(0.15), wc.vox);
      const step = metres.mul(this.pxPerM).div(dist).div(radius).clamp(2, 128).toVar();   // px between taps
      const lod = log2(step.mul(0.5)).max(0);                                         // (base: 2 px per texel)
      const taps = new Map<string, any>();
      const at = (x: number, y: number) => {
        const k = `${x},${y}`;
        if (!taps.has(k)) taps.set(k, texture(this.base.texture, c.add(vec2(x, y).mul(step).mul(this.texel))).level(lod).toVar());
        return taps.get(k);
      };
      const best = vec4(0).toVar(), bestScore = float(1e9).toVar();
      for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        let sum: any = vec4(0), sq: any = float(0), sl: any = float(0);
        for (let y = 0; y <= radius; y++) for (let x = 0; x <= radius; x++) {
          const t = at(sx * x, sy * y);
          const l = sqrt(dot(t.rgb, LUM));            // (perceptual: variance of linear albedo is tiny)
          sum = sum.add(t); sl = sl.add(l); sq = sq.add(l.mul(l));
        }
        const mean = sum.div(n).toVar(), ml = sl.div(n);
        const score = sq.div(n).sub(ml.mul(ml)).add(float(1).sub(mean.a).mul(0.05)).toVar();
        If(score.lessThan(bestScore), () => { best.assign(mean); bestScore.assign(score); });
      }
      return best;
    });
    const km = new THREE.NodeMaterial();
    km.fragmentNode = kuwahara();
    this.kuwaharaPass = new THREE.QuadMesh(km);

    // edges: Sobel on the washes' colour; for depth, the Laplacian of 1/z (zero on any plane, so slanted
    // ground far away does not light up; large at silhouettes and creases)
    const edgeFn = Fn(() => {
      const c = uv();
      const ws = (x: number, y: number) => {
        const u = c.add(vec2(x, y).mul(this.halfTexel));
        const w = texture(this.washes.texture, u).toVar();
        const z = perspectiveDepthToViewZ(texture(depth, u).x, near, far).negate();
        return { col: sqrt(w.rgb.div(max(w.a, 1e-3))), iz: float(1).div(z), a: w.a };
      };
      const s: any = {};
      for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) s[`${x},${y}`] = ws(x, y);
      const g = (x: number, y: number) => s[`${x},${y}`];
      const gx = g(1, -1).col.add(g(1, 0).col.mul(2)).add(g(1, 1).col).sub(g(-1, -1).col).sub(g(-1, 0).col.mul(2)).sub(g(-1, 1).col);
      const gy = g(-1, 1).col.add(g(0, 1).col.mul(2)).add(g(1, 1).col).sub(g(-1, -1).col).sub(g(0, -1).col.mul(2)).sub(g(1, -1).col);
      const colEdge = gx.length().add(gy.length()).mul(0.6);
      const iz0 = g(0, 0).iz;
      const lap = abs(g(1, 0).iz.add(g(-1, 0).iz).sub(iz0.mul(2))).add(abs(g(0, 1).iz.add(g(0, -1).iz).sub(iz0.mul(2))));
      const depthEdge = lap.div(max(iz0, 1e-6)).mul(4);
      // coverage edge: the silhouette against the sky
      const covEdge = abs(g(1, 0).a.sub(g(-1, 0).a)).add(abs(g(0, 1).a.sub(g(0, -1).a)));
      // (only real boundaries: the Kuwahara cells themselves differ a little)
      return vec4(colEdge.smoothstep(0.2, 0.6).mul(0.6).add(depthEdge.smoothstep(0.05, 0.3)).add(covEdge).clamp(0, 1), 0, 0, 1);
    });
    const em = new THREE.NodeMaterial();
    em.fragmentNode = edgeFn();
    this.edgePass = new THREE.QuadMesh(em);
  }

  setSize(w: number, h: number) {
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1);
    this.washes.setSize(hw, hh);
    this.base.setSize(hw, hh);
    this.glow.setSize(hw, hh);
    this.edges.setSize(hw, hh);
    this.texel.value.set(1 / w, 1 / h);
    this.halfTexel.value.set(1 / hw, 1 / hh);
  }

  render(r: THREE.WebGPURenderer) {
    r.setRenderTarget(this.base);
    this.basePass.render(r);
    r.setRenderTarget(this.washes);
    this.kuwaharaPass.render(r);
    r.setRenderTarget(this.edges);
    this.edgePass.render(r);
    r.setRenderTarget(null);
  }

  /** the abstracted albedo at uv (linear), falling back to `raw` where the half-res washes have no coverage
   *  (thin features, silhouettes) */
  albedo(raw: any) {
    const w = texture(this.washes.texture, uv());
    const a = w.rgb.div(max(w.a, 1e-3));
    return mix(raw, a, w.a.smoothstep(0.1, 0.5));
  }

  edge() { return texture(this.edges.texture, uv()).r; }

  /** the city lights after dark (night.value > 0), into the mip-mapped glow target */
  renderGlow(r: THREE.WebGPURenderer) {
    r.setRenderTarget(this.glow);
    this.glowPass.render(r);
    r.setRenderTarget(null);
  }

  /** the city glow blurred to ~1 m on screen at distance `dist` (sharp: the full-res glow, used far away) */
  glowAt(dist: any, sharp: any) {
    const px = this.pxPerM.div(dist);                       // px per metre there
    const lod = log2(px.mul(0.5)).clamp(0, 5);             // (glow target: 2 px per texel)
    return mix(sharp, texture(this.glow.texture, uv()).level(lod).rgb, lod.min(1));
  }

  /** light bleeding around lamps and windows: the glow at two blur widths (~8 and ~32 px) */
  glowBleed() {
    const g = this.glow.texture;
    return texture(g, uv()).level(float(2)).rgb.mul(0.6).add(texture(g, uv()).level(float(4)).rgb.mul(0.5));
  }
}

/** Pooling along voxel steps: 4 taps on the full-res normals (axis-aligned: any change is a step). */
export function voxelSteps(normalTex: THREE.Texture, texel: any) {
  const c = uv(), n0 = texture(normalTex, c).xyz;
  let e: any = float(0);
  for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]])
    e = e.add(texture(normalTex, c.add(vec2(x, y).mul(texel))).xyz.sub(n0).length().min(1));
  return e.mul(0.35).min(1);
}
