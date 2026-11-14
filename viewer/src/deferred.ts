// Deferred rendering with a cached city layer.
//
//  city      the voxel tiles, drawn into a G-buffer only when the camera, the tiles or the view mode
//            change (millions of faces): albedo (with AO), emissive + window code, normal + glass, depth
//  forward   everything that moves or is transparent (vehicles, rain, overlays), drawn every frame on top
//            of a copy of the city depth, so buildings hide them; three.js lights them
//  glow      additive light (lamp glows), depth-tested against city + forward, added when resolving
//  resolve   one full-screen pass per frame lights the city from the G-buffer (sun, sky, fog, lamps,
//            windows, shadows), composites the forward layer, then miniature DoF / tone mapping / FXAA
//  shadows   (optional) two sun shadow maps: the city over the whole region, redrawn only when the sun
//            moves or other tiles are loaded; and the vehicles in a small box around the view, every frame
//
// A frame with only moving vehicles costs their own geometry plus a few full-screen passes.
import * as THREE from 'three/webgpu';
import {
  abs, attribute, convertToTexture, dot, exp, float, fract, hash, instanceIndex, normalGeometry, getViewPosition, max, min, mix, mrt, output, perspectiveDepthToViewZ, pow, renderOutput, saturation,
  cos, normalWorld, positionGeometry, positionLocal, positionWorld, select, sin, smoothstep, step, texture, uniform, uv, vec2, vec3, vec4,
} from 'three/tsl';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import { cityGlow, lampLightAt, night, windowsLit } from './nightlights';
import { BOKEH, focalLength, focusDistance } from './tiltshift';
import { noiseLevelAt, noiseOverlay } from './noisemap';
import { Abstraction, PAPER_PX, paperTexture, voxelSteps, wc } from './watercolor';

/** how the resolved image is drawn: 'photo' (lit, tone mapped) or 'wc' (watercolour, watercolor.ts) */
export type Look = 'photo' | 'wc';

/** seconds, for the emergency beacons' flash pattern (main.ts sets it every frame) */
export const beaconTime = uniform(0);

/** Less clean: the city's voxels carry photo noise and grime, so models should too. Per-voxel brightness
 *  variation (voxel cell from the model-space position, nudged inside along the normal), darker towards
 *  the bottom (road dirt), and a per-instance amount of dirt. vox: model voxel size; grime: strength. */
function weathered(vox: number, grime: number) {
  const cell = positionGeometry.sub(normalGeometry.mul(vox * 0.25)).div(vox).floor();
  const n = hash(cell.x.add(cell.y.mul(57)).add(cell.z.mul(113)).add(instanceIndex.toFloat().mul(1.7)));
  const dirt = hash(instanceIndex.toFloat().mul(7.13).add(0.5));                 // this vehicle's dirt
  const low = float(1).sub(smoothstep(-0.95, -0.1, positionGeometry.y));       // 1 at the bottom
  return float(0.78).add(n.mul(0.34)).mul(float(1).sub(low.mul(grime * 0.5).mul(dirt.mul(0.8).add(0.4))));
}

/** per-voxel G-buffer outputs written by the voxel material (see voxelMaterial.ts mrtNode) */
const GBUF = ['output', 'emissive', 'normal'] as const;

/** layer of objects that cast shadows into the per-frame (vehicle) shadow map */
export const DYNAMIC_SHADOW_LAYER = 1;
const STATIC_SIZE = 4096, DYN_SIZE = 1024, DYN_HALF = 120;   // texels; m half-width of the vehicle shadow box

interface ShadowMap { rt: THREE.RenderTarget; cam: THREE.OrthographicCamera; mat: any }
const SLICE_QUADS = 250_000;   // quads per city-shadow slice frame (an integrated GPU draws ~0.5-1 M per ms: a slice must fit a frame's slack)

export class Deferred {
  private readonly city: THREE.RenderTarget;
  private readonly fwd: THREE.RenderTarget;
  private readonly glow: THREE.RenderTarget;
  private cityMRT = mrt({ output, emissive: vec4(0), normal: vec4(0.5, 1, 0.5, 0) });   // (normal stored x 0.5 + 0.5)
  private pipeline: THREE.RenderPipeline;
  private composite: any;
  private viewZ: any;
  private stat: ShadowMap | null = null;
  private dyn: ShadowMap | null = null;
  private outputMRT = mrt({ output });
  private depthOnly = new THREE.MeshBasicNodeMaterial();
  private camWorld = uniform(new THREE.Matrix4());
  private projInv = uniform(new THREE.Matrix4());

  // lighting, copied from the three.js lights / fog every frame
  readonly sunDir = uniform(new THREE.Vector3(0, 1, 0));
  readonly sunCol = uniform(new THREE.Color());
  readonly skyCol = uniform(new THREE.Color());       // hemisphere light, sky side (× intensity)
  readonly groundCol = uniform(new THREE.Color());    // hemisphere light, ground side (× intensity)
  readonly fogCol = uniform(new THREE.Color());
  readonly fogNear = uniform(700);
  readonly fogFar = uniform(2600);
  readonly background = uniform(new THREE.Color());
  readonly near = uniform(0.5);
  readonly far = uniform(6000);
  /** luminance of the light on a sun-facing surface (watercolour: lighting is painted relative to it) */
  private wcRef = uniform(1);
  private res = uniform(new THREE.Vector2(1, 1));     // drawing buffer, px
  private texel = uniform(new THREE.Vector2(1, 1));   // one px, in uv
  /** drawing-buffer px per CSS px: paper grain and wobble keep their size on screen at any resolution
   *  (a postcard rendered at 2x looks like the screen, only sharper) */
  readonly pxScale = uniform(1);
  /** the resolve inputs, kept for building the watercolour variant */
  private gb: Record<string, any> = {};
  private abstraction: Abstraction | null = null;
  private paper: THREE.DataTexture | null = null;
  private wcComposite: any = null;
  private look: Look = 'photo';
  private glowAt = -1;
  /** 1 in watercolour mode: vehicles and people paint themselves (wcSurface) into the forward layer */
  private wcOn = uniform(0);   // night / lit share when the watercolour glow was last drawn
  private tilt = false;
  readonly wc = wc;

  /** shadows: half-width (m) of the box the city shadow map must cover */
  constructor(private renderer: THREE.WebGPURenderer, shadows?: { half: number }) {
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const opts = { type: THREE.HalfFloatType, depthBuffer: true };
    this.city = new THREE.RenderTarget(size.x, size.y, { ...opts, count: GBUF.length });
    GBUF.forEach((n, i) => { this.city.textures[i].name = n; });
    // normals are axis-aligned (-1 / 0 / 1) and the glass share is 0..1: 8 bits store them exactly
    // (encoded x 0.5 + 0.5; 4 bytes less per pixel to write and read than half floats)
    this.city.textures[2].type = THREE.UnsignedByteType;
    (this.city as any).label = 'gbuffer';   // (names for the GPU pass timings, main.ts)
    this.city.depthTexture = new THREE.DepthTexture(size.x, size.y, THREE.FloatType);   // (32-bit: copyable)
    this.fwd = new THREE.RenderTarget(size.x, size.y, opts);
    this.fwd.depthTexture = new THREE.DepthTexture(size.x, size.y, THREE.FloatType);
    this.glow = new THREE.RenderTarget(size.x, size.y, opts);
    (this.fwd as any).label = 'fwd'; (this.glow as any).label = 'glow';
    this.glow.depthTexture = this.fwd.depthTexture;   // shared: glows are hidden by city and vehicles

    if (shadows) {
      this.stat = this.shadowMap(STATIC_SIZE, shadows.half, 'shadowCity');
      this.statTexel = (2 * shadows.half) / STATIC_SIZE;
      this.dyn = this.shadowMap(DYN_SIZE, DYN_HALF, 'shadowDyn');
      this.dyn.cam.layers.set(DYNAMIC_SHADOW_LAYER);
    }

    // --- resolve: light the city ---
    const alb = texture(this.city.textures[0], uv());
    const emi = texture(this.city.textures[1], uv());
    const nrmTex = texture(this.city.textures[2], uv());
    const nrm = vec4(nrmTex.xyz.mul(2).sub(1), nrmTex.w);   // (stored x 0.5 + 0.5)
    const depth = texture(this.city.depthTexture, uv()).x;
    const dist = perspectiveDepthToViewZ(depth, this.near, this.far).negate();
    const world = this.camWorld.mul(vec4(getViewPosition(uv(), depth, this.projInv), 1)).xyz;
    const lit = alb.rgb.mul(this.light(nrm.xyz, world));
    const glow = cityGlow(emi, nrm.w);   // (lamps and lit windows, after dark)
    const fogged = mix(lit.add(glow), this.fogCol, smoothstep(this.fogNear, this.fogFar, dist));
    // noise map (noisemap.ts): the city tinted by the averaged sound level at each point of the ground plan
    const noisy = noiseOverlay(fogged, noiseLevelAt(world));
    const cityCol = select(depth.greaterThanEqual(1), vec3(this.background as any), noisy);
    // forward layer is premultiplied (cleared to transparent black)
    const f = texture(this.fwd.texture, uv());
    const g = texture(this.glow.texture, uv());
    this.composite = vec4(cityCol.mul(float(1).sub(f.a)).add(f.rgb).add(g.rgb), 1);
    this.viewZ = perspectiveDepthToViewZ(texture(this.fwd.depthTexture, uv()).x, this.near, this.far);
    this.gb = { alb, nrm, depth, dist, world, f, g, glow };
    this.res.value.copy(size); this.texel.value.set(1 / size.x, 1 / size.y);

    this.pipeline = new THREE.RenderPipeline(renderer);
    this.pipeline.outputColorTransform = false;
    this.setTilt(false);
  }

  /** Light arriving at a surface (multiply by albedo): sun (with shadows) and sky. Shared by the city
   *  (resolve pass) and forward-lit objects such as vehicles, so both look the same. */
  light(n: any, world: any, vehicleShadows = true, taps = 4): any {
    // three.js physical lights on a rough dielectric: Lambert diffuse (albedo / π) from sun and hemisphere
    const hemi = mix(this.groundCol, this.skyCol, n.y.mul(0.5).add(0.5));
    let sun: any = this.sunCol.mul(max(dot(n, this.sunDir), 0));
    if (this.stat && this.dyn && world) {
      // looked up a little off the surface against shadow acne, by about one texel of the map: the city map
      // spans the whole region (~1.4 m texels; 0.35 m gave stripes over open ground), the vehicle map 0.23 m
      const webgl = this.renderer.coordinateSystem === THREE.WebGLCoordinateSystem;
      const lookup = (sm: ShadowMap, size: number, bias: number, off: number) => {
        const c = sm.mat.mul(vec4(world.add(n.mul(off)), 1));
        const ndc = c.xyz.div(c.w);
        const suv = vec2(ndc.x.mul(0.5).add(0.5), ndc.y.mul(0.5).add(0.5).oneMinus());
        const z = (webgl ? ndc.z.mul(0.5).add(0.5) : ndc.z).sub(bias);
        let lit: any = float(0);
        const offs = taps === 1 ? [[0, 0]] : [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]];   // 2×2 PCF (or 1 tap)
        for (const [dx, dy] of offs)
          lit = lit.add(step(z, texture(sm.rt.depthTexture!, suv.add(vec2(dx / size, dy / size))).x));
        const inside = suv.x.greaterThan(0).and(suv.x.lessThan(1)).and(suv.y.greaterThan(0)).and(suv.y.lessThan(1));
        return select(inside, lit.mul(1 / offs.length), float(1));
      };
      // depth range 5000 m: 1e-4 ≈ 0.5 m
      // (vehicles skip the vehicle shadow map: at its resolution they would shadow themselves)
      const statOff = Math.max(0.35, this.statTexel * 1.0);
      const st = lookup(this.stat, STATIC_SIZE, 1e-4, statOff);
      const sh = vehicleShadows ? min(st, lookup(this.dyn, DYN_SIZE, 5e-5, 0.35)) : st;
      sun = sun.mul(sh);
    }
    // (× 1.1: a faint specular share)
    return hemi.add(sun).mul(1.1 / Math.PI);
  }

  /** material for the voxel vehicle models (vehicleModels.ts): albedo from the model's fixed colours
   *  (vcol) or the instance's paint (vmat 1); head / tail lights (vmat 2 / 3) glow, mostly at night; lit like
   *  the city, plus the street lamps at night */
  vehicleMaterial() {
    const m = new THREE.MeshBasicNodeMaterial();
    const kind = attribute('vmat', 'float').add(0.5).floor();   // (interpolated: not exactly an integer)
    // paint a little muted, like the LiDAR colours of the city around it
    const paint = attribute('paint', 'vec3'), pl = dot(paint, vec3(0.299, 0.587, 0.114));
    const alb = select(kind.equal(1), mix(paint, vec3(pl), 0.25).mul(0.85), attribute('vcol', 'vec3'));
    const sky = this.light(normalWorld, positionWorld, false, 1);   // (small objects: one shadow tap is enough)
    const grime = weathered(0.25, 0.9), lampLit = lampLightAt(positionWorld, 0.8).mul(night);
    const l = sky.mul(grime).add(lampLit);
    const lamp = select(kind.equal(2), vec3(4, 3.6, 3), select(kind.equal(3), vec3(2.6, 0.15, 0.1), vec3(0)));
    // lights: 0 parked (off), 1 driving, 2 driving with blue beacons (emergency call)
    const lights = attribute('lights', 'float');
    // beacons: a double flash, the left half and right half of the roof bar in turn
    const flash = (ph: any) => { const f = fract(beaconTime.mul(1.4).add(ph)); return step(f, 0.1).add(step(abs(f.sub(0.2)), 0.05)); };
    const beacon = select(kind.equal(4), flash(0), select(kind.equal(5), flash(0.5), float(0))).mul(step(1.5, lights));
    const own = lamp.mul(night.mul(0.9).add(0.1)).mul(min(lights, 1)).add(vec3(0.08, 0.3, 4.5).mul(beacon));
    m.colorNode = select(this.wcOn.greaterThan(0.5), vec4(this.wcSurface(alb.mul(grime), sky, lampLit).add(own.mul(0.5)), 1),
      vec4(alb.mul(l).add(own), 1));
    return m;
  }

  /** material for pedestrians (pedestrians.ts): shirt / skin / trousers per instance, legs and arms
   *  swing with the walk phase (vertex shader) */
  pedestrianMaterial() {
    const m = new THREE.MeshBasicNodeMaterial();
    const part = attribute('part', 'vec2'), walk = attribute('walk', 'vec2');
    const limb = part.y.add(0.5).floor(), mat = part.x.add(0.5).floor();
    const ph = walk.x, pg = positionGeometry;
    const legSign = select(limb.equal(2), float(-1), float(1)), armSign = select(limb.equal(4), float(-1), float(1));
    const leg = select(limb.lessThan(3).and(limb.greaterThan(0)), sin(ph).mul(legSign).mul(0.2).mul(float(0.875).sub(pg.y).div(0.875)), float(0));
    const arm = select(limb.greaterThan(2), sin(ph).mul(armSign).mul(-0.14).mul(float(1.5).sub(pg.y).div(0.65)), float(0));
    // (positionNode replaces the already instanced position: add the swing to positionLocal, turned by
    // the person's heading `yaw`, instead of starting from the raw geometry)
    const dx = leg.add(arm), yaw = walk.y;
    m.positionNode = positionLocal.add(vec3(cos(yaw).mul(dx), abs(sin(ph)).mul(0.025), sin(yaw).negate().mul(dx)));
    const alb = select(mat.equal(1), attribute('shirt', 'vec3'), select(mat.equal(2), attribute('skin', 'vec3'),
      select(mat.equal(3), attribute('pants', 'vec3'), vec3(0.04, 0.035, 0.03))));
    const sky = this.light(normalWorld, positionWorld, false);
    const grime = weathered(0.125, 0.3), lampLit = lampLightAt(positionWorld, 0.8).mul(night);
    m.colorNode = select(this.wcOn.greaterThan(0.5), vec4(this.wcSurface(alb.mul(grime), sky, lampLit), 1),
      vec4(alb.mul(sky.mul(grime).add(lampLit)), 1));
    return m;
  }

  /** miniature look: shallow depth of field on the composited image (city + forward layer) */
  setTilt(on: boolean) { this.setLook(this.look, on); }

  /** look: photo or watercolour; tilt: miniature depth of field. radius: Kuwahara size (low tier: smaller) */
  setLook(look: Look, tilt = this.tilt, radius = 3) {
    this.look = look; this.tilt = tilt;
    this.wcOn.value = look === 'wc' ? 1 : 0;
    if (look === 'wc' && !this.wcComposite) {
      this.paper = paperTexture();
      this.abstraction = new Abstraction(this.city.textures[0], this.city.textures[1], this.city.textures[2],
        this.city.depthTexture!, this.near, this.far, radius);
      this.abstraction.setSize(this.city.width, this.city.height);
      this.wcComposite = this.watercolor();
    }
    let c = look === 'wc' ? this.wcComposite : this.composite;
    if (tilt) {
      const blurred: any = dof(c, this.viewZ, focusDistance, focalLength, BOKEH);
      c = look === 'wc' ? vec4(blurred.rgb, 1) : vec4(saturation(blurred.rgb, 1.3), 1);
    }
    if (look === 'wc') {
      // painted in display space already (no tone mapping); then shifted along the paper's relief
      const img = convertToTexture(renderOutput(c, THREE.NoToneMapping, THREE.SRGBColorSpace));
      const relief = texture(this.paper!, uv().mul(this.res).div(this.pxScale.mul(PAPER_PX))).rg.mul(2).sub(1);
      this.pipeline.outputNode = (img as any).sample(uv().add(relief.mul(wc.distortion.mul(1.5)).mul(this.pxScale).mul(this.texel)));
    } else this.pipeline.outputNode = fxaa(renderOutput(c));
    this.pipeline.needsUpdate = true;
  }

  /** Watercolour paint of a surface, in display space (paper = 1), before pigment density: the local colour
   *  as a wash, lit (tinted by the light: warm at dusk) or under a cool shadow glaze; after dark a dimmed
   *  ultramarine nocturne. sky: light from sun and sky (this.light); albedo linear. */
  private wcWash(albedo: any, sky: any) {
    const LUM = vec3(0.299, 0.587, 0.114);
    const s = sky.div(this.wcRef);                 // (relative to full sun)
    const t = dot(s, LUM);
    const hue = s.div(max(t, 1e-3)).clamp(0, 2);
    const glaze = vec3(0.66, 0.7, 0.86).mul(t.mul(0.4).add(0.8)).clamp(0, 1);
    const shade = mix(glaze, mix(vec3(1), hue, 0.35), smoothstep(0.3, 0.6, t));
    // (LiDAR albedo is dark, ~0.1-0.2: exposed like the photo look before it becomes a wash)
    // (more saturated than the albedo: averaging the voxels' varied colours greys them, and paint is pure)
    const g = pow(max(albedo.mul(wc.exposure), vec3(0)), vec3(1 / 2.2));
    const local = mix(vec3(dot(g, LUM)), g, 1.3).clamp(0, 1);
    const day = mix(vec3(1), local.mul(shade), 0.88);
    const nocturne = mix(local.mul(vec3(0.55, 0.6, 0.85)), vec3(dot(local, LUM)).mul(vec3(0.5, 0.55, 0.8)), 0.4).mul(0.75);
    return { T: mix(day, mix(vec3(1), nocturne, 0.92), night), local };
  }

  /** a forward-layer surface (vehicle, person) in watercolour, as linear colour: the wash; under a street
   *  lamp (lamp: its light) its own colour comes back, warmed (unlike the ground, which is left as paper) */
  private wcSurface(albedo: any, sky: any, lamp: any) {
    const { T, local } = this.wcWash(albedo, sky);
    const lift = float(1).sub(exp(dot(lamp, vec3(0.299, 0.587, 0.114)).mul(-1.2))).mul(0.7).mul(wc.lights).min(1);
    const lampLit = mix(vec3(1), local.mul(vec3(1, 0.92, 0.8)), 0.88);
    return pow(mix(T, lampLit, lift), vec3(2.2));
  }

  /** the watercolour resolve (watercolor.ts): transmittance T (paper = 1) per pixel, then pigment density */
  private watercolor(): any {
    const { alb, nrm, depth, dist, world, f, g, glow } = this.gb;
    const ab = this.abstraction!, paper = this.paper!;
    const LUM = vec3(0.299, 0.587, 0.114);
    const gamma = (c: any) => pow(max(c, vec3(0)), vec3(1 / 2.2));
    const sheet = texture(paper, uv().mul(this.res).div(this.pxScale.mul(PAPER_PX)));   // the paper: fixed to the screen
    // pigment blotches: fixed to the world, on the plane of each (axis-aligned) voxel face
    const an: any = abs(nrm.xyz);
    const plane = mix(mix(world.xy, world.zy, step(0.5, an.x)), world.xz, step(0.5, an.y));
    const blot = texture(paper, plane.div(60)).a;
    // local colour: the abstracted washes, or (wcVox) the voxels' own colours
    const raw = alb.rgb;
    const A = mix(raw, ab.albedo(raw), wc.abstraction.mul(float(1).sub(wc.vox.mul(0.7))));
    // the wash: lit or under the shadow glaze, a nocturne after dark (wcWash)
    let T: any = this.wcWash(A, this.light(nrm.xyz, world)).T;
    const up = (uv() as any).y.oneMinus();
    const nightSky = mix(vec3(0.42, 0.45, 0.62), vec3(0.2, 0.22, 0.38), up);
    // distance: fades to unpainted paper (by night: into the sky), along a ragged boundary
    const fade = smoothstep(this.fogNear.mul(0.3), this.fogFar.mul(0.5), dist.mul(blot.mul(0.5).add(0.75)));
    const horizon = mix(vec3(1), mix(vec3(0.42, 0.45, 0.62), vec3(0.2, 0.22, 0.38), up), night);
    T = mix(T, horizon, fade);
    // sky: paper, with a faint wash of the sky colour towards the top (by night: indigo)
    const sky = mix(mix(vec3(1), gamma(this.background), up.mul(0.4).add(0.1)), nightSky, night);
    T = select(depth.greaterThanEqual(1), sky, T);
    // the forward layer (vehicles, people, overlays), painted the same way
    // the forward layer is paint already (vehicles and people: wcSurface; overlays, rain: their own colours)
    const fT = gamma(f.rgb.div(max(f.a, 1e-3))).min(1);
    T = noiseOverlay(T, noiseLevelAt(world));   // (the city only, as in the photo look)
    T = T.mul(float(1).sub(f.a)).add(fT.mul(f.a));
    // what follows is measured on the city G-buffer (its edges, its surfaces, the lamp light on them): it
    // must not be painted over the vehicles and people in front of it, or they look see-through
    const city = float(1).sub(f.a);
    // pigment density: pooling at wash edges (and voxel steps, nearby, with wcVox), blotches, granulation
    const stepsUpTo = mix(float(40), float(1500), wc.vox.mul(wc.vox));
    const steps = voxelSteps(this.city.textures[2], this.texel).mul(wc.vox.smoothstep(0, 0.5))
      .mul(float(1).sub(smoothstep(stepsUpTo.mul(0.5), stepsUpTo, dist)));
    const painted = vec3(1).sub(T).length().mul(4).clamp(0, 1);     // (no pooling on bare paper)
    const edge = ab.edge().add(steps).mul(wc.edge).mul(painted).mul(0.7).mul(city);
    const blotD = blot.sub(0.5).mul(0.5).mul(wc.turbulence).mul(float(1).sub(fade)).mul(city);
    const gran = float(1).sub(sheet.b).mul(0.3).mul(wc.granulation).mul(mix(float(0.5), float(1.5), dot(T, LUM))).mul(painted);
    // Lights after dark are left as paper (painters paint around them): lamps, lit windows and the lamp
    // halos lift the pigment, sharp at the source and bleeding outwards like wet-in-wet (the blurred glow)
    // (the glow read at ~1 m on screen: up close a lit window is a soft dab, not a hard square of light)
    const soft = ab.glowAt(dist, glow);
    const lights = soft.add(ab.glowBleed()).mul(city).add(g.rgb);   // (halos: depth-tested already)
    const lift = float(1).sub(exp(dot(lights, LUM).mul(-2.5))).mul(0.85).mul(wc.lights).min(1);   // (some pigment stays)
    const lightHue = lights.div(max(dot(lights, LUM), 1e-3)).clamp(0, 1.6);
    let paint: any = pow(T, vec3(edge.add(blotD).add(gran).add(night.mul(0.35)).add(1).max(0.3)));
    paint = mix(paint, mix(vec3(1, 0.93, 0.78), vec3(1, 0.93, 0.78).mul(lightHue), 0.4).min(1), lift);
    const paperCol = vec3(0.97, 0.95, 0.9);
    return vec4(pow(paint.mul(paperCol), vec3(2.2)).add(soft.mul(city).add(g.rgb).mul(0.25)), 1);
  }

  private fwdReady = false;
  setSize(w: number, h: number) {   // (shadow maps keep their size)
    this.fwdReady = false;
    this.city.setSize(w, h);
    this.abstraction?.setSize(w, h);
    this.res.value.set(w, h); this.texel.value.set(1 / w, 1 / h);
    this.fwd.setSize(w, h);
    this.glow.setSize(w, h);
  }

  /** copy light / fog / camera state into the resolve uniforms */
  sync(camera: THREE.PerspectiveCamera, sunLight: THREE.DirectionalLight, hemi: THREE.HemisphereLight,
    fog: THREE.Fog, background: THREE.Color) {
    this.sunDir.value.subVectors(sunLight.position, sunLight.target.position).normalize();
    this.sunCol.value.copy(sunLight.color).multiplyScalar(sunLight.intensity);
    this.skyCol.value.copy(hemi.color).multiplyScalar(hemi.intensity);
    this.groundCol.value.copy(hemi.groundColor).multiplyScalar(hemi.intensity);
    this.fogCol.value.copy(fog.color);
    this.fogNear.value = fog.near;
    this.fogFar.value = fog.far;
    this.background.value.copy(background);
    this.near.value = camera.near;
    this.far.value = camera.far;
    this.camWorld.value.copy(camera.matrixWorld);
    this.projInv.value.copy(camera.projectionMatrixInverse);
    const lum = (c: THREE.Color) => 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    if (this.abstraction) this.abstraction.pxPerM.value = this.city.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    this.wcRef.value = Math.max(1e-4, (lum(this.skyCol.value) + lum(this.sunCol.value)) * 1.1 / Math.PI);
  }

  get shadows() { return this.stat !== null; }

  /** a shadow map: depth target (32-bit: copyable on WebGPU) and an orthographic sun camera */
  private shadowMap(size: number, half: number, label: string): ShadowMap {
    const rt = new THREE.RenderTarget(size, size, { type: THREE.UnsignedByteType, depthBuffer: true });
    rt.texture.name = 'output';
    rt.depthTexture = new THREE.DepthTexture(size, size, THREE.FloatType);
    (rt as any).label = label;
    const cam = new THREE.OrthographicCamera(-half, half, half, -half, 1, 5000);
    cam.coordinateSystem = this.renderer.coordinateSystem;
    cam.updateProjectionMatrix();
    return { rt, cam, mat: uniform(new THREE.Matrix4()) };
  }

  private aim(sm: ShadowMap, center: THREE.Vector3) {
    sm.cam.position.copy(center).addScaledVector(this.sunDir.value, 2500);
    sm.cam.lookAt(center);
    sm.cam.updateMatrixWorld();
    sm.mat.value.multiplyMatrices(sm.cam.projectionMatrix, sm.cam.matrixWorldInverse);
  }

  /** city shadow map over the whole region (expensive: when the sun moved or other tiles were loaded) */
  renderStaticShadow(cityScene: THREE.Scene, center: THREE.Vector3) {
    if (!this.stat) return;
    this.job = null;   // (supersedes a sliced redraw in progress)
    this.aim(this.stat, center);
    const r = this.renderer;
    r.setRenderTarget(this.stat.rt);
    r.setMRT(this.outputMRT);
    r.clear();
    r.render(cityScene, this.stat.cam);
    r.setMRT(null);
    r.setRenderTarget(null);
  }

  // --- city shadows in slices: after tiles load, the new map is drawn into a back buffer a group of
  // tiles per frame (depth testing merges the groups exactly as one draw would) and copied to the front
  // when complete, so there is no 20-30 ms frame. (The sun moving still redraws at once: see above.)
  private statBack: ShadowMap | null = null;
  private job: { groups: THREE.Object3D[][]; k: number } | null = null;
  get shadowBusy() { return this.job !== null; }
  private statTexel = 1;   // m per texel of the city shadow map

  beginStaticShadow(cityScene: THREE.Scene, center: THREE.Vector3) {
    if (!this.stat) return;
    this.statBack ??= this.shadowMap(STATIC_SIZE, 1, 'shadowCity');
    this.statBack.cam.copy(this.stat.cam);
    this.aim(this.statBack, center);
    // the tiles drawn now, in groups of about SLICE_QUADS
    const groups: THREE.Object3D[][] = [[]];
    let n = 0;
    cityScene.traverseVisible((o) => {
      if (!(o as THREE.Mesh).isMesh) return;
      const q = ((o as THREE.Mesh).geometry as THREE.InstancedBufferGeometry).instanceCount ?? 0;
      if (n > 0 && n + q > SLICE_QUADS) { groups.push([]); n = 0; }
      groups[groups.length - 1].push(o); n += q;
    });
    this.job = { groups, k: 0 };
  }

  /** draw the next group; returns true when the new map is complete and in use */
  stepStaticShadow(cityScene: THREE.Scene) {
    const job = this.job, back = this.statBack;
    if (!job || !back || !this.stat) return true;
    const group = new Set(job.groups[job.k]);
    const hidden: THREE.Object3D[] = [];
    cityScene.traverseVisible((o) => { if ((o as THREE.Mesh).isMesh && !group.has(o)) hidden.push(o); });
    for (const o of hidden) o.visible = false;
    const off = job.groups[job.k].filter((o) => !o.visible && o.parent);   // (hidden by a LOD change since)
    for (const o of off) o.visible = true;
    const r = this.renderer, autoClear = r.autoClear;
    r.setRenderTarget(back.rt);
    r.setMRT(this.outputMRT);
    if (job.k === 0) r.clear();
    r.autoClear = false;
    r.render(cityScene, back.cam);
    r.autoClear = autoClear;
    r.setMRT(null);
    r.setRenderTarget(null);
    for (const o of hidden) o.visible = true;
    for (const o of off) o.visible = false;
    if (++job.k < job.groups.length) return false;
    // complete: the back map becomes the front one
    r.copyTextureToTexture(back.rt.depthTexture!, this.stat.rt.depthTexture!);
    this.stat.mat.value.copy(back.mat.value);
    this.job = null;
    return true;
  }

  /** vehicle shadow map around `focus` (every frame while they move) */
  renderDynamicShadow(fwdScene: THREE.Scene, focus: THREE.Vector3) {
    if (!this.dyn) return;
    // snap to whole texels so shadows do not shimmer when the view pans
    const t = (2 * DYN_HALF) / DYN_SIZE;
    const f = focus.clone().applyMatrix4(this.dyn.cam.matrixWorldInverse);
    f.x = Math.round(f.x / t) * t; f.y = Math.round(f.y / t) * t;
    this.aim(this.dyn, f.applyMatrix4(this.dyn.cam.matrixWorld));
    const r = this.renderer;
    r.setRenderTarget(this.dyn.rt);
    r.clear();
    // plain material: the lit one samples this very shadow map (a feedback loop)
    const override = fwdScene.overrideMaterial;
    fwdScene.overrideMaterial = this.depthOnly;
    r.render(fwdScene, this.dyn.cam);
    fwdScene.overrideMaterial = override;
    r.setRenderTarget(null);
  }

  /** draw the city G-buffer (expensive; only when it changed) */
  renderCity(cityScene: THREE.Scene, camera: THREE.Camera) {
    const r = this.renderer;
    r.setRenderTarget(this.city);
    r.setMRT(this.cityMRT);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.render(cityScene, camera);
    r.setMRT(null);
    r.setRenderTarget(null);
    if (this.look === 'wc') this.abstraction!.render(r);   // (the washes follow the city G-buffer)
    this.glowAt = -1;
  }

  /** draw the forward layer on a copy of the city depth and the glow layer, then resolve and present */
  present(fwdScene: THREE.Scene, glowScene: THREE.Scene, camera: THREE.Camera) {
    const r = this.renderer;
    const autoClear = r.autoClear;
    // the city depth copied in by the GPU, so the forward layer is depth-tested against it (a shader writing
    // depth would disable early depth rejection for the vehicles drawn after it: hidden parked cars would
    // all be shaded)
    if (!this.fwdReady) {   // (the copy needs the target's framebuffer: it exists once it was drawn into)
      r.setRenderTarget(this.fwd); r.clear(); r.setRenderTarget(null);
      this.fwdReady = true;
    }
    r.copyTextureToTexture(this.city.depthTexture!, this.fwd.depthTexture!);
    r.setRenderTarget(this.fwd);
    r.setClearColor(0x000000, 0);
    r.clear(true, false, false);
    r.autoClear = false;
    r.render(fwdScene, camera);
    r.setRenderTarget(this.glow);
    r.clear(true, false, false);
    r.render(glowScene, camera);
    r.autoClear = autoClear;
    r.setRenderTarget(null);
    // watercolour: the bleeding glow follows the city and the hour (windows switch on and off)
    if (this.look === 'wc') {
      const key = night.value * 1000 + windowsLit.value;
      if (key !== this.glowAt) { this.glowAt = key; this.abstraction!.renderGlow(r); }   // (by day: cleared to black)
    }
    this.pipeline.render();
  }
}
