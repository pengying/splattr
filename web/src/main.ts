import * as THREE from "three";
import { VRButton } from "three/examples/jsm/webxr/VRButton.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import type { WorldManifest, WorldSummary } from "./types";

// ── DOM References ───────────────────────────────────────────────────────────
const viewportEl = document.getElementById("viewport")!;
const loadingEl = document.getElementById("loading")!;
const loadingTextEl = document.getElementById("loading-text")!;
const worldSelectEl = document.getElementById("world-select") as HTMLSelectElement;
const worldStatsEl = document.getElementById("world-stats")!;
const btnQuality = document.getElementById("btn-quality") as HTMLButtonElement;
const btnSharpness = document.getElementById("btn-sharpness") as HTMLButtonElement;
const btnCas = document.getElementById("btn-cas") as HTMLButtonElement;
const btnWalkMode = document.getElementById("btn-walk-mode") as HTMLButtonElement;
const btnAudio = document.getElementById("btn-audio") as HTMLButtonElement;
const btnDebug = document.getElementById("btn-debug") as HTMLButtonElement;
const btnReset = document.getElementById("btn-reset") as HTMLButtonElement;
const btnReplay = document.getElementById("btn-replay") as HTMLButtonElement;
const btnFlipY = document.getElementById("btn-flip-y") as HTMLButtonElement;
const replaySlider = document.getElementById("replay-slider") as HTMLInputElement;
const replayTimeEl = document.getElementById("replay-time")!;
const debugReadoutEl = document.getElementById("debug-readout")!;
const debugTextEl = document.getElementById("debug-text")!;
const xrSlotEl = document.getElementById("xr-slot")!;

// ── Three.js + Spark.js Setup ────────────────────────────────────────────────
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07090d);

const camera = new THREE.PerspectiveCamera(
  70,
  window.innerWidth / window.innerHeight,
  0.05,
  1000
);

// Camera rig holds the user's floor position (for both Desktop walk & WebXR local-floor!)
const cameraRig = new THREE.Group();
cameraRig.add(camera);
scene.add(cameraRig);

// Spark recommends antialias: false for optimal splat performance & sorting
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType("local-floor");
viewportEl.appendChild(renderer.domElement);

const SHARPNESS_PRESETS = [
  { label: "Sharp", blur: 0.2, focal: 1.0 },
  { label: "Crisp", blur: 0.14, focal: 1.0 },
  { label: "Ultra Crisp", blur: 0.09, focal: 1.0 },
  { label: "Soft", blur: 0.3, focal: 1.0 },
] as const;
let sharpnessIdx = 0;

const CAS_PRESETS = [
  { label: "CAS Off", strength: 0.0 },
  { label: "CAS Low", strength: 0.35 },
  { label: "CAS Crisp", strength: 0.7 },
] as const;
let casIdx = 1; // Default: subtle FidelityFX CAS sharpening on desktop

// Lightweight AMD FidelityFX CAS post-processing pass (desktop only; bypassed in WebXR).
// Spark renders into offscreen render targets in linear working space (encodeLinear=true),
// so we use a HalfFloat linear target and convert Linear -> sRGB before CAS to avoid gamma crush & 8-bit banding!
const casSupported =
  renderer.capabilities.isWebGL2 && Boolean(renderer.extensions.get("EXT_color_buffer_float"));
const casBufSize = new THREE.Vector2();
renderer.getDrawingBufferSize(casBufSize);
const casTarget = new THREE.WebGLRenderTarget(
  Math.max(1, casBufSize.x),
  Math.max(1, casBufSize.y),
  {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: casSupported ? THREE.HalfFloatType : THREE.UnsignedByteType,
    depthBuffer: true,
    stencilBuffer: false,
  }
);
const casCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const casScene = new THREE.Scene();
const casMaterial = new THREE.ShaderMaterial({
  uniforms: {
    tDiffuse: { value: casTarget.texture },
    uTexelSize: { value: new THREE.Vector2(1 / Math.max(1, casBufSize.x), 1 / Math.max(1, casBufSize.y)) },
    uSharpness: { value: CAS_PRESETS[casIdx].strength },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uTexelSize;
    uniform float uSharpness;
    varying vec2 vUv;
    vec3 toSrgb(vec3 lin) {
      return pow(clamp(lin, 0.0, 1.0), vec3(1.0 / 2.2));
    }
    void main() {
      vec3 a = toSrgb(texture2D(tDiffuse, vUv + vec2(0.0, -uTexelSize.y)).rgb);
      vec3 b = toSrgb(texture2D(tDiffuse, vUv + vec2(-uTexelSize.x, 0.0)).rgb);
      vec3 c = toSrgb(texture2D(tDiffuse, vUv).rgb);
      vec3 d = toSrgb(texture2D(tDiffuse, vUv + vec2(uTexelSize.x, 0.0)).rgb);
      vec3 e = toSrgb(texture2D(tDiffuse, vUv + vec2(0.0, uTexelSize.y)).rgb);
      vec3 mn = min(min(min(a, b), min(d, e)), c);
      vec3 mx = max(max(max(a, b), max(d, e)), c);
      vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0);
      amp = sqrt(amp);
      float peak = -1.0 / mix(8.0, 5.0, clamp(uSharpness, 0.0, 1.0));
      vec3 w = amp * peak;
      vec3 outCol = clamp((c + (a + b + d + e) * w) / (1.0 + 4.0 * w), 0.0, 1.0);
      gl_FragColor = vec4(outCol, 1.0);
    }
  `,
  depthTest: false,
  depthWrite: false,
});
casScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), casMaterial));

const isMobileOrXr = /Android|Quest|Mobile/i.test(navigator.userAgent);

const spark = new SparkRenderer({
  renderer,
  blurAmount: SHARPNESS_PRESETS[sharpnessIdx].blur,
  focalAdjustment: SHARPNESS_PRESETS[sharpnessIdx].focal,
  enableLod: true,
  enableLodFetching: true,
  lodSplatCount: isMobileOrXr ? 1_250_000 : 6_000_000,
  lodRenderScale: isMobileOrXr ? 1.0 : 0.75,
});
scene.add(spark);

// Optional WebXR button (active on HTTPS / localhost in WebXR-capable browsers like Android XR)
const vrBtn = VRButton.createButton(renderer, {
  optionalFeatures: ["local-floor", "bounded-floor", "hand-tracking"],
});
if (vrBtn) {
  xrSlotEl.appendChild(vrBtn);
}

// ── App State ────────────────────────────────────────────────────────────────
let currentWorldId = "";
let currentManifest: WorldManifest | null = null;
let currentSplat: SplatMesh | null = null;
let debugGroup: THREE.Group | null = null;
let floorCollider: THREE.Mesh | null = null;
let trajectoryCurve: THREE.CatmullRomCurve3 | null = null;
let trajectoryDuration = 10.0;
let audioEl: HTMLAudioElement | null = null;
let audioEnabled = false;

let walkMode = true; // true = hug local floor height; false = 6-DoF free fly
let debugVisible = false;
let splatFlipped = false;
let useXrLod = isMobileOrXr;
let useStreamingLod = true; // Prefer Spark 2.0 .rad distance-based HTTP-Range spatial streaming when available
let currentSummary: WorldSummary | null = null;

// Desktop look orientation (yaw/pitch)
let yaw = 0;
let pitch = 0;
let isDragging = false;
let lastPointerX = 0;
let lastPointerY = 0;

// Smooth click-to-teleport state
let teleportTarget: THREE.Vector3 | null = null;
const teleportRing = new THREE.Mesh(
  new THREE.RingGeometry(0.14, 0.22, 32),
  new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.85,
  })
);
teleportRing.rotation.x = -Math.PI / 2;
teleportRing.visible = false;
scene.add(teleportRing);

// Replay state
let replayPlaying = false;
let replayProgress = 0; // 0..1

// Keyboard input state
const keys = new Set<string>();

// XR snap-turn cooldown
let xrSnapReady = true;

// FPS tracker
let fpsFrames = 0;
let fpsAccum = 0;
let fpsDisplay = 0;

// ── Helpers ──────────────────────────────────────────────────────────────────
function setLoading(visible: boolean, text = "Loading…") {
  loadingTextEl.textContent = text;
  loadingEl.classList.toggle("hidden", !visible);
}

function getLocalFloorY(x: number, z: number): number {
  if (!currentManifest || currentManifest.trajectory.length === 0) {
    return currentManifest?.floor_y ?? 0;
  }
  // Nearest trajectory sample provides smooth local floor elevation on slopes/hills
  let bestDistSq = Infinity;
  let bestFloor = currentManifest.floor_y;
  for (const pt of currentManifest.trajectory) {
    const dx = pt.position[0] - x;
    const dz = pt.position[2] - z;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestFloor = pt.floor_y;
    }
  }
  return bestFloor;
}

function applyCameraOrientation() {
  camera.rotation.order = "YXZ";
  camera.rotation.y = yaw;
  camera.rotation.x = pitch;
  camera.rotation.z = 0;
}

function resetToSpawn() {
  if (!currentManifest) return;
  replayPlaying = false;
  replayProgress = 0;
  replaySlider.value = "0";
  updateReplayUI();
  teleportTarget = null;

  const [sx, sy, sz] = currentManifest.spawn.position;
  const [lx, ly, lz] = currentManifest.spawn.look_at;
  const floorY = getLocalFloorY(sx, sz);

  if (renderer.xr.isPresenting) {
    cameraRig.position.set(sx, floorY, sz);
  } else {
    cameraRig.position.set(sx, floorY, sz);
    camera.position.set(0, Math.max(0.4, sy - floorY), 0);
  }

  const dx = lx - sx;
  const dy = ly - sy;
  const dz = lz - sz;
  yaw = Math.atan2(-dx, -dz);
  const horiz = Math.hypot(dx, dz);
  pitch = THREE.MathUtils.clamp(Math.atan2(dy, Math.max(1e-4, horiz)), -1.4, 1.4);
  applyCameraOrientation();
}

function updateReplayUI() {
  btnReplay.textContent = replayPlaying ? "⏸ Pause Path" : "▶ Replay Path";
  btnReplay.classList.toggle("active", replayPlaying);
  replayTimeEl.textContent = `${(replayProgress * trajectoryDuration).toFixed(1)}s`;
}

function setAudioState(enabled: boolean) {
  audioEnabled = enabled;
  if (audioEl) {
    if (enabled) {
      audioEl.play().catch(() => {
        audioEnabled = false;
        btnAudio.textContent = "Audio Off";
        btnAudio.classList.remove("active");
      });
    } else {
      audioEl.pause();
    }
  }
  btnAudio.textContent = audioEnabled ? "Audio On" : "Audio Off";
  btnAudio.classList.toggle("active", audioEnabled);
}

function buildDebugVisuals(manifest: WorldManifest) {
  if (debugGroup) {
    scene.remove(debugGroup);
    debugGroup = null;
  }
  if (floorCollider) {
    scene.remove(floorCollider);
    floorCollider = null;
  }

  // Invisible raycastable floor plane for double-click teleportation
  const floorGeo = new THREE.PlaneGeometry(400, 400);
  const floorMat = new THREE.MeshBasicMaterial({ visible: false });
  floorCollider = new THREE.Mesh(floorGeo, floorMat);
  floorCollider.rotation.x = -Math.PI / 2;
  floorCollider.position.y = manifest.floor_y;
  scene.add(floorCollider);

  debugGroup = new THREE.Group();
  debugGroup.visible = debugVisible;

  // Floor grid centered around trajectory bounds
  const cx = 0.5 * (manifest.bounds.min[0] + manifest.bounds.max[0]);
  const cz = 0.5 * (manifest.bounds.min[2] + manifest.bounds.max[2]);
  const span = Math.max(
    12,
    Math.ceil(
      Math.max(
        manifest.bounds.max[0] - manifest.bounds.min[0],
        manifest.bounds.max[2] - manifest.bounds.min[2]
      ) * 1.5
    )
  );
  const grid = new THREE.GridHelper(span, Math.min(span, 80), 0x38bdf8, 0x1e3a5f);
  grid.position.set(cx, manifest.floor_y + 0.01, cz);
  debugGroup.add(grid);

  // Origin axes (1m each: R=X, G=Y up, B=Z)
  const axes = new THREE.AxesHelper(1.5);
  axes.position.set(0, manifest.floor_y + 0.02, 0);
  debugGroup.add(axes);

  // Camera trajectory spline + pose markers
  if (manifest.trajectory.length >= 2) {
    const rawPts = manifest.trajectory.map((p) => new THREE.Vector3(...p.position));

    // Smooth raw SfM poses (removes footstep/handlebar jitter) and thin knots by arc distance
    const smoothPts = (input: THREE.Vector3[], radius: number, yBoost = 1.6): THREE.Vector3[] => {
      const n = input.length;
      if (n <= 4 || radius < 1) return input.map((p) => p.clone());
      const sigmaXZ = Math.max(1.0, radius * 0.45);
      const sigmaY = Math.max(1.5, radius * 0.45 * yBoost);
      const out: THREE.Vector3[] = new Array(n);
      for (let i = 0; i < n; i++) {
        if (i === 0 || i === n - 1) {
          out[i] = input[i].clone();
          continue;
        }
        let sx = 0, sz = 0, wXZ = 0;
        let sy = 0, wY = 0;
        const j0 = Math.max(0, i - radius);
        const j1 = Math.min(n - 1, i + radius);
        for (let j = j0; j <= j1; j++) {
          const d = j - i;
          const kxz = Math.exp(-0.5 * (d / sigmaXZ) * (d / sigmaXZ));
          const ky = Math.exp(-0.5 * (d / sigmaY) * (d / sigmaY));
          sx += input[j].x * kxz;
          sz += input[j].z * kxz;
          wXZ += kxz;
          sy += input[j].y * ky;
          wY += ky;
        }
        out[i] = new THREE.Vector3(sx / wXZ, sy / wY, sz / wXZ);
      }
      return out;
    };

    const rad = Math.max(4, Math.min(16, Math.round(rawPts.length * 0.03)));
    const pass1 = smoothPts(rawPts, rad, 1.5);
    const smoothed = smoothPts(pass1, rad, 1.5);

    // Subsample knots to ~0.75m spacing so CatmullRom doesn't wiggle through dense micro-jitter
    const knots: THREE.Vector3[] = [smoothed[0]];
    for (let i = 1; i < smoothed.length - 1; i++) {
      if (smoothed[i].distanceTo(knots[knots.length - 1]) >= 0.75) {
        knots.push(smoothed[i]);
      }
    }
    knots.push(smoothed[smoothed.length - 1]);
    trajectoryCurve = new THREE.CatmullRomCurve3(
      knots.length >= 2 ? knots : smoothed,
      false,
      "centripetal",
      0.5
    );
    trajectoryCurve.arcLengthDivisions = Math.max(400, knots.length * 8);

    const curvePts = trajectoryCurve.getPoints(Math.max(120, knots.length * 6));
    const lineGeo = new THREE.BufferGeometry().setFromPoints(curvePts);
    const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
    debugGroup.add(new THREE.Line(lineGeo, lineMat));

    // Pose dots along trajectory
    const dotGeo = new THREE.SphereGeometry(0.06, 8, 8);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0xf472b6 });
    const inst = new THREE.InstancedMesh(dotGeo, dotMat, rawPts.length);
    const mat4 = new THREE.Matrix4();
    rawPts.forEach((p, idx) => {
      mat4.makeTranslation(p.x, p.y, p.z);
      inst.setMatrixAt(idx, mat4);
    });
    debugGroup.add(inst);

    const t0 = manifest.trajectory[0].timestamp_s;
    const t1 = manifest.trajectory[manifest.trajectory.length - 1].timestamp_s;
    trajectoryDuration = Math.max(4.0, t1 - t0);
  } else {
    trajectoryCurve = null;
    trajectoryDuration = 10.0;
  }

  scene.add(debugGroup);
}

// ── World Loader ─────────────────────────────────────────────────────────────
async function fetchPartsWithProgress(urls: string[], label: string): Promise<Uint8Array> {
  const partTotals = new Array<number>(urls.length).fill(0);
  const partLoaded = new Array<number>(urls.length).fill(0);

  const updateProgress = () => {
    const loaded = partLoaded.reduce((a, b) => a + b, 0);
    const total = partTotals.reduce((a, b) => a + b, 0);
    const mb = (loaded / (1024 * 1024)).toFixed(1);
    if (total > 0) {
      const pct = Math.min(100, Math.round((loaded / total) * 100));
      const totMb = (total / (1024 * 1024)).toFixed(1);
      setLoading(true, `Downloading ${label}: ${mb} / ${totMb} MB (${pct}%)`);
    } else {
      setLoading(true, `Downloading ${label}: ${mb} MB…`);
    }
  };

  const parts = await Promise.all(
    urls.map(async (url, idx) => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
      const total = Number(res.headers.get("Content-Length") || 0);
      partTotals[idx] = total;
      if (!res.body) {
        const buf = new Uint8Array(await res.arrayBuffer());
        partLoaded[idx] = buf.byteLength;
        partTotals[idx] = buf.byteLength;
        updateProgress();
        return buf;
      }
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        partLoaded[idx] = loaded;
        updateProgress();
      }
      const out = new Uint8Array(loaded);
      let offset = 0;
      for (const c of chunks) {
        out.set(c, offset);
        offset += c.byteLength;
      }
      return out;
    })
  );

  if (parts.length === 1) return parts[0];
  const totalBytes = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const p of parts) {
    merged.set(p, offset);
    offset += p.byteLength;
  }
  return merged;
}

async function loadWorld(summary: WorldSummary) {
  currentWorldId = summary.id;
  currentSummary = summary;
  setLoading(true, `Loading ${summary.name}…`);

  // Clean up previous world
  if (currentSplat) {
    scene.remove(currentSplat);
    currentSplat.dispose();
    currentSplat = null;
  }
  if (audioEl) {
    audioEl.pause();
    audioEl = null;
  }
  setAudioState(false);
  btnAudio.disabled = true;

  const manifestUrl = new URL(summary.manifest_url, window.location.href);
  const res = await fetch(manifestUrl.href);
  if (!res.ok) {
    throw new Error(`Failed to fetch manifest: ${res.status}`);
  }
  const manifest = (await res.json()) as WorldManifest;
  currentManifest = manifest;

  const hasRad = Boolean(manifest.rad_url);
  const hasXrLod = Boolean(manifest.xr_splat_url || manifest.xr_splat_parts?.length);
  const activeStreaming = hasRad && useStreamingLod;
  btnQuality.classList.toggle("hidden", !hasRad && !hasXrLod);
  const activeXr = !activeStreaming && hasXrLod && useXrLod;
  if (activeStreaming) {
    btnQuality.textContent = "LoD Stream";
    btnQuality.classList.add("active");
  } else {
    btnQuality.textContent = activeXr ? "XR 2M" : "Full SPZ";
    btnQuality.classList.toggle("active", !activeXr);
  }

  const baseUrl = new URL("./", manifestUrl).href;

  if (manifest.audio_url) {
    audioEl = new Audio(new URL(manifest.audio_url, baseUrl).href);
    audioEl.loop = true;
    audioEl.volume = 0.7;
    btnAudio.disabled = false;
  }

  buildDebugVisuals(manifest);
  resetToSpawn();

  let mbStr = "";
  let activeGs = manifest.num_gaussians;

  if (activeStreaming && manifest.rad_url) {
    const radUrl = new URL(manifest.rad_url, baseUrl).href;
    setLoading(true, `Connecting to LoD stream (${summary.name})…`);
    const mesh = new SplatMesh({ url: radUrl, paged: true });
    splatFlipped = false;
    scene.add(mesh);
    currentSplat = mesh;
    await mesh.initialized;
    const budgetM = ((spark.lodSplatCount ?? 3_000_000) / 1_000_000).toFixed(1);
    mbStr = `LoD Stream (${budgetM}M budget)`;
  } else {
    const activeFile = activeXr && manifest.xr_splat_url ? manifest.xr_splat_url : manifest.splat_url;
    const activeParts = activeXr ? manifest.xr_splat_parts : manifest.splat_parts;
    const partUrls =
      activeParts && activeParts.length > 0
        ? activeParts.map((p) => new URL(p, baseUrl).href)
        : [new URL(activeFile, baseUrl).href];
    const label =
      partUrls.length > 1 ? `${summary.name} (${partUrls.length} parts)` : `${summary.name} (${activeFile})`;
    const fileBytes = await fetchPartsWithProgress(partUrls, label);
    setLoading(true, `Unpacking Gaussians onto GPU…`);
    const mesh = new SplatMesh({ fileBytes, fileName: activeFile, lod: true });
    splatFlipped = false;
    scene.add(mesh);
    currentSplat = mesh;
    await mesh.initialized;
    activeGs = activeXr && manifest.xr_num_gaussians ? manifest.xr_num_gaussians : manifest.num_gaussians;
    mbStr = `${(fileBytes.byteLength / (1024 * 1024)).toFixed(1)} MB`;
  }

  const gsStr =
    activeGs >= 1_000_000
      ? `${(activeGs / 1_000_000).toFixed(2)}M`
      : `${Math.round(activeGs / 1000)}k`;
  const psnrStr =
    manifest.metrics?.mean_psnr_db != null
      ? ` · ${manifest.metrics.mean_psnr_db.toFixed(1)} dB`
      : "";
  worldStatsEl.textContent = `${gsStr} splats · ${mbStr}${psnrStr} · ${manifest.trajectory.length} poses`;

  setLoading(false);
}

// ── Input Handlers ───────────────────────────────────────────────────────────
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();

renderer.domElement.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  isDragging = true;
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;
  renderer.domElement.setPointerCapture(e.pointerId);
});

renderer.domElement.addEventListener("pointermove", (e) => {
  if (!isDragging || renderer.xr.isPresenting) return;
  const dx = e.clientX - lastPointerX;
  const dy = e.clientY - lastPointerY;
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;

  const sensitivity = 0.0032;
  yaw -= dx * sensitivity;
  pitch = THREE.MathUtils.clamp(pitch - dy * sensitivity, -1.48, 1.48);
  applyCameraOrientation();
});

renderer.domElement.addEventListener("pointerup", (e) => {
  isDragging = false;
  if (renderer.domElement.hasPointerCapture(e.pointerId)) {
    renderer.domElement.releasePointerCapture(e.pointerId);
  }
});

// Double-click on ground to smoothly teleport
renderer.domElement.addEventListener("dblclick", (e) => {
  if (!floorCollider || renderer.xr.isPresenting) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointerNdc, camera);
  const hits = raycaster.intersectObject(floorCollider);
  if (hits.length > 0) {
    const pt = hits[0].point;
    const dist = pt.distanceTo(cameraRig.position);
    if (dist < 40) {
      replayPlaying = false;
      updateReplayUI();
      const fy = getLocalFloorY(pt.x, pt.z);
      teleportTarget = new THREE.Vector3(pt.x, fy, pt.z);
      teleportRing.position.set(pt.x, fy + 0.03, pt.z);
      teleportRing.visible = true;
    }
  }
});

// Scroll wheel steps gently forward/backward
renderer.domElement.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (renderer.xr.isPresenting) return;
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    if (walkMode) fwd.y = 0;
    fwd.normalize();
    cameraRig.position.addScaledVector(fwd, -e.deltaY * 0.0025);
  },
  { passive: false }
);

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  const code = e.code;
  keys.add(code);

  if (code === "KeyF") {
    walkMode = !walkMode;
    btnWalkMode.textContent = walkMode ? "Walk Mode" : "Free Fly";
    btnWalkMode.classList.toggle("active", walkMode);
  } else if (code === "KeyG") {
    toggleDebug();
  } else if (code === "KeyR") {
    resetToSpawn();
  } else if (code === "KeyB") {
    cycleSharpness();
  } else if (code === "KeyC") {
    cycleCas();
  } else if (code === "KeyM" && !btnAudio.disabled) {
    setAudioState(!audioEnabled);
  } else if (code === "Space") {
    e.preventDefault();
    toggleReplay();
  }
});

window.addEventListener("keyup", (e) => {
  keys.delete(e.code);
});

function toggleDebug() {
  debugVisible = !debugVisible;
  if (debugGroup) debugGroup.visible = debugVisible;
  btnDebug.classList.toggle("active", debugVisible);
  debugReadoutEl.classList.toggle("hidden", !debugVisible);
}

function toggleReplay() {
  if (!trajectoryCurve) return;
  replayPlaying = !replayPlaying;
  teleportTarget = null;
  teleportRing.visible = false;
  if (replayPlaying && replayProgress >= 0.995) {
    replayProgress = 0;
  }
  if (audioEl && audioEnabled) {
    audioEl.currentTime = replayProgress * (audioEl.duration || trajectoryDuration);
  }
  updateReplayUI();
}

function cycleSharpness() {
  sharpnessIdx = (sharpnessIdx + 1) % SHARPNESS_PRESETS.length;
  const preset = SHARPNESS_PRESETS[sharpnessIdx];
  spark.blurAmount = preset.blur;
  spark.focalAdjustment = preset.focal;
  btnSharpness.textContent = preset.label;
  btnSharpness.classList.toggle("active", preset.blur <= 0.2);
}

function cycleCas() {
  casIdx = (casIdx + 1) % CAS_PRESETS.length;
  const preset = CAS_PRESETS[casIdx];
  casMaterial.uniforms.uSharpness.value = preset.strength;
  btnCas.textContent = preset.label;
  btnCas.classList.toggle("active", preset.strength > 0);
}

btnSharpness.addEventListener("click", cycleSharpness);
btnCas.addEventListener("click", cycleCas);

btnQuality.addEventListener("click", () => {
  if (!currentSummary || !currentManifest) return;
  if (currentManifest.rad_url) {
    useStreamingLod = !useStreamingLod;
  } else {
    useXrLod = !useXrLod;
  }
  loadWorld(currentSummary).catch((err) => {
    console.error(err);
    setLoading(true, `Error switching quality: ${String(err)}`);
  });
});

btnWalkMode.addEventListener("click", () => {
  walkMode = !walkMode;
  btnWalkMode.textContent = walkMode ? "Walk Mode" : "Free Fly";
  btnWalkMode.classList.toggle("active", walkMode);
});

btnAudio.addEventListener("click", () => {
  setAudioState(!audioEnabled);
});

btnDebug.addEventListener("click", toggleDebug);
btnReset.addEventListener("click", resetToSpawn);
btnReplay.addEventListener("click", toggleReplay);

btnFlipY.addEventListener("click", () => {
  if (!currentSplat) return;
  splatFlipped = !splatFlipped;
  currentSplat.rotation.x = splatFlipped ? Math.PI : 0;
  btnFlipY.classList.toggle("active", splatFlipped);
});

replaySlider.addEventListener("input", () => {
  replayProgress = Number(replaySlider.value) / 1000;
  applyReplayPose(replayProgress);
  updateReplayUI();
});

worldSelectEl.addEventListener("change", () => {
  const chosen = availableWorlds.find((w) => w.id === worldSelectEl.value);
  if (chosen) {
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set("world", chosen.id);
    window.history.replaceState(null, "", nextUrl.toString());
    loadWorld(chosen).catch((err) => {
      console.error(err);
      setLoading(true, `Error loading world: ${String(err)}`);
    });
  }
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.getDrawingBufferSize(casBufSize);
  const bw = Math.max(1, casBufSize.x);
  const bh = Math.max(1, casBufSize.y);
  casTarget.setSize(bw, bh);
  casMaterial.uniforms.uTexelSize.value.set(1 / bw, 1 / bh);
});

// ── Replay & Locomotion Loop ─────────────────────────────────────────────────
const replayTargetRig = new THREE.Vector3();

function applyReplayPose(tNorm: number, smoothDt?: number) {
  if (!trajectoryCurve || !currentManifest) return;
  const t = THREE.MathUtils.clamp(tNorm, 0, 1);
  const pos = trajectoryCurve.getPointAt(t);
  const eyeH = Math.max(0.4, currentManifest.camera_height_m || 1.6);
  const targetFloorY = pos.y - eyeH;
  replayTargetRig.set(pos.x, targetFloorY, pos.z);

  if (smoothDt !== undefined && smoothDt > 0) {
    const alpha = 1.0 - Math.exp(-7.0 * smoothDt);
    cameraRig.position.lerp(replayTargetRig, alpha);
    if (!renderer.xr.isPresenting) {
      camera.position.set(0, THREE.MathUtils.lerp(camera.position.y, eyeH, alpha), 0);
    }
  } else {
    cameraRig.position.copy(replayTargetRig);
    if (!renderer.xr.isPresenting) {
      camera.position.set(0, eyeH, 0);
    }
  }
}

function handleXRLocomotion(dt: number) {
  const session = renderer.xr.getSession();
  if (!session) return;

  const xrCam = renderer.xr.getCamera();
  const fwd = new THREE.Vector3();
  xrCam.getWorldDirection(fwd);
  fwd.y = 0;
  if (fwd.lengthSq() > 1e-6) fwd.normalize();
  const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize();

  for (const source of session.inputSources) {
    const gp = source.gamepad;
    if (!gp || gp.axes.length < 4) continue;
    const stickX = gp.axes[2] ?? 0;
    const stickY = gp.axes[3] ?? 0;

    if (source.handedness === "left") {
      // Left thumbstick: smooth walking relative to headset gaze
      const deadzone = 0.14;
      const moveSpeed = 2.4;
      if (Math.abs(stickY) > deadzone) {
        cameraRig.position.addScaledVector(fwd, -stickY * moveSpeed * dt);
      }
      if (Math.abs(stickX) > deadzone) {
        cameraRig.position.addScaledVector(right, stickX * moveSpeed * dt);
      }
      if (walkMode) {
        const targetY = getLocalFloorY(cameraRig.position.x, cameraRig.position.z);
        cameraRig.position.y = THREE.MathUtils.lerp(cameraRig.position.y, targetY, Math.min(1, dt * 8));
      }
    } else if (source.handedness === "right") {
      // Right thumbstick: comfortable 30° snap-turn
      if (Math.abs(stickX) > 0.65 && xrSnapReady) {
        cameraRig.rotation.y -= Math.sign(stickX) * (Math.PI / 6);
        xrSnapReady = false;
      } else if (Math.abs(stickX) < 0.25) {
        xrSnapReady = true;
      }
    }
  }
}

let lastTime = performance.now();

renderer.setAnimationLoop((now: number) => {
  const dt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;

  // FPS counter
  fpsFrames += 1;
  fpsAccum += dt;
  if (fpsAccum >= 0.5) {
    fpsDisplay = Math.round(fpsFrames / fpsAccum);
    fpsFrames = 0;
    fpsAccum = 0;
  }

  if (renderer.xr.isPresenting) {
    handleXRLocomotion(dt);
  } else if (replayPlaying && trajectoryCurve) {
    replayProgress += dt / trajectoryDuration;
    if (replayProgress >= 1.0) {
      replayProgress = 0; // loop cleanly back to start without flying backward
      applyReplayPose(0);
    } else {
      applyReplayPose(replayProgress, dt);
    }
    replaySlider.value = String(Math.round(replayProgress * 1000));
    updateReplayUI();
  } else {
    // Desktop WASD / Arrow locomotion
    const speed = (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 5.5 : 2.5) * dt;
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    if (walkMode) fwd.y = 0;
    if (fwd.lengthSq() > 1e-6) fwd.normalize();
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    right.y = 0;
    if (right.lengthSq() > 1e-6) right.normalize();

    let moved = false;
    if (keys.has("KeyW") || keys.has("ArrowUp")) {
      cameraRig.position.addScaledVector(fwd, speed);
      moved = true;
    }
    if (keys.has("KeyS") || keys.has("ArrowDown")) {
      cameraRig.position.addScaledVector(fwd, -speed);
      moved = true;
    }
    if (keys.has("KeyD") || keys.has("ArrowRight")) {
      cameraRig.position.addScaledVector(right, speed);
      moved = true;
    }
    if (keys.has("KeyA") || keys.has("ArrowLeft")) {
      cameraRig.position.addScaledVector(right, -speed);
      moved = true;
    }
    if (keys.has("KeyE") || keys.has("PageUp")) {
      camera.position.y += speed * 0.7;
      moved = true;
    }
    if (keys.has("KeyQ") || keys.has("PageDown")) {
      camera.position.y = Math.max(0.25, camera.position.y - speed * 0.7);
      moved = true;
    }

    if (moved) {
      teleportTarget = null;
      teleportRing.visible = false;
    }

    // Smooth teleport glide
    if (teleportTarget) {
      cameraRig.position.lerp(teleportTarget, Math.min(1, dt * 8));
      if (cameraRig.position.distanceTo(teleportTarget) < 0.04) {
        cameraRig.position.copy(teleportTarget);
        teleportTarget = null;
        teleportRing.visible = false;
      }
    }

    // Floor hugging in Walk Mode
    if (walkMode && currentManifest) {
      const targetFloor = getLocalFloorY(cameraRig.position.x, cameraRig.position.z);
      cameraRig.position.y = THREE.MathUtils.lerp(cameraRig.position.y, targetFloor, Math.min(1, dt * 8));
    }
  }

  // Update debug HUD if visible
  if (debugVisible && currentManifest) {
    const wp = new THREE.Vector3();
    camera.getWorldPosition(wp);
    debugTextEl.textContent =
      `World: ${currentWorldId}\n` +
      `FPS:   ${fpsDisplay}\n` +
      `Pos:   (${wp.x.toFixed(2)}, ${wp.y.toFixed(2)}, ${wp.z.toFixed(2)})\n` +
      `Floor: y=${cameraRig.position.y.toFixed(2)}m (eye +${camera.position.y.toFixed(2)}m)\n` +
      `Mode:  ${renderer.xr.isPresenting ? "WebXR" : walkMode ? "Walk" : "Free Fly"}`;
  }

  const casStrength = CAS_PRESETS[casIdx].strength;
  if (casSupported && !renderer.xr.isPresenting && casStrength > 0) {
    renderer.setRenderTarget(casTarget);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.render(casScene, casCamera);
  } else {
    renderer.render(scene, camera);
  }
});

// ── Bootstrap ────────────────────────────────────────────────────────────────
let availableWorlds: WorldSummary[] = [];

async function discoverWorlds(): Promise<WorldSummary[]> {
  // 1) Local Vite dev server middleware (dynamically scans ../data/*/world/world.json)
  // 2) Static hosting / GitHub Pages manifest (./worlds/worlds.json)
  const candidates = ["./api/worlds", "./worlds/worlds.json"];
  for (const url of candidates) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      const ct = res.headers.get("content-type") || "";
      if (!res.ok || !ct.includes("json")) continue;
      const data = (await res.json()) as { worlds?: WorldSummary[] };
      if (Array.isArray(data.worlds)) {
        return data.worlds;
      }
    } catch {
      // Try next discovery source
    }
  }
  return [];
}

async function init() {
  try {
    availableWorlds = await discoverWorlds();

    if (availableWorlds.length === 0) {
      setLoading(
        true,
        "No packaged worlds found.\nRun `uv run splattr run <video.insv>` (local) or `uv run splattr publish` (static)."
      );
      return;
    }

    worldSelectEl.innerHTML = "";
    for (const w of availableWorlds) {
      const opt = document.createElement("option");
      opt.value = w.id;
      opt.textContent = `${w.name} (${w.splat_size_mb} MB)`;
      worldSelectEl.appendChild(opt);
    }

    const params = new URLSearchParams(window.location.search);
    const requested = params.get("world");
    const initial =
      availableWorlds.find((w) => w.id === requested) ?? availableWorlds[0];
    worldSelectEl.value = initial.id;
    await loadWorld(initial);
  } catch (err) {
    console.error(err);
    setLoading(true, `Failed to initialize viewer: ${String(err)}`);
  }
}

init();
