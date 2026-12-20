// 나무통 코스 인식: 스크린샷에서 핀(소형 병·중형 통·고양이 토템) 위치를 찾아서,
// 코스마다 기록해 둔 핀 배치와 비교한다. 핀 찾기는 브라우저 안에서 도는 DINOv2-small로 한다.
import { AutoModel, Tensor, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = new URL('m/', import.meta.url).href;

let modelP = null;
export function loadModel(onProgress) {
  if (!modelP) modelP = AutoModel.from_pretrained('dinov2-small', {
    dtype: 'q8',
    progress_callback: p => { if (onProgress && p.status === 'progress' && p.file && p.file.endsWith('.onnx')) onProgress(p.progress || 0) }
  }).catch(e => { modelP = null; throw e });
  return modelP;
}

const PW = 896, PS = 14;
// letterbox (black bars) top and bottom are cut off first
function trimBox(img) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
  const c = document.createElement('canvas'); c.width = 64; c.height = 128;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0, 64, 128);
  const d = x.getImageData(0, 0, 64, 128).data, row = y => { let s = 0; for (let i = 0; i < 64; i++) s += d[(y * 64 + i) * 4] + d[(y * 64 + i) * 4 + 1] + d[(y * 64 + i) * 4 + 2]; return s / 192 };
  let t = 0, b = 127; while (t < 42 && row(t) < 12) t++; while (b > 85 && row(b) < 12) b--;
  return { x: 0, y: Math.round(t / 128 * H), w: W, h: Math.round((b - t + 1) / 128 * H) };
}

// patch features of the whole image, each unit length: {f, gh, gw, ar}
export async function patchFeatures(img) {
  const model = await loadModel();
  const box = trimBox(img), ar = box.w / box.h;
  const gw = PW / PS, gh = Math.max(4, Math.round(PW / ar / PS)), W = PW, H = gh * PS;
  let cur = img, cx = box.x, cy = box.y, cw = box.w, ch = box.h;
  while (cw > W * 2.2) {
    const t = document.createElement('canvas'); t.width = Math.round(cw / 2); t.height = Math.round(ch / 2);
    const tx = t.getContext('2d'); tx.imageSmoothingQuality = 'high'; tx.drawImage(cur, cx, cy, cw, ch, 0, 0, t.width, t.height);
    cur = t; cx = 0; cy = 0; cw = t.width; ch = t.height;
  }
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const x = cv.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high'; x.drawImage(cur, cx, cy, cw, ch, 0, 0, W, H);
  const d = x.getImageData(0, 0, W, H).data, n = W * H, m = [0, 0, 0];
  for (let i = 0; i < n; i++) { m[0] += d[i * 4]; m[1] += d[i * 4 + 1]; m[2] += d[i * 4 + 2] }
  const avg = (m[0] + m[1] + m[2]) / 3, g = m.map(v => avg / (v || 1));   // gray-world white balance
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225], t = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) t[c * n + i] = (Math.min(1, d[i * 4 + c] * g[c] / 255) - mean[c]) / std[c];
  // the model takes 224x224 only, so run it on overlapping tiles and average each patch
  const T = 224, TP = T / PS, D = 384, f = new Float32Array(gh * gw * D), cnt = new Float32Array(gh * gw);
  const xs = [], ys = [];
  for (let v = 0; ; v += T - 28) { if (v + T >= W) { xs.push(W - T); break } xs.push(v) }
  for (let v = 0; ; v += T - 28) { if (v + T >= H) { ys.push(Math.max(0, H - T)); break } ys.push(v) }
  const tile = new Float32Array(3 * T * T);
  for (const ty of ys) for (const tx of xs) {
    for (let c = 0; c < 3; c++) for (let yy = 0; yy < T; yy++) {
      const sy = Math.min(H - 1, ty + yy);
      for (let xx = 0; xx < T; xx++) tile[c * T * T + yy * T + xx] = t[c * n + sy * W + tx + xx];
    }
    const out = await model({ pixel_values: new Tensor('float32', tile, [1, 3, T, T]) });
    const a = out.last_hidden_state.data;
    for (let py = 0; py < TP; py++) for (let px = 0; px < TP; px++) {
      const gy = ty / PS + py, gx = tx / PS + px; if (gy >= gh || gx >= gw || gy % 1 || gx % 1) continue;
      const wgt = 1 / (1 + Math.hypot(py - TP / 2 + .5, px - TP / 2 + .5));
      const src = (1 + py * TP + px) * D, dst = (gy * gw + gx) * D;
      let s2 = 0; for (let j = 0; j < D; j++) s2 += a[src + j] * a[src + j]; s2 = Math.sqrt(s2) || 1;
      for (let j = 0; j < D; j++) f[dst + j] += a[src + j] / s2 * wgt;
      cnt[gy * gw + gx] += wgt;
    }
  }
  for (let p = 0; p < gh * gw; p++) {
    let s = 0; for (let j = 0; j < D; j++) s += f[p * D + j] ** 2; s = Math.sqrt(s) || 1;
    for (let j = 0; j < D; j++) f[p * D + j] /= s;
  }
  return { f, gh, gw, D, ar };
}

// pins: [{X,Y,t,s}] with X,Y measured in image heights from the top centre; t 0 small, 1 medium, 2 totem
export function findPins(P, protos, opts = {}) {
  const { f, gh, gw, D, ar } = P, th = opts.th ?? 0.5, best = new Float32Array(gh * gw), cls = new Uint8Array(gh * gw);
  for (let p = 0; p < gh * gw; p++) {
    let b = -9, k = 0;
    for (let c = 0; c < protos.length; c++) { let s = 0; const pr = protos[c]; for (let j = 0; j < D; j++) s += f[p * D + j] * pr[j]; if (s > b) { b = s; k = c } }
    best[p] = b; cls[p] = k;
  }
  const cand = [];
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const v = best[y * gw + x]; if (v <= th) continue;
    let peak = true;
    for (let dy = -1; dy <= 1 && peak; dy++) for (let dx = -1; dx <= 1; dx++) { const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < gh && xx >= 0 && xx < gw && best[yy * gw + xx] > v) { peak = false; break } }
    if (!peak) continue;
    const cx = (x + .5) / gw, cy = (y + .5) / gh;
    if (opts.maskLabel && ((cx > 0.63 && cy < 0.14) || (cx < 0.1 && cy < 0.12))) continue;
    if ((cx < 0.12 && cy < 0.35) || (cx < 0.2 && cy > 0.62) || (cx > 0.86 && cy > 0.78)) continue;   // HUD corners
    cand.push({ X: (cx - 0.5) * ar, Y: cy, t: cls[y * gw + x], s: v, px: cx, py: cy });
  }
  cand.sort((a, b) => b.s - a.s);
  // pins near the camera look big and light up several patches, so the same-type
  // exclusion radius grows toward the bottom of the frame (closer to the camera)
  const out = [], r0 = 1.6 / gh;
  for (const p of cand) {
    let ok = true;
    for (const q of out) {
      const d2 = (q.X - p.X) ** 2 + (q.Y - p.Y) ** 2, Y = Math.max(p.Y, q.Y);
      if (d2 < r0 * r0) { ok = false; break }
      if (q.t === p.t) { const r = p.t === 2 ? 0.12 + 0.15 * Y : 0.035 + 0.04 * Y * Y; if (d2 < r * r) { ok = false; break } }
    }
    if (ok) out.push(p);
  }
  return out;
}

// how well two pin layouts line up, allowing for a change of zoom and camera position (0..1)
const SC = Array.from({ length: 13 }, (_, i) => Math.exp(Math.log(0.6) + i * (Math.log(1.7) - Math.log(0.6)) / 12));
const WT = [1, 1.5, 2.5];
export function layoutScore(Q, R, tol = 0.045) {
  if (!Q.length || !R.length) return 0;
  let tot = 0; for (const p of Q) tot += WT[p.t]; for (const p of R) tot += WT[p.t];
  let best = 0; const t2 = tol * tol;
  for (const s of SC) {
    const T = [];
    for (const q of Q) for (const r of R) if (q.t === r.t) T.push([r.X - q.X * s, r.Y - q.Y * s]);
    const step = Math.max(1, Math.floor(T.length / 400));
    for (let k = 0; k < T.length; k += step) {
      const [tx, ty] = T[k]; let sc = 0;
      for (const q of Q) { const x = q.X * s + tx, y = q.Y * s + ty; for (const r of R) if (r.t === q.t && (r.X - x) ** 2 + (r.Y - y) ** 2 < t2) { sc += WT[q.t]; break } }
      for (const r of R) { for (const q of Q) { if (r.t !== q.t) continue; const x = q.X * s + tx, y = q.Y * s + ty; if ((r.X - x) ** 2 + (r.Y - y) ** 2 < t2) { sc += WT[r.t]; break } } }
      if (sc / tot > best) best = sc / tot;
    }
  }
  return best;
}

// whole-picture look of the scene (terrain shapes, in grey so colour and lighting matter less)
export async function globalFeature(img) {
  const model = await loadModel();
  const box = trimBox(img), T = 224, top = Math.round(box.h * 0.12);
  const cv = document.createElement('canvas'); cv.width = T; cv.height = T;
  const x = cv.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high';
  x.drawImage(img, box.x, box.y + top, box.w, box.h - top, 0, 0, T, T);
  const d = x.getImageData(0, 0, T, T).data, n = T * T, m = [0, 0, 0];
  for (let i = 0; i < n; i++) { m[0] += d[i * 4]; m[1] += d[i * 4 + 1]; m[2] += d[i * 4 + 2] }
  const avg = (m[0] + m[1] + m[2]) / 3, g = m.map(v => avg / (v || 1));
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225], t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const v = (Math.min(1, d[i * 4] * g[0] / 255) + Math.min(1, d[i * 4 + 1] * g[1] / 255) + Math.min(1, d[i * 4 + 2] * g[2] / 255)) / 3;
    for (let c = 0; c < 3; c++) t[c * n + i] = (v - mean[c]) / std[c];
  }
  const out = await model({ pixel_values: new Tensor('float32', t, [1, 3, T, T]) });
  const a = out.last_hidden_state.data, v = new Float32Array(384);
  let s = 0; for (let j = 0; j < 384; j++) { v[j] = a[j]; s += a[j] * a[j] } s = Math.sqrt(s) || 1;
  for (let j = 0; j < 384; j++) v[j] /= s;
  return v;
}

const zs = a => { const m = a.reduce((x, y) => x + y, 0) / a.length, sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length) || 1; return a.map(v => (v - m) / sd) };
// pin layout first, whole-picture look as a smaller second opinion.
// returns [[course, combined, layout, look], ...] best first
export function rank(Q, refs, G, wPins = 0.9) {
  const L = refs.map(r => layoutScore(Q, r.P));
  const I = refs.map(r => { if (!G || !r.g) return 0; let s = 0; for (let j = 0; j < 384; j++) s += G[j] * r.g[j]; return s });
  const zl = zs(L), zi = G ? zs(I) : I.map(() => 0), w = G ? wPins : 1;
  const best = {};
  refs.forEach((r, k) => { const c = w * zl[k] + (1 - w) * zi[k]; if (!(r.n in best) || c > best[r.n][0]) best[r.n] = [c, L[k], I[k]] });
  return Object.entries(best).map(([n, v]) => [n, ...v]).sort((a, b) => b[1] - a[1]);
}

const b64 = s => { const b = atob(s), v = new Float32Array(b.length); for (let i = 0; i < b.length; i++) v[i] = ((b.charCodeAt(i) << 24) >> 24) / 127; let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return v.map(x => x / n) };
export const unpack = R => R.map(r => ({ n: r.n, P: r.P.map(([X, Y, t]) => ({ X, Y, t })), g: r.g ? b64(r.g) : null }));
