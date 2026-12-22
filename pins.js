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
// 모니터를 폰으로 찍은 사진처럼 게임 화면 바깥에 하얀 웹페이지·여백이 있으면 그 부분을 먼저 잘라 낸다
function screenBox(img, W, H) {
  const N = 128, c = document.createElement('canvas'); c.width = N; c.height = N;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0, N, N);
  const d = x.getImageData(0, 0, N, N).data, page = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) { const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2], mx = Math.max(r, g, b), mn = Math.min(r, g, b); page[i] = (r + g + b) / 3 > 165 && mx - mn < 45 ? 1 : 0 }
  const run = (n, isPage) => { let best = [0, n], cur = -1; for (let i = 0; i <= n; i++) { const p = i === n || isPage(i); if (!p && cur < 0) cur = i; if (p && cur >= 0) { if (i - cur > best[1] - best[0] || best[1] - best[0] === n) best = [cur, i]; cur = -1 } } return best };
  let any = false; for (let i = 0; i < N; i++) { let s = 0; for (let y = 0; y < N; y++) s += page[y * N + i]; if (s > 0.8 * N) { any = true; break } }
  for (let i = 0; i < N && !any; i++) { let s = 0; for (let k = 0; k < N; k++) s += page[i * N + k]; if (s > 0.8 * N) any = true }
  if (!any) return { x: 0, y: 0, w: W, h: H };
  const [x0, x1] = run(N, i => { let s = 0; for (let y = 0; y < N; y++) s += page[y * N + i]; return s > 0.8 * N });
  const [y0, y1] = run(N, j => { let s = 0; for (let i = x0; i < x1; i++) s += page[j * N + i]; return s > 0.8 * (x1 - x0) });
  if ((x1 - x0) * (y1 - y0) < 0.3 * N * N) return { x: 0, y: 0, w: W, h: H };
  const px = Math.round, sx = W / N, sy = H / N, m = 1; // 경계 한 칸 안쪽으로
  const bx = Math.min(x1, x0 + (x0 > 0 ? m : 0)), ex = Math.max(bx + 1, x1 - (x1 < N ? m : 0)), by = Math.min(y1, y0 + (y0 > 0 ? m : 0)), ey = Math.max(by + 1, y1 - (y1 < N ? m : 0));
  return { x: px(bx * sx), y: px(by * sy), w: px((ex - bx) * sx), h: px((ey - by) * sy) };
}
// letterbox (black bars) top and bottom are cut off first
export function trimBox(img) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, S = screenBox(img, W, H);
  const c = document.createElement('canvas'); c.width = 64; c.height = 128;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, S.x, S.y, S.w, S.h, 0, 0, 64, 128);
  const d = x.getImageData(0, 0, 64, 128).data, row = y => { let s = 0; for (let i = 0; i < 64; i++) s += d[(y * 64 + i) * 4] + d[(y * 64 + i) * 4 + 1] + d[(y * 64 + i) * 4 + 2]; return s / 192 };
  let t = 0, b = 127; while (t < 42 && row(t) < 12) t++; while (b > 85 && row(b) < 12) b--;
  return { x: S.x, y: S.y + Math.round(t / 128 * S.h), w: S.w, h: Math.round((b - t + 1) / 128 * S.h) };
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
    const v = best[y * gw + x]; if (v <= (cls[y * gw + x] === 2 ? (opts.tt ?? Math.max(th, 0.6)) : th)) continue;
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
      if (q.t === p.t) { const r = p.t === 2 ? 0.12 + 0.15 * Y : 0.03 + 0.04 * Y * Y; if (d2 < r * r) { ok = false; break } }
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

// terrain: rocks, ground and walls with the pins blanked out, pooled into a coarse grid
export function terrainCells(P, protos, T) {
  const { f, gh, gw, D } = P, [R, C] = T.grid, K = T.pca.length;
  const pin = new Uint8Array(gh * gw);
  for (let p = 0; p < gh * gw; p++) { let b = -9; for (const pr of protos) { let s = 0; for (let j = 0; j < D; j++) s += f[p * D + j] * pr[j]; if (s > b) b = s } pin[p] = b > 0.45 ? 1 : 0 }
  const keep = new Uint8Array(gh * gw);
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const p = y * gw + x, near = pin[p] || (x > 0 && pin[p - 1]) || (x < gw - 1 && pin[p + 1]) || (y > 0 && pin[p - gw]) || (y < gh - 1 && pin[p + gw]);
    const cx = (x + .5) / gw, cy = (y + .5) / gh;
    const hud = (cx < 0.12 && cy < 0.35) || (cx < 0.2 && cy > 0.62) || (cx > 0.86 && cy > 0.78) || (cx > 0.63 && cy < 0.14) || cy < 0.12;
    keep[p] = near || hud ? 0 : 1;
  }
  const cells = [], ok = [], v = new Float32Array(D);
  for (let a = 0; a < R; a++) for (let b = 0; b < C; b++) {
    const y0 = Math.floor(a * gh / R), y1 = Math.floor((a + 1) * gh / R), x0 = Math.floor(b * gw / C), x1 = Math.floor((b + 1) * gw / C);
    v.fill(0); let n = 0, tot = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { tot++; const p = y * gw + x; if (!keep[p]) continue; n++; for (let j = 0; j < D; j++) v[j] += f[p * D + j] }
    if (!tot || n / tot < 0.3) { ok.push(0); cells.push(null); continue }
    let s = 0; for (let j = 0; j < D; j++) s += v[j] * v[j]; s = Math.sqrt(s) || 1;
    const w = new Float32Array(K); let s2 = 0;
    for (let k = 0; k < K; k++) { let t = 0; const r = T.pca[k]; for (let j = 0; j < D; j++) t += (v[j] / s - T.mu[j]) * r[j]; w[k] = t; s2 += t * t }
    s2 = Math.sqrt(s2) || 1; for (let k = 0; k < K; k++) w[k] /= s2;
    ok.push(1); cells.push(w);
  }
  return { R, C, ok, cells };
}
function terrainOneWay(A, B, win = 3) {
  let sum = 0, n = 0;
  for (let a = 0; a < A.R; a++) for (let b = 0; b < A.C; b++) {
    const va = A.cells[a * A.C + b]; if (!va) continue; let best = -9;
    for (let c = Math.max(0, a - win); c <= Math.min(B.R - 1, a + win); c++) for (let d = Math.max(0, b - win); d <= Math.min(B.C - 1, b + win); d++) {
      const vb = B.cells[c * B.C + d]; if (!vb) continue; let s = 0; for (let k = 0; k < va.length; k++) s += va[k] * vb[k]; if (s > best) best = s;
    }
    if (best > -9) { sum += best; n++ }
  }
  return n ? sum / n : 0;
}
export const terrainScore = (A, B) => (A && B) ? 0.5 * (terrainOneWay(A, B) + terrainOneWay(B, A)) : 0;

const zs = a => { const m = a.reduce((x, y) => x + y, 0) / a.length, sd = Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length) || 1; return a.map(v => (v - m) / sd) };
// pin layout first; terrain (rocks and ground) and the overall look as second opinions.
// returns [[course, combined, layout, terrain, look], ...] best first
export function rank(Q, refs, G, Tq, W = [0.7, 0.2, 0.1]) {
  const L = refs.map(r => layoutScore(Q, r.P));
  const Te = refs.map(r => terrainScore(Tq, r.t));
  const I = refs.map(r => { if (!G || !r.g) return 0; let s = 0; for (let j = 0; j < 384; j++) s += G[j] * r.g[j]; return s });
  const zl = zs(L), zt = Tq ? zs(Te) : Te.map(() => 0), zi = G ? zs(I) : I.map(() => 0);
  const best = {};
  refs.forEach((r, k) => { const c = W[0] * zl[k] + W[1] * zt[k] + W[2] * zi[k]; if (!(r.n in best) || c > best[r.n][0]) best[r.n] = [c, L[k], Te[k], I[k]] });
  return Object.entries(best).map(([n, v]) => [n, ...v]).sort((a, b) => b[1] - a[1]);
}

const i8 = s => { const b = atob(s), v = new Float32Array(b.length); for (let i = 0; i < b.length; i++) v[i] = ((b.charCodeAt(i) << 24) >> 24) / 127; return v };
const unit = v => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return v.map(x => x / n) };
function unpackTerr(r, T) {
  if (!r.tm || !T) return null; const K = T.pca.length, raw = i8(r.t), cells = []; let k = 0;
  for (const ch of r.tm) { if (ch === '1') { cells.push(unit(raw.slice(k * K, (k + 1) * K))); k++ } else cells.push(null) }
  return { R: T.grid[0], C: T.grid[1], cells };
}
export const unpack = (R, T) => R.map(r => ({ n: r.n, P: r.P.map(([X, Y, t]) => ({ X, Y, t })), g: r.g ? unit(i8(r.g)) : null, t: unpackTerr(r, T) }));

// ---- for the admin page: build a reference entry from a screenshot and its pins ----
const b64i8 = v => { const a = new Int8Array(v.length); for (let i = 0; i < v.length; i++) a[i] = Math.max(-127, Math.min(127, Math.round(v[i] * 127))); let s = ''; const u = new Uint8Array(a.buffer); for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]); return btoa(s) };
// pins given as image-relative {x, y, t}; returns the record the site's matcher reads
export async function refFeature(img, pins, protos, T) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, box = trimBox(img), ar = box.w / box.h;
  const r4 = v => Math.round(v * 1e4) / 1e4;
  const P = pins.map(p => [r4(((p.x * W - box.x) / box.w - 0.5) * ar), r4((p.y * H - box.y) / box.h), p.t | 0]);
  const PF = await patchFeatures(img);
  const G = await globalFeature(img); let mx = 0; for (const v of G) mx = Math.max(mx, Math.abs(v));
  const tc = terrainCells(PF, protos, T); const cells = tc.cells.filter(Boolean), flat = new Float32Array(cells.length * (cells[0] ? cells[0].length : 0));
  cells.forEach((c, i) => flat.set(c, i * c.length));
  return { P, g: b64i8(G.map(v => v / (mx || 1))), tm: tc.ok.join(''), t: b64i8(flat) };
}
// automatic pins for a new screenshot, image-relative {x, y, t}
export async function detectImagePins(img, protos) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, box = trimBox(img);
  const PF = await patchFeatures(img);
  return findPins(PF, protos).map(p => ({ x: Math.round((box.x + p.px * box.w) / W * 1e4) / 1e4, y: Math.round((box.y + p.py * box.h) / H * 1e4) / 1e4, t: p.t }));
}
