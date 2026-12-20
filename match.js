// 나무통 코스 인식: 색은 버리고(흑백·명암 정규화) 핀 배치와 지형 모양만 비교한다.
// 이미지 인식 모델 DINOv2-small(브라우저 안에서 실행)로 특징을 뽑아, 코스별 기준 사진들과 비교.
import { AutoModel, Tensor, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

const BASE = new URL('.', import.meta.url).href;
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = BASE + 'm/';

let modelP = null;
export function loadModel(onProgress) {
  if (!modelP) modelP = AutoModel.from_pretrained('dinov2-small', {
    dtype: 'q8',
    progress_callback: p => { if (onProgress && p.status === 'progress' && p.file && p.file.endsWith('.onnx')) onProgress(p.progress || 0) }
  }).catch(e => { modelP = null; throw e });
  return modelP;
}

const S = 224;
// crop: {x,y,w,h} in source pixels. mask: hide the label box that the guide screenshots carry.
export function prep(src, crop, mask) {
  const W = src.naturalWidth || src.width, H = src.naturalHeight || src.height;
  const c = crop || { x: 0, y: 0, w: W, h: H };
  // step down for a smooth average, then squash to 224x224
  let cur = src, cx = c.x, cy = c.y, cw = c.w, ch = c.h;
  while (cw > S * 2.5) {
    const t = document.createElement('canvas'); t.width = Math.round(cw / 2); t.height = Math.round(ch / 2);
    const tx = t.getContext('2d'); tx.imageSmoothingQuality = 'high'; tx.drawImage(cur, cx, cy, cw, ch, 0, 0, t.width, t.height);
    cur = t; cx = 0; cy = 0; cw = t.width; ch = t.height;
  }
  const cv = document.createElement('canvas'); cv.width = S; cv.height = S;
  const x = cv.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high';
  x.drawImage(cur, cx, cy, cw, ch, 0, 0, S, S);
  const d = x.getImageData(0, 0, S, S).data, n = S * S, g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  // contrast stretch between the 1st and 99th percentile (removes day/night and tint differences)
  const s = Array.from(g).sort((a, b) => a - b), lo = s[Math.floor(n * 0.01)], hi = s[Math.floor(n * 0.99)], k = 1 / Math.max(1, hi - lo);
  for (let i = 0; i < n; i++) g[i] = Math.min(1, Math.max(0, (g[i] - lo) * k));
  if (mask) {
    const fill = (x0, y0, x1, y1) => { for (let yy = Math.floor(y0 * S); yy < y1 * S; yy++) for (let xx = Math.floor(x0 * S); xx < x1 * S; xx++) g[yy * S + xx] = 0.5 };
    fill(0.63, 0, 1, 0.14); fill(0, 0, 0.1, 0.12);
  }
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225], t = new Float32Array(3 * n);
  for (let c2 = 0; c2 < 3; c2++) for (let i = 0; i < n; i++) t[c2 * n + i] = (g[i] - mean[c2]) / std[c2];
  return new Tensor('float32', t, [1, 3, S, S]);
}

const unit = v => { let s = 0; for (const a of v) s += a * a; s = Math.sqrt(s) || 1; return v.map(a => a / s) };
export async function embed(src, crop, mask) {
  const model = await loadModel();
  const out = await model({ pixel_values: prep(src, crop, mask) });
  const h = out.last_hidden_state, D = h.dims[2], N = h.dims[1], a = h.data;
  const cls = Array.from(a.slice(0, D)), mean = new Array(D).fill(0);
  for (let i = 1; i < N; i++) for (let j = 0; j < D; j++) mean[j] += a[i * D + j];
  return { cls: unit(cls), mean: unit(mean) };
}

// crops of a screenshot: 4:3 windows at a few sizes and positions (wide screens, HUD, zoom)
export function crops(W, H) {
  const out = [];
  for (const sc of [1, 0.85, 0.72]) {
    const h = Math.round(H * sc), w = Math.min(W, Math.round(h * 4 / 3));
    const xs = W / H > 1.5 ? [0.5, 0.36, 0.64] : [0.5];
    for (const fx of xs) {
      const x = Math.max(0, Math.min(W - w, Math.round(W * fx - w / 2))), y = Math.round((H - h) * 0.45);
      out.push({ x, y, w, h });
    }
  }
  return out;
}

// reference vectors are stored as int8 in base64
export function decodeRefs(R) {
  const dec = b => { const s = atob(b), v = new Array(s.length); for (let i = 0; i < s.length; i++) { let c = s.charCodeAt(i); if (c > 127) c -= 256; v[i] = c / 127 } return unit(v) };
  return R.map(r => ({ n: r.n, cls: dec(r.c), mean: dec(r.m) }));
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s };

// rank courses: best score over a course's reference photos and over the screenshot's crops
export async function rank(img, refs, onStep) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, cs = crops(W, H), best = {};
  for (let i = 0; i < cs.length; i++) {
    const e = await embed(img, cs[i], false);
    for (const r of refs) { const s = dot(e.cls, r.cls) + 0.3 * dot(e.mean, r.mean); if (!(r.n in best) || s > best[r.n]) best[r.n] = s }
    if (onStep) onStep((i + 1) / cs.length, i === 0 ? e : null);
  }
  return Object.entries(best).sort((a, b) => b[1] - a[1]);
}
