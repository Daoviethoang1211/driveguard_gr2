// Chạy mô hình CNN đã fine-tune (MobileNetV3 / ResNet18, định dạng ONNX) ngay trên trình duyệt.
//
//   mỗi 1/fps giây: landmark -> cắt mặt 160x160 (y hệt lúc train) -> encoder.onnx -> đặc trưng D chiều
//   các khung trong lúc hiệu chỉnh -> trung bình BASE_FRAMES khung = đặc trưng mốc của người lái
//   8 đặc trưng liên tiếp (1.6 s) + mốc -> head.onnx -> xác suất K cụm
//
// Mọi thông số (cỡ ảnh, fps, số khung, ý nghĩa cụm) đọc từ models/cnn/<id>/model.json do
// training/export.py --deploy sinh ra: train lại rồi deploy là web tự dùng mô hình mới.
import { cropMatrix, toChw } from './facecrop.js';

const BASE = new URL('../models/cnn/', import.meta.url);
const ORT_DIR = new URL('../vendor/onnxruntime-web/', import.meta.url).href;
const MAX_QUEUE = 3;          // ảnh chờ encoder; máy quá chậm thì bỏ và bắt đầu cửa sổ mới
const STALE_MS = 1200;        // kết quả cũ hơn mức này coi như không có

let ortPromise = null;
function loadOrt() {
  ortPromise ??= import(`${ORT_DIR}ort.wasm.min.mjs`).then((ort) => {
    ort.env.wasm.wasmPaths = ORT_DIR;
    // Đa luồng cần trang được cách ly (COOP/COEP); GitHub Pages không có nên thường là 1 luồng.
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    return ort;
  });
  return ortPromise;
}

export async function listModels() {
  const r = await fetch(new URL('index.json', BASE));
  if (!r.ok) throw new Error('Không đọc được models/cnn/index.json');
  return r.json();
}

export class CnnRunner {
  constructor() {
    this.meta = null; this.enc = null; this.head = null; this.ort = null;
    this.canvas = document.createElement('canvas');
    this.ctx = null;
    this.stats = { enc: [], head: [] };
    this.reset();
  }

  get ready() { return !!this.head; }

  async load(id) {
    const ort = (this.ort = await loadOrt());
    const dir = new URL(`${id}/`, BASE);
    const meta = await (await fetch(new URL('model.json', dir))).json();
    const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    const [enc, head] = await Promise.all([
      ort.InferenceSession.create(new URL('encoder.onnx', dir).href, opt),
      ort.InferenceSession.create(new URL('head.onnx', dir).href, opt),
    ]);
    await this.dispose();
    Object.assign(this, { meta, enc, head });
    const s = meta.crop.size;
    this.canvas.width = this.canvas.height = s;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.ctx.imageSmoothingEnabled = true;
    this.mouthIds = meta.clusters.filter((c) => c.role === 'mouth').map((c) => c.id);
    this.reset();
    // Chạy thử một lần để lần đầu thật không bị chậm (biên dịch WASM, cấp bộ nhớ)
    const z = new Float32Array(3 * s * s);
    await this.enc.run({ image: new ort.Tensor('float32', z, [1, 3, s, s]) });
    this.stats = { enc: [], head: [] };
    return meta;
  }

  async dispose() {
    const old = [this.enc, this.head];
    this.enc = this.head = null;
    for (const s of old) try { await s?.release(); } catch { /* */ }
  }

  // Bắt đầu phiên mới (camera mới / video mới)
  reset() {
    this.calibFeats = []; this.base = null;
    this.ring = []; this.probs = null; this.probsT = -Infinity;
    this.due = null; this.lastSample = null; this.lastNow = null; this.halfFrame = 0;
    this.queue = 0; this.chain = Promise.resolve(); this.gen = (this.gen || 0) + 1;
    this.encMs = 0; this.headMs = 0;
  }

  // Hiệu chỉnh lại: giữ mô hình, bỏ mốc cũ
  recalibrate() { this.reset(); }

  // Gọi ở MỌI khung. Đến lượt lấy mẫu (fps của mô hình) thì cắt mặt ngay và đưa vào hàng chờ encoder.
  // Trả về Promise khi có lấy mẫu (phân tích video thì await để kết quả không phụ thuộc tốc độ máy), ngược lại null.
  step(f, src, now, calibrating) {
    if (!this.ready) return null;
    const period = 1000 / this.meta.fps;
    // Lưới thời gian cố định 0, T, 2T…: lấy khung gần mỗi mốc nhất (sai lệch <= nửa khoảng cách 2 khung),
    // để video 12 khung/giây hay camera 30 khung/giây đều ra đúng `fps` mẫu/giây như lúc train.
    if (this.lastNow != null && now > this.lastNow) this.halfFrame = Math.min(period / 2, (now - this.lastNow) / 2);
    this.lastNow = now;
    if (this.due == null) this.due = now;
    if (now < this.due - this.halfFrame) return null;
    this.due = now - this.due > period ? now + period : this.due + period;

    // Cửa sổ lúc train không bắc cầu qua chỗ mất mặt hay khoảng trống
    const gap = this.lastSample != null && now - this.lastSample > 1.6 * period;
    this.lastSample = now;
    if (!f?.face) { this.ring = []; return null; }
    if (gap) this.ring = [];
    if (this.queue >= MAX_QUEUE) { this.ring = []; return null; }

    const s = this.meta.crop.size;
    const w = src.videoWidth || src.width, h = src.videoHeight || src.height;
    const p = f.lm.map((q) => ({ x: q.x * w, y: q.y * h }));
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, s, s);
    ctx.setTransform(...cropMatrix(p, s, this.meta.crop.scale));
    ctx.drawImage(src, 0, 0, w, h);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const x = toChw(ctx.getImageData(0, 0, s, s).data, s, this.meta.mean, this.meta.std);

    this.queue++;
    const gen = this.gen;
    this.chain = this.chain.then(() => (gen === this.gen ? this._process(x, now, calibrating, gen) : null))
      .catch((e) => console.warn('CNN', e))
      .finally(() => { if (gen === this.gen) this.queue--; });
    return this.chain;
  }

  async _process(x, t, calibrating, gen) {
    const ort = this.ort, s = this.meta.crop.size, D = this.meta.dim, T = this.meta.window;
    const t0 = performance.now();
    const out = await this.enc.run({ image: new ort.Tensor('float32', x, [1, 3, s, s]) });
    const feat = out.feat.data.slice();
    const t1 = performance.now();
    if (gen !== this.gen) return;
    this._stat('enc', t1 - t0);
    this.encMs = this.encMs ? this.encMs * 0.9 + (t1 - t0) * 0.1 : t1 - t0;

    if (calibrating) { this.calibFeats.push(feat); return; }
    if (!this.base) {
      // Hết hiệu chỉnh: lấy BASE_FRAMES khung cách đều trong lúc hiệu chỉnh (như data.build_windows)
      const cf = this.calibFeats, n = this.meta.baseFrames;
      if (cf.length < 2) return;        // không đủ khung mốc: CNN tắt đến khi hiệu chỉnh lại
      const base = new Float32Array(D);
      for (let i = 0; i < n; i++) {
        const v = cf[Math.round((i * (cf.length - 1)) / (n - 1))];
        for (let d = 0; d < D; d++) base[d] += v[d] / n;
      }
      this.base = base;
    }
    this.ring.push(feat);
    if (this.ring.length > T) this.ring.shift();
    if (this.ring.length < T) return;

    const feats = new Float32Array(T * D);
    this.ring.forEach((v, i) => feats.set(v, i * D));
    const t2 = performance.now();
    const r = await this.head.run({
      feats: new ort.Tensor('float32', feats, [1, T, D]),
      base: new ort.Tensor('float32', this.base, [1, D]),
    });
    if (gen !== this.gen) return;
    const t3 = performance.now();
    this._stat('head', t3 - t2);
    this.headMs = this.headMs ? this.headMs * 0.9 + (t3 - t2) * 0.1 : t3 - t2;
    this.probs = Array.from(r.prob.data);
    this.probsT = t;
  }

  _stat(k, v) {
    const a = this.stats[k];
    a.push(v);
    if (a.length > 2000) a.splice(0, a.length - 2000);
  }

  // Kết quả mới nhất (null nếu chưa có hoặc đã cũ)
  current(now) {
    if (!this.probs || now - this.probsT > STALE_MS || now < this.probsT - STALE_MS) return null;
    const mouth = this.mouthIds.reduce((a, i) => a + this.probs[i], 0);
    let top = 0;
    this.probs.forEach((p, i) => { if (p > this.probs[top]) top = i; });
    return { probs: this.probs, mouth: this.mouthIds.length ? mouth : null, top, label: this.meta.clusters[top]?.label };
  }

  get status() {
    if (!this.ready) return 'chưa tải';
    if (!this.base && !this.calibFeats.length) return 'chờ hiệu chỉnh';
    if (!this.base) return 'đang lấy mốc';
    if (this.ring.length < this.meta.window) return `đang gom ${this.ring.length}/${this.meta.window} khung`;
    return 'đang chạy';
  }
}
