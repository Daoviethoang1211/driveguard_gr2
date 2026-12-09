// Cắt mặt cho mô hình CNN: viết lại y hệt crop_matrix() trong training/prepare_dataset.py.
// Xoay cho hai mắt nằm ngang rồi lấy hình vuông quanh 478 landmark, nới ra `scale` lần.
// Không phụ thuộc trình duyệt để kiểm thử được bằng Node.

export const L_EYE = [33, 160, 158, 133, 153, 144];
export const R_EYE = [362, 385, 387, 263, 373, 380];

const mean = (p, idx) => {
  let x = 0, y = 0;
  for (const i of idx) { x += p[i].x; y += p[i].y; }
  return { x: x / idx.length, y: y / idx.length };
};

// p: điểm theo PIXEL của khung gốc. Trả về [a, b, c, d, e, f] cho ctx.setTransform():
//   x' = a·x + c·y + e,  y' = b·x + d·y + f   (tương đương M = [[a, c, e], [b, d, f]] của OpenCV)
export function cropMatrix(p, size = 160, scale = 1.35) {
  const a = mean(p, L_EYE), b = mean(p, R_EYE);
  const ang = Math.atan2(b.y - a.y, b.x - a.x);
  const c = Math.cos(-ang), s = Math.sin(-ang);
  // rot = [[c, -s], [s, c]], q = rot · p
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const q of p) {
    const u = c * q.x - s * q.y, v = s * q.x + c * q.y;
    if (u < x0) x0 = u; if (u > x1) x1 = u;
    if (v < y0) y0 = v; if (v > y1) y1 = v;
  }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const k = size / (Math.max(x1 - x0, y1 - y0) * scale);
  return [c * k, s * k, -s * k, c * k, size / 2 - cx * k, size / 2 - cy * k];
}

// RGBA uint8 (ImageData.data) -> Float32Array [3, H, W] đã chuẩn hoá ImageNet, đúng như data.to_tensor().
export function toChw(rgba, size, meanRgb, stdRgb) {
  const n = size * size, out = new Float32Array(3 * n);
  const s0 = 1 / (255 * stdRgb[0]), s1 = 1 / (255 * stdRgb[1]), s2 = 1 / (255 * stdRgb[2]);
  const m0 = meanRgb[0] / stdRgb[0], m1 = meanRgb[1] / stdRgb[1], m2 = meanRgb[2] / stdRgb[2];
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = rgba[j] * s0 - m0;
    out[n + i] = rgba[j + 1] * s1 - m1;
    out[2 * n + i] = rgba[j + 2] * s2 - m2;
  }
  return out;
}
