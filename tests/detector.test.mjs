// Kiểm thử logic thời gian thực và phép cắt mặt.   Chạy:  node --test tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DriverMonitor } from '../js/detector.js';
import { cropMatrix, toChw } from '../js/facecrop.js';

const FPS = 30, DT = 1000 / FPS;
const OPEN = { face: true, ear: 0.30, mar: 0.05, blink: 0.05, jaw: 0.02, yaw: 0, pitch: 0 };
const CLOSED = { ...OPEN, ear: 0.10, blink: 0.85 };
const NOFACE = { face: false };

// Chạy một kịch bản: danh sách [số giây, khung]; trả về các lần đổi trạng thái và sự kiện ngáp
function run(script, cfg = {}) {
  const m = new DriverMonitor({ mode: 'fusion', ...cfg });
  let t = 0;
  m.startCalibration(t);
  const enters = [], yawns = [];
  for (const [sec, frame] of [[3.5, OPEN], ...script]) {
    const end = t + sec * 1000;
    for (; t < end; t += DT) {
      const f = typeof frame === 'function' ? frame(t) : frame;
      const out = m.update(f, t);
      for (const e of out.events) {
        if (e.type === 'enter') enters.push({ state: e.state, t: +(t / 1000).toFixed(2), reason: e.reason });
        if (e.type === 'yawn') yawns.push(t);
      }
    }
  }
  return { m, enters, yawns, states: enters.map((e) => e.state) };
}

test('chớp mắt bình thường không báo', () => {
  const blinks = [];
  for (let i = 0; i < 10; i++) blinks.push([1.7, OPEN], [0.3, CLOSED]);
  const r = run(blinks);
  assert.ok(!r.states.includes('drowsy'), JSON.stringify(r.enters));
});

test('nhắm mắt 2 s thì báo buồn ngủ đúng lúc đủ 1.5 s', () => {
  const r = run([[2, OPEN], [2, CLOSED], [2, OPEN]]);
  const d = r.enters.find((e) => e.state === 'drowsy');
  assert.ok(d, JSON.stringify(r.enters));
  assert.ok(Math.abs(d.t - (3.5 + 2 + 1.5)) < 0.1, `báo lúc ${d.t}`);
  assert.equal(r.m.state, 'alert');
});

test('mất mặt 1-2 khung giữa lúc nhắm mắt không làm mất bộ đếm', () => {
  const r = run([[1, OPEN], [1.0, CLOSED], [2 * DT / 1000, NOFACE], [1.0, CLOSED], [1, OPEN]]);
  assert.ok(r.states.includes('drowsy'), JSON.stringify(r.enters));
});

test('mắt mở mà mất mặt lâu thì báo mất tập trung', () => {
  const r = run([[1, OPEN], [3, NOFACE], [1, OPEN]]);
  assert.deepEqual(r.states.filter((s) => s !== 'alert'), ['distracted'], JSON.stringify(r.enters));
});

test('đang nhắm mắt rồi mặt rời khung (gục hẳn) thì giữ buồn ngủ, không nhảy về tỉnh táo', () => {
  const r = run([[1, OPEN], [1.0, CLOSED], [4, NOFACE]]);
  assert.deepEqual(r.states, ['alert', 'drowsy'], JSON.stringify(r.enters));
});

test('cúi đầu xem điện thoại (mí mắt trông như nhắm) là mất tập trung, không phải buồn ngủ', () => {
  const down = { ...OPEN, pitch: -28, ear: 0.13, blink: 0.7 };
  const r = run([[1, OPEN], [3, down], [1, OPEN]]);
  assert.ok(r.states.includes('distracted'), JSON.stringify(r.enters));
  assert.ok(!r.states.includes('drowsy'), JSON.stringify(r.enters));
});

test('nhắm mắt rồi gục đầu xuống vẫn là buồn ngủ', () => {
  const nod = { ...CLOSED, pitch: -30 };
  const r = run([[1, OPEN], [0.7, CLOSED], [2, nod]]);
  const first = r.enters.find((e) => e.state !== 'alert');
  assert.equal(first?.state, 'drowsy', JSON.stringify(r.enters));
});

test('hiệu chỉnh bỏ qua khung nhắm mắt nên mốc EAR là lúc mắt mở', () => {
  const m = new DriverMonitor();
  m.startCalibration(0);
  let t = 0;
  for (; t < 3000; t += DT) m.update(CLOSED, t);          // 3 s đầu nhắm mắt
  assert.equal(m.state, 'calibrating');
  for (; t < 4000; t += DT) m.update(OPEN, t);
  assert.equal(m.state, 'alert');
  assert.ok(Math.abs(m.base.ear - OPEN.ear) < 1e-9, `mốc EAR ${m.base.ear}`);
});

test('quay đầu > 25° trong 2 s thì báo mất tập trung, liếc 1 s thì không', () => {
  const side = { ...OPEN, yaw: 35 };
  assert.ok(!run([[1, OPEN], [1, side], [1, OPEN]]).states.includes('distracted'));
  assert.ok(run([[1, OPEN], [2.5, side], [1, OPEN]]).states.includes('distracted'));
});

test('chế độ CNN: xác suất cụm há miệng cao >= 1 s thì tính 1 lần ngáp; chưa có CNN thì dùng blendshape', () => {
  const yawnCnn = { ...OPEN, cnnMouth: 0.9 };
  const r = run([[1, { ...OPEN, cnnMouth: 0.05 }], [1.5, yawnCnn], [1, { ...OPEN, cnnMouth: 0.05 }]], { mode: 'cnn' });
  assert.equal(r.yawns.length, 1);
  const lm = run([[1, OPEN], [1.5, yawnCnn], [1, OPEN]], { mode: 'landmark' });
  assert.equal(lm.yawns.length, 0, 'landmark không nhìn cnnMouth');
  const fb = run([[1, OPEN], [1.5, { ...OPEN, jaw: 0.9 }], [1, OPEN]], { mode: 'cnn' });
  assert.equal(fb.yawns.length, 1, 'CNN chưa sẵn sàng thì lùi về blendshape');
});

test('3 lần ngáp trong 5 phút thì báo mệt mỏi', () => {
  const y = { ...OPEN, mar: 0.7, jaw: 0.9 };
  const r = run([[2, OPEN], [1.5, y], [5, OPEN], [1.5, y], [5, OPEN], [1.5, y], [2, OPEN]]);
  assert.equal(r.yawns.length, 3);
  assert.ok(r.states.includes('fatigue'), JSON.stringify(r.enters));
});

test('cropMatrix khớp crop_matrix() của Python', () => {
  const cases = JSON.parse(readFileSync(new URL('./fixtures/crop_cases.json', import.meta.url)));
  for (const { p, M } of cases) {
    const [a, b, c, d, e, f] = cropMatrix(p.map(([x, y]) => ({ x, y })));
    const got = [[a, c, e], [b, d, f]];
    for (let i = 0; i < 2; i++) for (let j = 0; j < 3; j++) assert.ok(Math.abs(got[i][j] - M[i][j]) < 1e-3, `M[${i}][${j}] ${got[i][j]} != ${M[i][j]}`);
  }
});

test('toChw chuẩn hoá giống torchvision', () => {
  const rgba = new Uint8ClampedArray([255, 0, 128, 255, 10, 20, 30, 255, 0, 0, 0, 255, 255, 255, 255, 255]);
  const x = toChw(rgba, 2, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
  assert.ok(Math.abs(x[0] - (1 - 0.485) / 0.229) < 1e-5);
  assert.ok(Math.abs(x[4 + 1] - (20 / 255 - 0.456) / 0.224) < 1e-5);
  assert.ok(Math.abs(x[8 + 3] - (1 - 0.406) / 0.225) < 1e-5);
});

test('bấm "Tôi đã tỉnh": tắt cảnh báo, theo dõi tiếp, buồn ngủ lại thì báo lại như cũ', () => {
  const m = new DriverMonitor({ mode: 'fusion' });
  let t = 0;
  m.startCalibration(t);
  const feed = (sec, f) => { const ev = []; for (const end = t + sec * 1000; t < end; t += DT) ev.push(...m.update(f, t).events); return ev; };
  feed(3.5, OPEN); feed(1, OPEN);
  feed(2, CLOSED);
  assert.equal(m.state, 'drowsy');
  const ev = m.acknowledge(t);
  assert.deepEqual(ev.map((e) => e.type + ':' + e.state), ['exit:drowsy', 'enter:alert']);
  assert.equal(m.state, 'alert');
  assert.ok(m.base.calibrated, 'giữ mốc hiệu chỉnh');
  // Vẫn còn nhắm mắt ngay sau khi bấm: phải đủ 1,5 s mới báo lại, không bật lại tức thì
  feed(1.0, CLOSED);
  assert.equal(m.state, 'alert');
  feed(0.6, CLOSED);
  assert.equal(m.state, 'drowsy');
  // Không có cảnh báo thì bấm không làm gì
  feed(1, OPEN); feed(1.5, OPEN);
  assert.equal(m.state, 'alert');
  assert.deepEqual(m.acknowledge(t), []);
});
