// Logic phát hiện trạng thái người lái theo thời gian.
// Đầu vào mỗi khung hình: { face, ear, mar, blink, jaw, yaw, pitch }
//   ear, mar  : tính từ landmark (hình học)
//   blink, jaw: blendshape do mạng nơ-ron của MediaPipe dự đoán (0..1)
//   cnnMouth  : (tuỳ chọn) xác suất cụm "há miệng" do CNN đã fine-tune dự đoán trên cửa sổ 1.6 s
//   yaw, pitch: góc đầu (độ) từ ma trận biến đổi khuôn mặt
// Module này không phụ thuộc trình duyệt nên kiểm thử được bằng Node.

export const SENSITIVITY = {
  low:  { eyeRatio: 0.62, bsThr: 0.65, marDelta: 0.50, jawThr: 0.60, yawDeg: 32, pitchDeg: 25, perclos: 0.30 },
  mid:  { eyeRatio: 0.70, bsThr: 0.55, marDelta: 0.40, jawThr: 0.50, yawDeg: 25, pitchDeg: 20, perclos: 0.20 },
  high: { eyeRatio: 0.78, bsThr: 0.45, marDelta: 0.32, jawThr: 0.40, yawDeg: 18, pitchDeg: 15, perclos: 0.15 },
};

export const DEFAULTS = {
  mode: 'fusion',        // 'landmark' | 'model' (blendshape) | 'cnn' (MobileNetV3/ResNet18) | 'fusion'
  sensitivity: 'mid',
  eyeSec: 1.5,           // nhắm mắt liên tục bao lâu thì báo buồn ngủ
  headSec: 2.0,          // quay/cúi đầu bao lâu thì báo mất tập trung
  noFaceSec: 2.5,        // mất khuôn mặt bao lâu thì báo
  yawnSec: 1.0,          // há miệng tối thiểu để tính là ngáp
  yawnWindow: 300,       // đếm ngáp trong 5 phút
  yawnCount: 3,
  perclosWindow: 60,     // cửa sổ PERCLOS (giây)
  perclosMin: 15,        // cần ít nhất 15 s dữ liệu trước khi dùng PERCLOS
  calibSec: 3,
  holdMs: 1000,          // giữ cảnh báo thêm 1 s sau khi hết dấu hiệu
  cnnFusion: 'mean',     // Kết hợp miệng với CNN: 'mean' (trung bình) | 'max' (một trong hai thấy há miệng là đủ)
  yawnEyeGuard: true,    // không tính nhắm mắt khi đang há miệng (ngáp thường nhắm/nheo mắt) và 0.5 s sau đó
};

export const STATES = {
  idle:        { label: 'Chưa bắt đầu',        level: 0 },
  calibrating: { label: 'Đang hiệu chỉnh',     level: 0 },
  alert:       { label: 'Tỉnh táo',            level: 1 },
  fatigue:     { label: 'Dấu hiệu mệt mỏi',    level: 2 },
  distracted:  { label: 'Mất tập trung',       level: 3 },
  drowsy:      { label: 'Buồn ngủ',            level: 4 },
  nosignal:    { label: 'Mất tín hiệu camera', level: 3 },
};
export const ALARM_STATES = new Set(['drowsy', 'distracted']);

const FACE_GAP_MS = 500;      // mất mặt ngắn hơn mức này không làm mất bộ đếm nhắm mắt
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export class DriverMonitor {
  constructor(cfg = {}) {
    this.cfg = { ...DEFAULTS, ...cfg };
    this.reset();
  }

  reset() {
    this.base = { ear: 0.28, mar: 0.06, yaw: 0, pitch: 0, calibrated: false };
    this.calib = null;
    this.closedSince = null; this.openSince = null;
    this.mouthSince = null; this.mouthCounted = false;
    this.offSince = null; this.noFaceSince = null; this.nodSince = null; this.mouthLast = -Infinity;
    this.samples = []; this.detectStart = null;
    this.yawns = [];
    this.state = 'idle'; this.stateSince = 0; this.reason = '';
    this.condLast = 0; this.lastT = null;
    this._ev = [];
  }

  setConfig(c) { Object.assign(this.cfg, c); }

  thresholds() {
    const s = SENSITIVITY[this.cfg.sensitivity] || SENSITIVITY.mid;
    return { ...s, earThr: this.base.ear * s.eyeRatio, marThr: this.base.mar + s.marDelta };
  }

  startCalibration(now) {
    this.calib = { start: now, ear: [], mar: [], yaw: [], pitch: [], rejected: 0 };
    this.closedSince = this.openSince = this.mouthSince = this.offSince = this.noFaceSince = this.nodSince = null;
    this.samples = []; this.detectStart = null;
    this._setState('calibrating', now, 'Nhìn thẳng, mắt mở tự nhiên');
  }

  // Người dùng bấm "Tôi đã tỉnh": kết thúc cảnh báo hiện tại và bắt đầu ngữ cảnh mới.
  // Giữ mốc hiệu chỉnh (không phải nhìn thẳng lại); xoá các bộ đếm ngắn hạn (nhắm mắt, quay đầu,
  // PERCLOS, số lần ngáp) để cảnh báo cũ không bật lại ngay. Muốn báo lại phải đủ điều kiện từ đầu.
  // Trả về sự kiện (exit cảnh báo cũ, enter 'alert') để app ghi lịch sử như mọi lần đổi trạng thái.
  acknowledge(now) {
    const ev = (this._ev = []);
    if (this.calib || !ALARM_STATES.has(this.state)) return ev;
    this.closedSince = this.openSince = this.mouthSince = this.offSince = this.noFaceSince = this.nodSince = null;
    this.mouthCounted = false; this.mouthLast = -Infinity;
    this.samples = []; this.detectStart = now; this.yawns = [];
    this.condLast = 0;
    this._setState('alert', now, 'Đã tắt cảnh báo, đang theo dõi lại');
    return ev;
  }

  // Điểm 0..1 cho từng phương pháp; > 0.5 nghĩa là "nhắm mắt" / "há miệng".
  //   landmark: EAR/MAR so với mốc · model: blendshape MediaPipe · cnn: MobileNetV3/ResNet18 đã fine-tune
  // CNN chỉ học được nhóm "há miệng" (không có nhóm nhắm mắt), nên phần mắt của chế độ CNN dùng blendshape.
  scores(f, th) {
    const b = this.base;
    const eyeLm = clamp01((b.ear - f.ear) / Math.max(1e-6, b.ear - th.earThr) / 2);
    const eyeMd = clamp01(f.blink / th.bsThr / 2);
    const mouthLm = clamp01((f.mar - b.mar) / Math.max(1e-6, th.marThr - b.mar) / 2);
    const mouthMd = clamp01(f.jaw / th.jawThr / 2);
    const hasCnn = typeof f.cnnMouth === 'number';
    const mouthCnn = hasCnn ? clamp01(f.cnnMouth / (f.cnnMouthThr || 0.5) / 2) : null;
    // Kết hợp: trung bình có trọng số; khi đầu lệch nhiều thì EAR/MAR kém tin cậy -> giảm trọng số.
    const turned = Math.abs(f.yaw - b.yaw) > 15 || Math.abs(f.pitch - b.pitch) > 15;
    const w = turned ? 0.2 : 0.5;
    const mouthFu = w * mouthLm + (1 - w) * mouthMd;
    return {
      landmark: { eye: eyeLm, mouth: mouthLm },
      model:    { eye: eyeMd, mouth: mouthMd },
      cnn:      { eye: eyeMd, mouth: hasCnn ? mouthCnn : mouthMd, ready: hasCnn },
      fusion:   { eye: w * eyeLm + (1 - w) * eyeMd,
                  mouth: !hasCnn ? mouthFu : this.cfg.cnnFusion === 'max' ? Math.max(mouthFu, mouthCnn) : (mouthFu + mouthCnn) / 2 },
      turned,
    };
  }

  update(f, now) {
    const ev = (this._ev = []);
    const c = this.cfg;
    const dt = this.lastT == null ? 0 : Math.min(now - this.lastT, 250);
    this.lastT = now;

    if (this.state === 'idle') return this._out(f, null, now);

    if (this.calib) {
      const k = this.calib;
      // Chỉ lấy khung nhìn thẳng, mắt mở, miệng ngậm: hiệu chỉnh lúc đang nhắm mắt sẽ làm mốc sai.
      const good = f.face && Math.abs(f.yaw) < 35 && Math.abs(f.pitch) < 35 && (f.blink ?? 0) < 0.5 && (f.jaw ?? 0) < 0.4;
      if (good) { k.ear.push(f.ear); k.mar.push(f.mar); k.yaw.push(f.yaw); k.pitch.push(f.pitch); }
      else if (f.face) k.rejected++;
      const el = (now - k.start) / 1000;
      if (el >= c.calibSec && k.ear.length >= 10) {
        const ear = median(k.ear);
        this.base = {
          ear: ear > 0.12 && ear < 0.6 ? ear : 0.28,
          mar: Math.min(median(k.mar), 0.3),
          yaw: median(k.yaw), pitch: median(k.pitch), calibrated: true,
        };
        this.calib = null;
        ev.push({ type: 'calibrated', base: { ...this.base } });
        this._setState('alert', now, '');
      } else if (el > 15) {
        this.calib = null;
        ev.push({ type: 'calibfail' });
        this._setState('alert', now, '');
      } else {
        this.reason = !f.face ? 'Chưa thấy khuôn mặt, chỉnh lại góc điện thoại'
          : good ? 'Nhìn thẳng, mắt mở tự nhiên' : 'Mở mắt, ngậm miệng, nhìn thẳng để lấy mốc';
      }
      return this._out(f, null, now, (now - k.start) / 1000 / c.calibSec);
    }

    const th = this.thresholds();
    if (this.detectStart == null) this.detectStart = now;

    // Tư thế đầu (tính trước vì quyết định mắt có đáng tin không)
    const dy = f.face ? f.yaw - this.base.yaw : 0;
    const dp = f.face ? f.pitch - this.base.pitch : 0;
    // Cúi/quay đầu nhiều thì mí mắt nhìn từ camera trông như nhắm: không tính là nhắm mắt.
    const eyeReliable = !f.face || (Math.abs(dp) <= 0.7 * th.pitchDeg && Math.abs(dy) <= th.yawDeg);

    let sc = null, closed = false, mouthOpen = false, yawnEye = false;
    if (f.face) {
      this.noFaceSince = null;
      sc = this.scores(f, th);
      const m = sc[c.mode] || sc.fusion;
      mouthOpen = m.mouth > 0.5;
      if (mouthOpen) this.mouthLast = now;
      yawnEye = c.yawnEyeGuard && now - this.mouthLast < 500;
      closed = eyeReliable && !yawnEye && m.eye > 0.5;
    } else {
      this.noFaceSince ??= now;
      // Mất mặt rất ngắn (1-2 khung) thì giữ nguyên bộ đếm nhắm mắt/há miệng; lâu hơn mới xoá.
      if (now - this.noFaceSince > FACE_GAP_MS) {
        // Đang nhắm mắt >= 0.5 s rồi mặt rời khung: nhiều khả năng gục đầu -> tính tiếp là buồn ngủ.
        if (this.closedSince != null && this.openSince == null && this.noFaceSince - this.closedSince >= 500) this.nodSince ??= this.closedSince;
        this.closedSince = this.openSince = this.mouthSince = null;
        this.mouthCounted = false;
      }
    }

    // Gục đầu: đang nhắm mắt >= 0.5 s rồi đầu cúi hẳn xuống -> vẫn là buồn ngủ, không phải nhìn đi chỗ khác.
    if (f.face && !eyeReliable && Math.abs(dp) > 0.7 * th.pitchDeg && this.closedSince != null && this.openSince == null
        && now - this.closedSince >= 500) this.nodSince ??= this.closedSince;
    if (eyeReliable && f.face) this.nodSince = null;

    // Nhắm mắt liên tục (có độ trễ 150 ms để chớp mắt giả không ngắt chuỗi)
    if (f.face) {
      if (closed) { this.closedSince ??= now; this.openSince = null; }
      else if (this.closedSince != null) {
        this.openSince ??= now;
        if (now - this.openSince > 150) { this.closedSince = null; this.openSince = null; }
      }
    }
    const closedDur = this.closedSince != null && this.openSince == null ? (now - this.closedSince) / 1000 : 0;

    // PERCLOS: tỉ lệ thời gian nhắm mắt trong cửa sổ trượt (chỉ khung mắt đáng tin)
    if (f.face && eyeReliable && !yawnEye) this.samples.push({ t: now, dt, c: closed });
    const lo = now - c.perclosWindow * 1000;
    while (this.samples.length && this.samples[0].t < lo) this.samples.shift();
    let tot = 0, cl = 0;
    for (const s of this.samples) { tot += s.dt; if (s.c) cl += s.dt; }
    const perclos = tot > 0 ? cl / tot : 0;
    const perclosReady = (now - this.detectStart) / 1000 >= c.perclosMin && tot > 5000;

    // Ngáp
    if (f.face && mouthOpen) {
      this.mouthSince ??= now;
      if (!this.mouthCounted && (now - this.mouthSince) / 1000 >= c.yawnSec) {
        this.mouthCounted = true;
        this.yawns.push(now);
        ev.push({ type: 'yawn', t: now });
      }
    } else if (f.face) { this.mouthSince = null; this.mouthCounted = false; }
    const ylo = now - c.yawnWindow * 1000;
    while (this.yawns.length && this.yawns[0] < ylo) this.yawns.shift();

    const off = f.face ? (Math.abs(dy) > th.yawDeg || Math.abs(dp) > th.pitchDeg) : this.offSince != null;
    if (off) this.offSince ??= now; else this.offSince = null;
    const offDur = this.offSince != null ? (now - this.offSince) / 1000 : 0;
    const noFaceDur = this.noFaceSince != null ? (now - this.noFaceSince) / 1000 : 0;
    const nodDur = this.nodSince != null ? (now - this.nodSince) / 1000 : 0;

    // Kết luận trạng thái (theo thứ tự ưu tiên)
    let st = 'alert', why = '';
    if (closedDur >= c.eyeSec) { st = 'drowsy'; why = `Nhắm mắt liên tục ${closedDur.toFixed(1)} s`; }
    else if (nodDur >= c.eyeSec) { st = 'drowsy'; why = `Gục đầu sau khi nhắm mắt ${nodDur.toFixed(1)} s`; }
    else if (perclosReady && perclos >= th.perclos) { st = 'drowsy'; why = `PERCLOS ${(perclos * 100).toFixed(0)}% trong ${c.perclosWindow} s`; }
    else if (noFaceDur >= c.noFaceSec) { st = 'distracted'; why = 'Không thấy khuôn mặt'; }
    else if (offDur >= c.headSec) {
      st = 'distracted';
      why = !f.face ? `Quay đầu khỏi camera ${offDur.toFixed(1)} s` : Math.abs(dy) / th.yawDeg >= Math.abs(dp) / th.pitchDeg
        ? `Quay đầu ${Math.abs(dy).toFixed(0)}° trong ${offDur.toFixed(1)} s`
        : `Cúi/ngẩng đầu ${Math.abs(dp).toFixed(0)}° trong ${offDur.toFixed(1)} s`;
    }
    else if (this.yawns.length >= c.yawnCount) { st = 'fatigue'; why = `Ngáp ${this.yawns.length} lần trong 5 phút`; }
    else if (perclosReady && perclos >= th.perclos * 0.6) { st = 'fatigue'; why = `PERCLOS tăng (${(perclos * 100).toFixed(0)}%)`; }

    if (ALARM_STATES.has(st)) this.condLast = now;
    else if (ALARM_STATES.has(this.state) && now - this.condLast < c.holdMs) { st = this.state; why = this.reason; }

    this._setState(st, now, why);
    return this._out(f, sc, now, 1, { closed, mouthOpen, closedDur, perclos, perclosReady, offDur, noFaceDur, nodDur, dy, dp, th, eyeReliable });
  }

  _setState(st, now, why) {
    if (st !== this.state) {
      if (ALARM_STATES.has(this.state) || this.state === 'fatigue') {
        this._ev.push({ type: 'exit', state: this.state, t: now, dur: (now - this.stateSince) / 1000 });
      }
      this._ev.push({ type: 'enter', state: st, from: this.state, reason: why, t: now });
      this.state = st; this.stateSince = now;
    }
    this.reason = why;
  }

  _out(f, sc, now, progress = 1, d = {}) {
    return {
      state: this.state, reason: this.reason, events: this._ev,
      calibProgress: this.calib ? Math.min(1, progress) : 1,
      base: this.base, scores: sc, yawns: this.yawns.length, raw: f, ...d,
    };
  }
}
