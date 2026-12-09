// Chạy ĐÚNG logic của web app (js/detector.js) trên chuỗi chỉ số từng khung do evaluate.py xuất ra.
//   node eval_detector.mjs <vào.json> <ra.json>
// vào: { methods: [{name, mode, cnn}], videos: [{id, frames: [{t, face, ear, mar, blink, jaw, yaw, pitch, cnn: {...}}]}] }
// ra : { <video id>: { <method>: { yawns, drowsy, distracted, fatigue, drowsySec, distractedSec, seconds } } }
import { readFileSync, writeFileSync } from 'node:fs';
import { DriverMonitor, ALARM_STATES } from '../js/detector.js';

const [, , inp, outp] = process.argv;
const data = JSON.parse(readFileSync(inp, 'utf8'));
const out = {};
for (const v of data.videos) {
  out[v.id] = {};
  for (const m of data.methods) {
    const mon = new DriverMonitor({ mode: m.mode, ...(m.cfg || {}) });
    mon.startCalibration(0);
    const r = { yawns: 0, drowsy: 0, distracted: 0, fatigue: 0, drowsySec: 0, distractedSec: 0, seconds: 0 };
    let prevT = null;
    for (const fr of v.frames) {
      const now = fr.t * 1000;
      const f = fr.face ? { face: true, ear: fr.ear, mar: fr.mar, blink: fr.blink, jaw: fr.jaw, yaw: fr.yaw, pitch: fr.pitch } : { face: false };
      if (fr.face && m.cnn && fr.cnn && typeof fr.cnn[m.cnn] === 'number') f.cnnMouth = fr.cnn[m.cnn];
      const o = mon.update(f, now);
      for (const e of o.events) {
        if (e.type === 'yawn') r.yawns++;
        if (e.type === 'enter' && (ALARM_STATES.has(e.state) || e.state === 'fatigue')) r[e.state]++;
      }
      if (prevT != null && o.state !== 'calibrating') {
        r.seconds += fr.t - prevT;
        if (o.state === 'drowsy') r.drowsySec += fr.t - prevT;
        if (o.state === 'distracted') r.distractedSec += fr.t - prevT;
      }
      prevT = fr.t;
    }
    out[v.id][m.name] = r;
  }
}
writeFileSync(outp, JSON.stringify(out));
