# -*- coding: utf-8 -*-
"""
perf_monitor.py - Do hieu nang theo cong doan + do tre Sign -> Beep (Driver Guard)
-----------------------------------------------------------------------------------
Module doc lap, khong phu thuoc vao logic phat hien. main.py chi goi cac hook mong:

  Moi khung hinh (worker thread):
      PERF.lap_reset() ... PERF.mark("read") ... PERF.frame_begin()
      PERF.mark("<cong doan>") ...                    # cong doan: STAGES
      PERF.frame_end()
  Bao dong (worker thread):
      PERF.alarm_confirmed(reasons, sign_ages)        # luc xac nhan buon ngu
      ev = PERF.beep_requested(kind)                  # luc goi beep_async
      ev.mark_start() / ev.mark_end()                 # trong thread beep, quanh winsound.Beep
      PERF.finish_alarm()                             # luc dot bao dong ket thuc
  Vong doi (main thread): begin_run / end_run / flush

Dinh nghia do luong (quan trong khi dua vao bao cao):
  * latency_ms  = tu luc doc xong frame (lease.read tra ve) den luc frame da xu ly xong va
                  duoc dua len giao dien. KHONG gom thoi gian cho camera (stage 'read') va
                  KHONG gom time.sleep(0.006) cuoi vong lap.
  * FPS         = theo khoang thoi gian giua hai frame hoan tat lien tiep (GOM cho camera + sleep).
      fps_avg          : so frame / tong thoi gian
      fps_min, fps_p5  : tren tung cua so 1 giay (it nhieu hon theo tung frame)
      fps_inst_min/p5  : tren tung frame (1000 / khoang cach giua 2 frame)
  * Sign        = frame dau tien ma EAR (da lam muot) < nguong -> eye_closed_start cua main.py.
                  Day la moc PHAN MEM, khong phai luc mat that su khep, va khong gom do tre
                  camera/driver truoc khi frame toi ung dung.
  * Confirm     = thoi diem logic xac nhan buon ngu (is_alarm_on chuyen False -> True).
  * Beep call   = luc main.py goi beep_async.
  * Beep start  = ngay truoc khi winsound.Beep duoc goi trong thread (sau khi giành _BEEP_LOCK).
                  Do tre cua card am thanh/driver sau thoi diem nay phai do bang thiet bi ngoai.
"""
from __future__ import annotations

import csv
import logging
import os
import platform
import queue
import sys
import threading
import time
from array import array
from datetime import datetime
from functools import partial

import numpy as np

try:
    import psutil
except Exception:  # psutil la tuy chon: thieu thi cac cot CPU/RAM de trong
    psutil = None

log = logging.getLogger("drowsiness")

MODES = ("EAR", "CORE", "FULL")
STAGES = ("read", "pre", "detect", "ear", "occlusion", "behavior", "state", "render")

DEVICE_COLUMNS = ["device_name", "cpu_model", "cpu_logical", "ram_total_gb",
                  "os", "python", "opencv", "mediapipe", "frame_size"]

PERF_COLUMNS = (
    ["run_id", "row_type", "timestamp", "mode", "beep_interval", "benchmark",
     "window_idx", "window_start_s", "window_end_s", "duration_s", "warmup_s",
     "frames", "fps_avg", "fps_min", "fps_p5", "fps_inst_min", "fps_inst_p5",
     "latency_avg_ms", "latency_p95_ms", "latency_max_ms"]
    + ["stage_%s_ms" % s for s in STAGES]
    + ["cpu_proc_avg_pct", "cpu_proc_norm_avg_pct", "cpu_proc_max_pct",
       "cpu_sys_avg_pct", "ram_avg_mb", "ram_max_mb",
       "alarm_episodes", "beeps_alarm", "beeps_other", "end_reason"]
    + DEVICE_COLUMNS
)

ALARM_COLUMNS = [
    "run_id", "mode", "alarm_id", "reasons", "sign_source",
    "sign_time", "confirm_time", "beep_call_time", "beep_start_time",
    "sign_to_confirm_ms", "confirm_to_beep_call_ms", "beep_call_to_start_ms",
    "confirm_to_beep_start_ms", "sign_to_beep_start_ms",
    "audio_enabled", "first_beep_ok", "beep_interval", "beeps_in_episode",
    "episode_duration_s",
]


# ------------------------------------------------------------------ tien ich
def _c(v, nd=3):
    """Dinh dang 1 o CSV: None/NaN -> rong, float -> lam tron."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "" if v != v else round(v, nd)
    return v


def _pct(values, q):
    if len(values) == 0:
        return None
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def _cpu_model():
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def collect_device_info():
    return {
        "device_name": os.environ.get("DEVICE_NAME") or platform.node(),
        "cpu_model": _cpu_model(),
        "cpu_logical": os.cpu_count(),
        "ram_total_gb": (round(psutil.virtual_memory().total / 2 ** 30, 1)
                         if psutil else None),
        "os": "%s %s" % (platform.system(), platform.release()),
        "python": platform.python_version(),
        "opencv": "", "mediapipe": "", "frame_size": "",
    }


def _wall_str(t):
    if t is None:
        return ""
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


# ------------------------------------------------------------------ ghi CSV (nen)
def _append_csv(path, columns, row):
    """Chi chay tren thread ghi. Neu header cu khac header moi -> doi ten file cu (khong mat du lieu).
    Neu file dang bi khoa (vd. mo bang Excel tren Windows) -> ghi sang file du phong."""
    for attempt in range(2):
        try:
            exists = os.path.exists(path) and os.path.getsize(path) > 0
            if exists:
                with open(path, "r", newline="", encoding="utf-8-sig") as f:
                    head = next(csv.reader(f), [])
                if head != columns:
                    bak = "%s.bak_%s" % (path, datetime.now().strftime("%Y%m%d_%H%M%S"))
                    os.replace(path, bak)
                    log.warning("Header %s khac phien ban moi, da doi ten file cu -> %s", path, bak)
                    exists = False
            with open(path, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if not exists:
                    w.writerow(columns)
                w.writerow([_c(row.get(k)) for k in columns])
            return
        except PermissionError:
            if attempt == 0:
                base, ext = os.path.splitext(path)
                path = "%s_locked_%s%s" % (base, datetime.now().strftime("%Y%m%d_%H%M%S"), ext)
                log.warning("Khong ghi duoc file CSV (dang bi khoa?) -> ghi sang %s", path)
            else:
                raise


class _AsyncWriter:
    """Ghi file tren thread rieng de khong chen vao vong lap nhan dien."""

    def __init__(self):
        self._q = queue.Queue()
        threading.Thread(target=self._run, name="perf-writer", daemon=True).start()

    def submit(self, fn):
        self._q.put(fn)

    def _run(self):
        while True:
            fn = self._q.get()
            try:
                fn()
            except Exception as e:
                log.error("perf writer: %s", e)

    def flush(self, timeout=3.0):
        ev = threading.Event()
        self._q.put(ev.set)
        return ev.wait(timeout)


# ------------------------------------------------------------------ cau truc du lieu
class BeepEvent:
    __slots__ = ("kind", "call_pc", "start_pc", "end_pc", "ok", "started")

    def __init__(self, kind):
        self.kind = kind
        self.call_pc = time.perf_counter()
        self.start_pc = None
        self.end_pc = None
        self.ok = None
        self.started = threading.Event()

    def mark_start(self):
        self.start_pc = time.perf_counter()
        self.started.set()

    def mark_end(self, ok=True):
        self.end_pc = time.perf_counter()
        self.ok = ok


class _Episode:
    __slots__ = ("alarm_id", "run_id", "mode", "audio", "beep_interval", "reasons",
                 "sign_source", "sign_pc", "confirm_pc", "confirm_wall", "beeps", "end_pc")


class _Run:
    def __init__(self, run_id, mode, beep_interval, audio, warmup, bench_duration, window_sec):
        self.run_id, self.mode, self.beep_interval, self.audio = run_id, mode, beep_interval, audio
        self.warmup, self.bench_duration = warmup, bench_duration
        self.t_begin = time.perf_counter()
        self.measure_from = self.t_begin + warmup
        self.first_pc = None
        self.last_pc = None
        self.lat = array("f")
        self.itv = array("f")
        self.buckets = []
        self.stage = {s: 0.0 for s in STAGES}
        self.frames = 0
        self.warmup_frames = 0
        self.samples = []          # (cpu_proc, cpu_sys, ram_mb), 1 mau / giay
        self.frame_size = ""
        # cua so
        self.win_idx = 0
        self.win_end_rel = float(window_sec) if window_sec else 0.0
        self.w_lat_i = self.w_itv_i = self.w_smp_i = 0
        self.w_stage = {s: 0.0 for s in STAGES}
        self.w_frames = 0
        self.sampler_stop = threading.Event()
        self.sampler = None


# ------------------------------------------------------------------ PerfMonitor
class PerfMonitor:
    def __init__(self, base_dir, window_sec=10, default_warmup=0.0):
        self.perf_path = os.path.join(base_dir, "perf_log.csv")
        self.alarm_path = os.path.join(base_dir, "alarm_log.csv")
        self.window_sec = max(0, int(round(window_sec)))
        self.default_warmup = default_warmup
        self.device = collect_device_info()
        self.bench_done = threading.Event()
        self.last_summary = None

        self._lock = threading.Lock()
        self._writer = _AsyncWriter()
        self._run = None
        self._bench = None                 # (duration, warmup) cho run ke tiep
        self._cur = {}
        self._lap = time.perf_counter()
        self._t0 = None
        self._ep = None
        self._alarm_seq = 0
        self._cnt = {"alarms": 0, "beeps_alarm": 0, "beeps_other": 0}
        self._mode = ""
        self._audio = False
        self._beep_interval = 0.0
        self._run_id = ""
        if psutil is None:
            log.warning("psutil chua cai: cot CPU/RAM trong perf_log.csv se de trong (pip install psutil)")

    # ---------------- cau hinh
    def set_device_extra(self, **kw):
        self.device.update(kw)

    def arm_benchmark(self, duration, warmup):
        """Goi truoc khi start(): run ke tiep la benchmark `duration` giay, bo `warmup` giay dau."""
        self._bench = (float(duration), float(warmup))
        self.bench_done.clear()

    # ---------------- vong doi run
    def begin_run(self, mode, beep_interval, audio):
        with self._lock:
            if self._run is not None:          # worker restart: giu nguyen run dang chay
                return self._run.run_id
            bench, self._bench = self._bench, None
            warmup = bench[1] if bench else self.default_warmup
            run_id = "%s-%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"), mode)
            run = _Run(run_id, mode, beep_interval, audio, warmup,
                       bench[0] if bench else None, self.window_sec)
            self._run = run
            self._mode, self._audio, self._beep_interval, self._run_id = mode, audio, beep_interval, run_id
            self._cnt = {"alarms": 0, "beeps_alarm": 0, "beeps_other": 0}
            if not bench:
                self.bench_done.clear()
        if psutil is not None:
            run.sampler = threading.Thread(target=self._sample_loop, args=(run,),
                                           name="perf-sampler", daemon=True)
            run.sampler.start()
        log.info("PERF run start id=%s mode=%s audio=%s beep_interval=%.2f warmup=%.1fs bench=%s",
                 run_id, mode, audio, beep_interval, warmup,
                 "%.0fs" % bench[0] if bench else "no")
        return run_id

    def end_run(self, reason="stop"):
        """Chot run, ghi dong summary. Tra ve dict summary (hoac None neu chua co frame do duoc)."""
        with self._lock:
            run, self._run = self._run, None
        if run is None:
            return None
        run.sampler_stop.set()
        if run.sampler is not None:
            run.sampler.join(timeout=2.0)
        if run.first_pc is None or run.frames == 0:
            log.info("PERF run %s ket thuc (%s) nhung chua do duoc frame nao", run.run_id, reason)
            return None
        end_rel = run.last_pc - run.first_pc
        row = self._build_row(run, "summary", 0, run.lat, run.itv, run.buckets[:int(end_rel)],
                              run.stage, run.frames, run.samples, 0.0, end_rel)
        row.update(alarm_episodes=self._cnt["alarms"], beeps_alarm=self._cnt["beeps_alarm"],
                   beeps_other=self._cnt["beeps_other"], end_reason=reason)
        self.last_summary = row
        self._writer.submit(partial(_append_csv, self.perf_path, PERF_COLUMNS, row))
        log.info("PERF run end id=%s reason=%s frames=%d fps_avg=%s lat_avg=%sms",
                 run.run_id, reason, run.frames, _c(row.get("fps_avg"), 1),
                 _c(row.get("latency_avg_ms"), 1))
        return row

    def flush(self, timeout=3.0):
        return self._writer.flush(timeout)

    # ---------------- do tung frame (worker thread)
    def lap_reset(self):
        self._cur.clear()
        self._lap = time.perf_counter()

    def mark(self, stage):
        now = time.perf_counter()
        d = self._cur
        d[stage] = d.get(stage, 0.0) + (now - self._lap)
        self._lap = now

    def frame_begin(self):
        self._t0 = self._lap

    def note_frame(self, w, h):
        run = self._run
        if run is not None and not run.frame_size:
            run.frame_size = "%dx%d" % (w, h)

    def frame_end(self):
        now = time.perf_counter()
        cur, t0 = self._cur, self._t0
        with self._lock:
            run = self._run
            if run is None or t0 is None:
                cur.clear()
                return
            if now < run.measure_from:
                run.warmup_frames += 1
                cur.clear()
                return
            itv_ms = None
            if run.first_pc is None:
                run.first_pc = now
            else:
                itv_ms = (now - run.last_pc) * 1000.0
            run.last_pc = now
            rel = now - run.first_pc
            if run.win_end_rel > 0:
                while rel >= run.win_end_rel:      # frame hien tai thuoc cua so SAU
                    self._emit_window(run)
            if itv_ms is not None:
                run.itv.append(itv_ms)
            b = int(rel)
            if len(run.buckets) <= b:
                run.buckets.extend([0] * (b + 1 - len(run.buckets)))
            run.buckets[b] += 1
            run.lat.append((now - t0) * 1000.0)
            run.frames += 1
            run.w_frames += 1
            for k, v in cur.items():
                run.stage[k] = run.stage.get(k, 0.0) + v
                run.w_stage[k] = run.w_stage.get(k, 0.0) + v
            cur.clear()
            if run.bench_duration is not None and rel >= run.bench_duration:
                self.bench_done.set()

    # ---------------- bao dong Sign -> Beep (worker thread)
    def alarm_confirmed(self, reasons, sign_ages=None):
        """sign_ages: {ten_dau_hieu: so_giay_ke_tu_luc_bat_dau_den_bay_gio} (cung dong ho time.time()).
        Moc Sign = dau hieu bat dau SOM NHAT trong cac dau hieu dang kich hoat."""
        now_pc, now_w = time.perf_counter(), time.time()
        if self._ep is not None:                    # phong ho: dot truoc chua ket thuc
            self.finish_alarm()
        ep = _Episode()
        self._alarm_seq += 1
        ep.alarm_id = self._alarm_seq
        ep.run_id, ep.mode, ep.audio, ep.beep_interval = (self._run_id, self._mode,
                                                          self._audio, self._beep_interval)
        ep.reasons = list(reasons)
        if sign_ages:
            ep.sign_source, age = max(sign_ages.items(), key=lambda kv: kv[1])
            ep.sign_pc = now_pc - max(0.0, age)
        else:
            ep.sign_source, ep.sign_pc = "no_start_marker", None
        ep.confirm_pc, ep.confirm_wall, ep.beeps, ep.end_pc = now_pc, now_w, [], None
        self._ep = ep
        self._cnt["alarms"] += 1

    def beep_requested(self, kind):
        ev = BeepEvent(kind)
        if kind.startswith("alarm"):
            self._cnt["beeps_alarm"] += 1
            if self._ep is not None:
                self._ep.beeps.append(ev)
        else:
            self._cnt["beeps_other"] += 1
        return ev

    def finish_alarm(self):
        ep, self._ep = self._ep, None
        if ep is None:
            return
        ep.end_pc = time.perf_counter()
        self._writer.submit(partial(self._write_alarm, ep))

    def _write_alarm(self, ep):
        first = next((b for b in ep.beeps if b.kind == "alarm_first"), None)
        if first is not None:
            first.started.wait(1.0)              # thread beep co the chua kip chay khi dot ngan
        cpc = ep.confirm_pc

        def wall(pc):
            return None if pc is None else ep.confirm_wall + (pc - cpc)

        def ms(a, b):
            return None if a is None or b is None else (b - a) * 1000.0

        b_call = first.call_pc if first else None
        b_start = first.start_pc if first else None
        row = {
            "run_id": ep.run_id, "mode": ep.mode, "alarm_id": ep.alarm_id,
            "reasons": " + ".join(ep.reasons), "sign_source": ep.sign_source,
            "sign_time": _wall_str(wall(ep.sign_pc)), "confirm_time": _wall_str(ep.confirm_wall),
            "beep_call_time": _wall_str(wall(b_call)), "beep_start_time": _wall_str(wall(b_start)),
            "sign_to_confirm_ms": ms(ep.sign_pc, cpc),
            "confirm_to_beep_call_ms": ms(cpc, b_call),
            "beep_call_to_start_ms": ms(b_call, b_start),
            "confirm_to_beep_start_ms": ms(cpc, b_start),
            "sign_to_beep_start_ms": ms(ep.sign_pc, b_start),
            "audio_enabled": bool(ep.audio),
            "first_beep_ok": (first.ok if first and first.ok is not None else None),
            "beep_interval": ep.beep_interval,
            "beeps_in_episode": len(ep.beeps),
            "episode_duration_s": (ep.end_pc - cpc) if ep.end_pc else None,
        }
        _append_csv(self.alarm_path, ALARM_COLUMNS, row)

    # ---------------- noi bo
    def _sample_loop(self, run):
        try:
            proc = psutil.Process()
            proc.cpu_percent(None)
            psutil.cpu_percent(None)
            while not run.sampler_stop.wait(1.0):
                cp = proc.cpu_percent(None)
                cs = psutil.cpu_percent(None)
                ram = proc.memory_info().rss / 1048576.0
                with self._lock:
                    if self._run is not run or run.first_pc is None:
                        continue
                    run.samples.append((cp, cs, ram))
        except Exception as e:
            log.warning("perf sampler dung: %s", e)

    def _emit_window(self, run):
        """Goi trong self._lock. Dong cua so [k*W, (k+1)*W) ."""
        ws = self.window_sec
        k = run.win_idx
        s_rel, e_rel = k * ws, (k + 1) * ws
        if len(run.buckets) < e_rel:
            run.buckets.extend([0] * (e_rel - len(run.buckets)))
        row = self._build_row(run, "window", k + 1, run.lat[run.w_lat_i:], run.itv[run.w_itv_i:],
                              run.buckets[s_rel:e_rel], run.w_stage, run.w_frames,
                              run.samples[run.w_smp_i:], float(s_rel), float(e_rel))
        self._writer.submit(partial(_append_csv, self.perf_path, PERF_COLUMNS, row))
        run.w_lat_i, run.w_itv_i, run.w_smp_i = len(run.lat), len(run.itv), len(run.samples)
        run.w_stage = {s: 0.0 for s in STAGES}
        run.w_frames = 0
        run.win_idx += 1
        run.win_end_rel += ws

    def _build_row(self, run, kind, window_idx, lat, itv, buckets, stage, frames,
                   samples, start_rel, end_rel):
        row = {
            "run_id": run.run_id, "row_type": kind,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": run.mode, "beep_interval": run.beep_interval,
            "benchmark": run.bench_duration is not None,
            "window_idx": window_idx, "window_start_s": start_rel, "window_end_s": end_rel,
            "duration_s": end_rel - start_rel, "warmup_s": run.warmup, "frames": frames,
        }
        itv_a = np.array(itv, dtype=np.float64)
        lat_a = np.array(lat, dtype=np.float64)
        if itv_a.size and itv_a.sum() > 0:
            row["fps_avg"] = itv_a.size / (itv_a.sum() / 1000.0)
            row["fps_inst_min"] = 1000.0 / float(itv_a.max())
            row["fps_inst_p5"] = 1000.0 / float(np.percentile(itv_a, 95))
        if len(buckets):
            row["fps_min"] = float(min(buckets))
            row["fps_p5"] = _pct(buckets, 5)
        if lat_a.size:
            row["latency_avg_ms"] = float(lat_a.mean())
            row["latency_p95_ms"] = float(np.percentile(lat_a, 95))
            row["latency_max_ms"] = float(lat_a.max())
        for s in STAGES:
            row["stage_%s_ms" % s] = (stage.get(s, 0.0) / frames * 1000.0) if frames else None
        if samples:
            sm = np.array(samples, dtype=np.float64)
            ncpu = float(self.device.get("cpu_logical") or 1)
            row["cpu_proc_avg_pct"] = float(sm[:, 0].mean())
            row["cpu_proc_norm_avg_pct"] = float(sm[:, 0].mean()) / ncpu
            row["cpu_proc_max_pct"] = float(sm[:, 0].max())
            row["cpu_sys_avg_pct"] = float(sm[:, 1].mean())
            row["ram_avg_mb"] = float(sm[:, 2].mean())
            row["ram_max_mb"] = float(sm[:, 2].max())
        dev = dict(self.device)
        dev["frame_size"] = run.frame_size
        row.update(dev)
        return row


# ------------------------------------------------------------------ bao cao benchmark
def format_report(results, duration, warmup, beep_interval, device):
    """Bang Markdown tong hop cac run benchmark (moi phan tu la dict summary)."""
    def f(v, nd=1):
        return "-" if v is None or v == "" else ("%.*f" % (nd, v))

    L = ["# Benchmark Driver Guard", "",
         "- Thiet bi: **%s** | CPU: %s (%s luong) | RAM: %s GB" % (
             device.get("device_name"), device.get("cpu_model"),
             device.get("cpu_logical"), device.get("ram_total_gb")),
         "- OS: %s | Python %s | OpenCV %s | MediaPipe %s" % (
             device.get("os"), device.get("python"), device.get("opencv") or "?",
             device.get("mediapipe") or "?"),
         "- Moi mode do %.0f s (bo %.1f s khoi dong) | BEEP_INTERVAL=%.2f s" % (
             duration, warmup, beep_interval),
         "", "## FPS / do tre / tai nguyen", "",
         "| Mode | Frame | FPS TB | FPS min | FPS P5 | Latency TB (ms) | Latency P95 (ms) "
         "| CPU proc TB (% 1 core) | CPU proc TB (% tong) | RAM TB (MB) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["mode"], r.get("frames"), f(r.get("fps_avg")), f(r.get("fps_min"), 0),
            f(r.get("fps_p5"), 1), f(r.get("latency_avg_ms"), 2), f(r.get("latency_p95_ms"), 2),
            f(r.get("cpu_proc_avg_pct")), f(r.get("cpu_proc_norm_avg_pct")), f(r.get("ram_avg_mb"), 0)))
    L += ["", "## Thoi gian tung cong doan (ms/frame, trung binh)", "",
          "| Mode | " + " | ".join(STAGES) + " |", "|---|" + "---|" * len(STAGES)]
    for r in results:
        L.append("| %s | %s |" % (r["mode"], " | ".join(f(r.get("stage_%s_ms" % s), 3) for s in STAGES)))
    base = next((r for r in results if r["mode"] == "EAR"), None)
    if base and len(results) > 1 and base.get("latency_avg_ms") is not None:
        L += ["", "## Chenh lech so voi EAR", "", "| Mode | Latency TB (ms) | FPS TB |", "|---|---|---|"]
        for r in results:
            if r is base or r.get("latency_avg_ms") is None:
                continue
            dl = r["latency_avg_ms"] - base["latency_avg_ms"]
            df = (r.get("fps_avg") or 0) - (base.get("fps_avg") or 0)
            L.append("| %s | %+.2f | %+.1f |" % (r["mode"], dl, df))
    L += ["", "Ghi chu: latency = tu luc doc xong frame den luc xu ly xong (khong gom cho camera "
              "'read' va time.sleep 6 ms cuoi vong lap); FPS gom ca hai. FPS min/P5 tinh theo cua so 1 giay.", ""]
    return "\n".join(L)
