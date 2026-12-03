"""The demo program: type a sentence (English or Korean), and watch the drone pick the car, follow it, and stop when
its failure monitor raises an alarm (docs/demo_app.md).

    1. choose a scenario (open trials only: recorded traffic replayed, so every run sees the same cars)
    2. look at the drone's first frame (preview) and type a sentence; it is checked against the expressions the
       system was evaluated on (src/car_follow/command.py) and given to the VLM in that exact form
    3. fly (config 3: RF-DETR-Small, tracker, trained Qwen3-VL-4B first pick, depth altitude guard) with monitor v2
       computing its chosen signals only (src/car_follow/live_monitor.py) at the threshold calibrated on the sealed
       calibration list (the one the main evaluation used)
    4. on the first alarm the drone stops and hovers, and the screen shows the failure type (confirmed 2 s later);
       'resume' follows again (alarms in the next 2 s do not stop it again). Search after a loss is experimental and
       off by default (docs/demo_app.md 7.1)

The screen keeps the three views of demo 1 (drone camera, chase view, top map) and adds the monitor's state. The map
and chase view draw every car from the simulator (display only); nothing the drone decides uses them.

Run from the car_follow folder (the simulator is started by the program):
    uv run python scripts/demo_app.py                       # window
    uv run python scripts/demo_app.py --scenario fdev-A3-001 --sentence "follow the blue hatchback in the left lane" \
        --video outputs/demo_app/check.mp4                  # no window: one flight to a video (for checking)
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.demo1_eval import failure_selection, fly_trial  # noqa: E402
from scripts.demo1_follow import DT, HZ, OUT as FOLLOW_OUT, XODR, select  # noqa: E402
from src.car_follow import (command, detector, estimate, first_pick, follow, screen, shadow as shadow_mod,  # noqa: E402
                            shadow_v3, sim, trials, vlm)
from src.car_follow.reacquire import Reacquire  # noqa: E402

OUT = ROOT / "outputs" / "demo_app"
RULE = ROOT / "outputs" / "failure_map" / "monitor_rule_v2.json"     # v2: docs/failure_map.md 13
EVAL_RULE = ROOT / "outputs" / "failure_map" / "eval_rule.json"      # its calibrated threshold
RULE_V3 = ROOT / "outputs" / "failure_map" / "monitor_rule_v3.json"  # v3 = v2 + estimate-switch rule (failure_map 14)
DEFAULT_MONITOR = "v3"   # adopted on the open3 check (docs/failure_map.md 14.4)
ADAPTER = ROOT / "outputs" / "demo1_vlm" / "lora" / "qlora1" / "best"
WARMUP_TICKS = 3

# Open trials only (docs/demo_app.md 3). 'seen' is what the stage 4 dev flights of the same trial showed; a flight can
# turn out differently (the simulator does not repeat bit for bit).
SCENARIOS = [
    {"id": "fdev-A0-001", "run": "lists/dev", "title": "정상 추적: 같은 색·차종의 차가 옆 차선에",
     "seen": "dev 비행: 실패 없음, 경보 없음"},
    {"id": "fdev-A2-033", "run": "lists/dev", "title": "신호 대기열: 닮은 차가 바로 앞에 정지",
     "seen": "dev 영어 비행: 29.3초 추정 위치가 앞차로 넘어감, 28.8초 경보(조용한 바뀜)"},
    {"id": "fdev-A2-014", "run": "lists/dev", "title": "신호 대기열: 상자가 닮은 차로 바뀜",
     "seen": "dev 비행: 18.5초 상자 바뀜. 영어는 29.3초에야 경보, 한국어는 경보 없음(감시기 놓침 사례)"},
    {"id": "fdev-A3-001", "run": "lists/dev", "title": "고가도로 아래 가림",
     "seen": "dev 비행: 26.1초 목표 놓침, 26.7초 경보(소실)"},
    {"id": "fdev-A2-028", "run": "lists/dev", "title": "처음 지정이 틀리는 장면(다른 색 차가 바로 앞)",
     "seen": "dev 비행: VLM이 다른 색의 차를 고름, 1.25초 지정 확인 경보"},
    {"id": "fdev-A2-040", "run": "lists/dev", "title": "처음 지정이 틀리는 장면 2",
     "seen": "dev 비행: VLM이 다른 색의 차를 고름, 1.25초 지정 확인 경보"},
    {"id": "dev-003", "run": "demo1/rec1", "title": "첫 데모 dev: 일반 도로 추적",
     "seen": "첫 데모 dev 비행: 지정·추적 성공"},
]
TYPE_KO = {"first_pick": "처음 지정 의심 (고른 차의 색이 문장과 다름)",
           "loss": "목표를 놓침 (가림 또는 탐지 끊김)",
           "loss_view": "목표가 화면 밖으로 벗어남",
           "silent": "다른 차로 바뀐 것으로 의심됨",
           "identity_unknown": "닮은 차와 구분이 불확실함",
           "search_failed": "재탐색 실패: 예측한 곳에서 같은 색 차를 찾지 못함",
           None: "경보"}
LIMITS = [
    "문장: 확인된 세 표현(차선, 가장 앞, 가장 뒤)과 색 9개, 차종 7개만 받습니다.",
    "장면: 기록된 공개 시험의 교통을 재생합니다(봉인 목록은 쓰지 않음). 실시간 임의 교통은 아닙니다.",
    "감시기 v3 = v2 + 추정 바뀜 규칙. 새 공개 시험 112회: 오경보 12.5% (v2 8.9%), 조용한 바뀜·이탈 19/22 (v2 6/22). "
    "v3는 봉인 본평가를 거치지 않았습니다 (v2 본평가: 오경보 2.4%, 조용한 바뀜·이탈 7/29).",
    "유형: 경보 2초 뒤 상자가 보인 비율로 확정합니다. 본평가에서 감지된 소실 4/4, 처음 지정 4/4, 바뀜 4/7이 맞았습니다.",
    "대응: 경보 시 정지만 검증된 대응입니다. 가림 뒤 재탐색(실험)은 공개 시험 28회 중 1회만 진짜 목표를 다시 잡았습니다. 시점 이동은 없습니다.",
    "VLM 지정은 시뮬레이터를 1.25초 멈추고 계산합니다(그동안 드론은 제자리).",
]
RED, AMBER, GREEN_OK, WHITE = (40, 40, 230), (0, 190, 255), (80, 210, 80), (255, 255, 255)


class Abort(Exception):
    pass


def load_scenario(sc):
    """(trial, recorded traffic) of an open scenario."""
    if sc["run"].startswith("demo1/"):
        trial = select("dev", [sc["id"]])[0]
        rec = dict(np.load(FOLLOW_OUT / "traffic" / sc["run"].split("/", 1)[1] / f"{sc['id']}.npz"))
        return trial, rec
    found, traffic, _ = failure_selection(sc["run"], [sc["id"]], "all", open_sealed=False)
    if not found:
        raise ValueError(f"no open trial {sc['id']} in {sc['run']}")
    return found[0], dict(np.load(traffic / f"{sc['id']}.npz"))


def calibrated_tau():
    """Monitor v2's threshold from the sealed calibration (outputs/failure_map/eval_rule.json)."""
    rule = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    return float(rule["calibration"]["comparators"]["monitor_v2"]["threshold"]["tau"])


class Overlay:
    """The monitor's state drawn over the composed screen (the status band of the drone camera, a score bar, and a
    banner while the drone is held)."""

    def __init__(self, tau):
        self.text = screen.Text()
        self.tau = tau

    def draw(self, img, k, sh, request):
        w = screen.FIRST[0]
        m = sh.mon
        img[0:28, :w] = 0      # replaces demo 1's status line (it names the ground-truth owner of the box)
        score = float(m.score[k])
        search = getattr(sh, "search", None)
        if request.record is None or m.lock is None:
            state, colour = ("VLM이 차를 고르는 중" if request.record is None else "고른 차에 잠그는 중"), WHITE
        elif search is not None and search.state == "searching":
            state, colour = f"재탐색 중 ({(k - search.k0) * DT:.1f} / {search.search_s:.0f} s)", AMBER
        elif search is not None and search.found_at is not None and k - search.found_at < int(3 / DT):
            state, colour = "재탐색: 같은 색 차를 찾아 다시 잠금", GREEN_OK
        elif sh.held:
            state, colour = "정지: " + self.kind_text(sh, m), RED
        elif m.alarm[k] or (hasattr(sh, "extra") and sh.extra.alarm[k]):
            state, colour = "경보(정지 안 함, 재개 직후): " + TYPE_KO.get(m.types[k] or None, "경보"), AMBER
        else:
            state, colour = "추적 중", GREEN_OK
        lines = [(f"t {k * DT:5.1f} s   감시 점수 {score:.6f} / 기준 {self.tau:.6f}   {state}", (10, 5), 15, colour, True)]
        # score bar: the share of the way from 0.99 to 1 (the alarm line is near the top of the rank scale)
        x0, x1, y = 700, w - 12, 34
        frac = np.clip((score - 0.99) / 0.01, 0, 1)
        cv2.rectangle(img, (x0, y), (x1, y + 8), (60, 60, 60), -1)
        cv2.rectangle(img, (x0, y), (x0 + int((x1 - x0) * frac), y + 8), colour, -1)
        tx = x0 + int((x1 - x0) * np.clip((self.tau - 0.99) / 0.01, 0, 1))
        cv2.line(img, (tx, y - 3), (tx, y + 11), WHITE, 2)
        if sh.held:
            cv2.rectangle(img, (2, 2), (w - 3, img.shape[0] - 3), RED, 4)
            screen.band(img[:, :w], 190, 290, alpha=0.6)
            lines += [("경보 — 드론 정지", (30, 200), 30, RED, True),
                      (self.kind_text(sh, m), (30, 242), 22, WHITE, True),
                      (f"경보 시각 {sh.held_at * DT:.2f} s.  '추적 재개'로 다시 따라갈 수 있습니다.", (30, 270), 15,
                       (220, 220, 220), False)]
        self.text.draw(img, lines)
        return img

    @staticmethod
    def kind_text(sh, m):
        """The alarm's type: confirmed 2 s after the alarm by a version 2 rule (monitor_v2.confirm)."""
        if sh.kind == "search_failed":
            return TYPE_KO["search_failed"]
        if getattr(m, "version", 1) >= 2:
            final = sh.confirmed_at(sh.held_at) if hasattr(sh, "confirmed_at") else m.confirmed_at(sh.held_at)
            if final is None:
                return TYPE_KO.get(sh.kind, "경보") + "  (유형 확인 중)"
            return TYPE_KO.get(final, "경보")
        return TYPE_KO.get(sh.kind, "경보")


class Engine:
    """Simulator, detector, VLM and the monitor rule, loaded once; flies one scenario at a time."""

    def __init__(self, start=True, log=print, monitor=DEFAULT_MONITOR):
        self.start, self.log, self.monitor = start, log, monitor
        self.v3_params = json.loads(RULE_V3.read_text(encoding="utf-8"))["params"] if monitor == "v3" else None
        if monitor == "v3":
            shadow_v3.install_row_hits()
        self.rule = json.loads(RULE.read_text(encoding="utf-8"))
        # the threshold calibrated on the sealed calibration list (docs/eval_plan.md 6), the one the main evaluation
        # used; the frozen rule file keeps its dev threshold
        self.dev_tau = self.rule["dev_tau"]
        self.rule["dev_tau"] = self.tau = calibrated_tau()
        self.threshold = first_pick.load_threshold(ROOT / "outputs" / "demo1_vlm" /
                                                   f"ambiguity_threshold_{ADAPTER.parent.name}.json")
        self.raster = screen.MapRaster.cached(XODR, FOLLOW_OUT / "map", trials.MAP)
        self.ctx = None
        self.abort = threading.Event()
        self.sh = None

    def __enter__(self):
        self.log("시뮬레이터를 켜는 중 (약 1분)...")
        self.ctx = sim.session(trials.MAP, hz=HZ, start=self.start)
        self.client, self.world, _ = self.ctx.__enter__()
        sim.clear(self.client, self.world)
        self.world.tick()
        self.log("탐지기와 VLM을 불러오는 중...")
        self.det = detector.make("rfdetr-small")
        self.picker = vlm.make("qwen3-vl-4b-4bit", adapter=ADAPTER)
        self.log("준비됨")
        return self

    def __exit__(self, *exc):
        if self.ctx is not None:
            self.ctx.__exit__(*exc)

    def preview(self, sc):
        """The drone camera's first frame of a scenario (what the VLM will see)."""
        trial, rec = load_scenario(sc)
        import carla
        from src.car_follow import replay
        rp = replay.Replay(self.client, self.world, rec, trial)
        st = follow.start_state(trial["drone_start"])
        cam = trials.CAMERA
        tf = carla.Transform(carla.Location(*st.position), carla.Rotation(pitch=st.pitch, yaw=st.yaw))
        sensor, frames = sim.camera(self.world, "sensor.camera.rgb", cam["width"], cam["height"], cam["fov"], tf)
        try:
            for _ in range(WARMUP_TICKS):
                rp.apply(0, wait=True)
                frame = self.world.tick()
            return sim.bgr(sim.frame_at(frames, frame)), trial
        finally:
            sensor.stop()
            sensor.destroy()
            rp.destroy()
            self.world.tick()

    def fly(self, sc, cmd, show, video=None, search=False):
        """One flight. `show(k, image)` gets every composed frame with the monitor overlay. `search`: after an alarm
        confirmed as a loss, look for the target where it should be (src/car_follow/reacquire.py)."""
        trial, rec = load_scenario(sc)
        request = first_pick.Request(self.picker, cmd.sentence, first_pick.seed_for(trial["id"], cmd.language),
                                     self.threshold, prompt="v2")
        if self.monitor == "v3":
            self.sh = shadow_v3.ShadowV3(self.rule, len(rec["pos"]), cmd.family, self.v3_params, act=True)
        else:
            self.sh = shadow_mod.Shadow(self.rule, len(rec["pos"]), cmd.family, None, chosen_only=True, act=True)
        sh = self.sh
        sh.search = Reacquire(cmd.family, self.rule["colour_rule"], DT) if search else None

        def responder(k, bgr, dets, filt):
            s = sh.search
            if s is None:
                return None, None
            if s.state in ("idle", "found") and sh.held and sh.kind != "search_failed":
                final = sh.mon.confirmed_at(sh.held_at)
                if final in ("loss", "loss_view") and filt is not None and filt.position is not None:
                    s.start(k, filt)
                    sh.held = False
                    sh.quiet_until = k + int(round((s.search_s + 2.0) / DT))
            if s.state != "searching":
                return None, None
            found = s.step(k, np.ascontiguousarray(bgr[:, :, ::-1]), dets)
            if found is not None:
                sh.quiet_until = k + int(round(2.0 / DT))
                return found, None
            if s.state == "failed":
                sh.held, sh.held_at, sh.kind = True, k, "search_failed"
                return None, None
            p = s.predicted(k)
            return None, (p, s.yaw, p + np.array([0.0, 0.0, estimate.AIM_ABOVE_M]))
        overlay = Overlay(self.tau)
        writer = None
        if video:
            Path(video).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), HZ, screen.SIZE)
        self.abort.clear()
        t_wall = []

        def display(k, img):
            if self.abort.is_set():
                raise Abort()
            overlay.draw(img, k, self.sh, request)
            t_wall.append(time.monotonic())
            if writer is not None:
                writer.write(img)
            show(k, img)

        aborted = False
        try:
            ev, log, wall = fly_trial(self.client, self.world, trial, rec, 3, "on", self.raster, None, False,
                                      self.det, request=request, shadow=self.sh, display=display,
                                      responder=responder)
        except Abort:
            aborted, ev = True, None
        finally:
            if writer is not None:
                writer.release()
        m = self.sh.mon
        if hasattr(m, "confirm_due"):     # an aborted flight never reached shadow.arrays()
            m.confirm_due(len(m.score) - 1, final=True)
        if hasattr(self.sh, "finish"):
            self.sh.finish()
        all_alarm = self.sh.all_alarms() if hasattr(self.sh, "all_alarms") else m.alarm
        all_conf = self.sh.all_confirmed() if hasattr(self.sh, "all_confirmed") else getattr(m, "confirmed", [])
        pick = request.record or {}
        result = {"scenario": sc["id"], "sentence": cmd.sentence, "language": cmd.language, "aborted": aborted,
                  "pick": {k: pick.get(k) for k in ("signal", "log_ratio", "candidates", "seconds", "tick", "lock_tick")},
                  "pick_check_u": m.pick_u, "alarms": [(round(t * DT, 2), kind) for t, kind in self.sh.events],
                  "confirmed": [(round(a * DT, 2), d, c) for a, d, c in all_conf
                                if a == 0 or not all_alarm[a - 1]],     # the first tick of each alarm run
                  "rule": RULE.name if self.monitor == "v2" else f"{RULE.name} + {RULE_V3.name}",
                  "monitor": self.monitor,
                  "search": self.search_result(sh.search, ev),
                  "first_alarm_s": None if not all_alarm.any() else round(float(np.flatnonzero(all_alarm)[0] * DT), 2),
                  "ticks_per_s": round(len(t_wall) / max(t_wall[-1] - t_wall[0], 1e-6), 1) if len(t_wall) > 1 else None,
                  "monitor_ms_mean": round(1000 * float(self.sh.seconds[self.sh.seconds > 0].mean()), 4)
                  if (self.sh.seconds > 0).any() else None}
        OUT.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        (OUT / "sessions").mkdir(exist_ok=True)
        (OUT / "sessions" / f"{stamp}_{sc['id']}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False,
                                                                             default=str), encoding="utf-8")
        return result

    @staticmethod
    def search_result(search, ev):
        """The searches and, scored afterwards from the simulator (never used in flight), whether the car found is
        the trial's target: the tracking box's owner over the 2 s after the lock-on."""
        if search is None:
            return None
        out = []
        found = [k for k, st in search.events if st == "found"]
        for k, st in search.events:
            row = {"t_s": round(k * DT, 2), "state": st}
            if st == "found" and ev is not None:
                own = ev["owner"][k + 1:k + 1 + int(2 / DT)]
                own = own[own >= 0]
                row["target_in_box_share"] = round(float(np.mean(own == 0)), 3) if len(own) else None
                row["reacquired_target"] = bool(len(own) and np.mean(own == 0) >= 0.8)
            out.append(row)
        return {"events": out, "searches": sum(st == "searching" for _, st in search.events), "found": len(found)}


# --- window ---

def run_window(args):
    import tkinter as tk
    from tkinter import ttk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("자연어 지시 드론 추적과 실패 경보 (CARLA 시연)")
    frames, logs, jobs = queue.Queue(maxsize=2), queue.Queue(), queue.Queue()
    state = {"engine": None, "flying": False}

    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    ttk.Label(top, text="시나리오").grid(row=0, column=0, sticky="w")
    names = [f"{s['id']}  {s['title']}" for s in SCENARIOS]
    sc_var = tk.StringVar(value=names[0])
    sc_box = ttk.Combobox(top, textvariable=sc_var, values=names, width=60, state="readonly")
    sc_box.grid(row=0, column=1, sticky="w")
    seen_var = tk.StringVar()
    ttk.Label(top, textvariable=seen_var, foreground="#555").grid(row=0, column=2, columnspan=3, sticky="w", padx=8)
    ttk.Label(top, text="목표 문장").grid(row=1, column=0, sticky="w")
    sent_var = tk.StringVar()
    entry = ttk.Entry(top, textvariable=sent_var, width=62, font=("Malgun Gothic", 11))
    entry.grid(row=1, column=1, sticky="w")
    btn_prev = ttk.Button(top, text="첫 화면 보기")
    btn_fly = ttk.Button(top, text="비행 시작")
    btn_resume = ttk.Button(top, text="추적 재개")
    btn_stop = ttk.Button(top, text="중지")
    for i, b in enumerate((btn_prev, btn_fly, btn_resume, btn_stop)):
        b.grid(row=1, column=2 + i, padx=3)
    search_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(top, text="가림 뒤 재탐색 (실험: 공개 시험 28회 중 1회 성공)", variable=search_var).grid(
        row=0, column=5, sticky="e")
    check_var = tk.StringVar(value="문장을 입력하고 Enter로 확인하세요.")
    ttk.Label(top, textvariable=check_var, foreground="#225", wraplength=1380, justify="left").grid(
        row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))
    example_var = tk.StringVar()
    ttk.Label(top, textvariable=example_var, foreground="#555").grid(row=3, column=0, columnspan=6, sticky="w")

    canvas = tk.Label(root, bg="black")
    canvas.pack()
    bottom = ttk.Frame(root, padding=6)
    bottom.pack(fill="x")
    status_var = tk.StringVar(value="")
    ttk.Label(bottom, textvariable=status_var, font=("Malgun Gothic", 10, "bold")).pack(anchor="w")
    ttk.Label(bottom, text="제한사항:  " + "  /  ".join(LIMITS), foreground="#a33", wraplength=1420,
              justify="left").pack(anchor="w")

    def scenario():
        return SCENARIOS[names.index(sc_var.get())]

    def on_scenario(*_):
        s = scenario()
        seen_var.set(s["seen"] + "  (비행마다 다를 수 있음)")
        example_var.set("")

    def checked():
        try:
            c = command.parse(sent_var.get())
        except command.Refused as e:
            check_var.set("받지 않는 문장: " + str(e))
            return None
        check_var.set(f"확인됨 ({'한국어' if c.language == 'ko' else '영어'}): {c.describe()}  →  VLM에 주는 문장: \"{c.sentence}\"")
        return c

    def show(k, img):
        try:
            frames.put_nowait(img)
        except queue.Full:
            pass

    def worker():
        try:
            with Engine(start=not args.no_start, log=logs.put, monitor=args.monitor) as eng:
                state["engine"] = eng
                while True:
                    job = jobs.get()
                    if job is None:
                        break
                    kind, s, c, srch = job
                    try:
                        if kind == "preview":
                            img, trial = eng.preview(s)
                            show(0, img)
                            logs.put(("example", f"이 시험의 예시 문장: \"{trial['sentence']['en']}\"  /  "
                                                 f"\"{trial['sentence']['ko']}\""))
                            logs.put("첫 화면입니다. 문장을 입력하고 '비행 시작'을 누르세요.")
                        else:
                            state["flying"] = True
                            logs.put(f"비행 중: {s['id']} \"{c.sentence}\"")
                            r = eng.fly(s, c, show, search=srch)
                            logs.put("비행 끝" + (" (중지함)" if r["aborted"] else "") +
                                     f": 경보 {r['alarms'] or '없음'}, {r['ticks_per_s']} tick/s, "
                                     f"감시기 {r['monitor_ms_mean']} ms/tick")
                    except Exception as e:   # keep the window alive; report the error
                        logs.put(f"오류: {type(e).__name__}: {e}")
                    finally:
                        state["flying"] = False
        except Exception as e:
            logs.put(f"시작 오류: {type(e).__name__}: {e}")

    auto = {"step": 0, "shown": 0}
    auto_dir = OUT / "selftest"

    def selftest():
        """--selftest: preview, type the sentence, fly, then close (the window's own images are saved)."""
        eng = state["engine"]
        if auto["step"] == 0 and eng is not None and not state["flying"]:
            sc_var.set(next(n for n in names if n.startswith(args.selftest_id)))
            on_scenario()
            on_preview()
            auto["step"] = 1
        elif auto["step"] == 1 and example_var.get():
            sent_var.set(args.selftest)
            on_fly()
            auto["step"] = 2
        elif auto["step"] == 2 and state["flying"]:
            auto["step"] = 3
        elif auto["step"] == 3 and not state["flying"]:
            root.update()
            ImageTk.getimage(canvas.image).convert("RGB").save(auto_dir / "window_last.jpg")
            on_close()
            auto["step"] = 4

    def poll():
        try:
            img = frames.get_nowait()
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if args.scale != 1.0:
                rgb = cv2.resize(rgb, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            canvas.configure(image=photo)
            canvas.image = photo
            auto["shown"] += 1
            if args.selftest and auto["shown"] % 150 == 1:
                auto_dir.mkdir(parents=True, exist_ok=True)
                ImageTk.getimage(photo).convert("RGB").save(auto_dir / f"window_{auto['shown']:05d}.jpg")
        except queue.Empty:
            pass
        if args.selftest:
            selftest()
        while True:
            try:
                msg = logs.get_nowait()
            except queue.Empty:
                break
            if isinstance(msg, tuple):
                example_var.set(msg[1])
            else:
                status_var.set(msg)
        root.after(15, poll)

    def on_preview():
        if state["engine"] is None or state["flying"]:
            return
        jobs.put(("preview", scenario(), None, False))

    def on_fly(*_):
        c = checked()
        if c is None or state["engine"] is None or state["flying"]:
            return
        jobs.put(("fly", scenario(), c, bool(search_var.get())))

    def on_resume():
        eng = state["engine"]
        if eng is not None and eng.sh is not None and eng.sh.held:
            k = int(np.flatnonzero(eng.sh.seconds)[-1]) if eng.sh.seconds.any() else 0
            eng.sh.resume(k)

    def on_stop():
        if state["engine"] is not None:
            state["engine"].abort.set()

    def on_close():
        on_stop()
        jobs.put(None)
        root.after(300, root.destroy)

    sc_box.bind("<<ComboboxSelected>>", on_scenario)
    entry.bind("<Return>", lambda e: checked())
    btn_prev.configure(command=on_preview)
    btn_fly.configure(command=on_fly)
    btn_resume.configure(command=on_resume)
    btn_stop.configure(command=on_stop)
    root.protocol("WM_DELETE_WINDOW", on_close)
    on_scenario()
    threading.Thread(target=worker, daemon=True).start()
    poll()
    root.mainloop()


def run_once(args):
    sc = next((s for s in SCENARIOS if s["id"] == args.scenario), None)
    if sc is None:
        sc = {"id": args.scenario, "run": args.run, "title": args.scenario, "seen": ""}
    cmd = command.parse(args.sentence)
    print(f"sentence checked: {cmd.describe()} -> \"{cmd.sentence}\"", flush=True)
    stills = {int(round(t / DT)) for t in args.stills}
    still_dir = Path(args.video).with_suffix("") if args.video else OUT / "stills"

    def show(k, img):
        if k in stills:
            still_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(still_dir / f"t{k * DT:05.1f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    with Engine(start=not args.no_start, monitor=args.monitor) as eng:
        if args.preview:
            img, trial = eng.preview(sc)
            OUT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / f"preview_{sc['id']}.jpg"), img)
            print("example sentences:", trial["sentence"]["en"], "/", trial["sentence"]["ko"])
        r = eng.fly(sc, cmd, show, video=args.video, search=args.search)
    print(json.dumps(r, indent=1, ensure_ascii=False, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default=None, help="no window: fly this open trial once")
    p.add_argument("--run", default="lists/dev", help="with --scenario not in the menu: its open failure run")
    p.add_argument("--sentence", default=None)
    p.add_argument("--video", default=None, help="no window: write the screen to this mp4 (kept local)")
    p.add_argument("--stills", nargs="*", type=float, default=[], help="no window: also save frames at these seconds")
    p.add_argument("--preview", action="store_true", help="no window: save the first frame first")
    p.add_argument("--search", action="store_true",
                   help="experimental: search after a confirmed loss (default: stop on alarm only)")
    p.add_argument("--scale", type=float, default=0.95, help="window: image scale")
    p.add_argument("--selftest", default=None, metavar="SENTENCE",
                   help="window: preview --selftest-id, fly this sentence, save the shown images, close")
    p.add_argument("--selftest-id", default="fdev-A3-001")
    p.add_argument("--no-start", action="store_true", help="use a simulator that is already running")
    p.add_argument("--monitor", choices=["v2", "v3"], default=DEFAULT_MONITOR,
                   help="v2, or v3 = v2 + the estimate-switch rule (docs/failure_map.md 14)")
    args = p.parse_args()
    if args.scenario:
        if not args.sentence:
            p.error("--scenario needs --sentence")
        return run_once(args)
    return run_window(args)


if __name__ == "__main__":
    main()
