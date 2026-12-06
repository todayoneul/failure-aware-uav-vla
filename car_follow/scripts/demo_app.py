"""The demo program: type a sentence (English or Korean), and watch the drone pick the car, follow it, and stop when
its failure monitor raises an alarm (docs/demo_app.md).

    1. choose a scenario (open trials only: recorded traffic replayed, so every run sees the same cars)
    2. look at the drone's first frame (preview) and type a sentence; it is checked against the expressions the
       system was evaluated on (src/car_follow/command.py) and given to the VLM in that exact form
    3. fly (config 3: RF-DETR-Small, tracker, trained Qwen3-VL-4B first pick, depth altitude guard) with monitor v3:
       v2 computing its chosen signals only (src/car_follow/live_monitor.py) at the threshold calibrated on the sealed
       calibration list (the one the main evaluation used), plus the estimate-switch rule (src/car_follow/shadow_v3.py,
       docs/failure_map.md 14); --monitor v2 drops the extra rule
    4. on the first alarm the drone stops and hovers, and the screen shows the failure type (confirmed 2 s later);
       'resume' follows again (alarms in the next 2 s do not stop it again). After a first-pick alarm the drone picks
       again among the cars of the sentence's colour (src/car_follow/redesignate.py, adopted on its check,
       docs/demo_app.md 8). Search after a loss is experimental and off by default (docs/demo_app.md 7.1)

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
from src.car_follow import (command, detector, estimate, first_pick, follow, pick_view, recovery, screen,  # noqa: E402
                            shadow as shadow_mod, shadow_v3, sim, trials, vlm)
from src.car_follow.reacquire import Reacquire  # noqa: E402
from src.car_follow.redesignate import Redesignate  # noqa: E402

OUT = ROOT / "outputs" / "demo_app"
RULE = ROOT / "outputs" / "failure_map" / "monitor_rule_v2.json"     # v2: docs/failure_map.md 13
EVAL_RULE = ROOT / "outputs" / "failure_map" / "eval_rule.json"      # its calibrated threshold
RULE_V3 = ROOT / "outputs" / "failure_map" / "monitor_rule_v3.json"  # v3 = v2 + estimate-switch rule (failure_map 14)
DEFAULT_MONITOR = "v3"   # adopted on the open3 check (docs/failure_map.md 14.4)
RULE_RD = ROOT / "outputs" / "failure_map" / "redesignate_rule.json"   # re-designation (docs/demo_app.md 8)
ADAPTER = ROOT / "outputs" / "demo1_vlm" / "lora" / "qlora1" / "best"
WARMUP_TICKS = 3

# Open trials only (docs/demo_app.md 3). 'seen' is what the stage 4 dev flights of the same trial showed, with v2 and v3
# at the calibrated threshold replayed on their records; a flight can turn out differently (the simulator does not
# repeat bit for bit).
SCENARIOS = [
    {"id": "fdev-A0-001", "run": "lists/dev", "title": "정상 추적: 같은 색·차종의 차가 옆 차선에",
     "seen": "dev 비행: 실패 없음, 경보 없음 (v2, v3 모두)"},
    {"id": "fdev-A2-033", "run": "lists/dev", "title": "신호 대기열: 닮은 차가 바로 앞에 정지",
     "seen": "dev 영어 비행: 29.3초 추정 위치가 앞차로 넘어감, 28.8초 경보(바뀜 의심). 12-02 시연 비행: v2는 놓치고 v3가 29.4초 경보"},
    {"id": "fdev-A2-014", "run": "lists/dev", "title": "신호 대기열: 상자가 닮은 차로 바뀜",
     "seen": "dev 비행: 18.5초 상자 바뀜. v2는 영어 29.5초에야 경보, 한국어는 놓침. v3는 두 언어 모두 18.2초 경보"},
    {"id": "fdev-A3-001", "run": "lists/dev", "title": "고가도로 아래 가림",
     "seen": "dev 비행: 26.1초 목표 놓침, 27.0초 경보(소실)"},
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
           "redesignate_failed": "재지정 실패: 문장의 색과 맞는 차를 찾지 못함",
           "switch_failed": "ID switch 복구 실패: 안전 정지 유지",
           None: "경보"}
LIMITS = [
    "문장: 확인된 세 표현(차선, 가장 앞, 가장 뒤)과 색 9개, 차종 7개만 받습니다.",
    "장면: 기록된 공개 시험의 교통을 재생합니다(봉인 목록은 쓰지 않음). 실시간 임의 교통은 아닙니다.",
    "{monitor}",
    "유형: 경보 2초 뒤 상자가 보인 비율로 확정합니다. 본평가에서 감지된 소실 4/4, 처음 지정 4/4, 바뀜 4/7이 맞았습니다.",
    "대응: 경보 시 유형별로 대응합니다. (1) 처음 지정 의심: 색 필터 VLM 재지정(공개 확인 8/12 복구), "
    "(2) 가림·고가도로 소실: 도로 경로·3D 높이·외형 기반 재탐색 v2(미학습 공개 확인 open5_a3 16/20 복구, 기존 1/28), "
    "(3) ID switch 의심: 시선 기반 3D 재정렬·시점 확장 복구 및 쌍둥이 정체 불확실 안전 정지(open5_a2 10/14 복구, 2/14 안전 정지).",
    "VLM 지정은 시뮬레이터를 1.25초 멈추고 계산합니다(그동안 드론은 제자리).",
]
LIMITS_MONITOR = {
    "v3": "감시기 v3 = v2 + 추정 바뀜 규칙. 새 공개 시험 112회: 오경보 12.5% (v2 8.9%), 조용한 바뀜·이탈 19/22 (v2 6/22). "
          "v3는 봉인 본평가를 거치지 않았습니다 (v2 본평가: 오경보 2.4%, 조용한 바뀜·이탈 7/29).",
    "v2": "감시기 v2 (보정 문턱). 봉인 본평가: 오경보 2.4%, 조용한 바뀜·이탈 7/29. 새 공개 시험 112회: 오경보 8.9%, "
          "조용한 바뀜·이탈 6/22 (v3는 19/22).",
}


def limits(monitor):
    return [LIMITS_MONITOR[monitor] if x == "{monitor}" else x for x in LIMITS]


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


def redesignate_default():
    """On by default only if its check on new open trials adopted it (scripts/demo_redesignate_check.py)."""
    if not RULE_RD.exists():
        return False
    return json.loads(RULE_RD.read_text(encoding="utf-8")).get("adoption", {}).get("decision") == "adopted"


def calibrated_tau():
    """Monitor v2's threshold from the sealed calibration (outputs/failure_map/eval_rule.json)."""
    rule = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    return float(rule["calibration"]["comparators"]["monitor_v2"]["threshold"]["tau"])


TYPE_SHORT = {"first_pick": "고른 차의 색이 문장과 다름", "loss": "목표를 놓침", "loss_view": "목표가 화면 밖으로 나감",
              "silent": "다른 차로 바뀐 것 같음", "identity_unknown": "닮은 차와 구분이 불확실함",
              "search_failed": "재탐색 실패", "redesignate_failed": "색이 맞는 차가 없음",
              "switch_failed": "ID switch 복구 실패", None: "경보"}


class Overlay:
    """The monitor's state drawn over the composed screen: one short status line with a risk bar (the monitor score
    against its threshold), and a two-line banner while the drone is held. The last state is kept in `status` for the
    window's side panel."""

    def __init__(self, tau):
        self.text = screen.Text()
        self.tau = tau
        self.status = {"state": "대기", "colour": WHITE, "kind": None, "alarm_s": None, "t": 0.0}

    def draw(self, img, k, sh, request):
        w = screen.FIRST[0]
        m = sh.mon
        img[0:30, :w] = 0      # replaces demo 1's status line (it names the ground-truth owner of the box)
        score = float(m.score[k])
        search = getattr(sh, "search", None)
        swrec = getattr(sh, "switch_rec", None)
        rd_phase = rd_state(sh, k)
        sw_last = (swrec.events[-1] if (swrec is not None and swrec.events) else None)
        sw_age = (k - sw_last.lock_tick) if (sw_last is not None and sw_last.outcome == "relocked"
                                             and sw_last.lock_tick is not None) else None
        kind = None
        if request.record is None or m.lock is None:
            state, colour = ("VLM 선택 중" if request.record is None else "락온 중"), WHITE
        elif swrec is not None and swrec.state == "widening":
            state, colour = "ID switch 복구: 시점 확장 재식별 중", AMBER
        elif sw_age is not None and 0 <= sw_age < int(0.8 / DT):
            state, colour = "ID switch 감지 → 시선 3D 재정렬", AMBER
        elif sw_age is not None and int(0.8 / DT) <= sw_age < int(3.0 / DT):
            state, colour = "ID switch 복구: 목표 재정렬 완료", GREEN_OK
        elif search is not None and search.state == "searching":
            state, colour = f"도로 경로 재탐색 중 {(k - search.k0) * DT:.1f} s", AMBER
        elif search is not None and search.found_at is not None and k - search.found_at < int(3 / DT):
            state, colour = "재탐색: 목표 재획득", GREEN_OK
        elif rd_phase == "picking":
            kind = self.kind_text(sh, m, short=True)
            state, colour = f"재지정: 색이 맞는 {sh.redesignate.attempt.compatible}대 중 다시 고름", AMBER
        elif rd_phase == "relocked":
            state, colour = "재지정: 목표 재지정 완료", GREEN_OK
        elif sh.held:
            kind = self.kind_text(sh, m, short=True)
            state, colour = "정지", RED
        elif m.alarm[k] or (hasattr(sh, "extra") and sh.extra.alarm[k]):
            state, colour = "경보 (재개 직후, 정지 안 함)", AMBER
        else:
            state, colour = "추적 중", GREEN_OK
        lines = [(f"{k * DT:5.1f} s", (10, 6), 15, (200, 200, 200), True),
                 (state, (90, 5), 16, colour, True)]
        # risk bar: coloured by the monitor score itself (red >= threshold, amber >= 70%, green below)
        x0, x1, y = w - 250, w - 14, 11
        lines.append(("위험도", (x0 - 52, 6), 14, (200, 200, 200), True))
        frac = np.clip((score - 0.99) / 0.01, 0, 1)
        bar_col = RED if score >= self.tau else (AMBER if frac >= 0.7 else GREEN_OK)
        cv2.rectangle(img, (x0, y), (x1, y + 9), (60, 60, 60), -1)
        cv2.rectangle(img, (x0, y), (x0 + int((x1 - x0) * frac), y + 9), bar_col, -1)
        tx = x0 + int((x1 - x0) * np.clip((self.tau - 0.99) / 0.01, 0, 1))
        cv2.line(img, (tx, y - 4), (tx, y + 13), WHITE, 2)
        alarm_s = None
        if rd_phase == "picking" and sh.held:
            alarm_s = sh.held_at * DT
            cv2.rectangle(img, (2, 2), (w - 3, img.shape[0] - 3), AMBER, 4)
            screen.band(img[:, :w], 200, 278, alpha=0.6)
            lines += [(f"재지정 중 · {kind or '고른 차의 색이 문장과 다름'}", (30, 208), 26, AMBER, True),
                      (f"경보 {alarm_s:.1f} s · 색이 맞는 후보 {sh.redesignate.attempt.compatible}대 중 다시 선택",
                       (32, 248), 16, (225, 225, 225), False)]
        elif sw_age is not None and 0 <= sw_age < int(0.8 / DT):
            alarm_s = sw_last.tick * DT
            cv2.rectangle(img, (2, 2), (w - 3, img.shape[0] - 3), AMBER, 4)
            screen.band(img[:, :w], 200, 278, alpha=0.55)
            lines += [("ID switch 감지 → 3D 위치 재정렬", (30, 208), 26, AMBER, True),
                      (f"경보 {alarm_s:.1f} s · 상자 시선과 도로 평면 교점으로 트랙 재초기화",
                       (32, 248), 16, (225, 225, 225), False)]
        elif sh.held:
            alarm_s = sh.held_at * DT
            kind = kind or self.kind_text(sh, m, short=True) or "경보"
            cv2.rectangle(img, (2, 2), (w - 3, img.shape[0] - 3), RED, 4)
            screen.band(img[:, :w], 200, 278, alpha=0.6)
            extra = hasattr(sh, "extra") and sh.extra.alarm[sh.held_at] and not m.alarm[sh.held_at]
            pending = self.kind_text(sh, m).endswith("(유형 확인 중)")
            lines += [(f"정지 · {kind}", (30, 208), 28, RED, True),
                      (f"경보 {alarm_s:.1f} s" + (" · 유형 확인 중" if pending else ""),
                       (32, 248), 16, (225, 225, 225), False)]
        self.status = {"state": state, "colour": colour, "kind": kind, "alarm_s": alarm_s, "t": k * DT}
        self.text.draw(img, lines)
        return img

    @staticmethod
    def kind_text(sh, m, short=False):
        """The alarm's type: confirmed 2 s after the alarm by a version 2 rule (monitor_v2.confirm)."""
        names = TYPE_SHORT if short else TYPE_KO
        if sh.kind in ("search_failed", "redesignate_failed", "identity_unknown", "switch_failed"):
            return names[sh.kind]
        if getattr(m, "version", 1) >= 2:
            final = sh.confirmed_at(sh.held_at) if hasattr(sh, "confirmed_at") else m.confirmed_at(sh.held_at)
            if final is None:
                return names.get(sh.kind, "경보") + ("" if short else "  (유형 확인 중)")
            return names.get(final, "경보")
        return names.get(sh.kind, "경보")


def rd_state(sh, k):
    """The re-designation's phase for the screen: 'picking' (locked on, the drone still holds), 'relocked' (the 3 s
    after it follows again), or None."""
    rd = getattr(sh, "redesignate", None)
    if rd is None or rd.state != "locked":
        return None
    a = rd.attempt
    if k < a.release_tick:
        return "picking"
    return "relocked" if k - a.release_tick < int(3 / DT) else None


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
        self.wmap = None
        if XODR.exists():
            try:
                import carla
                self.wmap = carla.Map("Town05_Opt", XODR.read_text(encoding="utf-8"))
            except Exception:
                self.wmap = None
        self.ctx = None
        self.abort = threading.Event()
        self.sh = None
        self.overlay = None
        pick_view.PickView.compact = True     # one short line per step in the demo program (display only)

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

    def fly(self, sc, cmd, show, video=None, search=False, redesignate=False, stop_after_pick=False,
            switch_recover=False, search_v2=True):
        """One flight. `show(k, image)` gets every composed frame with the monitor overlay (None: no screen at all,
        for batch checks). `search`: after an alarm confirmed as a loss, look for the target where it should be
        (src/car_follow/reacquire.py). `redesignate`: after a first-pick alarm, pick again among the cars of a
        compatible colour (src/car_follow/redesignate.py). `stop_after_pick` (batch checks of the re-designation):
        end the flight just after the lock-on when no first-pick alarm held the drone."""
        trial, rec = load_scenario(sc)
        request = first_pick.Request(self.picker, cmd.sentence, first_pick.seed_for(trial["id"], cmd.language),
                                     self.threshold, prompt="v2")
        if self.monitor == "v3":
            self.sh = recovery.RecoveryShadow(self.rule, len(rec["pos"]), cmd.family, self.v3_params, act=True)
        else:
            self.sh = shadow_mod.Shadow(self.rule, len(rec["pos"]), cmd.family, None, chosen_only=True, act=True)
        sh = self.sh
        use_coord = (self.monitor == "v3" and not stop_after_pick and (switch_recover or (search and search_v2)))
        coord = None
        if use_coord:
            coord = recovery.RecoveryCoordinator(
                sh, cmd.family, self.rule["colour_rule"], DT, wmap=self.wmap, vlm_model=self.picker,
                sentence=cmd.sentence, seed=first_pick.seed_for(trial["id"], cmd.language),
                threshold=self.threshold, enable_redesignate=redesignate,
                enable_reacquire=search, enable_switch_recover=switch_recover)
            sh.search = coord.reacquire
            sh.redesignate = rd = coord.redesignate
            sh.switch_rec = coord.switch_rec
        else:
            sh.search = Reacquire(cmd.family, self.rule["colour_rule"], DT) if search else None
            rd = sh.redesignate = (Redesignate(self.picker, cmd.sentence, first_pick.seed_for(trial["id"], cmd.language),
                                               self.threshold, cmd.family, self.rule["colour_rule"], DT)
                                   if redesignate else None)
            sh.switch_rec = None

        def redesignate_step(k, bgr, dets):
            found = None
            if rd.state == "idle" and sh.held and sh.kind == "first_pick":
                found = rd.start(k, np.ascontiguousarray(bgr[:, :, ::-1]), bgr, dets)
            elif rd.state == "handoff":
                found = rd.step(k, dets)
            if rd.state == "failed" and sh.held and sh.kind == "first_pick":
                sh.kind = "redesignate_failed"
            if found is not None:
                sh.quiet_until = rd.attempt.release_tick + int(round(2.0 / DT))
                if hasattr(sh, "relock"):
                    sh.relock(k)
                return found
            if rd.state == "locked" and sh.held and sh.kind == "first_pick" and k >= rd.attempt.release_tick:
                sh.held = False
            return None

        def responder(k, bgr, dets, filt):
            if coord is not None:
                return coord(k, bgr, dets, filt)
            if stop_after_pick and (rd is None or rd.state == "idle") and request.record is not None:
                lock = request.record.get("lock_tick")
                if lock is not None and k > lock + 1 and not (sh.held and sh.kind == "first_pick"):
                    raise Abort()
            if stop_after_pick and rd is not None and rd.state == "failed":
                raise Abort()     # nothing more to score: the drone stays held
            if rd is not None:
                found = redesignate_step(k, bgr, dets)
                if found is not None:
                    return found, None
            s = sh.search
            if s is None:
                return None, None
            if s.state in ("idle", "found") and sh.held and sh.kind != "search_failed":
                final = (sh.confirmed_at if hasattr(sh, "confirmed_at") else sh.mon.confirmed_at)(sh.held_at)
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
        overlay = self.overlay = Overlay(self.tau)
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
            if show is not None:
                show(k, img)

        aborted = False
        screen_on = show is not None or video is not None
        try:
            ev, log, wall = fly_trial(self.client, self.world, trial, rec, 3, "on", self.raster if screen_on else None,
                                      None, False, self.det, request=request, shadow=self.sh,
                                      display=display if screen_on else None, responder=responder)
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
                  "first_pick_right": pick.get("right"),
                  "redesignate": self.redesignate_result(rd, ev),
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
    def redesignate_result(rd, ev):
        """The re-designation and, scored afterwards from the simulator (never used in flight), whether the car locked
        on is the trial's target: the box's owner over the 2 s after the lock-on (>= 80%: the target), and the share of
        the rest of the flight with the box on the target (ticks with a box)."""
        if rd is None or rd.attempt is None:
            return None
        out = rd.record()
        a = rd.attempt
        if a.lock_tick is not None and ev is not None:
            own = ev["owner"][a.lock_tick + 1:a.lock_tick + 1 + int(2 / DT)]
            own = own[own >= 0]
            out["target_in_box_share"] = round(float(np.mean(own == 0)), 3) if len(own) else None
            out["reacquired_target"] = bool(len(own) and np.mean(own == 0) >= 0.8)
            rest = ev["owner"][a.lock_tick + 1:]
            rest = rest[rest >= 0]
            out["rest_target_share"] = round(float(np.mean(rest == 0)), 3) if len(rest) else None
        return out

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
    root.title("자연어 지시 드론 추적 · 실패 감지")
    frames, logs, jobs = queue.Queue(maxsize=2), queue.Queue(), queue.Queue()
    state = {"engine": None, "flying": False}

    BG, PANEL, INK, SUB, ACCENT = "#f3f3f1", "#ffffff", "#1d1d1b", "#6b6b68", "#2a78d6"
    UI = ("Malgun Gothic", 10)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=INK, font=UI, fieldbackground=PANEL)
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=INK)
    style.configure("Panel.TLabel", background=PANEL, foreground=INK)
    style.configure("Sub.TLabel", background=BG, foreground=SUB)
    style.configure("PanelSub.TLabel", background=PANEL, foreground=SUB, font=("Malgun Gothic", 9))
    style.configure("Head.TLabel", background=PANEL, foreground=SUB, font=("Malgun Gothic", 9, "bold"))
    style.configure("TButton", background="#e4e4e1", foreground=INK, borderwidth=0, padding=(12, 5))
    style.map("TButton", background=[("active", "#d6d6d2")])
    style.configure("Go.TButton", background=ACCENT, foreground="white")
    style.map("Go.TButton", background=[("active", "#3d8be6")])
    style.configure("Panel.TCheckbutton", background=PANEL, foreground=INK)
    style.map("Panel.TCheckbutton", background=[("active", PANEL)])
    style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=INK, arrowcolor=INK)
    root.option_add("*TCombobox*Listbox.background", PANEL)
    root.option_add("*TCombobox*Listbox.foreground", INK)
    style.configure("TEntry", fieldbackground=PANEL, foreground=INK, insertcolor=INK)

    top = ttk.Frame(root, padding=(10, 8, 10, 4))
    top.pack(fill="x")
    names = [f"{s['id']}  {s['title']}" for s in SCENARIOS]
    sc_var = tk.StringVar(value=names[0])
    ttk.Label(top, text="장면", style="Sub.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
    sc_box = ttk.Combobox(top, textvariable=sc_var, values=names, width=44, state="readonly")
    sc_box.grid(row=0, column=1, sticky="w")
    ttk.Label(top, text="목표 문장", style="Sub.TLabel").grid(row=0, column=2, sticky="w", padx=(14, 6))
    sent_var = tk.StringVar()
    entry = ttk.Entry(top, textvariable=sent_var, width=46, font=("Malgun Gothic", 12))
    entry.grid(row=0, column=3, sticky="we", ipady=3)
    btn_prev = ttk.Button(top, text="첫 화면")
    btn_fly = ttk.Button(top, text="비행 시작", style="Go.TButton")
    btn_resume = ttk.Button(top, text="추적 재개")
    btn_stop = ttk.Button(top, text="중지")
    for i, b in enumerate((btn_prev, btn_fly, btn_resume, btn_stop)):
        b.grid(row=0, column=4 + i, padx=(8 if i == 0 else 3, 0))
    check_var = tk.StringVar(value="문장을 입력하고 Enter로 확인하세요.")
    check_lbl = ttk.Label(top, textvariable=check_var, style="Sub.TLabel")
    check_lbl.grid(row=1, column=3, columnspan=5, sticky="w", pady=(4, 0))
    example_var = tk.StringVar()
    example_lbl = ttk.Label(top, textvariable=example_var, style="Sub.TLabel", cursor="hand2")
    example_lbl.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

    body = ttk.Frame(root, padding=(10, 4, 10, 8))
    body.pack(fill="both", expand=True)
    # the composed screen is shown stacked (drone camera over [chase view | map]): a squarer, larger window
    cam_w, cam_h = screen.FIRST
    fit = min(1.25, (root.winfo_screenheight() - 190) / (cam_h + cam_h // 2)) * args.scale
    view_w, view_h = int(cam_w * fit), int((cam_h + cam_h // 2) * fit)
    from PIL import ImageDraw, ImageFont
    note = Image.new("RGB", (view_w, view_h), (32, 33, 36))
    draw = ImageDraw.Draw(note)
    for i, (t, size, col) in enumerate((("시뮬레이터를 켜는 중입니다 (약 1분)", 26, (235, 235, 232)),
                                        ("준비되면 고른 장면의 드론 첫 화면이 여기에 나옵니다.", 18, (170, 172, 175)),
                                        ("화면 속 차를 보고 목표 문장을 입력하세요. 위의 예시를 눌러 넣을 수도 있습니다.", 18,
                                         (170, 172, 175)))):
        f = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if i == 0 else "C:/Windows/Fonts/malgun.ttf", size)
        w_t = draw.textbbox((0, 0), t, font=f)[2]
        draw.text(((view_w - w_t) / 2, view_h / 2 - 50 + i * 40), t, font=f, fill=col)
    blank = ImageTk.PhotoImage(note)
    canvas = tk.Label(body, image=blank, bg="black", bd=0)
    canvas.image = blank
    canvas.pack(side="left", anchor="n")
    side = ttk.Frame(body, style="Panel.TFrame", padding=12, width=300)
    side.pack(side="left", fill="y", padx=(10, 0))
    side.pack_propagate(False)

    def head(text):
        ttk.Label(side, text=text, style="Head.TLabel").pack(anchor="w", pady=(10, 2))

    head("상태")
    badge = tk.Label(side, text="대기", font=("Malgun Gothic", 16, "bold"), bg="#8a8c8f", fg="white",
                     padx=10, pady=6, anchor="w")
    badge.pack(fill="x")
    kind_var = tk.StringVar(value="")
    ttk.Label(side, textvariable=kind_var, style="Panel.TLabel", wraplength=270,
              font=("Malgun Gothic", 11, "bold")).pack(anchor="w", pady=(6, 0))
    time_var = tk.StringVar(value="")
    ttk.Label(side, textvariable=time_var, style="PanelSub.TLabel").pack(anchor="w")
    head("경보 기록")
    alarms = tk.Listbox(side, height=5, bg="#f6f6f4", fg=INK, bd=0, highlightthickness=0, font=UI,
                        selectbackground="#f6f6f4", selectforeground=INK, activestyle="none")
    alarms.pack(fill="x")
    head("이 장면")
    seen_var = tk.StringVar()
    ttk.Label(side, textvariable=seen_var, style="PanelSub.TLabel", wraplength=270, justify="left").pack(anchor="w")
    head("대응")
    rd_var = tk.BooleanVar(value=redesignate_default() if args.redesignate is None else args.redesignate == "on")
    ttk.Checkbutton(side, text="처음 지정 의심 시 재지정", variable=rd_var, style="Panel.TCheckbutton").pack(anchor="w")
    search_var = tk.BooleanVar(value=not args.no_search)
    ttk.Checkbutton(side, text="가림·고가도로 뒤 재탐색 (v2)", variable=search_var, style="Panel.TCheckbutton").pack(anchor="w")
    sw_var = tk.BooleanVar(value=not args.no_switch_recover)
    ttk.Checkbutton(side, text="ID switch 자동 복구", variable=sw_var, style="Panel.TCheckbutton").pack(anchor="w")
    limits_text = "제한사항:  " + "  /  ".join(limits(args.monitor))

    def show_limits():
        from tkinter import messagebox
        messagebox.showinfo("제한사항", "\n\n".join(limits(args.monitor)), parent=root)

    ttk.Button(side, text="제한사항 보기", command=show_limits).pack(anchor="w", pady=(14, 0))
    status_var = tk.StringVar(value="")
    ttk.Label(side, textvariable=status_var, style="PanelSub.TLabel", wraplength=270, justify="left").pack(
        side="bottom", anchor="w")

    def hexcol(bgr):
        return "#%02x%02x%02x" % (int(bgr[2] * 0.8), int(bgr[1] * 0.8), int(bgr[0] * 0.8))

    seen_alarms = set()

    def update_panel():
        eng = state["engine"]
        ov = getattr(eng, "overlay", None) if eng is not None else None
        if ov is None or not state["flying"]:
            return
        st = ov.status
        badge.configure(text=st["state"], bg=hexcol(st["colour"]))
        kind_var.set(st["kind"] or "")
        time_var.set(f"비행 {st['t']:.1f} s" + (f"  ·  경보 {st['alarm_s']:.1f} s" if st["alarm_s"] is not None else ""))
        if st["alarm_s"] is not None and st["alarm_s"] not in seen_alarms:
            seen_alarms.add(st["alarm_s"])
            alarms.insert("end", f"{st['alarm_s']:5.1f} s   {st['kind'] or '경보'}")

    def reset_panel():
        seen_alarms.clear()
        alarms.delete(0, "end")
        badge.configure(text="비행 준비", bg="#8a8c8f")
        kind_var.set("")
        time_var.set("")

    def scenario():
        return SCENARIOS[names.index(sc_var.get())]

    def on_scenario(*_):
        s = scenario()
        seen_var.set(s["seen"] + " (비행마다 다를 수 있음)")
        example_var.set("")
        if state["engine"] is not None and not args.selftest:
            on_preview()      # the drone's first view of the chosen scene, so the sentence can be written from it

    def checked():
        try:
            c = command.parse(sent_var.get())
        except command.Refused as e:
            check_var.set("받지 않는 문장: " + str(e))
            check_lbl.configure(foreground="#c0392b")
            return None
        check_var.set(f"확인됨 ({'한국어' if c.language == 'ko' else '영어'}) · {c.describe()}  →  \"{c.sentence}\"")
        check_lbl.configure(foreground="#1f8a3a")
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
                    kind, s, c, srch, redo, swr = job
                    try:
                        if kind == "preview":
                            img, trial = eng.preview(s)
                            show(0, img)
                            logs.put(("example", f"예시 (눌러서 넣기): {trial['sentence']['ko']}"))
                            state["example"] = trial["sentence"]["ko"]
                            logs.put("드론의 첫 화면입니다. 따라갈 차를 문장으로 입력하고 '비행 시작'을 누르세요.")
                        else:
                            state["flying"] = True
                            logs.put(f"비행 중: {s['id']} \"{c.sentence}\"")
                            r = eng.fly(s, c, show, search=srch, redesignate=redo, switch_recover=swr)
                            logs.put("비행 끝" + (" (중지함)" if r["aborted"] else "") +
                                     f" · 경보 {len(r['alarms'])}회 · {r['ticks_per_s']} tick/s · "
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
            if checked() is None:      # refused: keep the message, save and close
                auto["step"] = 3
                return
            on_fly()
            auto["step"] = 2
        elif auto["step"] == 2 and state["flying"]:
            auto["step"] = 3
        elif auto["step"] == 3 and not state["flying"]:
            auto["step"] = 3.5     # one more round of messages before saving
        elif auto["step"] == 3.5:
            root.update()
            auto_dir.mkdir(parents=True, exist_ok=True)
            if getattr(canvas, "image", None) is not None:
                ImageTk.getimage(canvas.image).convert("RGB").save(auto_dir / "window_last.jpg")
            texts = {"title": root.title(), "scenario": sc_var.get(), "seen": seen_var.get(),
                     "sentence": sent_var.get(), "check": check_var.get(), "example": example_var.get(),
                     "status": status_var.get(), "limits": limits_text}
            (auto_dir / "window_texts.json").write_text(json.dumps(texts, indent=1, ensure_ascii=False),
                                                        encoding="utf-8")
            on_close()
            auto["step"] = 4

    def poll():
        try:
            img = frames.get_nowait()
            cam = cv2.resize(img[:, :cam_w], (cam_w, cam_h)) if img.shape[1] >= cam_w else cv2.resize(img, (cam_w, cam_h))
            side_w = img.shape[1] - cam_w
            if side_w > 0:     # the flight's composed screen: [chase view | map] under the camera
                lower = np.hstack([img[:cam_h // 2, cam_w:], img[cam_h // 2:cam_h // 2 * 2, cam_w:]])
                lower = cv2.resize(lower, (cam_w, cam_h // 2))
            else:              # the first view of a scene: the camera only
                lower = np.full((cam_h // 2, cam_w, 3), 36, np.uint8)
            rgb = cv2.cvtColor(np.vstack([cam, lower]), cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (view_w, view_h), interpolation=cv2.INTER_AREA if fit < 1 else cv2.INTER_LINEAR)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            canvas.configure(image=photo)
            canvas.image = photo
            auto["shown"] += 1
            if args.selftest and auto["shown"] % 150 == 1:
                auto_dir.mkdir(parents=True, exist_ok=True)
                ImageTk.getimage(photo).convert("RGB").save(auto_dir / f"window_{auto['shown']:05d}.jpg")
        except queue.Empty:
            pass
        while True:
            try:
                msg = logs.get_nowait()
            except queue.Empty:
                break
            if isinstance(msg, tuple):
                example_var.set(msg[1])
            else:
                status_var.set(msg)
        update_panel()
        if state["engine"] is not None and not state.get("previewed") and not args.selftest:
            state["previewed"] = True
            on_preview()      # show the first scene as soon as the simulator is ready
        if args.selftest:      # after the messages, so the saved texts carry the flight's last status
            selftest()
        root.after(15, poll)

    def on_preview():
        if state["engine"] is None or state["flying"]:
            return
        jobs.put(("preview", scenario(), None, False, False, False))

    def on_fly(*_):
        c = checked()
        if c is None or state["engine"] is None or state["flying"]:
            return
        reset_panel()
        jobs.put(("fly", scenario(), c, bool(search_var.get()), bool(rd_var.get()), bool(sw_var.get())))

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
    example_lbl.bind("<Button-1>", lambda e: (sent_var.set(state.get("example", "")), checked()) if state.get("example")
                     else None)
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
        redo = redesignate_default() if args.redesignate is None else args.redesignate == "on"
        r = eng.fly(sc, cmd, show, video=args.video, search=(args.search or not args.no_search),
                    redesignate=redo, switch_recover=not args.no_switch_recover)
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
                   help="enable road-guided occlusion reacquisition v2 (on by default)")
    p.add_argument("--no-search", action="store_true",
                   help="disable occlusion reacquisition (stop only on loss)")
    p.add_argument("--no-switch-recover", action="store_true",
                   help="disable silent-switch recovery (stop only on silent alarm)")
    p.add_argument("--scale", type=float, default=1.0, help="window: extra image scale (the view fits the screen)")
    p.add_argument("--selftest", default=None, metavar="SENTENCE",
                   help="window: preview --selftest-id, fly this sentence, save the shown images, close")
    p.add_argument("--selftest-id", default="fdev-A3-001")
    p.add_argument("--no-start", action="store_true", help="use a simulator that is already running")
    p.add_argument("--redesignate", choices=["on", "off"], default=None,
                   help="after a first-pick alarm, pick again among the cars of the sentence's colour (default: on "
                        "only if its check adopted it, outputs/failure_map/redesignate_rule.json)")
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
