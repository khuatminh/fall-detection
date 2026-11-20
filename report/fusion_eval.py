"""Đánh giá Decision Fusion (đai + camera) trên 100 chuỗi: 70 chuỗi URFD + 30 lần thả đai thật.

Ground truth: fall-01..30 = NGÃ (dương); adl-01..40 và 30 lần thả đai (data/drops/) = KHÔNG NGÃ.

Đai (70 chuỗi URFD): gia tốc kế URFD (fall-XX-acc.csv, đơn vị g, ~30-40 Hz không đều) được
  - nội suy tuyến tính về 50 Hz, đổi sang m/s²;
  - quay về hệ trục SisFall (Y xuống chân): (ax, -ay, -az) — URFD đứng thẳng đo ay ≈ +1 g;
  - đệm 3 s đầu/cuối bằng mẫu đầu/cuối (người đứng yên trước / nằm yên sau), vì detector cần 2 s
    trước đỉnh và 2.5 s sau đỉnh mà nhiều chuỗi URFD kết thúc ngay sau cú ngã;
  - URFD KHÔNG có con quay: điền 0 cho gx, gy, gz. Model AI cần gyro: trên chính SisFall, đặt gyro = 0
    làm recall của model rơi về ~0% (script tự đo lại, xem gyro_ablation_sisfall) -> cấu hình chính cho
    URFD = "no-ai" (ngưỡng + nghiêng + tư thế trước va chạm, giữ nguyên); biến thể AI + gyro = 0 vẫn được báo cáo.
  rồi đưa qua ĐÚNG detector C++ của firmware (tools/ei_host/stream.cpp, ngưỡng trong config.h).
Camera (70 chuỗi URFD): kết quả từng chuỗi của report/vision_eval.py (ảnh gốc) — phải chạy trước.
30 lần thả: đai theo data/drops/trials.csv (belt_triggered, ai_score, peak_g), camera = STANDING
  (người đứng trước camera suốt lúc thả); đối chiếu với quyết định thật trong data/drops/drops.log.

Fusion: server/fusion.FusionEngine(FusionConfig(countdown_s=15, standing_confirm_s=3, no_vision_policy="warn")),
  tin "impact" đến 2.5 s sau đỉnh gia tốc (như firmware); dòng tư thế camera 15 FPS phát lại theo
  timeline thật của chuỗi, hết video thì giữ tư thế cuối (settled_posture).

    python report/vision_eval.py      # trước (tạo per_sequence trong vision_metrics.json)
    python report/fusion_eval.py

Kết quả: docs/results/fusion_metrics.json, docs/results/fusion_metrics.md, docs/figures/cm_fusion.png
"""

from __future__ import annotations

import csv
import json
from datetime import datetime

import numpy as np

from shared import RES_DIR, ROOT, binary_metrics, metrics_table, plot_confusion, write_json
from stream_eval import DEFAULT_MODEL, G, HZ, build, run_firmware_detector
from vision_eval import BASE_URL, URFD, fetch

from common.protocol import LYING, STANDING
from server.fusion import FusionConfig, FusionEngine

DROPS = ROOT / "data" / "drops"
PAD_S = 3.0
IMPACT_DELAY_S = 2.5  # firmware kết luận 125 mẫu (2.5 s) sau đỉnh
CAM_FPS = 15
# Ngưỡng firmware (firmware/fall_belt/config.h)
TRIGGER_G, AI_THR, MIN_TILT, MAX_PRE_TILT = 1.8, 0.5, 30.0, 65.0
FUSION_CFG = dict(countdown_s=15.0, standing_confirm_s=3.0, no_vision_policy="warn")


# ----------------------------------------------------------------------------- đai trên URFD
def load_acc(seq: str) -> np.ndarray:
    """fall-01-acc.csv (t_ms, SV, ax, ay, az [g]) -> (N, 6) 50 Hz hệ SisFall, đã đệm PAD_S mỗi đầu."""
    path = URFD / f"{seq}-acc.csv"
    if not path.exists():
        fetch(f"{BASE_URL}{seq}-acc.csv", path)
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    t, idx = np.unique(raw[:, 0] / 1000, return_index=True)
    raw = raw[idx]
    tt = np.arange(0.0, t[-1], 1 / HZ)  # t = 0 trùng khung video đầu tiên
    acc = np.column_stack([np.interp(tt, t, raw[:, k]) for k in (2, 3, 4)]) * G * [1, -1, -1]
    pad = int(PAD_S * HZ)
    acc = np.vstack([np.repeat(acc[:1], pad, 0), acc, np.repeat(acc[-1:], pad, 0)])
    return np.hstack([acc, np.zeros_like(acc)]).astype(np.float32)


def belt_on_urfd(seqs: list[str], use_ai: bool) -> dict[str, dict]:
    exe = build(DEFAULT_MODEL, "stream")
    events = run_firmware_detector(
        exe, {s: load_acc(s) for s in seqs}, TRIGGER_G, AI_THR, MIN_TILT, MAX_PRE_TILT, use_ai
    )
    out = {}
    for s, evs in events.items():
        falls = [e for e in evs if e["fall"]]
        first = falls[0] if falls else max(evs, key=lambda e: e["peak_g"], default=None)
        out[s] = {
            "fall": bool(falls),
            "peak_g": round(max((e["peak_g"] for e in evs), default=0.0), 3),
            "score": first["ai"] if first else 0.0,
            "n_triggers": len(evs),
            # thời điểm đỉnh theo đồng hồ video (bỏ phần đệm); None nếu không có va chạm nào
            "peak_t": round(first["peak"] / HZ - PAD_S, 3) if first else None,
        }
    return out


def gyro_ablation_sisfall() -> dict | None:
    """Cùng detector, trên SisFall: gyro thật vs gyro = 0 vs no-ai -> % bản ghi ngã / ADL bị báo."""
    cache = ROOT / "build" / "sisfall_50hz.npz"
    if not cache.exists():
        return None  # cần tinyml/stream_eval.py chạy trước (tạo cache SisFall)
    data = dict(np.load(cache))
    zero = {k: np.hstack([v[:, :3], np.zeros_like(v[:, 3:])]).astype(np.float32) for k, v in data.items()}
    exe = build(DEFAULT_MODEL, "stream")
    out = {}
    for name, d, ai in (("ai_gyro", data, True), ("ai_gyro0", zero, True), ("no_ai", data, False)):
        ev = run_firmware_detector(exe, d, TRIGGER_G, AI_THR, MIN_TILT, MAX_PRE_TILT, ai)
        hit = {k: any(e["fall"] for e in es) for k, es in ev.items()}
        out[name] = {
            "fall_recall": float(np.mean([hit[k] for k in hit if k[0] == "F"])),
            "adl_alarm_rate": float(np.mean([hit[k] for k in hit if k[0] == "D"])),
        }
    return out


def ablation_md(a: dict | None) -> str:
    if not a:
        return "(chưa có build/sisfall_50hz.npz — chạy tinyml/stream_eval.py trước)\n"
    names = {"ai_gyro": "Có AI, gyro thật", "ai_gyro0": "Có AI, gyro = 0", "no_ai": "Không AI (no-ai)"}
    rows = "| Đai trên SisFall | Bản ghi ngã được báo | ADL bị báo nhầm |\n|---|---|---|\n"
    for k, n in names.items():
        rows += f"| {n} | {a[k]['fall_recall']:.1%} | {a[k]['adl_alarm_rate']:.1%} |\n"
    return rows + "\nModel Edge Impulse dựa nhiều vào gyro: điền 0 làm model gần như không bao giờ báo ngã.\n"


# ----------------------------------------------------------------------------- fusion
def run_fusion(timeline: list, duration: float, impact: dict | None) -> str:
    """Phát lại 1 chuỗi vào FusionEngine. Trả về SOS / WARN / IGNORED / NONE (đai không báo)."""
    eng = FusionEngine(FusionConfig(**FUSION_CFG))
    t_imp = None if impact is None else max(impact["peak_t"], 0.0) + IMPACT_DELAY_S
    end = duration if t_imp is None else max(duration, t_imp + FUSION_CFG["countdown_s"]) + 1
    k, posture, fired = 0, timeline[0][1], False
    for t in np.arange(0.0, end + 1e-9, 1 / CAM_FPS):
        while k < len(timeline) and timeline[k][0] <= t:  # hết video: giữ tư thế cuối
            posture = timeline[k][1]
            k += 1
        eng.on_belt_status(t)  # đai online suốt chuỗi
        eng.on_posture(t, posture)
        if t_imp is not None and not fired and t >= t_imp:
            eng.on_belt_impact(t, impact["score"], impact["peak_g"])
            fired = True
        for a in eng.tick(t):
            if a.kind == "decision":
                return a.data["result"]
    return "NONE"


# ----------------------------------------------------------------------------- 30 lần thả
def load_drops() -> list[dict]:
    rows = list(csv.DictReader((DROPS / "trials.csv").open(encoding="utf-8")))
    decisions = []  # (thời điểm, kết quả) thật từ log MQTT của server
    seen = set()
    for line in (DROPS / "drops.log").open(encoding="utf-8"):
        ts, topic, payload = line.rstrip("\r\n").split(" ", 2)
        if topic == "fall/server/state":
            d = json.loads(payload)["last_decision"]
            if d and d["t"] not in seen:
                seen.add(d["t"])
                decisions.append((datetime.fromisoformat(ts[:26]).timestamp(), d["result"]))
    out = []
    for r in rows:
        belt = r["belt_triggered"] == "yes"
        t0 = datetime.fromisoformat(r["timestamp"]).timestamp()
        logged = next((res for ts, res in decisions if t0 - 1 <= ts <= t0 + 40), None) if belt else None
        out.append(
            {
                "trial": int(r["trial"]),
                "belt": {"fall": belt, "peak_g": float(r["peak_g"]), "score": float(r["ai_score"]), "peak_t": 2.0},
                "logged_result": logged,
                "csv_result": r["fusion_result"],
            }
        )
    return out


# ----------------------------------------------------------------------------- main
METHODS = {
    "belt": "Belt-Only",
    "vision_strict": "Vision-Only (strict ≥ 50%)",
    "vision_settled": "Vision-Only (settled)",
    "fusion_sos": "Decision Fusion (Strict SOS-only)",
    "fusion_sos_warn": "Proposed Fusion (SOS + WARN)",
}


def evaluate(belt: dict, vision: dict, drops: list[dict]) -> tuple[list[dict], dict]:
    seqs = []
    for s, v in vision.items():
        b = belt[s]
        res = run_fusion(v["timeline"], v["duration_s"], b if b["fall"] else None)
        seqs.append(
            {
                "id": s,
                "source": "urfd",
                "fall": s.startswith("fall"),
                "belt": b,
                "vision": {k: v[k] for k in ("strict_50pct", "lying_ratio", "settled_posture")},
                "fusion_result": res,
            }
        )
    for d in drops:
        b = d["belt"]
        res = run_fusion([[0.0, STANDING]], 0.0, b if b["fall"] else None)
        seqs.append(
            {
                "id": f"drop-{d['trial']:02d}",
                "source": "drops",
                "fall": False,
                "belt": b,
                "vision": {"strict_50pct": False, "lying_ratio": 0.0, "settled_posture": STANDING},
                "fusion_result": res,
                "logged_result": d["logged_result"],
            }
        )
    for q in seqs:
        q["pred"] = {
            "belt": q["belt"]["fall"],
            "vision_strict": q["vision"]["strict_50pct"],
            "vision_settled": q["vision"]["settled_posture"] == LYING,
            "fusion_sos": q["fusion_result"] == "SOS",
            "fusion_sos_warn": q["fusion_result"] in ("SOS", "WARN"),
        }
    metrics = {}
    for subset, keep in (("urfd70", lambda q: q["source"] == "urfd"), ("all100", lambda q: True)):
        sub = [q for q in seqs if keep(q)]
        metrics[subset] = {m: binary_metrics([q["fall"] for q in sub], [q["pred"][m] for q in sub]) for m in METHODS}
    return seqs, metrics


def main() -> None:
    vm = json.loads((RES_DIR / "vision_metrics.json").read_text(encoding="utf-8"))
    vision = vm["summary"]["goc"].get("per_sequence")
    if not vision:
        raise SystemExit("Thiếu per_sequence trong vision_metrics.json — chạy report/vision_eval.py trước.")
    drops = load_drops()
    assert len(vision) == 70 and len(drops) == 30, (len(vision), len(drops))

    results = {}
    for variant, use_ai in (("no_ai", False), ("ai_gyro0", True)):
        belt = belt_on_urfd(sorted(vision), use_ai)
        results[variant] = dict(zip(("sequences", "metrics"), evaluate(belt, vision, drops), strict=True))

    main_seqs, main_m = results["no_ai"]["sequences"], results["no_ai"]["metrics"]
    ablation = gyro_ablation_sisfall()
    # Mô phỏng 30 lần thả phải khớp quyết định thật mà server đã ghi trong drops.log
    mismatch = [
        q["id"]
        for q in main_seqs
        if q["source"] == "drops" and q["belt"]["fall"] and q["logged_result"] != q["fusion_result"]
    ]

    m = main_m["all100"]["fusion_sos_warn"]
    plot_confusion(
        np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]),
        ["Không ngã", "Ngã"],
        "Proposed Fusion (SOS + WARN)",
        "cm_fusion",
        "70 chuỗi URFD + 30 lần thả đai thật",
    )

    def table(variant, subset):
        return metrics_table([(name, results[variant]["metrics"][subset][k]) for k, name in METHODS.items()])

    def errors(variant, key):
        qs = results[variant]["sequences"]
        fn = [q["id"] for q in qs if q["fall"] and not q["pred"][key]]
        fp = [q["id"] for q in qs if not q["fall"] and q["pred"][key]]
        return f"FN ({len(fn)}): {', '.join(fn) or '—'}  \nFP ({len(fp)}): {', '.join(fp) or '—'}\n"

    counts = {r: sum(q["fusion_result"] == r for q in main_seqs) for r in ("SOS", "WARN", "IGNORED", "NONE")}
    md = (
        "# Đánh giá Decision Fusion (tự sinh bởi `report/fusion_eval.py`)\n\n"
        "100 chuỗi: 70 chuỗi URFD (30 ngã + 40 sinh hoạt) + 30 lần thả đai thật trước camera (data/drops/).\n"
        'Lớp dương = **NGÃ**. FusionConfig(countdown_s=15, standing_confirm_s=3, no_vision_policy="warn").\n'
        f"Đai: detector C++ của firmware (≥{TRIGGER_G} g, AI ≥ {AI_THR}, nghiêng ≥ {MIN_TILT:.0f}°, "
        f"trước ≤ {MAX_PRE_TILT:.0f}°); URFD không có gyro -> gx=gy=gz=0.\n"
        "30 lần thả đai dùng kết quả đai THẬT (có AI, có gyro) ghi trong trials.csv ở mọi cấu hình.\n\n"
        "## Cấu hình chính: đai no-ai trên URFD (gyro = 0 nên không dùng model AI)\n\n### 100 chuỗi\n\n"
        + table("no_ai", "all100")
        + "\n### 70 chuỗi URFD\n\n"
        + table("no_ai", "urfd70")
        + f"\nKết quả fusion 100 chuỗi: {counts}.\n\n"
        + "Chuỗi sai của Proposed Fusion:  \n"
        + errors("no_ai", "fusion_sos_warn")
        + "\nChuỗi sai của Belt-Only:  \n"
        + errors("no_ai", "belt")
        + "\n## Vì sao không dùng AI trên URFD: đối chứng gyro = 0 trên SisFall\n\n"
        + ablation_md(ablation)
        + "\n## Kiểm tra độ nhạy: đai có AI, gyro = 0 trên URFD\n\n### 100 chuỗi\n\n"
        + table("ai_gyro0", "all100")
        + "\n### 70 chuỗi URFD\n\n"
        + table("ai_gyro0", "urfd70")
        + "\n## Ghi chú phương pháp\n\n"
        "- Gia tốc URFD: nội suy tuyến tính về 50 Hz, quay về hệ SisFall (ax, −ay, −az), đệm 3 s đầu/cuối "
        "bằng mẫu đầu/cuối; giả định t = 0 của file gia tốc trùng khung video đầu.\n"
        "- *strict ≥ 50%*: camera báo NẰM (sau làm mượt) ở ≥ 50% khung nằm thật; chuỗi không có khung nằm "
        "thật thì tính trên mọi khung. *settled*: tư thế làm mượt ở khung cuối chuỗi là NẰM.\n"
        "- Fusion: tin impact đến 2.5 s sau đỉnh; tư thế camera phát lại 15 FPS theo timeline thật, hết video "
        "giữ tư thế cuối; *Strict SOS-only* chỉ tính SOS, *Proposed* tính SOS hoặc WARN là báo ngã.\n"
        "- 30 lần thả: camera = STANDING; kết quả mô phỏng "
        + ("khớp" if not mismatch else f"KHÔNG khớp ({', '.join(mismatch)})")
        + " với quyết định thật của server trong drops.log.\n"
    )
    (RES_DIR / "fusion_metrics.md").write_text(md, encoding="utf-8")
    write_json(
        "fusion_metrics",
        {
            "config": {
                "fusion": FUSION_CFG,
                "belt": {"trigger_g": TRIGGER_G, "ai": AI_THR, "min_tilt": MIN_TILT, "max_pre_tilt": MAX_PRE_TILT},
                "urfd_acc": {"resample_hz": HZ, "axes": "(ax, -ay, -az)", "pad_s": PAD_S, "gyro": "zeros"},
                "impact_delay_s": IMPACT_DELAY_S,
                "camera_fps": CAM_FPS,
            },
            "primary_variant": "no_ai",
            "gyro_ablation_sisfall": ablation,
            "drops_log_mismatch": mismatch,
            "variants": results,
        },
    )
    print(f"  bảng: {(RES_DIR / 'fusion_metrics.md').relative_to(ROOT)}")
    for k, name in METHODS.items():
        x = main_m["all100"][k]
        print(
            f"  {name:36} Acc {x['accuracy']:.1%}  Prec {x['precision']:.1%}  Rec {x['recall']:.1%}  "
            f"Spec {x['specificity']:.1%}  F1 {x['f1']:.1%}  TP {x['tp']} FP {x['fp']} FN {x['fn']} TN {x['tn']}"
        )
    if mismatch:
        print(f"  CẢNH BÁO: mô phỏng lệch log thật ở {mismatch}")


if __name__ == "__main__":
    main()
