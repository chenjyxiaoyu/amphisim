"""Summarize paired contact runs and retain every native event window."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json

import numpy as np

from amphisim.validation.closed_pairs import resolution
from amphisim.validation.contact_baseline import sha256
from amphisim.results.reader import read_history
from amphisim.validation.contact_closed import WAVE
from amphisim.validation.convergence import impulse
from amphisim.validation.divergence import investigate
from amphisim.validation.model_uncertainty import pair
from amphisim.validation.optimization import provenance
from amphisim.validation.paired_trials import write


def compare_pair(a, b):
    if b["arm"] == "delay":
        am, bm = a["manifest"]["observations"], b["manifest"]["observations"]
        masked = {**bm, "sensor_timing": {**bm["sensor_timing"],
                                         "delay_s": am["sensor_timing"]["delay_s"]}}
        if am != masked:
            return {"valid": False, "reason": "observation differs beyond delay"}
        b = {**b, "manifest": {**b["manifest"], "observations": masked}}
    if a["manifest"].get("rotor_ids") != b["manifest"].get("rotor_ids"):
        return {"valid": False, "reason": "rotor order mismatch"}
    if a.get("initial") != b.get("initial"):
        return {"valid": False, "reason": "initial state mismatch"}
    return pair(*(dict(row, events=row["native"].get("crossings", {}), stability=row.get("stability"))
                  for row in (a, b)))


def native(row):
    path = Path(row["archive"]) / ("history.npz" if "settings" in row else "native.npz")
    if sha256(path) != row["native_sha256"]:
        raise ValueError(f"native history changed: {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def trace(a, b):
    left, right = native(a), native(b)
    if not np.array_equal(left["t"], right["t"]):
        raise ValueError("paired native clocks differ")
    results = {}
    for field, floor in (("T", 1e-4), ("Q", 1e-6), ("torque_body_Nm", 1e-6),
                         ("position_world_m", .005), ("tilt_deg", .5)):
        if field == "tilt_deg":
            def tilt(data):
                return np.rad2deg(np.arccos(np.clip(1 - 2*np.sum(
                    data["quaternion_wxyz"][:, 1:3]**2, axis=1), -1, 1)))
            delta = (tilt(right) - tilt(left))[:, None]
        else:
            delta = right[field] - left[field]
        threshold = np.maximum(floor, .05 * np.abs(left[field])) if field in ("T", "Q") else floor
        crossed = np.abs(delta) > threshold
        results[field] = []
        for channel, mask in enumerate(crossed.T):
            first = np.flatnonzero(mask)
            entry = {"first_s": None, "max_abs_delta": float(np.max(np.abs(delta[:, channel])))}
            if len(first):
                index = int(first[0])
                entry.update(first_s=float(left["t"][index]), sample=index, at_first={
                    key: [side[key][index].tolist() for side in (left, right)]
                    for key in ("rpm", "T", "Q", "torque_body_Nm", "moment_terms_body_Nm")
                    if key in left and key in right
                })
            results[field].append(entry)
    return results


def window(history, j, bounds):
    t = history["t"]
    lo, hi = bounds
    selected = (lo <= t) & (t < hi)
    in_range = t[0] <= lo < hi <= t[-1]
    widths = np.maximum(0., np.minimum(hi, t[1:]) - np.maximum(lo, t[:-1]))
    return {field: {
        "impulse": impulse(t, history[field][:, j], (lo + hi)/2, (hi - lo)/2),
        "impulse_left_hold": float(widths @ history[field][:-1, j]) if in_range else None,
        "peak": float(np.max(np.abs(history[field][selected, j]))) if selected.any() else None,
    } for field in ("T", "Q")}


def windows(row, history, rotor, surface, j, common):
    sequence = row["native"].get("crossings", {})[surface][rotor]
    events = []
    for event in sequence:
        stamp = event["time_s"]
        bounds = (stamp-.1, stamp+.1)
        events.append(dict(**event, bounds=bounds, overlapping=sum(
            abs(other["time_s"] - stamp) < .2 for other in sequence) > 1,
            truncated=bounds[0] < history["t"][0] or bounds[1] > history["t"][-1],
            **window(history, j, bounds)))
    exits = [event["time_s"] for event in events if event["direction"] == "exit"]
    return dict(events=events, common=window(history, j, common),
                final_exit_s=exits[-1] if exits else None,
                final_exit=bool(exits) and bool(np.all(history[f"height_{surface}_m"][
                    history["t"] >= history["t"][-1]-1, j] > 0)),
                reentries=sum(event["direction"] == "entry" and any(
                    exit_s < event["time_s"] for exit_s in exits) for event in events))


def channel_deltas(a, b):
    return {channel: {metric: investigate(a[channel][metric], b[channel][metric], channel, fraction)
                      for metric, fraction in (("impulse", .02), ("peak", .05))}
            for channel in ("T", "Q")}


def refinement(a, b, events, ids, common):
    if any(side["status"] != "complete" for side in (a, b)):
        return dict(status="incomplete")
    label = f'{Path(a["archive"]).name}__{Path(b["archive"]).name}'
    left, right = native(a), native(b)
    position = float(np.linalg.norm(left["position_world_m"][-1] - right["position_world_m"][-1]))
    tilt = a["native"]["peak_tilt_deg"] - b["native"]["peak_tilt_deg"]
    rows = []
    order_a = a.get("rotor_ids", a.get("manifest", {}).get("rotor_ids"))
    order_b = b.get("rotor_ids", b.get("manifest", {}).get("rotor_ids"))
    if order_a != order_b or not order_a:
        return dict(status="incomplete", reason="rotor order mismatch")
    for rotor in order_a if ids is None else ids:
        j = order_a.index(rotor)
        for surface in ("background", "local"):
            first = windows(a, left, rotor, surface, j, common)
            second = windows(b, right, rotor, surface, j, common)
            ea, eb = first["events"], second["events"]
            same_sequence = [e["direction"] for e in ea] == [e["direction"] for e in eb]
            event_deltas = []
            if same_sequence:
                for i, (x, y) in enumerate(zip(ea, eb, strict=True)):
                    close = abs(x["time_s"] - y["time_s"]) <= .002
                    neighbors_agree = all(abs(ea[k]["time_s"] - eb[k]["time_s"]) <= .002
                                          for k in (i-1, i+1) if 0 <= k < len(ea))
                    if close and neighbors_agree:
                        event_deltas.append(dict(index=i, time_delta_s=x["time_s"]-y["time_s"],
                                                 loads=channel_deltas(x, y)))
            paired = {item["index"] for item in event_deltas}
            for name, side in (("coarse", ea), ("fine", eb)):
                for i, event in enumerate(side):
                    events.append(dict(comparison=label, side=name, rotor=rotor, surface=surface,
                                       pairing="matched" if i in paired else "unpaired", **event))
            rows.append(dict(rotor=rotor, surface=surface, coarse=first, fine=second,
                             final_exit_status=("confirmed" if first["final_exit"] and second["final_exit"] else
                                                "absent_both" if not first["final_exit"] and
                                                not second["final_exit"] else "unresolved"),
                             final_exit_time_stable=(abs(first["final_exit_s"] - second["final_exit_s"]) <= .002
                                                     if first["final_exit"] and second["final_exit"] else None),
                             reentries_status="stable" if first["reentries"] == second["reentries"] and
                             len(paired) == len(ea) == len(eb) else "critical",
                             event_impulses_status="unresolved" if len(paired) != len(ea) or len(ea) != len(eb)
                             else "investigate" if any(item is None or not item["stable"]
                                  for delta in event_deltas for channel in delta["loads"].values()
                                  for item in channel.values()) else "stable" if ea else "no_events",
                             common_deltas=channel_deltas(first["common"], second["common"]),
                             mechanism_window_s=(3.820, 3.934) if common[1] == 5.0 else None,
                             mechanism_deltas=channel_deltas(window(left, j, (3.820, 3.934)),
                                                             window(right, j, (3.820, 3.934)))
                             if common[1] == 5.0 else None,
                             matched=event_deltas))
    return dict(status="compared", comparison=label, position_distance_m=position,
                tilt_difference_deg=tilt, position_stable=position <= .005, tilt_stable=abs(tilt) <= .5,
                common_window_s=common, rotors=rows)


def read_trial(path):
    row = json.loads(path.read_text())
    row["archive"] = str(path.parent.resolve())
    return row


def summarize(source, historical, destination, study):
    rows = [read_trial(path) for path in sorted(source.glob("*/trial.json"))]
    index = {(r["scene"], r["arm"], r["dt"], r["scale"], r["seed"]): r for r in rows}
    pairs = []
    for (scene, arm, dt, scale, seed), row in index.items():
        if arm in ("H", "W"):
            continue
        base = index.get((scene, "W", dt, scale, seed))
        if base is None:
            pairs.append(dict(scene=scene, arm=arm, dt=dt, scale=scale, seed=seed, valid=False,
                              reason="missing W arm"))
            continue
        comparison = compare_pair(base, row) if row["status"] == base["status"] == "complete" else {
            "valid": False, "reason": row.get("failure") or "incomplete arm"}
        if comparison["valid"]:
            comparison["native_trace"] = trace(base, row)
            if arm == "unity" or (scene == "hover" and arm == "water"):
                candidate = native(row)
                comparison["exact_negative_control"] = all(
                    np.array_equal(value, candidate[key]) for key, value in native(base).items())
        pairs.append(dict(scene=scene, arm=arm, dt=dt, scale=scale, seed=seed, **comparison))
    t07 = destination / "T07"
    t08 = destination / "T08"
    t09 = destination / "T09"
    for folder in (t07, t08, t09):
        folder.mkdir(parents=True, exist_ok=True)
    status = Counter(row["status"] if row["status"] != "complete" else
                     "task_passed" if row["passed"] else "task_failed" for row in rows)
    write(t07 / "pairs.json", dict(trials=rows, pairs=pairs, status_counts=status,
                                  denominator=dict(planned=len(pairs), valid=sum(p["valid"] for p in pairs))))
    events, comparisons, ranks = [], [], []
    for (scene, arm, dt, scale, seed), row in index.items():
        if scene != WAVE or arm in ("H", "L") or seed != 15 or (dt, scale) == (.001, 1.):
            continue
        coarse_dt = .0005 if dt == .00025 else .001
        base = index.get((scene, arm, coarse_dt, 1., seed))
        if base is None:
            comparisons.append(dict(status="incomplete", reason="missing coarse arm", arm=arm, dt=dt))
            continue
        report = refinement(base, row, events, None, (3.7, 5.0))
        comparisons.append(report)
        if arm != "W":
            control_coarse = index.get((scene, "W", coarse_dt, 1., seed))
            control_fine = index.get((scene, "W", dt, scale, seed))
            quartet = (control_coarse, base, control_fine, row)
            if all(item and item["status"] == "complete" for item in quartet):
                coarse_pair, fine_pair = compare_pair(*quartet[:2]), compare_pair(*quartet[2:])
                if not coarse_pair["valid"] or not fine_pair["valid"]:
                    continue
                metrics = {}
                base_tilt = abs(control_coarse["native"]["peak_tilt_deg"] - control_fine["native"]["peak_tilt_deg"])
                base_position = np.linalg.norm(np.subtract(control_coarse["native"]["position_m"],
                                                           control_fine["native"]["position_m"]))
                for key, stable in (("peak_tilt_deg", report.get("tilt_stable") and base_tilt <= .5),
                                    ("final_height_error_m", report.get("position_stable") and base_position <= .005)):
                    candidate = resolution(*(item["metrics"].get(key) for item in quartet))
                    metrics[key] = candidate if stable else dict(candidate, rank="unresolved", numerical_status="unresolved")
                quartet_native = [native(item) for item in quartet]
                for j, rotor in enumerate(base["manifest"]["rotor_ids"]):
                    for field in ("T", "Q"):
                        values = [window(hist, j, (3.7, 5.0))[field]["impulse"] for hist in quartet_native]
                        trend = resolution(*values)
                        stable = all(check is not None and check["stable"] for check in
                                     (investigate(values[0], values[2], field, .02),
                                      investigate(values[1], values[3], field, .02)))
                        metrics[f"{rotor}.{field}.common"] = trend if stable else dict(
                            trend, rank="unresolved", numerical_status="unresolved")
                ranks.append(dict(arm=arm, dt=dt, scale=scale, metrics=metrics,
                                  task_flip_persists=(base["passed"], row["passed"]) ==
                                  (not control_coarse["passed"], not control_fine["passed"]) and
                                  control_coarse["passed"] == control_fine["passed"]))
    history_rows = []
    for side in ("coarse", "fine"):
        path = historical / side
        report = json.loads((path / "report.json").read_text())
        history_rows.append(dict(status=report["status"], archive=str(path), native=report.get("metrics"),
                                 rotor_ids=report["rotor_ids"], settings=report["settings"], differences=report.get("differences"),
                                 native_sha256=sha256(path / "history.npz")))
    # The historical capture calls its native series history.npz.
    historical_comparison = historical_refinement(history_rows, events)
    write(t08 / "refinement.json", dict(main=comparisons, effect_resolution=ranks, historical_M2=historical_comparison,
                                       historical_inputs=history_rows))
    with (t08 / "events.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ("comparison", "side", "rotor", "surface", "pairing", "direction", "occurrence",
                   "time_s", "overlapping", "truncated")
        measurements = tuple(f"{channel}_{metric}" for channel in ("T", "Q")
                             for metric in ("impulse", "impulse_left_hold", "peak"))
        writer = csv.DictWriter(stream, fieldnames=(*columns, "window_start_s", "window_end_s", *measurements))
        writer.writeheader()
        for event in events:
            lo, hi = event["bounds"]
            writer.writerow(dict({key: event.get(key) for key in columns}, window_start_s=lo, window_end_s=hi,
                                 **{f"{channel}_{metric}": value for channel in ("T", "Q")
                                    for metric, value in event[channel].items()}))
    frozen = json.loads((study / "inputs.json").read_text())
    h = index[WAVE, "H", .001, 1., 15]
    archive = Path.cwd() / frozen["archive"]
    for name in ("config.json", "history.npz"):
        if sha256(archive / name) != frozen["archive_sha256"][name]:
            raise ValueError(f"historical archive changed: {name}")
    baseline = read_history(archive / "history.npz", json.loads((archive / "config.json").read_text()))
    rerun = native(h)
    channels = {key: bool(np.array_equal(baseline[key], rerun[key]))
                for key in ("t", "position_world_m", "quaternion_wxyz", "T", "Q", "duty", "rpm",
                            "control_updated", "wake_frame_step")}
    regression = dict(archive=str(archive), trial=h["archive"], channels=channels,
                      passed=all(channels.values()))
    evidence(study, destination, status, pairs, comparisons, historical_comparison, regression, ranks)


def historical_refinement(rows, events):
    return refinement(*rows, events, ("M2",), (3.7, 4.8))


def evidence(study, destination, status, pairs, comparisons, historical, regression, ranks):
    paths = {
        "T01": ("inputs.json",), "T02": ("T02/samples.npz", "T02/windows.csv"),
        "T03": ("T03/permissions.json",), "T04": ("T04/memory.json", "T04/memory.npz"),
        "T05": ("T05/contact.csv", "T05/corrections.json"), "T06": ("T06/shaft.csv", "T06/energy.json"),
        "T07": ("T07/pairs.json",), "T08": ("T08/events.csv", "T08/refinement.json"),
        "T09": ("T09/report.md",),
    }
    by_surface = {row["surface"]: row for row in historical.get("rotors", [])}
    failures = [row for row in pairs if not row["valid"]]
    rejected = [row for row in failures if row["arm"] != "L" and
                (row["scene"], row["arm"]) != ("hover", "N")]
    flips = [row for row in pairs if row["valid"] and row.get("run_pass_flip")]
    lines = ["# 过水载荷验证与模型选择", "",
             "保留原默认 W。L 在 T04 的纯水升速边界改变响应，本轮适用于归档诊断与规定运动；"
             "N 作为显式研究对照。现有桨表是静态理论 T/Q，瞬态过水误差和驱动实际参数仍需实测。", "",
             f"试次分类为 `{dict(status)}`。有效配对 {sum(row['valid'] for row in pairs)}/{len(pairs)}，"
             f"发现 {len(flips)} 个场景验收翻转。历史 H 独立记录。", "",
             "## 数值与场景判定", "",
             f"历史 H 逐样本回归通过 {sum(regression['channels'].values())}/{len(regression['channels'])} 个通道。", "",
             f"主线比较 {len(comparisons)} 组，末位置超 5 mm 的有 "
             f"{sum(row.get('position_stable') is False for row in comparisons)} 组，"
             f"峰值倾角超 0.5° 的有 {sum(row.get('tilt_stable') is False for row in comparisons)} 组。", ""]
    for surface, row in by_surface.items():
        a, b = row["coarse"], row["fine"]
        lines.append(f"- 历史 M2 {surface} 面最终出水 {a['final_exit']}/{b['final_exit']}，"
                     f"末次出水时刻是否相差 ≤2 ms 为 {row['final_exit_time_stable']}，"
                     f"再浸 {a['reentries']}/{b['reentries']}，事件窗冲量状态 {row['event_impulses_status']}。")
    controls = [row for row in pairs if "exact_negative_control" in row]
    lines.append("")
    lines.append(f"倍率 1 与纯空气水列负对照逐样本完全一致 {sum(row['exact_negative_control'] for row in controls)}"
                 f"/{len(controls)}。")
    lines += ["", "## 模型敏感量与适用范围", ""]
    for row in ranks:
        supported = [key for key, value in row["metrics"].items()
                     if value["rank"] in ("positive", "negative") and "numerical_status" not in value]
        lines.append(f"- {row['arm']} 在 {row['dt']} s、盘点倍率 {row['scale']} 的分辨量为 "
                     f"{'、'.join(supported) or '无'}。同向任务翻转为 {row['task_flip_persists']}。")
    for row in sorted((row for row in pairs if row["valid"] and row["scene"] == WAVE
                       and row["dt"] == .001 and row["scale"] == 1 and row["seed"] == 15),
                      key=lambda row: row["arm"]):
        times = [(entry["first_s"], field, channel + 1)
                 for field, channels in row["native_trace"].items()
                 for channel, entry in enumerate(channels) if entry["first_s"] is not None]
        if times:
            stamp, field, channel = min(times)
            lines.append(f"- {row['arm']} 首个超线样本为 {stamp:g} s，通道 {field}[{channel}]。")
    lines += ["", "N 去除载荷权重滞后，需接受出入水冲量变化。W 保留权重滞后，部分浸水且加速"
              "时仍需检查局部载荷。L 另带有量纲的载荷状态，纯水升速边界尚未通过。", "",
              "## 配对翻转与未覆盖", ""]
    lines += [f"- {row['scene']} / {row['arm']}，物理步 {row['dt']} s，盘点倍率 {row['scale']}，"
              f"种子 {row['seed']}。" for row in flips]
    lines += [f"- {row['scene']} / {row['arm']} 未进入分母，原因 {row['reason']}。" for row in rejected]
    lines += ["", "详见 [闭环](../T07/pairs.json)、[细化](../T08/refinement.json)与"
              "[原始事件窗](../T08/events.csv)。超线或无法建立序列对应的窗口按未分辨处理。", "",
              "按现有观测范围，优先补测升速穿越时同步的轴速、浸没高度、推力和轴扭矩。"
              "隔离驱动假设时，同步记录电压、电流和占空比。"]
    report = destination / "T09/report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = {}
    for ticket, names in paths.items():
        base = study if ticket < "T07" else destination
        items[ticket] = [dict(path=str(base / name),
                              sha256=sha256(base / name) if (base / name).exists() else None,
                              missing=None if (base / name).exists() else "required evidence absent")
                         for name in names]
    previous = {}
    for ticket, name in (("T01", "inputs.json"), ("T02", "T02/audit.json"),
                         ("T03", "T03/permissions.json"), ("T04", "T04/provenance.json"),
                         ("T05", "T05/provenance.json"), ("T06", "T06/provenance.json")):
        path = study / name
        if path.exists():
            data = json.loads(path.read_text())
            previous[ticket] = dict(path=str(path), sha256=sha256(path),
                                    command=data.get("command", data.get("audit_command")))
            if ticket == "T02":
                previous[ticket]["command"] = ("python -B -m amphisim.validation.contact_audit "
                                                "../.scratch/contact-load-validation/inputs.json "
                                                "../.scratch/contact-load-validation/T02")
    write(report.with_name("manifest.json"), dict(provenance=provenance(Path.cwd()), tickets=items,
                                                 previous_provenance=previous,
                                                 historical_regression=regression,
                                                 commands=[
                                                     "python -B -m amphisim.validation.contact_closed runs/contact-study",
                                                     "python -B -m amphisim.validation.contact_closed runs/contact-study --seeds W open_circuit_voltage_V esc_gain joint",
                                                     "python -B -m amphisim.validation.contact_closed runs/contact-study --quarter W N open_circuit_voltage_V esc_gain joint delay",
                                                     "python -B -m amphisim.validation.native runs/optimization-01 runs/contact-study-m2",
                                                     "python -B -m amphisim.validation.contact_evidence runs/contact-study runs/contact-study-m2 ../.scratch/contact-load-validation ../.scratch/contact-load-validation",
                                                 ],
                                                 missing=[item for group in items.values()
                                                          for item in group if item["missing"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "historical", "destination", "study"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.source, args.historical, args.destination, args.study)


if __name__ == "__main__":
    main()
