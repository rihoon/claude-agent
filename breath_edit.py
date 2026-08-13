#!/usr/bin/env python3
"""숨소리 / 여백 편집기.

analyze  오디오(또는 영상)를 훑어서 무음 구간과 숨소리 구간을 컷 리스트(JSON)로 뽑는다.
apply    컷 리스트를 받아 실제로 편집한 파일을 만든다.

분석과 적용을 분리한 이유는, 자동 검출을 그대로 믿고 자르면 반드시 사고가 나기 때문이다.
중간에 JSON을 사람이 보고 고칠 수 있어야 한다.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SR = 16000          # 분석용 샘플레이트
WIN = 0.040         # 분석 윈도우 40ms
HOP = 0.010         # 홉 10ms


def ffmpeg_bin():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg을 찾을 수 없습니다. `pip install imageio-ffmpeg` 하거나 ffmpeg을 설치하세요.")


def probe_duration(path):
    out = subprocess.run(
        [ffmpeg_bin(), "-i", path, "-hide_banner"],
        capture_output=True, text=True,
    ).stderr
    for line in out.splitlines():
        if "Duration:" in line:
            hms = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = hms.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return None


def load_mono(path):
    """ffmpeg으로 16kHz 모노 float32 PCM을 뽑아 numpy 배열로."""
    proc = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", path,
         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.exit(f"오디오 디코딩 실패:\n{proc.stderr.decode(errors='replace')}")
    x = np.frombuffer(proc.stdout, dtype=np.float32)
    if x.size == 0:
        sys.exit("오디오 트랙이 비어 있습니다.")
    return x.astype(np.float64)


def frame_features(x):
    """프레임별 RMS(dB)와 스펙트럼 기울기.

    tilt = 고역(2~7kHz) / 저역(80~800Hz) 에너지비, dB.
    목소리는 성대 진동 때문에 저역이 압도적이라 tilt가 크게 음수다.
    숨소리는 성대를 안 쓰는 광대역 히스라 tilt가 0 근처거나 양수다.
    이 한 축이 "조용한 말"과 "숨"을 가른다. 크기만 봐서는 절대 안 갈린다.
    """
    win = int(WIN * SR)
    hop = int(HOP * SR)
    n = max(1, 1 + (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[np.clip(idx, 0, len(x) - 1)]

    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)

    power = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1 / SR)
    low = power[:, (freqs >= 80) & (freqs <= 800)].sum(axis=1)
    high = power[:, (freqs >= 2000) & (freqs <= 7000)].sum(axis=1)
    tilt = 10 * np.log10((high + 1e-12) / (low + 1e-12))

    return db, tilt


def segments_from_mask(mask, min_len):
    """불리언 마스크에서 True 구간을 (시작프레임, 끝프레임)으로. 짧은 건 버린다."""
    segs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        segs.append((start, len(mask)))
    return segs


def analyze(path, gap_min, breath_max):
    x = load_mono(path)
    db, tilt = frame_features(x)

    # 노이즈 플로어와 발화 레벨을 파일 자체에서 추정한다. 고정 임계값은 소스마다 깨진다.
    floor = np.percentile(db, 10)
    speech_lvl = np.percentile(db, 90)
    span = max(speech_lvl - floor, 6.0)
    gate = floor + span * 0.35

    audible = db > gate
    # 이 파일에서 "유성음다운 tilt"가 뭔지도 파일에서 배운다.
    voiced_tilt = np.median(tilt[db > speech_lvl - 6]) if (db > speech_lvl - 6).any() else -20.0

    # 1단계: 유성음 = 충분히 크고 + 저역이 지배적인 프레임
    voiced = audible & (tilt < voiced_tilt + 8)
    voiced = close_gaps(voiced, int(0.08 / HOP))    # 파열음 앞 폐쇄구간에 속지 않게
    voiced = drop_short(voiced, int(0.10 / HOP))

    # 2단계: 유성음이 아닌 구간을 무음 / 숨 / 무성자음으로 가른다.
    regions = []
    for a, b in segments_from_mask(~voiced, int(0.08 / HOP)):
        t0, t1 = a * HOP, b * HOP
        dur = t1 - t0
        seg_db, seg_tilt = db[a:b], tilt[a:b]
        lift = seg_db.mean() - floor              # 룸톤 대비 얼마나 떠 있나
        below = speech_lvl - seg_db.mean()        # 발화 대비 얼마나 작나

        if a == 0 or b >= len(voiced):
            # 파일 맨 앞뒤 여백은 리드인/아웃이라 컷 대상에서 뺀다.
            kind = "edge"
        elif lift < 4.0:
            # 룸톤 수준 = 진짜 빈 구간
            kind = "gap" if dur >= gap_min else "short"
        elif (dur <= breath_max and below >= 10.0
              and seg_tilt.mean() > voiced_tilt + 10):
            # 들리긴 하는데 작고 광대역 = 숨
            kind = "breath"
        else:
            # ㅅ/ㅍ 같은 무성자음이거나 애매한 구간. 건드리지 않는 게 안전하다.
            kind = "unvoiced"

        regions.append({
            "start": round(t0, 3),
            "end": round(t1, 3),
            "duration": round(dur, 3),
            "kind": kind,
            "level_db": round(float(seg_db.mean()), 1),
            "tilt_db": round(float(seg_tilt.mean()), 1),
        })

    return {
        "source": os.path.abspath(path),
        "duration": round(len(x) / SR, 3),
        "noise_floor_db": round(float(floor), 1),
        "speech_db": round(float(speech_lvl), 1),
        "gate_db": round(float(gate), 1),
        "voiced_tilt_db": round(float(voiced_tilt), 1),
        "regions": regions,
    }


def close_gaps(mask, n):
    out = mask.copy()
    for a, b in segments_from_mask(~mask, 1):
        if b - a <= n and a > 0 and b < len(mask):
            out[a:b] = True
    return out


def drop_short(mask, n):
    out = mask.copy()
    for a, b in segments_from_mask(mask, 1):
        if b - a < n:
            out[a:b] = False
    return out


def build_plan(report, gap_target, breath_mode, pad):
    """컷 리스트 -> (삭제할 구간, 감쇄할 구간)."""
    cuts, ducks = [], []
    for r in report["regions"]:
        if r["kind"] == "gap":
            # 여백은 통째로 지우지 않고 gap_target까지만 줄인다.
            # 전부 붙여버리면 말이 숨 못 쉬고 밀린다.
            keep = gap_target
            excess = r["duration"] - keep
            if excess > 0.02:
                mid = (r["start"] + r["end"]) / 2
                cuts.append((round(mid - excess / 2, 3), round(mid + excess / 2, 3)))
        elif r["kind"] == "breath":
            if breath_mode == "cut":
                cuts.append((max(0.0, r["start"] - pad), r["end"] + pad))
            elif breath_mode == "duck":
                ducks.append((max(0.0, r["start"] - pad), r["end"] + pad))
    return sorted(cuts), sorted(ducks)


def apply_edit(src, report, out, gap_target, breath_mode, pad, duck_db):
    cuts, ducks = build_plan(report, gap_target, breath_mode, pad)
    total = report["duration"]

    keeps = []
    cur = 0.0
    for a, b in cuts:
        a, b = max(a, cur), min(b, total)
        if b - a > 0.01 and a > cur:
            keeps.append((cur, a))
        cur = max(cur, b)
    if cur < total:
        keeps.append((cur, total))
    if not keeps:
        sys.exit("남는 구간이 없습니다. 설정을 완화하세요.")

    has_video = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", src, "-map", "0:v:0",
         "-t", "0.01", "-f", "null", "-"],
        capture_output=True,
    ).returncode == 0

    gain = 10 ** (-abs(duck_db) / 20)
    n = len(keeps)
    parts = []

    # 입력 스트림([0:a])은 여러 번 참조해도 ffmpeg이 알아서 분기하지만,
    # 필터 출력 라벨은 한 번만 소비할 수 있다. 감쇄를 거쳤으면 asplit이 필요하다.
    if ducks:
        cond = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in ducks)
        parts.append(f"[0:a]volume={gain:.4f}:enable='{cond}'[ad]")
        labels = "".join(f"[as{i}]" for i in range(n))
        parts.append(f"[ad]asplit={n}{labels}")
        asrc = [f"[as{i}]" for i in range(n)]
    else:
        asrc = ["[0:a]"] * n

    for i, (a, b) in enumerate(keeps):
        parts.append(f"{asrc[i]}atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS[a{i}x]")
        if has_video:
            parts.append(f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[v{i}x]")

    if has_video:
        chain = "".join(f"[v{i}x][a{i}x]" for i in range(n))
        parts.append(f"{chain}concat=n={n}:v=1:a=1[vout][aout]")
        maps = ["-map", "[vout]", "-map", "[aout]"]
    else:
        chain = "".join(f"[a{i}x]" for i in range(n))
        parts.append(f"{chain}concat=n={n}:v=0:a=1[aout]")
        maps = ["-map", "[aout]"]

    graph = ";".join(parts)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(graph)
        graph_file = f.name

    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-i", src,
           "-filter_complex_script", graph_file, *maps, out]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(graph_file)
    if proc.returncode != 0:
        sys.exit(f"렌더 실패:\n{proc.stderr}")

    removed = sum(b - a for a, b in cuts)
    return {
        "output": os.path.abspath(out),
        "cuts": len(cuts),
        "ducked": len(ducks),
        "removed_sec": round(removed, 2),
        "new_duration": round(total - removed, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="숨소리/여백 자동 편집")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="컷 리스트만 뽑는다")
    a.add_argument("input")
    a.add_argument("-o", "--out", help="JSON 저장 경로")
    a.add_argument("--gap-min", type=float, default=0.5, help="이보다 긴 무음을 여백으로 본다 (초)")
    a.add_argument("--breath-max", type=float, default=0.8, help="숨소리 최대 길이 (초)")

    p = sub.add_parser("apply", help="컷 리스트를 적용해 파일을 만든다")
    p.add_argument("input")
    p.add_argument("-r", "--report", help="analyze가 만든 JSON (없으면 즉석 분석)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--gap-min", type=float, default=0.5)
    p.add_argument("--breath-max", type=float, default=0.8)
    p.add_argument("--gap-target", type=float, default=0.3, help="여백을 이 길이까지만 줄인다 (초)")
    p.add_argument("--breath", choices=["duck", "cut", "keep"], default="duck",
                   help="duck=줄이기(자연스러움), cut=삭제, keep=그대로")
    p.add_argument("--duck-db", type=float, default=18.0, help="duck일 때 감쇄량 (dB)")
    p.add_argument("--pad", type=float, default=0.02, help="구간 앞뒤 여유 (초)")

    args = ap.parse_args()

    if args.cmd == "analyze":
        rep = analyze(args.input, args.gap_min, args.breath_max)
        text = json.dumps(rep, ensure_ascii=False, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
            counts = {}
            for r in rep["regions"]:
                counts[r["kind"]] = counts.get(r["kind"], 0) + 1
            print(f"{args.out} 저장. 구간 {len(rep['regions'])}개 {counts}")
        else:
            print(text)
    else:
        if args.report:
            with open(args.report, encoding="utf-8") as f:
                rep = json.load(f)
        else:
            rep = analyze(args.input, args.gap_min, args.breath_max)
        res = apply_edit(args.input, rep, args.out, args.gap_target,
                         args.breath, args.pad, args.duck_db)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
