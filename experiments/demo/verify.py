"""Cross-check the recorded Space runs, the five judged outputs, and the two videos."""
import csv
import hashlib
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "ce1b707b680fbfbd27b1da95793a65e1c34fcb01"
VIDEOS = {
    "10-spring-rice.mp4": "57d8a3dd0b1b7cf3dd636bd921b82d162fb7480d1a3ff9776906a6e0523b3159",
    "11-rice-hotdog.mp4": "42fffd0c887bf946a9ccf55254c0973022cf664e5bd3d4c22f3459ec06c477cb",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def verify():
    for name, expected in VIDEOS.items():
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name)
    runs = read_csv(HERE / "web.csv")
    sample = [r for r in runs if r["sample"] == "공통 10건"]
    extra = [r for r in runs if r["sample"] == "별도 확인"]
    check(len(runs) == 12 and len(sample) == len({r["recipe_id"] for r in sample}) == 10, "sample")
    check({r["space_revision"] for r in runs} == {REVISION}, "revision")
    check({(r["request"], r["goal"]) for r in sample} == {("조금 덜 짜게 해 줘", "짠맛 -15%")}, "goal")
    check(Counter(r["path"] for r in sample) == {"1차 통과": 8, "2차 통과": 1, "계산기 복구": 1}, "path")
    for r in runs:
        same = r["slider_changes"] == r["natural_changes"]
        check(r["same"] == ("예" if same else "아니오"), r["dish"])
    seconds = [float(r["elapsed_s"]) for r in sample]
    check(statistics.median(seconds) == 2.85 and sum(t <= 3 for t in seconds) == 7, "latency")
    check([float(r["elapsed_s"]) for r in sample if r["path"] == "계산기 복구"] == [10.95], "recovery")
    check(len(extra) == 2 and {r["recipe_id"] for r in extra} == {"mfds-224", "mfds-445"}, "extra")
    rice = next(r for r in extra if r["recipe_id"] == "mfds-224")
    check(rice["path"] == "계산기 직접 실행" and rice["same"] == "예", "rice")
    check((float(rice["slider_salty_pct"]), float(rice["slider_umami_pct"])) == (-17.799, 21.1582), "rice changes")
    hotdog = next(r for r in sample if r["recipe_id"] == "mfds-443")
    check((float(hotdog["slider_salty_pct"]), float(hotdog["natural_salty_pct"])) == (-14.1008, -14.4382), "hotdog")
    changed = {r["dish"]: r for r in sample if r["same"] == "아니오"}
    web = [r for r in read_csv(HERE.parent / "qualitative/adjustments.csv") if r["번호"].startswith("W")]
    check(len(changed) == len(web) == 5 and set(changed) == {r["요리"] for r in web}, "W01-W05")
    for pair in web:
        run = changed[pair["요리"]]
        check(run["request"] == pair["요청"], pair["번호"])
        for field, label in (("slider_changes", "A 변경표"), ("natural_changes", "B 변경표")):
            check(run[field].replace(" ", "") == pair[label].replace(" ", ""), (pair["번호"], label))
    print(f"시연 영상 {len(VIDEOS)}개 · 공통 {len(sample)}건 중 변경표가 다른 {len(web)}쌍 확인")
    print(f"자연어 요청 중앙값 {statistics.median(seconds):.2f}초 · 3초 이내 {sum(t <= 3 for t in seconds)}건")


if __name__ == "__main__":
    verify()
