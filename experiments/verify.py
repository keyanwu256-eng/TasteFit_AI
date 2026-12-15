"""Recompute the tables in this repository without model or network access."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKS = ("training", "quantitative", "demo", "qualitative")


def check_space():
    manifest = (ROOT / "docs/space-files.sha256").read_text(encoding="utf-8")
    files = {}
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        files[name] = digest
    if len(files) != 63:
        raise ValueError("배포 파일 목록은 63개여야 합니다.")
    mismatches = []
    for name, digest in files.items():
        path = ROOT / name
        if not path.is_file():
            mismatches.append(name)
            continue
        data = path.read_bytes()
        # A Windows checkout may have converted LF text to CRLF.
        if hashlib.sha256(data).hexdigest() == digest:
            continue
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != digest:
            mismatches.append(name)
    if mismatches:
        raise ValueError("배포 버전과 다른 파일\n" + "\n".join(mismatches))
    print(f"발표 시점 Space의 파일 {len(files)}개 일치", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-space", action="store_true", help="배포 당시의 파일 해시도 확인합니다.")
    args = ap.parse_args()
    if args.check_space:
        check_space()
    for name in CHECKS:
        print(f"\n[{name}]", flush=True)
        subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(HERE / name / "verify.py")],
            cwd=HERE / name,
            check=True,
        )
    print("\n학습 기록, 정량 평가, 시연, 정성 평가 검산 통과")


if __name__ == "__main__":
    main()
