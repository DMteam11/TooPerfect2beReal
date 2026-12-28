"""合併三個模型的 perturbations.csv，並檢查列鍵與數值是否一致。

用法：
  python -m tools.merge_perturbations --inputs results/pilot_occlusion_cnndetection \
      results/pilot_occlusion_syntheticsight results/pilot_occlusion_univfd \
      --out results/pilot_occlusion_merged
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from experiments.occlusion.run import FIELDS


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} 欄位與契約不符：{reader.fieldnames}")
        return list(reader)


def merge(input_dirs: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for d in input_dirs:
        path = d / "perturbations.csv"
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}")
        rows.extend(_read(path))
    return rows


def check(rows: list[dict], *, expected_samples: int | None = None,
          expected_failed: int | None = None) -> list[str]:
    """回傳問題清單；空清單代表通過。"""
    problems: list[str] = []

    keys = Counter((r["sample_id"], r["model"], r["perturbation_id"], r["threshold_id"]) for r in rows)
    dup = [k for k, v in keys.items() if v > 1]
    if dup:
        problems.append(f"列鍵重複 {len(dup)} 組，例如 {dup[0]}")

    for r in rows:
        if r["score_modified"] == "":
            continue
        expected = float(r["score_modified"]) - float(r["score_original"])
        if abs(float(r["delta_score"]) - expected) > 1e-9:
            problems.append(f"delta_score 不一致：{r['sample_id']} {r['perturbation_id']}")
            break

    models = {r["model"] for r in rows}
    per_model = {m: {r["sample_id"] for r in rows if r["model"] == m} for m in models}
    sets = list(per_model.values())
    if sets and any(s != sets[0] for s in sets):
        problems.append("各模型的 sample_id 集合不一致")
    if expected_samples is not None:
        for m, s in per_model.items():
            if len(s) != expected_samples:
                problems.append(f"{m} 的圖數為 {len(s)}，預期 {expected_samples}")

    if expected_failed is not None:
        failed = {r["sample_id"] for r in rows if r["roi_failed"] == "1"}
        if len(failed) != expected_failed:
            problems.append(f"ROI 失敗圖數為 {len(failed)}，預期 {expected_failed}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合併並檢查遮擋實驗的 perturbations.csv")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--expected-failed", type=int)
    args = parser.parse_args(argv)

    rows = merge(args.inputs)
    problems = check(rows, expected_samples=args.expected_samples, expected_failed=args.expected_failed)
    if problems:
        print("檢查未通過：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "perturbations.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"已合併 {len(rows)} 列，檢查通過：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
