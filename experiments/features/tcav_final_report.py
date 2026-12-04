"""Validate and document the fixed-LR 18-CAV pilot."""
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from experiments.features.tcav_activations import digest, read_rows
from experiments.features.tcav_compare import write_csv

OUTPUT = Path("results/tcav_fixed_lr18")
FIGURES = Path("docs/figures/tcav/fixed_lr18")
DOC = Path("docs/TCAV_FIXED_LR18.md")


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text())
    assert len(summary["runs"]) == 18
    assert summary["l2"] == .1 and summary["epochs"] == 800
    assert summary["layer_dimensions"] == {"layer1": 256, "layer2": 512, "layer3": 1024}
    assert summary["activation_inputs_sha256"] == digest(OUTPUT / "extraction_inputs.json")
    assert summary["bootstrap_samples_sha256"] == digest(OUTPUT / "bootstrap_samples.json")
    rows = read_rows(OUTPUT / "split.csv")
    assert rows == read_rows(Path("results/tcav_pilot_comparison/split.csv"))
    groups = defaultdict(set)
    for row in rows:
        groups[row["group"]].add(row["split"])
        if row["split"] == "heldout":
            assert all(row[f"train_{d}"] == "False" for d in ("real", "fake", "mixed"))
        sample_id = row["sample_id"]
        with np.load(OUTPUT / "activations" / f"{sample_id}.npz") as new:
            with np.load(Path("results/tcav_pilot_comparison/activations") / f"{sample_id}.npz") as old:
                if row["eligible"] == "False":
                    assert str(new["failure"]) == str(old["failure"])
                    continue
                for variant in ("original", "bilateral_light", "bilateral_medium", "bilateral_strong",
                                "frequency_light", "frequency_medium", "frequency_strong"):
                    np.testing.assert_array_equal(new[f"layer3_{variant}"], old[f"layer3_{variant}"])
    assert all(len(splits) == 1 for splits in groups.values())
    resamples = json.loads((OUTPUT / "bootstrap_samples.json").read_text())
    for domain, draws in resamples.items():
        training_ids = {r["sample_id"] for r in rows if r[f"train_{domain}"] == "True"}
        assert len(draws) == 30
        assert all(set(draw) <= training_ids for draw in draws)
    assert len(read_rows(OUTPUT / "heldout_projections.csv")) == 18 * 2 * summary["heldout_counts"]["all"]
    assert len(read_rows(OUTPUT / "loss.csv")) == 18 * 81
    cav_index, table = [], []
    for name, stats in summary["runs"].items():
        layer, domain, method = name.split("/")
        model_path = OUTPUT / f"{name.replace('/', '_')}_cav.npz"
        with np.load(model_path) as model:
            assert model["cav"].shape == (summary["layer_dimensions"][layer],)
            assert model["bootstrap_cavs"].shape == (30, summary["layer_dimensions"][layer])
            assert np.isclose(np.linalg.norm(model["cav"]), 1, rtol=1e-6)
            np.testing.assert_allclose(model["bootstrap_cavs"] @ model["cav"],
                                       stats["bootstrap_cosines"], atol=2e-6)
        alternate = "frequency" if method == "bilateral" else "bilateral"
        same = stats["projections"][method]["all"]
        cross = stats["projections"][alternate]["all"]
        loss = stats["final_losses"]
        cosine = stats["bootstrap_cosines"]
        table.append({
            "layer": layer, "domain": domain, "method": method,
            "train_bce": loss["train_bce"], "heldout_bce": loss["heldout_bce"],
            "heldout_accuracy": stats["heldout_accuracy"]["all"],
            "monotonic_same": same["monotonic_count"], "monotonic_cross": cross["monotonic_count"],
            "heldout_n": same["pairs"], "cosine_median": stats["bootstrap_median"],
            "cosine_min": min(cosine), "cosine_max": max(cosine),
        })
        cav_index.append({
            "name": name, "cav_file": str(model_path), "cav_sha256": digest(model_path),
            "coordinate": "unit LR normal in raw spatial-mean channel activation coordinates",
            "positive_direction": "original to strong skin smoothing",
            "primary_candidate": name == "layer3/mixed/frequency",
        })
    write_csv(OUTPUT / "comparison.csv", table)
    freeze = {
        "l2": .1, "epochs": 800, "optimizer": "Adam", "learning_rate": .01,
        "summary_sha256": digest(OUTPUT / "summary.json"),
        "split_sha256": digest(OUTPUT / "split.csv"),
        "activation_inputs_sha256": digest(OUTPUT / "extraction_inputs.json"),
        "formal_manifest_expected_sha256": "24fedac17b7744076c4380f28be67a635c8475d9986c7ca504db0db3451f3443",
        "formal_manifest_expected_rows": 2302,
        "cavs": cav_index,
    }
    gradient_path = OUTPUT / "gradient_check.json"
    gradient_checks = json.loads(gradient_path.read_text())
    assert len(gradient_checks) == 6 and all(check["passed"] for check in gradient_checks)
    freeze["gradient_check_sha256"] = digest(gradient_path)
    (OUTPUT / "cav_index.json").write_text(json.dumps(freeze, indent=2) + "\n")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for image_name in ("layer1_loss.png", "layer2_loss.png", "layer3_loss.png",
                       "bootstrap_cosines.png", "projection_checks.png"):
        with Image.open(OUTPUT / image_name) as image:
            image.verify()
        shutil.copyfile(OUTPUT / image_name, FIGURES / image_name)

    lines = [
        "# 固定 LR 的 18 組皮膚平滑 CAV", "",
        "本輪固定 L2＝0.1、Adam 學習率 0.01、800 epoch，完整比較 layer1–3、"
        "雙邊濾波／頻帶衰減，以及真圖／假圖／平衡混合概念集。"
        "所有訓練及跨方法投影均使用本輪 CAV 和同一份影像抽取參數紀錄。", "",
        "## 資料與重抽樣", "",
        f"- pilot 輸入 {summary['pilot_input']} 張，合格 {summary['eligible']} 張，"
        f"共用留出 {summary['heldout_counts']['all']} 張"
        f"（{summary['heldout_counts']['real']} 真、{summary['heldout_counts']['fake']} 假）。",
        "- 真圖、假圖、平衡混合各用 149、300、288 組訓練配對。混合組真、假各 144，"
        "FFHQ／Wiki 各 72，StyleGAN／text2img／inpainting 各 48。",
        "- 人物、DFF 三元組及 pHash 近重複群組都放在同一切分，與前輪切分完全一致。",
        "- 每組 30 次群組 bootstrap，三層及兩種濾波共用同一訓練來源的重抽樣 ID 清單。"
        "每次的標準化只使用抽中的訓練圖。",
        "- activation 取區塊 ReLU 後輸出，空間平均為 256、512、1,024 維。"
        "逐特徵平均與標準差由訓練原圖／高度配對估計，標準差下限 0.0001。"
        "LR 權重轉回原 activation 座標並正規化後保存。",
        "- 只讀 pilot 圖，沿用 d331632 稽核的 198 筆排除決策。"
        "模型、影像與參數雜湊見 extraction_inputs.json。", "",
        "## 磨皮版本", "",
        "沿用預覽參數。輕、中、高混合權重為 0.35、0.65、1.0，"
        "遮罩內做 6 像素羽化，逐張檢查遮罩外像素完全一致。", "",
        "| 方法 | 輕度／中度 | 高度 |", "|---|---|---|",
        "| 雙邊 | diameter 13、sigmaColor 0.045、sigmaSpace 3 | diameter 17、sigmaColor 0.09、sigmaSpace 5 |",
        "| 頻帶 | Gaussian σ 0.5 與 2.5 像素差 | Gaussian σ 0.5 與 3.5 像素差 |", "",
        "三層重新抽取，layer3 與前輪相同影像版本逐值一致。高度同時更改了濾波參數，"
        "完整順序衡量這三組實際設定的效果。", "",
        "## 比較結果", "",
        "BCE／準確率比較原圖與高度配對。完整順序要求原圖 < 輕度 < 中度 < 高度。"
        "跨方法使用同一條本輪 CAV 投影本輪另一種磨皮，cosine 比較重抽樣與完整訓練 CAV。", "",
        "| 層 | 訓練集 | 濾波 | BCE 訓練／留出 | 留出準確率 | 同方法順序 | 跨方法順序 | cosine 中位數（範圍） |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"real": "真圖", "fake": "假圖", "mixed": "混合",
              "bilateral": "雙邊", "frequency": "頻帶"}
    for item in table:
        lines.append(
            f"| {item['layer']} | {labels[item['domain']]} | {labels[item['method']]} | "
            f"{item['train_bce']:.3f}／{item['heldout_bce']:.3f} | {item['heldout_accuracy']:.1%} | "
            f"{item['monotonic_same']}/{item['heldout_n']} | {item['monotonic_cross']}/{item['heldout_n']} | "
            f"{item['cosine_median']:.3f}（{item['cosine_min']:.3f}–{item['cosine_max']:.3f}） |")
    lines += [
        "", "[Layer1 loss](figures/tcav/fixed_lr18/layer1_loss.png) · "
        "[Layer2 loss](figures/tcav/fixed_lr18/layer2_loss.png) · "
        "[Layer3 loss](figures/tcav/fixed_lr18/layer3_loss.png) · "
        "[Bootstrap cosine](figures/tcav/fixed_lr18/bootstrap_cosines.png) · "
        "[投影檢查](figures/tcav/fixed_lr18/projection_checks.png)", "",
        "layer1 的 cosine 中位數約 0.926–0.969，同方法及跨方法投影全部為 109/109，"
        "分類準確率約 74–78%。layer2 的 cosine 中位數約 0.905–0.913，"
        "混合頻帶的留出 BCE 0.298、準確率 89.9%、跨方法順序 108/109。"
        "layer3 混合頻帶的 BCE 0.245、準確率 90.8%，cosine 中位數 0.735，"
        "最小 0.235，顯示分類表現與方向穩定性有不同趨勢。", "",
        "混合頻帶的 bootstrap 彼此 cosine 中位數在 layer1、layer2、layer3"
        "分別為 0.920、0.845、0.575。完整兩兩與跨濾波 cosine 記在 summary.json。", "",
        "## 進入 TCAV 的設定與限制", "",
        "主候選沿用 layer3／混合／頻帶，其餘 17 組用於檢查層、概念集及濾波的影響。"
        "本輪所有 LR 設定相同，資料曾用於 pilot 開發，正式 TCAV 在獨立 2,302 張清單評估。"
        "cav_index.json 保存 18 條 CAV 與預期正式清單雜湊。",
        "",
        "以上是 test 評估前凍結的指定。完成 test 分析後，報告改以 layer2／混合／頻帶為主要分析候選，"
        "理由與選擇時間見[正式 TCAV 報告](TCAV_TEST.md)。",
        "",
        "正式 TCAV 將空間平均 CAV 定義為每個 feature map 位置加 v／sqrt(H×W)，"
        "讓完整擾動為單位長度。方向導數為逐空間梯度加總與 v 內積，再除以 sqrt(H×W)。"
        "這是均勻空間擾動的約定，皮膚 ROI 用於概念影像製作。"
        "已用一張留出真圖及一張留出假圖，在三層做解析梯度與中央有限差分比較，"
        "6 組均通過數值誤差檢查，記錄見 gradient_check.json。",
        "",
        "本輪檢查概念表示。fake logit 的敏感度及統計檢定由後續 TCAV 計算。"
        "正式分析須並列隨機／打亂標籤概念和非皮膚平滑對照，按真、假與來源報告，"
        "並量測跨重抽樣 CAV 的 TCAV 變化。", "",
        "## 重跑與結果", "",
        "    git show d331632:data_prep/audit/140k_overlap_v2/decisions.csv > /tmp/tcav_decisions.csv",
        "    TORCH_HOME=/private/tmp/tp2r-torch OMP_NUM_THREADS=2 .venv/bin/python -m experiments.features.tcav_activations --audit /tmp/tcav_decisions.csv --output results/tcav_fixed_lr18 --layers layer1 layer2 layer3",
        "    .venv/bin/python -m experiments.features.tcav_compare --output results/tcav_fixed_lr18 --l2 0.1 --epochs 800 --bootstraps 30",
        "    .venv/bin/python -m experiments.features.tcav_gradient_check",
        "    .venv/bin/python -m experiments.features.tcav_final_report", "",
        "[結果目錄](../results/tcav_fixed_lr18/)含 CAV、bootstrap 向量及 ID、loss.csv、"
        "heldout_projections.csv、comparison.csv、summary.json 及 cav_index.json。"
        "[先前實驗](TCAV_EXPERIMENTS.md)保留歷史設定。", "",
    ]
    DOC.write_text("\n".join(lines))
    print("Verified 18 CAVs, common versions, grouped splits, 30 resamples and all diagnostics.")


if __name__ == "__main__":
    main()
