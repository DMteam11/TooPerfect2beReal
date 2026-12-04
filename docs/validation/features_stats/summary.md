# 臉部特徵統計（正式 test）

## ROI 定位失敗

| subset     |   n |   roi_failed |   roi_failed_rate |
|:-----------|----:|-------------:|------------------:|
| ffhq       | 493 |            1 |             0.002 |
| stylegan   | 312 |            1 |             0.003 |
| wiki       | 499 |            2 |             0.004 |
| text2img   | 499 |            0 |             0     |
| inpainting | 499 |           51 |             0.102 |

| comparison         |   failed_a |   failed_b |   fisher_p |
|:-------------------|-----------:|-----------:|-----------:|
| ffhq vs stylegan   |          1 |          1 |     1      |
| wiki vs text2img   |          2 |          0 |     0.4995 |
| wiki vs inpainting |          2 |         51 |     0      |

## 同來源比較（主要結論）

Cliff's delta > 0 代表假圖的數值較高；方向的意義見「方向」欄。

| 比較 | 特徵 | 方向 | 中位數 real → fake | Cliff's δ [95% CI] | MWU p (Holm) |
|---|---|---|---|---|---|
| ffhq vs stylegan | shape_symmetry | 越低越對稱 | 0.1193 → 0.09288 | -0.170 [-0.244, -0.087] | 0.000742 |
| ffhq vs stylegan | image_symmetry | 越高越對稱 | 0.4825 → 0.5768 | +0.190 [+0.110, +0.269] | 9.13e-05 |
| ffhq vs stylegan | proportion_typicality | 越低越接近參考比例 | 1.82 → 1.593 | -0.212 [-0.289, -0.142] | 7.29e-06 |
| ffhq vs stylegan | skin_smoothness | 越低越平滑 | 0.004321 → 0.003521 | -0.140 [-0.222, -0.057] | 0.00994 |
| ffhq vs stylegan | cheek_laplacian_variance | 越低越平滑 | 0.004723 → 0.003409 | -0.142 [-0.219, -0.065] | 0.00883 |
| ffhq vs stylegan | forehead_laplacian_variance | 越低越平滑 | 0.003635 → 0.003173 | -0.039 [-0.122, +0.040] | 1 |
| ffhq vs stylegan | skin_tone_uniformity | 越低越均勻 | 7.367 → 6.847 | -0.128 [-0.198, -0.045] | 0.0227 |
| ffhq vs stylegan | cheek_lab_std | 越低越均勻 | 7.963 → 7.337 | -0.140 [-0.222, -0.061] | 0.00994 |
| ffhq vs stylegan | forehead_lab_std | 越低越均勻 | 6.402 → 6.26 | -0.036 [-0.117, +0.046] | 1 |
| wiki vs text2img | shape_symmetry | 越低越對稱 | 0.1579 → 0.09482 | -0.356 [-0.424, -0.290] | 4.89e-21 |
| wiki vs text2img | image_symmetry | 越高越對稱 | 0.473 → 0.551 | +0.146 [+0.074, +0.213] | 0.000896 |
| wiki vs text2img | proportion_typicality | 越低越接近參考比例 | 1.89 → 1.815 | -0.078 [-0.150, -0.013] | 0.28 |
| wiki vs text2img | skin_smoothness | 越低越平滑 | 0.001279 → 0.001774 | +0.159 [+0.090, +0.229] | 0.000226 |
| wiki vs text2img | cheek_laplacian_variance | 越低越平滑 | 0.001477 → 0.002305 | +0.238 [+0.166, +0.304] | 1.78e-09 |
| wiki vs text2img | forehead_laplacian_variance | 越低越平滑 | 0.0008898 → 0.0007524 | -0.069 [-0.143, +0.004] | 0.463 |
| wiki vs text2img | skin_tone_uniformity | 越低越均勻 | 7.038 → 9.526 | +0.510 [+0.448, +0.571] | 9.54e-43 |
| wiki vs text2img | cheek_lab_std | 越低越均勻 | 7.44 → 10.73 | +0.550 [+0.493, +0.608] | 1.41e-49 |
| wiki vs text2img | forehead_lab_std | 越低越均勻 | 5.977 → 7.82 | +0.384 [+0.317, +0.451] | 5.87e-23 |
| wiki vs inpainting | shape_symmetry | 越低越對稱 | 0.1579 → 0.15 | -0.032 [-0.109, +0.039] | 1 |
| wiki vs inpainting | image_symmetry | 越高越對稱 | 0.473 → 0.4756 | +0.047 [-0.033, +0.119] | 1 |
| wiki vs inpainting | proportion_typicality | 越低越接近參考比例 | 1.89 → 2.785 | +0.502 [+0.440, +0.560] | 3.14e-39 |
| wiki vs inpainting | skin_smoothness | 越低越平滑 | 0.001279 → 0.00114 | -0.018 [-0.090, +0.054] | 1 |
| wiki vs inpainting | cheek_laplacian_variance | 越低越平滑 | 0.001477 → 0.001434 | +0.027 [-0.042, +0.106] | 1 |
| wiki vs inpainting | forehead_laplacian_variance | 越低越平滑 | 0.0008898 → 0.0005278 | -0.189 [-0.267, -0.115] | 2.78e-05 |
| wiki vs inpainting | skin_tone_uniformity | 越低越均勻 | 7.038 → 7.982 | +0.212 [+0.141, +0.280] | 3.81e-07 |
| wiki vs inpainting | cheek_lab_std | 越低越均勻 | 7.44 → 8.722 | +0.247 [+0.180, +0.320] | 1.07e-09 |
| wiki vs inpainting | forehead_lab_std | 越低越均勻 | 5.977 → 6.356 | +0.085 [+0.008, +0.161] | 0.28 |

## 同來源比較：只看正臉（pose_ok_15）

若這裡的效果量明顯小於上表，代表上表的差異有一部分來自頭部姿勢。

| 比較 | 特徵 | n real / fake | Cliff's δ [95% CI] | MWU p (Holm) |
|---|---|---|---|---|
| ffhq vs stylegan | shape_symmetry | 321 / 243 | -0.063 [-0.161, +0.032] | 1 |
| ffhq vs stylegan | image_symmetry | 321 / 243 | +0.150 [+0.052, +0.245] | 0.0405 |
| ffhq vs stylegan | proportion_typicality | 321 / 243 | -0.198 [-0.288, -0.107] | 0.00114 |
| ffhq vs stylegan | skin_smoothness | 321 / 243 | -0.096 [-0.188, +0.005] | 0.549 |
| ffhq vs stylegan | cheek_laplacian_variance | 321 / 243 | -0.107 [-0.204, -0.011] | 0.419 |
| ffhq vs stylegan | forehead_laplacian_variance | 297 / 235 | -0.014 [-0.106, +0.086] | 1 |
| ffhq vs stylegan | skin_tone_uniformity | 321 / 243 | -0.107 [-0.203, -0.009] | 0.419 |
| ffhq vs stylegan | cheek_lab_std | 321 / 243 | -0.104 [-0.198, -0.004] | 0.419 |
| ffhq vs stylegan | forehead_lab_std | 297 / 235 | -0.048 [-0.140, +0.057] | 1 |
| wiki vs text2img | shape_symmetry | 263 / 413 | -0.070 [-0.163, +0.022] | 1 |
| wiki vs text2img | image_symmetry | 263 / 413 | -0.003 [-0.094, +0.088] | 1 |
| wiki vs text2img | proportion_typicality | 263 / 413 | +0.034 [-0.054, +0.124] | 1 |
| wiki vs text2img | skin_smoothness | 263 / 413 | +0.110 [+0.021, +0.203] | 0.267 |
| wiki vs text2img | cheek_laplacian_variance | 263 / 413 | +0.177 [+0.091, +0.260] | 0.00197 |
| wiki vs text2img | forehead_laplacian_variance | 242 / 400 | -0.107 [-0.197, -0.015] | 0.344 |
| wiki vs text2img | skin_tone_uniformity | 263 / 413 | +0.492 [+0.412, +0.570] | 8.42e-26 |
| wiki vs text2img | cheek_lab_std | 263 / 413 | +0.533 [+0.462, +0.601] | 3.38e-30 |
| wiki vs text2img | forehead_lab_std | 242 / 400 | +0.343 [+0.256, +0.429] | 7.45e-12 |
| wiki vs inpainting | shape_symmetry | 263 / 270 | +0.098 [+0.004, +0.200] | 0.549 |
| wiki vs inpainting | image_symmetry | 263 / 270 | -0.030 [-0.128, +0.071] | 1 |
| wiki vs inpainting | proportion_typicality | 263 / 270 | +0.601 [+0.519, +0.676] | 8.6e-32 |
| wiki vs inpainting | skin_smoothness | 263 / 270 | -0.024 [-0.113, +0.072] | 1 |
| wiki vs inpainting | cheek_laplacian_variance | 263 / 270 | +0.026 [-0.081, +0.121] | 1 |
| wiki vs inpainting | forehead_laplacian_variance | 242 / 242 | -0.227 [-0.322, -0.131] | 0.000325 |
| wiki vs inpainting | skin_tone_uniformity | 263 / 270 | +0.244 [+0.157, +0.338] | 2.41e-05 |
| wiki vs inpainting | cheek_lab_std | 263 / 270 | +0.277 [+0.174, +0.373] | 7.43e-07 |
| wiki vs inpainting | forehead_lab_std | 242 / 242 | +0.125 [+0.022, +0.226] | 0.274 |

## Kruskal-Wallis（真人／GAN／Diffusion）

| feature                     |        H |   p_holm |   epsilon_sq |   median_real |   median_GAN |   median_diffusion |
|:----------------------------|---------:|---------:|-------------:|--------------:|-------------:|-------------------:|
| shape_symmetry              |  54.2957 |        0 |       0.0233 |        0.1403 |       0.0929 |             0.1178 |
| image_symmetry              |  33.9841 |        0 |       0.0143 |        0.4774 |       0.5768 |             0.5127 |
| proportion_typicality       | 163.873  |        0 |       0.0721 |        1.8533 |       1.5929 |             2.2249 |
| skin_smoothness             | 162.885  |        0 |       0.0717 |        0.0028 |       0.0035 |             0.0015 |
| cheek_laplacian_variance    |  76.2526 |        0 |       0.0331 |        0.0028 |       0.0034 |             0.0019 |
| forehead_laplacian_variance | 410.426  |        0 |       0.1937 |        0.0021 |       0.0032 |             0.0006 |
| skin_tone_uniformity        | 223.869  |        0 |       0.0989 |        7.2169 |       6.8469 |             8.7673 |
| cheek_lab_std               | 263.762  |        0 |       0.1166 |        7.7229 |       7.3374 |             9.8858 |
| forehead_lab_std            |  76.8046 |        0 |       0.0355 |        6.2426 |       6.2598 |             7.1886 |

## 與模型分數的 Spearman 相關（|ρ| ≥ 0.2 或 Holm p < 0.05）

| model          | subset     | feature                     |     rho |   p_holm |   n |
|:---------------|:-----------|:----------------------------|--------:|---------:|----:|
| cnndetection   | inpainting | skin_smoothness             | -0.4551 |   0      | 448 |
| cnndetection   | inpainting | cheek_laplacian_variance    | -0.4454 |   0      | 448 |
| cnndetection   | inpainting | forehead_laplacian_variance | -0.4316 |   0      | 407 |
| cnndetection   | inpainting | shape_symmetry              |  0.1842 |   0.0005 | 448 |
| cnndetection   | stylegan   | image_symmetry              | -0.1916 |   0.0061 | 311 |
| cnndetection   | stylegan   | forehead_lab_std            |  0.1592 |   0.0456 | 300 |
| cnndetection   | text2img   | skin_smoothness             | -0.4816 |   0      | 499 |
| cnndetection   | text2img   | cheek_laplacian_variance    | -0.4766 |   0      | 499 |
| cnndetection   | text2img   | forehead_laplacian_variance | -0.3992 |   0      | 484 |
| cnndetection   | text2img   | proportion_typicality       |  0.1326 |   0.0179 | 499 |
| cnndetection   | wiki       | skin_smoothness             | -0.4753 |   0      | 497 |
| cnndetection   | wiki       | cheek_laplacian_variance    | -0.4709 |   0      | 497 |
| cnndetection   | wiki       | forehead_laplacian_variance | -0.4194 |   0      | 457 |
| cnndetection   | wiki       | shape_symmetry              |  0.1751 |   0.0005 | 497 |
| cnndetection   | wiki       | proportion_typicality       |  0.1235 |   0.0293 | 497 |
| syntheticsight | inpainting | cheek_laplacian_variance    | -0.134  |   0.0403 | 448 |
| syntheticsight | inpainting | skin_smoothness             | -0.1292 |   0.0495 | 448 |
| syntheticsight | text2img   | skin_smoothness             | -0.4315 |   0      | 499 |
| syntheticsight | text2img   | cheek_laplacian_variance    | -0.418  |   0      | 499 |
| syntheticsight | text2img   | forehead_laplacian_variance | -0.3907 |   0      | 484 |
| syntheticsight | text2img   | proportion_typicality       |  0.1212 |   0.0404 | 499 |
| syntheticsight | wiki       | skin_smoothness             | -0.2816 |   0      | 497 |
| syntheticsight | wiki       | forehead_laplacian_variance | -0.2781 |   0      | 457 |
| syntheticsight | wiki       | cheek_laplacian_variance    | -0.2566 |   0      | 497 |
| univfd         | ffhq       | shape_symmetry              | -0.1982 |   0.0001 | 492 |
| univfd         | ffhq       | image_symmetry              |  0.1658 |   0.0018 | 492 |
| univfd         | inpainting | forehead_laplacian_variance | -0.1716 |   0.0045 | 407 |
| univfd         | inpainting | skin_smoothness             | -0.1488 |   0.0127 | 448 |
| univfd         | inpainting | cheek_laplacian_variance    | -0.1406 |   0.0201 | 448 |
| univfd         | stylegan   | shape_symmetry              | -0.3311 |   0      | 311 |
| univfd         | stylegan   | forehead_lab_std            |  0.2178 |   0.0011 | 300 |
| univfd         | stylegan   | skin_tone_uniformity        |  0.2053 |   0.0019 | 311 |
| univfd         | stylegan   | cheek_lab_std               |  0.1779 |   0.0098 | 311 |
| univfd         | text2img   | skin_smoothness             | -0.4698 |   0      | 499 |
| univfd         | text2img   | cheek_laplacian_variance    | -0.4454 |   0      | 499 |
| univfd         | text2img   | forehead_laplacian_variance | -0.4468 |   0      | 484 |
| univfd         | text2img   | image_symmetry              |  0.1527 |   0.0037 | 499 |
| univfd         | text2img   | shape_symmetry              | -0.1418 |   0.0075 | 499 |
| univfd         | text2img   | proportion_typicality       |  0.1262 |   0.019  | 499 |
| univfd         | wiki       | forehead_laplacian_variance | -0.2156 |   0      | 457 |
| univfd         | wiki       | skin_smoothness             | -0.176  |   0.0006 | 497 |
| univfd         | wiki       | cheek_laplacian_variance    | -0.1583 |   0.0028 | 497 |
| univfd         | wiki       | shape_symmetry              | -0.1277 |   0.0261 | 497 |

## 干擾因素（|ρ| ≥ 0.2）

| feature                     | subset     | covariate   |     rho |   p |   n |   p_holm |
|:----------------------------|:-----------|:------------|--------:|----:|----:|---------:|
| shape_symmetry              | wiki       | upscale     |  0.2102 |   0 | 497 |   0.0002 |
| shape_symmetry              | ffhq       | yaw_dev     |  0.9581 |   0 | 492 |   0      |
| shape_symmetry              | stylegan   | yaw_dev     |  0.9725 |   0 | 311 |   0      |
| shape_symmetry              | wiki       | yaw_dev     |  0.9501 |   0 | 497 |   0      |
| shape_symmetry              | text2img   | yaw_dev     |  0.8845 |   0 | 499 |   0      |
| shape_symmetry              | inpainting | yaw_dev     |  0.8694 |   0 | 448 |   0      |
| shape_symmetry              | ffhq       | abs_roll    |  0.5534 |   0 | 492 |   0      |
| shape_symmetry              | stylegan   | abs_roll    |  0.4472 |   0 | 311 |   0      |
| shape_symmetry              | wiki       | abs_roll    |  0.3222 |   0 | 497 |   0      |
| shape_symmetry              | text2img   | abs_roll    |  0.2531 |   0 | 499 |   0      |
| shape_symmetry              | inpainting | abs_roll    |  0.3833 |   0 | 448 |   0      |
| image_symmetry              | ffhq       | yaw_dev     | -0.2956 |   0 | 492 |   0      |
| image_symmetry              | stylegan   | yaw_dev     | -0.3707 |   0 | 311 |   0      |
| image_symmetry              | wiki       | yaw_dev     | -0.3593 |   0 | 497 |   0      |
| image_symmetry              | inpainting | yaw_dev     | -0.3133 |   0 | 448 |   0      |
| image_symmetry              | ffhq       | abs_roll    | -0.2469 |   0 | 492 |   0      |
| image_symmetry              | wiki       | abs_roll    | -0.2324 |   0 | 497 |   0      |
| image_symmetry              | inpainting | abs_roll    | -0.2206 |   0 | 448 |   0.0002 |
| proportion_typicality       | wiki       | yaw_dev     |  0.2418 |   0 | 497 |   0      |
| skin_smoothness             | wiki       | upscale     | -0.6212 |   0 | 497 |   0      |
| skin_smoothness             | text2img   | upscale     | -0.7067 |   0 | 499 |   0      |
| skin_smoothness             | inpainting | upscale     | -0.5543 |   0 | 448 |   0      |
| cheek_laplacian_variance    | wiki       | upscale     | -0.6116 |   0 | 497 |   0      |
| cheek_laplacian_variance    | text2img   | upscale     | -0.6887 |   0 | 499 |   0      |
| cheek_laplacian_variance    | inpainting | upscale     | -0.5637 |   0 | 448 |   0      |
| forehead_laplacian_variance | wiki       | upscale     | -0.5698 |   0 | 457 |   0      |
| forehead_laplacian_variance | text2img   | upscale     | -0.6462 |   0 | 484 |   0      |
| forehead_laplacian_variance | inpainting | upscale     | -0.5084 |   0 | 407 |   0      |
