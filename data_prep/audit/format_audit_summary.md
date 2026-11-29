# Format audit (raw files)

seed 2026, up to 500 files per subset; 140k train split not inspected.

| subset     |   label | generator        |   n_inspected | formats_%                   | modes                      |   width_median |   width_min |   width_max |   height_median |   square_% |   jpeg_q_median | jpeg_q_p10_p90   | subsampling_%                                 |   colorfulness_median |   gray_% |   exif_% |   icc_% |   file_kb_median |   bpp_median |
|:-----------|--------:|:-----------------|--------------:|:----------------------------|:---------------------------|---------------:|------------:|------------:|----------------:|-----------:|----------------:|:-----------------|:----------------------------------------------|----------------------:|---------:|---------:|--------:|-----------------:|-------------:|
| ffhq       |       0 | none             |           500 | JPEG 100.0                  | RGB 500                    |            256 |         256 |         256 |             256 |      100   |              95 | 95-95            | 4:2:0 100.0                                   |                  41.9 |      0   |      0   |     0   |             28.2 |       3.5255 |
| stylegan   |       1 | StyleGAN         |           500 | JPEG 100.0                  | RGB 500                    |            256 |         256 |         256 |             256 |      100   |              95 | 95-95            | 4:2:0 100.0                                   |                  40.6 |      0   |      0   |     0   |             27   |       3.3795 |
| wiki       |       0 | none             |           500 | JPEG 98.0; PNG 1.8; GIF 0.2 | RGB 440; L 54; RGBA 5; P 1 |            440 |         117 |         600 |             523 |        2.4 |              80 | 80-94            | 4:4:4 41.2; 4:2:0 39.4; other 12.2; 4:2:2 7.1 |                  40.3 |     15   |     11.6 |    41.4 |             46.7 |       1.757  |
| text2img   |       1 | SD1.5-text2img   |           500 | JPEG 100.0                  | RGB 500                    |            512 |         512 |         512 |             512 |      100   |              75 | 75-75            | 4:2:0 100.0                                   |                  40.2 |     13.8 |      0   |     0   |             35.7 |       1.115  |
| inpainting |       1 | SD1.5-inpainting |           500 | JPEG 100.0                  | RGB 500                    |            512 |         512 |         512 |             512 |      100   |              75 | 75-75            | 4:2:0 100.0                                   |                  40.6 |     14.4 |      0   |     0   |             33.7 |       1.052  |

## Automatic warnings

- [DFF] file formats differ between groups: wiki: JPEG 98.0; PNG 1.8; GIF 0.2 | text2img: JPEG 100.0 | inpainting: JPEG 100.0
- [DFF] aspect ratio differs (square % {'wiki': 2.4, 'text2img': 100.0, 'inpainting': 100.0})
- [DFF] JPEG quality differs (median {'wiki': 80.0, 'text2img': 75.0, 'inpainting': 75.0})

Unreadable files: 0