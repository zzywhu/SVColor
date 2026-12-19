# SVColor · SVBA

## Oxford Spires · Keble College 02

**S10 · 1 m · 10° · ±100 ms** &nbsp; | &nbsp; 269 camera poses · 34 coloring holdouts · 46.15% common mask

| Camera poses | Point coloring | PSNR ↑ (dB) | SSIM ↑ | Coverage ↑ |
|:--|:--|--:|--:|--:|
| Initial | Z-buffer | 15.80 | 0.2281 | 62.98% |
| SVBA · L1 | Z-buffer | 19.76 | 0.3973 | 63.25% |
| SVBA · Final | Z-buffer | 20.27 | 0.4498 | 62.75% |
| **SVBA · Final** | **Density-guided** | **21.86** | **0.5946** | **80.86%** |

![Per-frame PSNR and SSIM changes for camera refinement and density-guided coloring](docs/preview/oxford_per_view.png)

![Camera trajectories and per-frame translation and rotation updates](docs/preview/oxford_trajectory.png)
