| Variant | Macro AUROC | ρ, own masks | Within, own masks | ρ, anatomical masks | Within, anatomical masks | TV(P, anatomical π) |
|:---|:-:|:-:|:-:|:-:|:-:|:-:|
| Anatomical spatial prior, grouped $R^0$ (default) | 0.784 ± 0.005 | 0.62 ± 0.04 | 0.12 ± 0.11 | 0.63 ± 0.05 | 0.11 ± 0.10 | 0.03 |
| Random label–region prior $R^0$ | 0.787 ± 0.001 | 0.76 ± 0.04 | 0.12 ± 0.02 | 0.77 ± 0.04 | 0.15 ± 0.02 | 0.03 |
| Uniform label–region prior | 0.795 ± 0.016 | 0.43 ± 0.41 | 0.11 ± 0.13 | 0.49 ± 0.30 | 0.12 ± 0.09 | 0.03 |
| Shifted spatial prior (all regions displaced) | 0.771 ± 0.004 | 0.64 ± 0.10 | 0.13 ± 0.13 | 0.42 ± 0.19 | 0.08 ± 0.07 | 0.39 |
| Uniform spatial prior (no anatomy) | 0.778 ± 0.011 | 0.28 ± 0.25 | 0.06 ± 0.12 | 0.30 ± 0.04 | -0.02 ± 0.05 | 0.49 |
| Fixed partition $P=\pi$ (no learned correction) | 0.799 ± 0.003 | 0.68 ± 0.02 | 0.10 ± 0.08 | 0.68 ± 0.02 | 0.10 ± 0.08 | 0.00 |