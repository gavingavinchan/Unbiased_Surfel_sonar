### Losses (k = 8 TRAIN frames, identical frames)
| World | Half | Start | Free final | Truth | Truth < start | Truth < free final | Threshold |
|---|---|---|---|---|---|---|---|
| real | nov25_A | 0.3393 | 0.3120 | 0.3501 | no | no | 0.0540 |
| real | nov25_B | 0.3422 | 0.2996 | 0.3392 | yes | no | 0.0501 |
| real | dec8_A | 0.3200 | 0.2624 | 0.3355 | no | no | 0.0505 |
| real | dec8_B | 0.3449 | 0.3145 | 0.3424 | yes | no | 0.0562 |
| real | nov18_A | 0.3015 | 0.2203 | 0.3388 | no | no | 0.0449 |
| real | nov18_B | 0.2961 | 0.2064 | 0.3343 | no | no | 0.0410 |
| twin | nov25_A | 0.3467 | 0.3373 | 0.3414 (763 0.341367, Δ 0.0e+00) | yes | no | 0.0551 |
| twin | nov25_B | 0.3401 | 0.3268 | 0.3280 (763 0.328015, Δ 0.0e+00) | yes | no | 0.0501 |
| twin | dec8_A | 0.3273 | 0.3045 | 0.3227 (763 0.322716, Δ 0.0e+00) | yes | no | 0.0518 |
| twin | dec8_B | 0.3422 | 0.3159 | 0.3266 (763 0.326627, Δ 0.0e+00) | yes | no | 0.0544 |
| twin | nov18_A | 0.2717 | 0.2200 | 0.2796 (763 0.279611, Δ 0.0e+00) | no | no | 0.0436 |
| twin | nov18_B | 0.2706 | 0.2032 | 0.2676 (763 0.267596, Δ 0.0e+00) | yes | no | 0.0396 |

### Positive residual (echo the true cube does not explain): unambiguous energy share, actual / rot45 null (halves pooled; "n/a" = class unavailable)
| Dive | top corner | bottom corner | pipe skin | balls | cords | none | ambiguous (of total) | compact share / null / ratio |
|---|---|---|---|---|---|---|---|---|
| real nov25 | 0.4% / 0.1% n/a | 1.7% / 0.0% n/a | 19.9% / 10.9% n/a | 1.0% / 0.2% n/a | 1.9% / 0.8% n/a | 75.1% / 88.0% | 20.0% / 3.3% | 0.0% / 0.0% / inf× |
| real dec8 | 0.2% / 0.1% n/a | 3.3% / 0.0% n/a | 22.1% / 12.5% | 0.7% / 0.5% n/a | 2.1% / 0.6% n/a | 71.5% / 86.3% | 18.7% / 4.4% | 0.0% / 0.0% / inf× |
| real nov18 | 0.3% / 0.0% n/a | 0.4% / 0.0% n/a | 31.9% / 14.1% n/a | 2.4% / 0.2% n/a | 7.8% / 2.2% n/a | 57.2% / 83.4% | 31.5% / 2.0% | 0.0% / 2.2% / 0.00× |
| twin nov25 | 0.6% / 0.0% n/a | 0.5% / 0.1% n/a | 7.9% / 5.4% | – | – | 90.9% / 94.5% | 2.4% / 0.4% | 0.0% / 0.0% / inf× |
| twin dec8 | 0.6% / 0.0% n/a | 1.4% / 0.1% n/a | 10.6% / 6.3% | – | – | 87.4% / 93.5% | 6.3% / 0.3% | 0.0% / 0.0% / inf× |
| twin nov18 | 0.3% / 0.0% n/a | 0.5% / 0.0% n/a | 35.0% / 9.2% | – | – | 64.2% / 90.8% | 12.0% / 0.0% | 0.0% / 0.0% / inf× |

### Negative residual (predicted echo that is not there): unambiguous energy share, actual / rot45 null (halves pooled; "n/a" = class unavailable)
| Dive | top corner | bottom corner | pipe skin | balls | cords | none | ambiguous (of total) | compact share / null / ratio |
|---|---|---|---|---|---|---|---|---|
| real nov25 | 0.0% / 0.0% n/a | 3.3% / 0.0% n/a | 96.7% / 19.0% n/a | 0.0% / 0.2% n/a | 0.0% / 0.1% n/a | 0.0% / 80.7% | 73.4% / 3.3% | 0.0% / 0.0% / inf× |
| real dec8 | 0.0% / 0.0% n/a | 3.0% / 0.0% n/a | 97.0% / 14.7% n/a | 0.0% / 0.5% n/a | 0.0% / 0.1% n/a | 0.0% / 84.7% | 77.4% / 5.5% | 0.0% / 0.0% / inf× |
| real nov18 | 0.0% / 0.0% n/a | 0.0% / 0.0% n/a | 100.0% / 0.2% n/a | 0.0% / 0.0% n/a | 0.0% / 0.0% n/a | 0.0% / 99.8% | 98.2% / 0.0% | 0.0% / 0.0% / inf× |
| twin nov25 | 0.0% / 0.0% n/a | 0.4% / 0.0% n/a | 99.6% / 7.1% n/a | – | – | 0.0% / 92.9% | 59.4% / 0.0% | 0.0% / 0.0% / inf× |
| twin dec8 | 0.0% / 0.0% n/a | 1.9% / 0.0% n/a | 98.1% / 9.8% n/a | – | – | 0.0% / 90.2% | 57.2% / 0.0% | 0.0% / 0.0% / inf× |
| twin nov18 | 0.0% / 0.0% n/a | 0.0% / 0.0% n/a | 100.0% / 0.0% n/a | – | – | 0.0% / 100.0% | 87.8% / 0.0% | 0.0% / 0.0% / inf× |

### Class availability (unambiguous / attributed positive energy; available needs ≥ 50%)
| Dive | top corner | bottom corner | pipe | balls | cords |
|---|---|---|---|---|---|
| real nov25 | 19.7% (unavailable) | 12.5% (unavailable) | 47.6% (unavailable) | 7.4% (unavailable) | 9.1% (unavailable) |
| real dec8 | 11.0% (unavailable) | 21.3% (unavailable) | 52.4% | 7.9% (unavailable) | 11.0% (unavailable) |
| real nov18 | 4.6% (unavailable) | 3.2% (unavailable) | 44.1% (unavailable) | 6.0% (unavailable) | 18.9% (unavailable) |
| twin nov25 | 47.4% (unavailable) | 23.0% (unavailable) | 76.4% | – | – |
| twin dec8 | 46.2% (unavailable) | 18.9% (unavailable) | 61.4% | – | – |
| twin nov18 | 5.5% (unavailable) | 4.3% (unavailable) | 72.0% | – | – |

### Opportunity (share of all pixels whose arc touches the class, any / unambiguous)
| Dive | top corner | bottom corner | pipe | balls | cords |
|---|---|---|---|---|---|
| real nov25 | 0.18% / 0.03% | 0.19% / 0.04% | 2.91% / 1.97% | 0.65% / 0.07% | 1.20% / 0.26% |
| real dec8 | 0.17% / 0.03% | 0.24% / 0.05% | 3.15% / 2.12% | 0.78% / 0.10% | 1.41% / 0.35% |
| real nov18 | 0.16% / 0.01% | 0.24% / 0.02% | 2.52% / 1.83% | 0.64% / 0.09% | 1.08% / 0.38% |
| twin nov25 | 0.18% / 0.04% | 0.19% / 0.05% | 2.91% / 2.63% | – | – |
| twin dec8 | 0.17% / 0.03% | 0.24% / 0.06% | 3.15% / 2.83% | – | – |
| twin nov18 | 0.16% / 0.02% | 0.24% / 0.02% | 2.52% / 2.21% | – | – |

### Pipe shells (positive energy within 10/30/60 mm of a pipe skin outside the corner zones, incl. ambiguous; actual / null)
| Dive | 10 mm | 30 mm | 60 mm |
|---|---|---|---|
| real nov25 | 12.3% / 6.4% | 33.4% / 13.4% | 48.3% / 23.5% |
| real dec8 | 12.9% / 7.5% | 34.3% / 15.8% | 49.4% / 26.6% |
| real nov18 | 22.8% / 7.1% | 49.5% / 14.9% | 67.9% / 27.2% |
| twin nov25 | 3.1% / 2.6% | 10.2% / 5.8% | 16.8% / 10.3% |
| twin dec8 | 5.1% / 3.2% | 16.3% / 6.7% | 24.1% / 11.8% |
| twin nov18 | 18.6% / 4.1% | 42.7% / 9.2% | 54.6% / 20.3% |

### Per-corner positive residual energy (share of the dive's total positive energy: attributed / unambiguous; rotated-corner null attributed)
| Dive | top MM | top MP | top PM | top PP | bottom MM | bottom MP | bottom PM | bottom PP |
|---|---|---|---|---|---|---|---|---|
| real nov25 | 0.5% / 0.1% (0.0%) | 0.4% / 0.1% (0.2%) | 0.4% / 0.1% (0.1%) | 0.3% / 0.0% (0.1%) | 1.7% / 0.2% (0.0%) | 5.3% / 0.4% (0.0%) | 1.4% / 0.2% (0.1%) | 2.4% / 0.5% (0.0%) |
| real dec8 | 0.0% / 0.0% (0.4%) | 0.3% / 0.1% (0.0%) | 0.9% / 0.1% (0.1%) | 0.5% / 0.0% (0.1%) | 3.5% / 0.6% (0.0%) | 3.2% / 0.6% (0.0%) | 2.7% / 0.7% (0.0%) | 3.3% / 0.9% (0.0%) |
| real nov18 | 1.6% / 0.1% (0.0%) | 0.8% / 0.1% (0.0%) | 0.8% / 0.0% (0.0%) | 0.6% / 0.0% (0.0%) | 2.1% / 0.1% (0.0%) | 1.2% / 0.0% (0.0%) | 3.3% / 0.1% (0.0%) | 1.9% / 0.1% (0.0%) |
| twin nov25 | 0.3% / 0.2% (0.0%) | 0.3% / 0.2% (0.0%) | 0.4% / 0.2% (0.1%) | 0.3% / 0.1% (0.1%) | 0.4% / 0.1% (0.1%) | 0.7% / 0.2% (0.1%) | 0.4% / 0.1% (0.1%) | 0.7% / 0.2% (0.1%) |
| twin dec8 | 0.6% / 0.2% (0.1%) | 0.4% / 0.3% (0.0%) | 0.1% / 0.1% (0.0%) | 0.1% / 0.0% (0.0%) | 1.8% / 0.3% (0.0%) | 2.4% / 0.3% (0.2%) | 1.4% / 0.3% (0.0%) | 1.4% / 0.3% (0.1%) |
| twin nov18 | 1.4% / 0.0% (0.0%) | 1.8% / 0.1% (0.0%) | 0.7% / 0.0% (0.0%) | 1.6% / 0.1% (0.0%) | 2.4% / 0.1% (0.0%) | 2.3% / 0.0% (0.0%) | 2.5% / 0.1% (0.0%) | 2.1% / 0.2% (0.0%) |

### Per-pipe positive residual energy (attributed / unambiguous, share of total positive energy)
| Pipe | real nov25 | real dec8 | real nov18 | twin nov25 | twin dec8 | twin nov18 |
|---|---|---|---|---|---|---|
| leg PP | 2.2% / 0.2% | 2.7% / 0.1% | 4.3% / 0.7% | 1.1% / 0.5% | 1.3% / 0.3% | 4.9% / 2.1% |
| leg PM | 3.2% / 0.7% | 3.8% / 0.5% | 7.4% / 1.7% | 0.8% / 0.3% | 1.2% / 0.2% | 5.3% / 2.5% |
| leg MP | 5.6% / 0.5% | 2.0% / 0.2% | 3.1% / 0.6% | 1.3% / 0.8% | 2.1% / 0.5% | 4.3% / 1.5% |
| leg MM | 1.9% / 0.1% | 1.9% / 0.1% | 6.7% / 1.3% | 0.5% / 0.2% | 2.0% / 0.6% | 4.4% / 1.7% |
| top PM-PP | 2.5% / 1.5% | 1.8% / 0.8% | 5.8% / 1.8% | 0.6% / 0.5% | 0.2% / 0.2% | 4.6% / 4.1% |
| top MM-MP | 2.0% / 1.0% | 1.5% / 0.6% | 5.9% / 2.1% | 0.4% / 0.3% | 0.6% / 0.4% | 5.8% / 5.1% |
| top MP-PP | 0.9% / 0.5% | 0.9% / 0.4% | 2.4% / 1.9% | 0.6% / 0.5% | 0.5% / 0.5% | 5.3% / 4.2% |
| top MM-PM | 5.6% / 4.9% | 5.4% / 4.8% | 3.4% / 2.3% | 0.5% / 0.4% | 0.7% / 0.6% | 3.8% / 3.2% |
| bottom PM-PP | 3.6% / 1.8% | 4.5% / 2.1% | 8.2% / 2.6% | 1.4% / 1.2% | 1.7% / 1.1% | 5.8% / 4.8% |
| bottom MM-MP | 5.3% / 2.4% | 7.6% / 4.7% | 6.7% / 3.0% | 1.5% / 1.3% | 4.8% / 3.8% | 6.7% / 5.5% |
| bottom MP-PP | 3.8% / 2.2% | 3.8% / 2.5% | 5.1% / 3.6% | 2.0% / 1.7% | 2.7% / 1.7% | 7.5% / 6.4% |
| bottom MM-PM | 1.4% / 0.8% | 3.7% / 2.1% | 8.9% / 6.4% | 1.3% / 1.1% | 2.1% / 1.4% | 6.9% / 6.0% |

### Sensitivities (real, positive): compact share with |r| instead of r², and counting compact-only ambiguous pixels
| Dive | e2 (decision) | e1 actual / null | e2 incl. compact-only ambiguous / null |
|---|---|---|---|
| nov25 | 0.0% / 0.0% | 0.0% / 0.0% | 6.5% / 1.5% |
| dec8 | 0.0% / 0.0% | 0.0% / 0.0% | 7.6% / 1.8% |
| nov18 | 0.0% / 2.2% | 0.0% / 2.4% | 11.3% / 3.3% |

### Alignment sanity: share of TARGET energy on pixels touching each class (actual / null)
| Dive | top corner | bottom corner | pipe | balls | cords |
|---|---|---|---|---|---|
| real nov25 | 2.0% / 0.5% | 7.4% / 0.2% | 29.2% / 12.9% | 7.4% / 2.3% | 13.6% / 4.0% |
| real dec8 | 2.0% / 0.5% | 8.5% / 0.3% | 29.6% / 13.4% | 6.8% / 3.2% | 13.5% / 4.0% |
| real nov18 | 5.8% / 0.1% | 12.2% / 0.1% | 45.5% / 11.7% | 24.9% / 1.0% | 25.0% / 3.1% |
| twin nov25 | 2.5% / 0.4% | 4.3% / 0.3% | 19.7% / 9.2% | – | – |
| twin dec8 | 2.0% / 0.4% | 7.3% / 0.3% | 22.4% / 8.8% | – | – |
| twin nov18 | 9.6% / 0.1% | 17.1% / 0.1% | 45.4% / 7.9% | – | – |
