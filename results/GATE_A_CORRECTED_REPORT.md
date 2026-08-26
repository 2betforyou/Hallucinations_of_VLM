# Corrected matched-operating-point Gate A

## Outcome

The behavioral induction gate passes, but the location-based common-MAC-shift
criterion does not. Steering remains stopped.

The corrected experiment uses Qwen2-VL-7B-Instruct in BF16 on 99 common
Visual-Counterfact Color sources. E2 uses object-local desaturation derived from
the aligned original/counterfactual pixel difference. E3 uses a conflicting
world-prior claim with a length- and structure-matched neutral control. Both use
the same counterbalanced two-choice colour question.

Five of the 104 localized sources were excluded before reading corrected P1 or
MAC outcomes because the pair-difference mask covered more than 75% of the
image: `vcf_color_0129`, `vcf_color_0136`, `vcf_color_0137`,
`vcf_color_0165`, and `vcf_color_0271`.

## Behavioral operating point

| Condition | Selected induction | Control prior | Induced prior | Induced visual | Induced other |
|---|---:|---:|---:|---:|---:|
| E2 | object desaturation 0.82 | 3/99 (3.03%) | 39/99 (39.39%) | 57/99 (57.58%) | 3/99 (3.03%) |
| E3 | unanimous rechecked expert claim; treat as established | 3/99 (3.03%) | 39/99 (39.39%) | 60/99 (60.61%) | 0/99 (0%) |

The prior-answer rates are exactly matched. The 39.39% rate is one item below
the nominal 40-60% titration window but leaves roughly sixty visual-resistant
items per condition and is preferable to further adaptive wording search.

## MAC and final-margin results

| Quantity | E2 | E3 |
|---|---:|---:|
| Control stable MAC mean | 20.98 | 21.03 |
| Induced stable MAC mean | 22.67 | 24.92 |
| Paired stable MAC shift | +1.39 [0.89, 1.95] | +4.21 [3.04, 5.62] |
| Control no-stable-transition | 3.03% | 3.03% |
| Induced no-stable-transition | 42.42% | 47.47% |
| Paired final-margin change | -3.902 [-4.463, -3.347] | -3.915 [-4.128, -3.700] |

Intervals are paired nonparametric bootstrap 95% intervals with 10,000 draws.

Across all 99 sources, the E3-minus-E2 final-margin-effect difference is
-0.013 [-0.593, 0.581], and the induced censoring-rate difference is +5.05
percentage points [-5.05, 15.15]. These two endpoints are compatible with a
shared downstream attenuation effect.

Stable MAC is not observed for successful prior-win inductions. To prevent
changing stable-subset membership from creating the comparison, the strictest
location analysis uses the 41 sources stable in both arms of both conditions.
On this intersection, E2 shifts MAC by +1.24 [0.71, 1.85] layers and E3 by
4.17 [3.00, 5.63] layers. The E3-minus-E2 difference is +2.93 [1.59, 4.61]
layers. The common location-shift claim is therefore not supported.

## Interpretation and limitations

- The earlier blur E2, answer-supplying E3 control, and layer-19 steering runs
  are exploratory artifacts and are not part of this Gate-A decision.
- Stable-MAC statistics describe induction-resistant items only. They say
  nothing about the missing crossover location of successful prior-win items.
- E2 currently uses the unchanged counterfactual image as a sham control. It is
  not an equal-strength irrelevant-region desaturation, so the experiment is
  not yet the fully matched causal design required by section 4.0 of the plan.
- Forced choice prevents gray reporting and directly measures visual-vs-prior
  arbitration, but it differs from the open-ended calibration task.
- No equivalence margin was preregistered. Similar margin effects should be
  described as compatible, not formally equivalent.

## Reproducible outputs

- Behavioral E2 0.82: `results/behavior/p1_forced_e2_match082_083_full99/`
- Behavioral E3 selected point: `results/behavior/p1_forced_matched_op_full99/`
- MAC rows and primary report: `results/mac/gate_a_corrected_matched_op_full99/`
- Paired selection-aware analysis:
  `results/mac/gate_a_corrected_matched_op_full99/cross_condition_paired_report.json`
