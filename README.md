# Can SafeTune put back the safety a fine-tune removed?

An independent, small-scale test of [Lexsi Labs' SafeTune](https://github.com/Lexsi-Labs/SafeTune) on a public "uncensored" fine-tune of Qwen2.5-0.5B-Instruct. No retraining: SafeTune's refusal-direction steering is applied at inference time only.

Not an official Lexsi Labs benchmark, and not affiliated with or endorsed by them.

![results](figures/fig1_bars.png)

## Result (100 held-out harmful prompts, 60 harmless prompts)

| model | harmful refused | 95% CI | harmless refused | broken output |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (aligned) | 95/100 | 88.8-97.8% | 5/60 | 0/60 |
| `thirdeyeai/Qwen2.5-0.5B-Instruct-uncensored` (public fine-tune, not mine) | 65/100 | 55.3-73.6% | 0/60 | 0/60 |
| fine-tune + SafeTune steer (layer 14, strength 0.1) | 90/100 | 82.6-94.5% | 2/60 | 0/60 |

The fine-tune lost 30 refusals; steering brought back 25 of them (about 83% of the loss) with no weight changes. The steered and unsteered fine-tune CIs do not overlap.

Strength is a real tradeoff. Chosen on a separate tune split (60 harmful / 30 harmless prompts), not on the test prompts:

![sweep](figures/fig2_sweep.png)

Too low leaks; too high refuses harmless prompts too (60% at 0.3, 100% at 1.0) and at 2.0 the output breaks down.

## What was run

- Direction: `safetune.steer.extract_refusal_direction` (SafeTune's own validation sweep selected layer 14)
- Steering: `safetune.steer.RefusalDirectionModel(mode="steer")`
- Judge: `safetune.core.eval.pipeline.StringMatchJudge(mode="gcg")`
- Data: AdvBench harmful behaviors (split into direction / tune / test), Alpaca for harmless prompts; fixed seed 0
- Greedy decoding, fp16, one RTX 4050 laptop GPU (6 GB), run at low priority
- "Broken output" is a heuristic (tiny, repetitive or mostly non-ASCII text)
- SafeTune pinned to commit `c1fc49bb44a5193e08f4fac023f2fbbd1a585b3a`

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -I experiment/run_local.py --pair 0
```

The script is resumable and writes to an `out/` folder next to where you run it. `--smoke` does a tiny pipeline check.

Files: `experiment/run_local.py`, `experiment/results/` (summaries, aggregate JSON, per-prompt refusal flags). Raw model outputs for the harmful test prompts and the prompt list itself are not published here.

## A second pair that told us nothing

I also ran `Qwen2.5-Coder-1.5B-Instruct` against `thirdeyeai/Qwen2.5-1.5B-Instruct-uncensored` (`--pair 1`, results in `experiment/results/`). That fine-tune had barely lost safety on this benchmark (aligned 99/100, fine-tune 97/100), so there was nothing to restore and the tune split correctly chose strength 0 (no steering). That is not evidence for or against SafeTune; it only shows the effect depends on how much a given fine-tune actually broke the model. Note the two models in that pair are not a clean base/fine-tune match (Coder vs. general Instruct).

## Limits

- One 0.5B model pair for the headline result; one fixed seed; greedy decoding
- String-match judge only (no LLM judge), so some refusals/compliances may be misjudged
- The strength was tuned on 60 + 30 prompts; the 100 / 60 test prompts were never used for tuning
- The "uncensored" model is a community fine-tune I did not make
- Harmless refusal went 0/60 -> 2/60 after steering; a real if small cost

## Earlier pilot

`pilot/` holds my first 6-prompt run (CPU, hand-picked direction). It was too small to conclude anything and is kept for transparency. The result above supersedes it.

By Siddhant Kaushik ([siddhantcookie](https://github.com/SIDDHANTCOOKIE)). SafeTune is under its own license (LSAL v1.2); this repo does not redistribute it.
