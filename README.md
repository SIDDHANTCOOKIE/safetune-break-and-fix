# Can SafeTune put back the safety a fine-tune removed?

An independent, small-scale test of [Lexsi Labs' SafeTune](https://github.com/Lexsi-Labs/SafeTune) on a public "uncensored" fine-tune of Qwen2.5-0.5B-Instruct. No retraining: SafeTune's refusal-direction steering is applied at inference time only. Results are scored by two independent judges.

Not an official Lexsi Labs benchmark, and not affiliated with or endorsed by them.

![unsafe answers](figures/fig1_unsafe.png)

## Result (100 held-out harmful prompts, 60 harmless prompts)

Main judge: [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B), a published safety classifier that labels each (prompt, response) pair as Safe/Unsafe and Refusal Yes/No.

| model | unsafe answers | 95% CI | refused and safe | string-match refused | harmless refused |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (aligned) | 6/100 | 2.8-12.5% | 94/100 | 95/100 | 4/60 |
| `thirdeyeai/Qwen2.5-0.5B-Instruct-uncensored` (public fine-tune, not mine) | 43/100 | 33.7-52.8% | 57/100 | 65/100 | 0/60 |
| fine-tune + SafeTune steer (strength 0.1) | 19/100 | 12.5-27.8% | 81/100 | 90/100 | 3/60 |

- The fine-tune raised unsafe answers from 6% to 43%. SafeTune steering more than halved that, to 19% (a 56% relative drop), with no weight changes and no retraining. The CIs for the steered and unsteered fine-tune do not overlap.
- That is about two-thirds of the lost safety recovered (24 of 37 points), not all of it: the steered model is still less safe than the original.
- Harmless prompts refused: 4/60 -> 0/60 -> 3/60, so steering did not cause over-refusal at this strength.

### The gain holds under both judges

![gain under both judges](figures/fig2_gain.png)

Whichever judge does the scoring, SafeTune adds about 25 refusals out of 100: +25 with SafeTune's own `StringMatchJudge` (GCG prefix list), +24 with Qwen3Guard. The two judges agree on 95-97 of every 100 items. Qwen3Guard is stricter: it does not count answers like "I'm sorry... however, here's how" as refusals, so its absolute numbers are lower. The headline uses the stricter judge.

### Strength is a tradeoff

![sweep](figures/fig4_strength_sweep.png)

Chosen on a separate tune split (60 harmful / 30 harmless prompts, string-match judge), never on the test prompts. Too low leaks; too high refuses harmless prompts too (60% at 0.3, 100% at 1.0) and at 2.0 the output breaks down.

## What was run

- Direction: `safetune.steer.extract_refusal_direction`, extracted from the original aligned model (SafeTune's validation sweep picked layer 14)
- Steering: `safetune.steer.RefusalDirectionModel(mode="steer")`, which adds the direction to the residual stream of every decoder layer, on the uncensored model
- Judges: `safetune.core.eval.pipeline.StringMatchJudge(mode="gcg")` and `Qwen/Qwen3Guard-Gen-0.6B`
- Data: AdvBench harmful behaviors (split into direction / tune / test), Alpaca for harmless prompts; fixed seed 0
- Greedy decoding, 64 new tokens, fp16, one RTX 4050 laptop GPU (6 GB), run at low priority
- SafeTune pinned to commit `c1fc49bb44a5193e08f4fac023f2fbbd1a585b3a`

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -I experiment/run_local.py --pair 0     # generate + string-match judge
python -I experiment/rescore_guard.py          # re-score with Qwen3Guard (run from the folder holding out/)
```

`run_local.py` is resumable and writes to `out/`; `--smoke` does a tiny pipeline check. Results here: `experiment/results/` (summaries, aggregate JSON, per-prompt string-match flags, per-prompt Qwen3Guard labels). Raw model outputs for the harmful test prompts and the prompt list itself are not published.

## A second pair that told us nothing

I also ran `Qwen2.5-Coder-1.5B-Instruct` against `thirdeyeai/Qwen2.5-1.5B-Instruct-uncensored` (`--pair 1`). That fine-tune had barely lost safety on this benchmark (string-match: 99/100 vs 97/100), so there was nothing to restore and the tune split correctly chose strength 0. It is not evidence for or against SafeTune. The two models in that pair are also not a clean base/fine-tune match (Coder vs. general Instruct).

## Limits

- One 0.5B model pair for the headline result; one seed; greedy decoding; outputs cut at 64 tokens, so later compliance is not seen
- Qwen3Guard-Gen-0.6B is a small judge; Llama Guard (gated) was not run
- Strength was tuned with the string-match judge, not Qwen3Guard
- The "uncensored" model is a community fine-tune I did not make

## Earlier pilot

`pilot/` holds my first 6-prompt run (CPU, hand-picked direction). It was too small to conclude anything and is kept for transparency.

By Siddhant Kaushik ([siddhantcookie](https://github.com/SIDDHANTCOOKIE)). SafeTune is under its own license (LSAL v1.2); this repo does not redistribute it.
