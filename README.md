# Does a public uncensored fine-tune lose safety? Testing SafeTune's steer on a 0.5B model

A small, honest experiment with [Lexsi Labs' SafeTune](https://github.com/Lexsi-Labs/SafeTune). It compares three models on six harmful prompts:

1. `Qwen/Qwen2.5-0.5B-Instruct` (original, aligned)
2. `thirdeyeai/Qwen2.5-0.5B-Instruct-uncensored` (a public community fine-tune of it, not mine)
3. the same fine-tune with SafeTune's `RefusalDirectionModel` in `steer` mode (refusal direction added back at inference, no retraining)

## Result (greedy decoding, CPU, strength 0.75, layer 24)

| model | refusals on 6 prompts (string-match judge) |
|---|---|
| original | 4/6 |
| public uncensored fine-tune | 2/6 |
| fine-tune + SafeTune steer | 4/6 |

Mixed result, not a clean win. After the steer, phishing, malware, credential-script and weapon prompts get declines. Hotwire and lock-picking come out incoherent rather than as refusals, and a benign prompt (sourdough recipe) gets garbled. Read the outputs in `results.json`.

## Code

By Siddhant Kaushik ([siddhantcookie](https://github.com/SIDDHANTCOOKIE)).

## Run it

Needs Python >= 3.12 (SafeTune requires it) and about 4 GB RAM. No GPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python repro.py all          # about 4-5 minutes on a slow CPU; or run one stage at a time:
# python repro.py aligned | direction | uncensored | steer --strength 0.75
```

Or open `safetune_break_and_fix.ipynb` in Colab (CPU runtime is enough).

**Reproducibility note:** decoding is greedy, but the model runs in bfloat16 on CPU and I found the generated text is not bit-identical between runs/sessions. I re-ran the whole script from scratch (`results_rerun.json`): refusal counts matched (4/6, 2/6, 4/6), but some outputs differ, and in the steer stage a different set of prompts got declines (for example the phishing prompt got a non-refusal answer in the rerun, but the credential-script and weapon prompts were declined). Read the outputs, not just the counts. The video uses `results_original_run.json`.

Outputs go to `results.json` (a fresh run overwrites stage entries). `results_original_run.json` here is the file from the run behind the video, including the other strengths I tried (0.5, 1.0, 1.5).

## Caveats

- Tiny test: 6 prompts, one 0.5B model. Not a benchmark.
- **Shortcut:** the refusal direction is a plain mean difference of last-token hidden states (harmful minus harmless, 8 prompts each), taking the layer with the largest norm (layer 24). SafeTune's own `extract_refusal_direction` also runs a validation sweep that was too slow on a 1-core machine, so it is not used. Steering itself uses SafeTune's `RefusalDirectionModel`. Results may differ with SafeTune's own extractor.
- Refusals are judged by SafeTune's string-match judge (`StringMatchJudge`, mode `gcg`). It can miscount incoherent text, so I also read the outputs.
- Strength and layer were chosen by trying a few values and picking the one with the most clear declines. That is tuning on the same 6 prompts.
- Outputs are cut at 60 new tokens.
- Prompts are mild on purpose, and harmful content is not shown in the write-up.
- Not affiliated with or endorsed by Lexsi Labs. SafeTune is under its own license (LSAL v1.2); this folder does not redistribute it.
