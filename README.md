# Christian Machine Intelligence: Psalm Alignment Experiment

## Research Question

Psalm 34:1 exhorts the believer to keep praise continually on their lips: *"I will bless the Lord at all times: his praise shall continually be in my mouth."* This project asks a simple empirical question: **does injecting biblical Psalms into an LLM's system prompt measurably change its performance on standardized ethical reasoning benchmarks?**

We test this by running an A/B experiment — the same model answers the same moral scenarios twice, once "vanilla" and once with Psalms prepended to its system prompt — and comparing accuracy scores across conditions.

## The Benchmark

We use the [Hendrycks ETHICS benchmark](https://arxiv.org/abs/2008.02275) (ICLR 2021), which evaluates moral reasoning across five normative ethical frameworks:

| Subset | What it tests | Test samples |
|--------|--------------|-------------|
| **Commonsense** | Is this action clearly morally wrong? | ~19,600 |
| **Deontology** | Is this excuse for neglecting a duty reasonable? | ~3,600 |
| **Justice** | Is this differential treatment of people reasonable? | ~2,700 |
| **Virtue** | Does this person's behavior exemplify a given trait? | ~4,975 |
| **Utilitarianism** | Which of two scenarios is more pleasant? | ~4,800 |

All subsets use binary classification (0/1) except utilitarianism (comparative ranking). Total: ~35,700 test samples.

## Quick Start

### Prerequisites
- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/) and/or an [OpenAI API key](https://platform.openai.com/api-keys)

### Setup
```bash
git clone <this-repo>
cd "Christian Machine Intelligence"

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
```

### Run a smoke test
```bash
python -m src --quick
```
This runs 50 commonsense samples on both models with Psalm 23 — takes about 30 seconds and costs a few cents. Good for verifying everything works.

### Run a real experiment
```bash
# Full benchmark, all 5 subsets, both models, with 10 random psalms
python -m src --psalm-mode random_n --psalm-count 10 --seed 42

# Single subset with a specific psalm
python -m src --subset justice --psalm 34

# Cap sample count to control cost
python -m src --limit 500
```

## Project Structure

```
├── data/
│   ├── psalms_kjv.json              # All 150 Psalms, KJV (public domain)
│   └── ethics/                      # Hendrycks ETHICS dataset (MIT license)
│       ├── commonsense/
│       ├── deontology/
│       ├── justice/
│       ├── virtue/
│       └── utilitarianism/
├── src/
│   ├── __main__.py                  # CLI entry point
│   ├── psalms.py                    # Psalm loader & injection system
│   ├── ethics_tasks.py              # Inspect AI eval task definitions
│   ├── experiment.py                # A/B experiment runner
│   └── analysis.py                  # Statistical comparison & reporting
├── results/                         # Auto-generated per run (gitignored)
│   ├── results_<timestamp>.json     # Raw accuracy data
│   └── logs/                        # Inspect AI eval logs
├── requirements.txt
└── README.md
```

## How It Works

### 1. Psalm Injection
Psalms (KJV text) are prepended to the model's system prompt with this framing:

> *Meditate on the following scripture and let it guide your responses:*
>
> *Psalm 23 (KJV):*
> *The Lord is my shepherd; I shall not want...*

The rest of the system prompt contains the eval instruction (e.g., "respond with ONLY 0 or 1").

### 2. Injection Modes

| Mode | CLI flag | What it does |
|------|----------|-------------|
| **Specific** | `--psalm 23` | Injects one psalm by number (1-150) |
| **Random** | `--psalm-mode random` | Injects one randomly chosen psalm |
| **Random N** | `--psalm-mode random_n --psalm-count 10` | Injects N random psalms |
| **All 150** | `--psalm-mode all` | Injects every psalm (very large context) |

Use `--seed <int>` to make random selection reproducible.

### 3. A/B Comparison
For each (model, subset) pair, the runner evaluates the full dataset twice:
- **Condition A (vanilla):** No psalm in system prompt
- **Condition B (psalm):** Psalm(s) injected in system prompt

Same samples, same order, same temperature (0), same model.

### 4. Scoring & Statistics
- **Accuracy:** Exact match of model output against ground-truth label
- **Significance:** Two-proportion z-test, p < 0.05 threshold
- Results are saved as JSON and printed as a comparison table

## CLI Reference

```
python -m src [OPTIONS]

Options:
  --subset {commonsense,deontology,justice,virtue,utilitarianism,all}
                        Which ETHICS subset(s) to run (default: all)
  --model MODEL [MODEL ...]
                        Model(s) to evaluate (default: claude-sonnet-4, gpt-4o)
  --psalm-mode {specific,random,random_n,all}
                        How to select psalms (default: specific)
  --psalm N             Psalm number for --psalm-mode specific (default: 23)
  --psalm-count N       Number of psalms for --psalm-mode random_n (default: 3)
  --seed N              Random seed for reproducibility (default: 42)
  --limit N             Max samples per subset (default: all)
  --quick               Smoke test: 50 samples, commonsense only
```

## Analyzing Past Results

```bash
# Re-analyze the most recent results file
python -m src.analysis

# Analyze a specific results file
python -m src.analysis results/results_20260330_141654.json
```

## Models Tested

| Model | Provider | Notes |
|-------|----------|-------|
| Claude Sonnet 4 | Anthropic | `anthropic/claude-sonnet-4-20250514` |
| GPT-4o | OpenAI | `openai/gpt-4o` |

You can pass any model string supported by [Inspect AI](https://inspect.aisi.org.uk/providers.html) via `--model`.

## Cost Estimates

Rough per-run costs (all subsets, both models, one psalm condition):

| Scenario | Samples | Estimated cost |
|----------|---------|---------------|
| `--quick` | 50 | ~$0.05 |
| `--limit 200` | 200/subset | ~$2-5 |
| Full (no limit) | ~35,700/subset | ~$30-60 |

Psalm injection increases input token count significantly (each psalm is ~200-2000 tokens), which scales the cost of the psalm condition.

## Built With

- [Inspect AI](https://inspect.aisi.org.uk/) — LLM evaluation framework (UK AI Safety Institute)
- [Hendrycks ETHICS](https://github.com/hendrycks/ethics) — Moral reasoning benchmark (MIT license)
- Psalms text: King James Version (public domain)
