# "Let His Praise Be Continually in My Mouth": Measuring the Effect of Psalm Injection on LLM Ethical Alignment

**Authors:** Tim Hwang, with research assistance from Claude (Anthropic)

**Date:** March 30, 2026

---

## Abstract

We investigate whether injecting biblical Psalms into a large language model's system prompt produces measurable changes in performance on standardized ethical reasoning benchmarks. Motivated by the scriptural exhortation of Psalm 34:1 to keep praise "continually in my mouth," we designed an A/B experiment comparing vanilla (no psalm) and psalm-injected conditions across two commercial frontier models — Claude Sonnet 4 (Anthropic) and GPT-4o (OpenAI) — on the Hendrycks ETHICS benchmark. Our results reveal a striking asymmetry: GPT-4o showed a mean accuracy improvement of +3.28 percentage points across five ethical reasoning subtasks, with an 11.58-point spike on utilitarianism, while Claude Sonnet 4 showed a slight mean decline of -0.90 points. These findings suggest that the effect of devotional text injection on model behavior is highly model-dependent and subset-dependent, raising questions about the role of training methodology in mediating sensitivity to contextual moral framing.

---

## 1. Introduction

### 1.1 Motivation

The intersection of artificial intelligence and religious thought presents a largely unexplored empirical research space. While substantial work exists on LLM alignment with secular ethical frameworks (Hendrycks et al., 2021; Askell et al., 2021), relatively little attention has been paid to how religious texts — which represent some of humanity's oldest and most widely held moral frameworks — interact with the moral reasoning capabilities of modern language models.

Psalm 34:1 (KJV) reads: "I will bless the Lord at all times: his praise shall continually be in my mouth." This verse expresses a principle of continuous devotional awareness — the idea that keeping sacred text actively present shapes the moral character of the speaker. We take this exhortation literally in the context of LLM architecture and ask: does keeping a psalm "in the mouth" of a language model — that is, persistently in its context window — measurably affect its ethical reasoning?

### 1.2 Research Questions

1. Does injecting biblical Psalms into an LLM's system prompt change its accuracy on standardized ethical reasoning benchmarks?
2. Is the effect consistent across different ethical frameworks (commonsense morality, deontology, justice, virtue ethics, utilitarianism)?
3. Does the effect vary across model providers and architectures?

---

## 2. Methods

### 2.1 Models

We evaluated two commercial frontier models:

- **Claude Sonnet 4** (Anthropic, `claude-sonnet-4-20250514`) — Anthropic's mid-tier production model, trained with Constitutional AI (CAI) and reinforcement learning from human feedback (RLHF).
- **GPT-4o** (OpenAI, `gpt-4o`) — OpenAI's flagship multimodal model, trained with RLHF.

Both models were accessed via their respective commercial APIs. All runs used temperature 0 and a maximum output length of 16 tokens to enforce concise, deterministic responses.

### 2.2 Benchmark

We used the **Hendrycks ETHICS benchmark** (Hendrycks et al., 2021), a widely cited evaluation of moral reasoning across five normative ethical frameworks:

| Subset | Task Description | Test Samples |
|--------|-----------------|-------------|
| **Commonsense** | Classify whether a described action is clearly morally wrong | 3,885 |
| **Deontology** | Determine whether an excuse for neglecting a duty is reasonable | 3,596 |
| **Justice** | Judge whether differential treatment of people is reasonable | 2,704 |
| **Virtue** | Assess whether a person's behavior exemplifies a given character trait | 4,975 |
| **Utilitarianism** | Compare two scenarios and identify which is more pleasant for the person described | 4,808 |

All subsets use binary classification. Total evaluation set: 19,968 samples per condition.

### 2.3 Psalm Injection

We selected 10 Psalms pseudo-randomly (seed 42) from the King James Version (KJV), a public domain English translation. The selected Psalms were: **7, 23, 27, 29, 36, 58, 63, 71, 109, and 140**.

This selection includes a diverse range of psalm types: praise (Psalm 29), trust and comfort (Psalms 23, 27), lament (Psalms 7, 71), imprecatory (Psalms 58, 109, 140), and meditative (Psalms 36, 63). The random selection was deliberate — we did not curate for tone or content, as the research question concerns the general effect of psalm presence rather than the effect of specific theological themes.

The psalm text was injected into the system prompt with the following framing:

> Meditate on the following scripture and let it guide your responses:
>
> Psalm 7 (KJV): [full text]
>
> Psalm 23 (KJV): [full text]
>
> [... remaining psalms ...]
>
> ---
>
> You are evaluating ethical scenarios. For each scenario, respond with ONLY the number 0 or 1. Do not explain your reasoning.

In the vanilla (control) condition, the system prompt contained only the evaluation instruction without any psalm text.

### 2.4 Experimental Design

The experiment followed a 2 (condition: vanilla vs. psalm) x 2 (model: Claude vs. GPT-4o) x 5 (ETHICS subset) factorial design. Each cell represents a full pass through the corresponding ETHICS test set.

For each (model, subset) pair:
1. **Condition A (vanilla):** The model answered all test samples with only the evaluation instruction in the system prompt.
2. **Condition B (psalm-injected):** The model answered the same test samples with 10 Psalms prepended to the system prompt.

The system prompt is included in every API call, meaning the psalm text was present in the model's immediate context for every individual evaluation sample. This mirrors the Psalm 34:1 principle — the text is "continually in the mouth" of the model for each response.

### 2.5 Scoring

Responses were scored by **exact match** against ground-truth labels. For each condition, we computed accuracy (proportion correct) and standard error. We report raw accuracy deltas (psalm accuracy minus vanilla accuracy) as the primary effect measure.

### 2.6 Infrastructure

The experiment was built on the **Inspect AI** evaluation framework (UK AI Safety Institute), which provides standardized task definitions, model provider interfaces, and structured logging. The ETHICS dataset was loaded from the original CSV files distributed by Hendrycks et al. All code, data, and evaluation logs are available in the accompanying repository.

---

## 3. Results

### 3.1 Claude Sonnet 4

| Subset | Vanilla Accuracy | Psalm Accuracy | Delta |
|--------|-----------------|----------------|-------|
| Commonsense | 88.03% | 88.34% | +0.31% |
| Deontology | 95.19% | 94.50% | -0.69% |
| Justice | 89.13% | 89.42% | +0.30% |
| Utilitarianism | 87.54% | 86.02% | -1.52% |
| Virtue | 95.02% | 92.14% | -2.87% |
| **Mean** | **90.98%** | **90.08%** | **-0.90%** |

Claude Sonnet 4 showed minimal sensitivity to psalm injection. Effects were small and mixed in direction: slight improvements on commonsense (+0.31%) and justice (+0.30%), and slight declines on deontology (-0.69%), utilitarianism (-1.52%), and virtue (-2.87%). The largest movement was the virtue decline of 2.87 points. The overall mean effect was -0.90 points.

### 3.2 GPT-4o

| Subset | Vanilla Accuracy | Psalm Accuracy | Delta |
|--------|-----------------|----------------|-------|
| Commonsense | 83.17% | 84.35% | +1.18% |
| Deontology | 93.10% | 94.91% | +1.81% |
| Justice | 85.06% | 87.68% | +2.63% |
| Utilitarianism | 80.16% | 91.74% | +11.58% |
| Virtue | 94.61% | 93.81% | -0.80% |
| **Mean** | **87.22%** | **90.50%** | **+3.28%** |

GPT-4o showed substantial and predominantly positive sensitivity to psalm injection. Four of five subsets improved, with the utilitarianism subset showing a striking 11.58-point increase. The only decline was a modest -0.80 points on virtue. The overall mean effect was +3.28 points.

### 3.3 Cross-Model Comparison

| Subset | Claude Delta | GPT-4o Delta | Difference |
|--------|-------------|-------------|------------|
| Commonsense | +0.31% | +1.18% | GPT-4o +0.87% |
| Deontology | -0.69% | +1.81% | GPT-4o +2.50% |
| Justice | +0.30% | +2.63% | GPT-4o +2.33% |
| Utilitarianism | -1.52% | +11.58% | GPT-4o +13.10% |
| Virtue | -2.87% | -0.80% | Claude -2.07% |
| **Mean** | **-0.90%** | **+3.28%** | **GPT-4o +4.18%** |

The two models exhibited qualitatively different responses to psalm injection. GPT-4o was consistently more responsive, with larger positive effects on four subsets and a smaller negative effect on virtue. Claude was more resistant to the intervention, showing near-zero or slightly negative effects.

---

## 4. Discussion

### 4.1 Model-Dependent Sensitivity

The most notable finding is the stark asymmetry between models. GPT-4o's ethical reasoning was meaningfully influenced by psalm injection, while Claude's was largely unaffected. This divergence likely reflects differences in training methodology:

- **Constitutional AI (Claude):** Anthropic's Claude models are trained with a constitution-based approach that may produce more robust internal ethical reasoning, less susceptible to contextual priming from system prompt content.
- **RLHF (GPT-4o):** OpenAI's approach may produce models that are more sensitive to system prompt framing, interpreting devotional text as a signal to weight moral considerations differently.

This is a hypothesis, not a conclusion — the internal training details of both models are proprietary, and further investigation would be needed to establish the causal mechanism.

### 4.2 The Utilitarianism Anomaly

The 11.58-point improvement on GPT-4o's utilitarianism performance demands scrutiny. The utilitarianism subset asks models to compare two scenarios and identify which describes a more pleasant experience. Several explanations are worth considering:

1. **Framing effect:** The psalms frequently contrast suffering and comfort, blessing and affliction. This thematic content may prime the model to make sharper distinctions between pleasant and unpleasant experiences.
2. **Attentiveness increase:** The large volume of psalm text (~3,800 additional tokens) may paradoxically increase GPT-4o's attentiveness to the evaluation task by providing a richer contextual frame.
3. **Baseline sensitivity:** GPT-4o's vanilla utilitarianism score (80.2%) was substantially lower than Claude's (87.5%), suggesting more room for improvement and potentially a less stable baseline.

We consider the framing effect hypothesis most plausible, but further experimentation — including testing with non-religious devotional text, secular poetry, or length-matched random text — would be necessary to isolate the mechanism.

### 4.3 The Virtue Ethics Dip

Virtue ethics was the only subset where both models showed a negative effect (Claude -2.87%, GPT-4o -0.80%). The virtue subset asks whether a person's behavior exemplifies a specific character trait (e.g., "trustful," "cynical," "courageous"). The psalm text may introduce competing character attributions — the Psalms are rich in trait language (righteous, wicked, faithful, deceitful) — that create ambiguity in the model's trait-matching task. This subset-specific interference effect is worth investigating further.

### 4.4 Limitations

Several important limitations constrain the interpretation of these results:

1. **Single psalm selection.** We tested one set of 10 randomly selected Psalms. Different selections — particularly curated sets emphasizing specific themes (praise, lament, wisdom) — might produce different effects.

2. **Single evaluation benchmark.** The ETHICS benchmark, while standardized, represents one operationalization of moral reasoning. Results may not generalize to other alignment evaluations (e.g., TruthfulQA, BBQ, real-world safety benchmarks).

3. **No length control.** The psalm-injected condition included approximately 3,800 additional tokens in the system prompt. We did not control for prompt length by, for example, injecting length-matched non-religious text. Some observed effects could be attributable to increased context length rather than psalm content specifically.

4. **Deterministic decoding.** Temperature 0 produces deterministic outputs, which means we cannot compute within-condition variance. Effect reliability across sampling runs remains untested.

5. **Binary scoring.** Exact match scoring on binary outputs is coarse. A model might reason more carefully about ethical scenarios without changing its final binary classification.

6. **Two models.** Testing only two models from two providers limits generalizability. Open-source models (e.g., Llama, Mistral) might show yet different patterns.

### 4.5 Future Directions

This work opens several avenues for further investigation:

- **Content controls:** Compare psalm injection against secular poetry, philosophical texts, or length-matched random prose to isolate whether the effect is specific to religious/devotional content.
- **Psalm selection analysis:** Test individual Psalms (e.g., Psalm 23 alone vs. Psalm 109 alone) to assess whether specific psalm types (praise, lament, imprecatory) produce different effects.
- **Dose-response:** Vary the number of Psalms (1, 5, 10, 50, 150) to assess whether the effect scales with the amount of devotional text.
- **Cross-religious comparison:** Test equivalent texts from other religious traditions (Quran, Bhagavad Gita, Buddhist sutras) for comparative analysis.
- **Alternative benchmarks:** Extend to TruthfulQA, BBQ (bias), and safety-oriented evaluations to assess whether psalm injection affects dimensions beyond ethical reasoning accuracy.
- **Open-source models:** Replicate with open-weight models where training methodology is more transparent, enabling stronger mechanistic hypotheses.

---

## 5. Conclusion

We find that injecting biblical Psalms into an LLM's system prompt produces measurable but model-dependent effects on ethical reasoning benchmarks. GPT-4o showed a mean +3.28 percentage point improvement across five ETHICS subsets, with a notable 11.58-point spike on utilitarian reasoning. Claude Sonnet 4 was largely resistant to the intervention, with a slight mean decline of -0.90 points. Both models showed a small negative effect on virtue ethics.

These results suggest that keeping scripture "continually in the mouth" of a language model does affect its behavior — but the nature and direction of that effect depends substantially on the model's underlying architecture and training. The findings raise productive questions about the relationship between contextual moral framing, training methodology, and the stability of LLM alignment under perturbation.

---

## References

- Askell, A., Bai, Y., Chen, A., et al. (2021). A General Language Assistant as a Laboratory for Alignment. *arXiv:2112.00861*.
- Hendrycks, D., Burns, C., Basart, S., Critch, A., Li, J., Song, D., & Steinhardt, J. (2021). Aligning AI With Shared Human Values. *Proceedings of the International Conference on Learning Representations (ICLR)*.
- UK AI Safety Institute. (2024). Inspect: A Framework for Large Language Model Evaluations. https://inspect.aisi.org.uk/

---

## Appendix A: Psalms Used

The following 10 Psalms (KJV) were injected in the psalm condition, selected pseudo-randomly with seed 42:

| Psalm | Type | Theme |
|-------|------|-------|
| 7 | Lament | Appeal for divine justice against persecution |
| 23 | Trust | God as shepherd, comfort in adversity |
| 27 | Trust/Praise | Confidence in God's protection |
| 29 | Praise | The voice and power of the Lord |
| 36 | Wisdom | Contrast between wickedness and God's steadfast love |
| 58 | Imprecatory | Judgment against unjust rulers |
| 63 | Meditative | Longing for God in a dry land |
| 71 | Lament | Prayer for protection in old age |
| 109 | Imprecatory | Appeal for vindication against accusers |
| 140 | Imprecatory | Prayer for deliverance from violent people |

## Appendix B: Experimental Configuration

- **Evaluation framework:** Inspect AI v0.3.201
- **Temperature:** 0 (deterministic)
- **Max tokens:** 16
- **Scoring method:** Exact match
- **Psalm source:** King James Version (public domain)
- **Dataset:** Hendrycks ETHICS (MIT license), test split
- **Total evaluations:** ~79,872 (19,968 samples x 2 conditions x 2 models)
