# Support Ticket Routing (Banking77)

Routing customer-support messages to the right intent, using five confusable
transfer-related intents from [Banking77](https://huggingface.co/datasets/PolyAI/banking77).
Three approaches are compared:

1. **Baseline:** TF-IDF + logistic regression.
2. **LLM:** Llama 3.2 3B (`llama3.2:3b`) run locally via [Ollama](https://ollama.com), with three prompt versions
   (v1 label only, v2 label definitions, v3 definitions + JSON output with an "unsure" option).
3. **Hybrid:** use the baseline when it is confident, otherwise fall back to the LLM (v3).

Train/validation/test splits are built once; the test set is frozen (`test_set.csv`) and evaluated a single time.
Prompt and threshold choices were made on validation data.

## Results

| System | Val acc | Test acc |
|---|---|---|
| **TF-IDF + LogReg (baseline)** | 0.860 | **0.880** |
| LLM, prompt v1 | 0.700 | 0.688 |
| LLM, prompt v2 | 0.680 | 0.720 |
| LLM, prompt v3 | 0.720 | 0.680 |
| Hybrid (threshold 0.6, 70% routed to LLM) | – | 0.712 |
| Hybrid (threshold 0.8, 98% routed to LLM) | – | 0.680 |

Takeaways:

- The baseline wins. On the examples the hybrid routes to the LLM, the LLM is less accurate than the baseline
  (59% vs 83% at threshold 0.6), so the hybrid only loses accuracy.
- Baseline confidence is low overall (median 0.50), since the intents are near-duplicates. Low confidence
  marks close calls between similar intents rather than clear baseline errors. When the baseline *is*
  confident (>= 0.6) it was 100% accurate on the 37 test examples that cleared the bar, so
  reject-and-escalate to a human is more promising than LLM fallback.
- Some remaining errors are label noise, e.g. "How long does it take for a transfer to get to a recipient?"
  is labeled `transfer_not_received_by_recipient`.
- The three prompt versions differ by only 2-4 validation points on 50 examples, which is within noise.
  v3 was best on validation (0.72), but v2 scored highest on the frozen test set (0.72 vs 0.68 for v3), so the
  prompt ranking is within noise on 50 validation examples and should not be read as a real preference.

![Confusion matrix](confusion_matrix.png)

## Files

- `ticket_routing.ipynb`: full pipeline (data, baseline, LLM prompts, hybrid)
- `test_set.csv`: frozen test split
- `llm_cache.csv`: cached LLM outputs, so the notebook re-runs without calling Ollama
- `prompt_log.csv`: per-prompt accuracy and example mistakes
- `confusion_matrix.png`: baseline confusion matrix

## Running

```bash
pip install scikit-learn pandas datasets ollama jupyter
ollama pull llama3.2:3b
jupyter notebook ticket_routing.ipynb
```
