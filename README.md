<div align="center">
  <h1>AI Grammar Corrector</h1>
  <p>Review suggested edits to short English text with a fine-tuned T5-Small model and a side-by-side Streamlit editor.</p>
  <p>
    <a href="https://akash-ai-grammar-main.streamlit.app/"><img src="https://img.shields.io/badge/Live_Demo-FF4B4B?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white" alt="Live Demo" /></a>
    <a href="#run-locally"><img src="https://img.shields.io/badge/Run_Locally-1D4ED8?style=for-the-badge" alt="Run Locally" /></a>
    <a href="#small-evaluation-not-an-accuracy-claim"><img src="https://img.shields.io/badge/Benchmark-334155?style=for-the-badge" alt="Benchmark" /></a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Hugging_Face-C47F00?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face" />
  </p>
</div>

---

Try **He go to school every day.** → **He goes to school every day.**

## What the demo does

- Runs inference on CPU with the adapter in [`grammar_model_lora/`](grammar_model_lora/) and the public [T5-Small base model](https://huggingface.co/google-t5/t5-small). No API key or training data is needed to use the editor.
- Keeps numbers, supported currency amounts, URLs, email addresses, and simple IDs intact. If the model drops one of the supported currency symbols but keeps the exact amount, the app restores the symbol. If another protected value changes, the app keeps the original and explains why.
- Clears old suggestions after the input changes. An unchanged suggestion does **not** mean the input is error-free.
- Provides a small evaluation dashboard. Try the built-in rows or upload a UTF-8 CSV with `Input,Expected` headers (up to 20 rows and 100 KB). It reports exact match, ROUGE-L, BLEU, and character edit distance; those measure reference similarity, not grammatical correctness. The public app does not load a separate BERTScore model.

## Small evaluation, not an accuracy claim

We manually wrote and froze 95 synthetic English examples before deriving the editor safeguard: [71 development cases](benchmarks/development.tsv) and [24 holdout cases](benchmarks/holdout.tsv). The test covers agreement, tense, articles, prepositions, pronouns, word order, countability, punctuation, spelling, capitalization, clean sentences, fragments, protected literals, meaning checks, and short multi-sentence input.

| Approach | Development (71) | Holdout (24) |
| --- | ---: | ---: |
| Return the input unchanged | 19 | 11 |
| T5-Small + LoRA, before literal safeguards | 44 | 17 |
| Same model, with literal safeguards | **45** | **17** |

A match means the output equaled one of the supplied acceptable strings after trimming surrounding whitespace. The guarded editor left all 30 already-acceptable inputs in these two samples unchanged. The one development gain was a grammar correction that retained the original rupee symbol. The samples are small and non-random, valid alternatives can be missed by exact matching, and the holdout is separate from the examples used to refine the safeguard, not proof of disjointness from all historical training text.

The model handled simple agreement and the short multi-sentence examples better than articles, capitalization, and indirect-question word order on these samples. It can miss errors, make incomplete corrections, or alter a phrase's meaning. The safeguard protects specific literals, not every name, fact, or negation. This is an English demo, not a spell checker, translator, or fact checker. Review outputs before using them and avoid submitting private text to the public host.

## Run locally

Use Python 3.12. The first real correction downloads the public base checkpoint (approximately 242 MB); Streamlit caches the loaded model per process. The free host may sleep when idle, so the first request after waking may be slower.

```bash
git clone https://github.com/BlxrryFxce17/AI-Grammar-Corrector.git
cd AI-Grammar-Corrector
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app_streamlit.py
```

Windows PowerShell activation: `.\.venv\Scripts\Activate.ps1`.

The editor allows up to 1,000 characters and 128 model input tokens, including the training prefix and special tokens. Longer prose should be split into smaller sections. It uses deterministic beam search and the same `fix: ` prefix as the original training script, [`fine_tune_grammer_t5.py`](fine_tune_grammer_t5.py). The training script and adapter weights were not changed by these editor updates. Its separate optional dependencies are listed in `requirements-training.txt`.

## Reproduce the checks

```bash
python -m unittest discover -s tests
python -m tests.smoke_streamlit
python benchmarks/evaluate.py --split holdout --mode noop
python benchmarks/evaluate.py --split holdout --mode model
python benchmarks/evaluate.py --split holdout --mode guarded --output holdout-results.json
```

Use `--split development` for the larger sample. The smoke test uses the actual model and checks a correction, numbers and currency, a blank, a long input, stale output after editing, unchanged text, Clear, an example, and the dashboard.

[Deployment notes](STREAMLIT_DEPLOY.md) · [Original editor screenshot](img/streamlit_ui_screenshot.png)
