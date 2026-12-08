# Streamlit Cloud deployment

Deploy the `deploy/streamlit-demo` branch of this repository from Streamlit Community Cloud. Use `app_streamlit.py` for the main file, Python 3.12, and no secrets. Choose a public app URL only after the deploy form confirms availability.

The public demo uses the tracked fine-tuned LoRA adapter with the public T5-Small base model. The first correction downloads the base model. It is cached for that process, and may reload after the free host sleeps or restarts. It does not require any API key or training dataset.

For an end-to-end test, paste `He go to school every day.` and select **Fix Grammar**. Check that the output is `He goes to school every day.`, the difference highlights are shown, and the download provides the corrected text. Try **Clear**, one built-in example, and the built-in Evaluation Dashboard test.

The public dashboard caps CSV size and row count, and reports ROUGE-L, BLEU, exact match, and character edit distance. It omits BERTScore so the app doesn't need to load a second neural model on the free tier. This deployment branch does not alter the training scripts or adapter weights.
