# Streamlit Cloud deployment

Deploy `BlxrryFxce17/AI-Grammar-Corrector` from branch `main`, entry point `app_streamlit.py`, using Python 3.12. No secrets are required. The public app is intended to use `akash-ai-grammar-corrector.streamlit.app`.

The app loads the tracked LoRA adapter and a pinned, public T5-Small base checkpoint. The first submitted correction can take longer on a fresh process. The model is cached until the process restarts. On the public deployment, the dashboard is capped at 20 rows and does not load a separate BERTScore model.

To smoke-test the live editor, paste `He go to school every day.` and select **Fix Grammar**. Confirm the output is `He goes to school every day.`, inspect the differences and download controls, and run the built-in dashboard sample. Try `The invoice total are ₹2,450.75.` to confirm the amount and original currency survive correction. Confirm that the correct URL opens without signing into Streamlit.

GitHub coordinates (owner, repository, branch, and entry point) identify a Streamlit app. To migrate branches, verify a new deployment before releasing the existing subdomain. See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
