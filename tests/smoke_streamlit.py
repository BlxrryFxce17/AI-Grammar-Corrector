"""Check the Streamlit entry point with actual model inference."""
from streamlit.testing.v1 import AppTest


def launch():
    return AppTest.from_file("app_streamlit.py", default_timeout=180).run()


def submit(app, text):
    app.text_area[0].set_value(text)
    return app.button(key="fix").click().run(timeout=180)


if __name__ == "__main__":
    app = launch()
    assert not app.exception
    app = submit(app, "He go to school every day.")
    assert app.text_area[1].value == "He goes to school every day."
    assert not app.error and not app.exception
    app.text_area[0].set_value("A different sentence.").run()
    assert len(app.text_area) == 1, "stale output after input changed"
    app = submit(app, "")
    assert len(app.text_area) == 1 and app.info
    app = submit(app, "The invoice total are ₹2,450.75.")
    assert app.text_area[1].value == "The invoice total is ₹2,450.75."
    assert app.warning and not app.exception
    app = submit(app, ("Very small " * 70).strip())
    assert any("too long" in w.value for w in app.warning)
    assert len(app.text_area) == 1
    app = submit(app, "Please do not guess my password.")
    assert app.text_area[1].value == "Please do not guess my password."
    app.button(key="clear").click().run()
    assert len(app.text_area) == 1 and app.text_area[0].value == ""
    next(b for b in app.button if b.label == "She don’t likes watch movie at night.").click().run()
    assert len(app.text_area) == 2 and app.text_area[0].value
    app.radio[0].set_value("📊 Evaluation Dashboard").run()
    next(b for b in app.button if "Run Evaluation" in b.label).click().run(timeout=180)
    assert app.success and not app.exception and not app.error
    print("Streamlit smoke test passed: inference, edits, blank, currency, length, no change, Clear, examples and dashboard.")
