# HC-02 CarePlan MVP

## Windows setup
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, add your Gemini API key, then:
```powershell
streamlit run app.py
```

This MVP supports selectable-text PDFs. Scanned PDFs need OCR, not included here.
Automated checks are preliminary and do not prove clinical faithfulness. Human review is required.
Use synthetic summaries for demos. Integrate the official dataset, glossary, drug reference, gold examples and evaluate.py when provided.
