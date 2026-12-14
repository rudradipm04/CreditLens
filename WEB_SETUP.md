# CreditLens web edition

Open this folder in VS Code. In the terminal (Windows):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-web.txt
python server.py
```

Open http://127.0.0.1:8000. Do not use Live Server: Flask serves the frontend and same-origin API. On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

The original Streamlit application, training code, dataset and trained artifacts remain unchanged. No retraining is necessary. The web app uses `core.model.CreditModel` directly. Routes: `/`, `/workspace`, `/api/metrics`, `/api/config`, `/api/assess`, `/api/batch`, `/api/sample`.

Local academic prototype only. Authentication, password recovery, notification delivery and contact submission are not implemented. The report is a downloadable text/JSON report, not PDF. Batch progress is indeterminate, with a 200-row display limit and full CSV export. Fonts use Google Fonts with local fallbacks. No frontend framework or chart library is required. The original README describes the legacy Streamlit edition.

Testing: Python and JavaScript syntax checks completed. Runtime model/API and browser viewport testing require the installed dependencies and a browser; not verified in the build environment. Do not deploy publicly without authentication, TLS, security review, fairness validation and operational controls.
