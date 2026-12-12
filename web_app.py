import os
import io
import time
import uuid
import base64
import secrets
from typing import Dict, Any
import pandas as pd
import numpy as np
from fastapi import FastAPI, Request, Form, UploadFile, File, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Import Twoich klas analitycznych z pliku main.py
from main import (
    DataIngestionModule,
    FairnessAuditorModule,
    MitigationEngine,
    VisualizationSubsystem,
    HypothesisTester
)

# ==============================================================================
# KONFIGURACJA BEZPIECZEŃSTWA (ZMIENNE ŚRODOWISKOWE)
# ==============================================================================
APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "ZmienToHaslo2026!")
SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_hex(32))
SESSION_MAX_AGE = 3600 * 8  # 8 godzin

serializer = URLSafeTimedSerializer(SECRET_KEY)
app = FastAPI(title="Medical EHR Bias Auditor", docs_url=None, redoc_url=None)

# Prosta ochrona przed Brute-Force (IP -> [liczba_prób, czas_ostatniej_próby])
FAILED_LOGINS: Dict[str, list] = {}
MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 300


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def verify_session(request: Request) -> str:
    token = request.cookies.get("session_token")
    if not token:
        raise HTTPException(status_code=401, detail="Brak autoryzacji")
    try:
        data = serializer.loads(token, max_age=SESSION_MAX_AGE)
        return data["user"]
    except (BadSignature, SignatureExpired):
        raise HTTPException(status_code=401, detail="Sesja wygasła")


# ==============================================================================
# SZABLONY HTML (NOWOCZESNY INTERFEJS TAILWIND CSS)
# ==============================================================================

LOGIN_HTML = """
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Logowanie | System Audytu Biasu EHR</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-900 min-h-screen flex items-center justify-center p-4">
    <div class="max-w-md w-full bg-slate-800 border border-slate-700 rounded-2xl shadow-2xl p-8">
        <div class="text-center mb-8">
            <div class="inline-flex items-center justify-center w-14 h-14 rounded-xl bg-indigo-600/20 text-indigo-400 mb-4 border border-indigo-500/30">
                <svg class="w-8 h-8" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"/>
                </svg>
            </div>
            <h1 class="text-2xl font-bold text-white">Medical AI Fairness</h1>
            <p class="text-slate-400 text-sm mt-1">Zaloguj się, aby uzyskać dostęp do audytora EHR</p>
        </div>
        {error_block}
        <form method="POST" action="/login" class="space-y-5">
            <div>
                <label class="block text-sm font-medium text-slate-300 mb-1.5">Login</label>
                <input type="text" name="username" required autocomplete="username"
                    class="w-full px-4 py-2.5 bg-slate-900/80 border border-slate-600 rounded-lg text-white focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 outline-none transition">
            </div>
            <div>
                <label class="block text-sm font-medium text-slate-300 mb-1.5">Hasło</label>
                <input type="password" name="password" required autocomplete="current-password"
                    class="w-full px-4 py-2.5 bg-slate-900/80 border border-slate-600 rounded-lg text-white focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 outline-none transition">
            </div>
            <button type="submit"
                class="w-full py-2.5 px-4 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold rounded-lg shadow-lg shadow-indigo-600/30 transition duration-150">
                Zaloguj się bezpiecznie
            </button>
        </form>
    </div>
</body>
</html>
"""

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Panel Audytu Biasu EHR</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-800 min-h-screen flex flex-col">
    <!-- Nawigacja -->
    <nav class="bg-slate-900 text-white border-b border-slate-800 sticky top-0 z-50">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
            <div class="flex items-center space-x-3">
                <span class="bg-indigo-600 p-2 rounded-lg font-bold text-sm">EHR</span>
                <span class="font-semibold text-lg tracking-tight">System Audytu i Redukcji Biasu Algorytmicznego</span>
            </div>
            <div class="flex items-center space-x-4">
                <span class="text-xs text-slate-400 bg-slate-800 px-3 py-1.5 rounded-full border border-slate-700">Sesja chroniona</span>
                <a href="/logout" class="text-sm text-rose-400 hover:text-rose-300 font-medium transition">Wyloguj</a>
            </div>
        </div>
    </nav>

    <!-- Główny kontener -->
    <main class="max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 flex-1 grid grid-cols-1 lg:grid-cols-12 gap-8">

        <!-- LEWY PANEL: KONFIGURACJA -->
        <div class="lg:col-span-4 space-y-6">
            <div class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                <h2 class="text-base font-bold text-slate-900 uppercase tracking-wider mb-4 flex items-center">
                    <span class="w-6 h-6 rounded-full bg-indigo-100 text-indigo-700 text-xs flex items-center justify-center mr-2">1</span>
                    Zbiór danych medycznych (CSV)
                </h2>
                <label class="block w-full cursor-pointer border-2 border-dashed border-slate-300 hover:border-indigo-500 rounded-xl p-5 text-center transition bg-slate-50/50">
                    <input type="file" id="csvFile" accept=".csv" class="hidden" onchange="inspectCSV()">
                    <svg class="mx-auto h-8 w-8 text-slate-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"/>
                    </svg>
                    <span id="fileNameLabel" class="text-sm font-medium text-indigo-600">Kliknij, aby wybrać plik CSV</span>
                    <p class="text-xs text-slate-400 mt-1">Obsługiwane separatory: przecinek oraz średnik</p>
                </label>
            </div>

            <div class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6 space-y-4">
                <h2 class="text-base font-bold text-slate-900 uppercase tracking-wider mb-2 flex items-center">
                    <span class="w-6 h-6 rounded-full bg-indigo-100 text-indigo-700 text-xs flex items-center justify-center mr-2">2</span>
                    Konfiguracja atrybutów
                </h2>

                <div>
                    <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Cecha chroniona (np. płeć, rasa)</label>
                    <select id="protectedCol" onchange="updateProtectedValues()" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-white focus:ring-2 focus:ring-indigo-500 outline-none"></select>
                </div>

                <div>
                    <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Wartość grupy uprzywilejowanej (= 1)</label>
                    <select id="privilegedVal" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-white focus:ring-2 focus:ring-indigo-500 outline-none"></select>
                </div>

                <hr class="border-slate-100">

                <div>
                    <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Zmienna docelowa / diagnoza (Target)</label>
                    <select id="targetCol" onchange="updateTargetValues()" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-white focus:ring-2 focus:ring-indigo-500 outline-none"></select>
                </div>

                <div>
                    <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Wartość pozytywna diagnozy (= 1)</label>
                    <select id="positiveTargetVal" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-white focus:ring-2 focus:ring-indigo-500 outline-none"></select>
                </div>

                <hr class="border-slate-100">

                <div>
                    <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Model klasyfikacji</label>
                    <select id="modelChoice" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-white focus:ring-2 focus:ring-indigo-500 outline-none">
                        <option value="rf">Random Forest (Balanced)</option>
                        <option value="lr">Logistic Regression (Balanced)</option>
                    </select>
                </div>

                <button id="runBtn" onclick="runAnalysis()" disabled
                    class="w-full mt-4 py-3 px-4 bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-semibold rounded-xl shadow-md transition flex items-center justify-center space-x-2">
                    <span>Uruchom audyt i redukcję biasu</span>
                </button>
                <div id="statusMsg" class="text-xs text-center text-slate-500 pt-1"></div>
            </div>
        </div>

        <!-- PRAWY PANEL: WYNIKI I WYKRESY -->
        <div class="lg:col-span-8 space-y-6">
            <!-- Placeholder przed uruchomieniem -->
            <div id="emptyState" class="bg-white rounded-2xl border border-slate-200 p-12 text-center h-full flex flex-col items-center justify-center">
                <div class="w-16 h-16 bg-slate-100 rounded-full flex items-center justify-center text-slate-400 mb-4">
                    <svg class="w-8 h-8" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
                    </svg>
                </div>
                <h3 class="text-lg font-semibold text-slate-800">Gotowy do analizy danych klinicznych</h3>
                <p class="text-sm text-slate-500 max-w-md mt-2">Wgraj plik CSV po lewej stronie, wskaż cechę chronioną oraz zmienną docelową, aby uruchomić audyt sprawiedliwości i mitygację metodą Reweighing.</p>
            </div>

            <!-- Kontener wyników -->
            <div id="resultsContainer" class="hidden space-y-6">
                <!-- Podsumowanie zbioru -->
                <div id="datasetSummary" class="bg-slate-900 text-slate-200 rounded-2xl p-5 text-sm flex flex-wrap justify-between gap-4"></div>

                <!-- Karty Hipotez H1 i H2 -->
                <div id="hypothesesCards" class="grid grid-cols-1 md:grid-cols-2 gap-4"></div>

                <!-- Tabela metryk -->
                <div class="bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden">
                    <div class="px-6 py-4 border-b border-slate-100 bg-slate-50/50">
                        <h3 class="font-bold text-slate-800">Porównanie metryk klasyfikacji i sprawiedliwości</h3>
                    </div>
                    <div class="overflow-x-auto">
                        <table class="w-full text-sm text-left">
                            <thead class="text-xs text-slate-500 uppercase bg-slate-50 border-b border-slate-200">
                                <tr>
                                    <th class="px-4 py-3">Etap potoku</th>
                                    <th class="px-4 py-3">Accuracy</th>
                                    <th class="px-4 py-3">F1-Score</th>
                                    <th class="px-4 py-3">TPR (Czułość)</th>
                                    <th class="px-4 py-3">TNR (Swoistość)</th>
                                    <th class="px-4 py-3">SPD</th>
                                    <th class="px-4 py-3">DI</th>
                                    <th class="px-4 py-3">EOD</th>
                                </tr>
                            </thead>
                            <tbody id="metricsTableBody" class="divide-y divide-slate-100"></tbody>
                        </table>
                    </div>
                </div>

                <!-- Wykresy -->
                <div class="grid grid-cols-1 gap-6">
                    <div class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                        <h3 class="font-bold text-slate-800 mb-4">Kompromis: Dokładność vs Sprawiedliwość (Trade-Off)</h3>
                        <img id="imgTradeoff" class="w-full rounded-lg border border-slate-100" alt="Wykres Tradeoff">
                    </div>
                    <div class="bg-white rounded-2xl shadow-sm border border-slate-200 p-6">
                        <h3 class="font-bold text-slate-800 mb-4">Porównanie kluczowych wskaźników przed i po mitygacji</h3>
                        <img id="imgComparison" class="w-full rounded-lg border border-slate-100" alt="Wykres Porównania">
                    </div>
                </div>
            </div>
        </div>
    </main>

    <script>
        let schemaData = {};

        async function inspectCSV() {
            const fileInput = document.getElementById('csvFile');
            if (!fileInput.files.length) return;

            const file = fileInput.files[0];
            document.getElementById('fileNameLabel').innerText = file.name;
            document.getElementById('statusMsg').innerText = "Analizowanie schematu kolumn...";

            const formData = new FormData();
            formData.append("file", file);

            const res = await fetch("/api/inspect", { method: "POST", body: formData });
            if (!res.ok) {
                alert("Błąd odczytu pliku CSV.");
                return;
            }
            const data = await res.json();
            schemaData = data.columns;

            const protSelect = document.getElementById('protectedCol');
            const targSelect = document.getElementById('targetCol');
            protSelect.innerHTML = "";
            targSelect.innerHTML = "";

            Object.keys(schemaData).forEach(col => {
                protSelect.add(new Option(col, col));
                targSelect.add(new Option(col, col));
            });

            // Automatyczny dobór domyślnych kolumn
            for (const c of ["gender", "sex", "race", "age"]) {
                if (schemaData[c]) { protSelect.value = c; break; }
            }
            for (const c of ["readmitted", "diagnosis", "target", "outcome"]) {
                if (schemaData[c]) { targSelect.value = c; break; }
            }

            updateProtectedValues();
            updateTargetValues();
            document.getElementById('runBtn').disabled = false;
            document.getElementById('statusMsg').innerText = `Załadowano ${Object.keys(schemaData).length} kolumn.`;
        }

        function updateProtectedValues() {
            const col = document.getElementById('protectedCol').value;
            const privSelect = document.getElementById('privilegedVal');
            privSelect.innerHTML = "";
            (schemaData[col] || []).forEach(v => privSelect.add(new Option(v, v)));
            if ((schemaData[col] || []).includes("Male")) privSelect.value = "Male";
        }

        function updateTargetValues() {
            const col = document.getElementById('targetCol').value;
            const posSelect = document.getElementById('positiveTargetVal');
            posSelect.innerHTML = "";
            const vals = schemaData[col] || [];
            vals.forEach(v => posSelect.add(new Option(v, v)));
            if (vals.includes("<30")) posSelect.value = "<30";
            else if (vals.includes("1")) posSelect.value = "1";
            else if (vals.length) posSelect.value = vals[vals.length - 1];
        }

        async function runAnalysis() {
            const fileInput = document.getElementById('csvFile');
            const prot = document.getElementById('protectedCol').value;
            const targ = document.getElementById('targetCol').value;

            if (prot === targ) {
                alert("Cecha chroniona i zmienna docelowa muszą być różnymi kolumnami!");
                return;
            }

            const btn = document.getElementById('runBtn');
            btn.disabled = true;
            btn.innerText = "Przetwarzanie danych i trenowanie...";
            document.getElementById('statusMsg').innerText = "Trwają obliczenia na serwerze...";

            const formData = new FormData();
            formData.append("file", fileInput.files[0]);
            formData.append("protected_col", prot);
            formData.append("privileged_val", document.getElementById('privilegedVal').value);
            formData.append("target_col", targ);
            formData.append("positive_target_val", document.getElementById('positiveTargetVal').value);
            formData.append("model_choice", document.getElementById('modelChoice').value);

            try {
                const res = await fetch("/api/analyze", { method: "POST", body: formData });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || "Błąd obliczeń");

                renderResults(data);
                document.getElementById('statusMsg').innerText = "Analiza zakończona sukcesem.";
            } catch (err) {
                alert("Błąd: " + err.message);
                document.getElementById('statusMsg').innerText = "Wystąpił błąd.";
            } finally {
                btn.disabled = false;
                btn.innerText = "Uruchom audyt i redukcję biasu";
            }
        }

        function renderResults(data) {
            document.getElementById('emptyState').classList.add('hidden');
            document.getElementById('resultsContainer').classList.remove('hidden');

            document.getElementById('datasetSummary').innerHTML = `
                <div><span class="text-slate-400">Rekordy po oczyszczeniu:</span> <strong class="text-white">${data.info.rows}</strong></div>
                <div><span class="text-slate-400">Liczba cech (OHE):</span> <strong class="text-white">${data.info.features}</strong></div>
                <div><span class="text-slate-400">Klasa pozytywna (Y=1):</span> <strong class="text-indigo-400">${data.info.pos_rate}%</strong></div>
                <div><span class="text-slate-400">Grupa uprzywilejowana (S=1):</span> <strong class="text-emerald-400">${data.info.priv_rate}%</strong></div>
            `;

            const hypDiv = document.getElementById('hypothesesCards');
            hypDiv.innerHTML = "";
            Object.values(data.hypotheses).forEach(h => {
                const badge = h.status
                    ? `<span class="px-2.5 py-1 text-xs font-bold rounded-full bg-emerald-100 text-emerald-800">POTWIERDZONA</span>`
                    : `<span class="px-2.5 py-1 text-xs font-bold rounded-full bg-amber-100 text-amber-800">ODRZUCONA</span>`;
                hypDiv.innerHTML += `
                    <div class="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
                        <div class="flex justify-between items-start gap-2 mb-2">
                            <h4 class="font-bold text-slate-800 text-sm">${h.name}</h4>
                            ${badge}
                        </div>
                        <p class="text-xs text-slate-600 leading-relaxed">${h.reason}</p>
                    </div>
                `;
            });

            const tbody = document.getElementById('metricsTableBody');
            tbody.innerHTML = "";
            const labels = { "baseline": "Model Bazowy (Baseline)", "pre_processing": "Pre-processing (Reweighing)" };
            for (const [key, m] of Object.entries(data.metrics)) {
                tbody.innerHTML += `
                    <tr class="hover:bg-slate-50">
                        <td class="px-4 py-3 font-semibold text-slate-800">${labels[key] || key}</td>
                        <td class="px-4 py-3">${m.Accuracy.toFixed(4)}</td>
                        <td class="px-4 py-3">${m.F1_Score.toFixed(4)}</td>
                        <td class="px-4 py-3 font-medium text-indigo-600">${m.Sensitivity_TPR.toFixed(4)}</td>
                        <td class="px-4 py-3">${m.Specificity_TNR.toFixed(4)}</td>
                        <td class="px-4 py-3 font-semibold">${m.SPD.toFixed(4)}</td>
                        <td class="px-4 py-3 font-semibold">${m.Disparate_Impact.toFixed(4)}</td>
                        <td class="px-4 py-3">${m.Equalized_Odds_Diff.toFixed(4)}</td>
                    </tr>
                `;
            }

            document.getElementById('imgTradeoff').src = "data:image/png;base64," + data.plots.tradeoff;
            document.getElementById('imgComparison').src = "data:image/png;base64," + data.plots.comparison;
        }
    </script>
</body>
</html>
"""


# ==============================================================================
# ENDPOINTY AUTORYZACJI I API
# ==============================================================================

@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return LOGIN_HTML.format(error_block="")


@app.post("/login", response_class=HTMLResponse)
async def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    ip = get_client_ip(request)
    now = time.time()

    # Sprawdzenie blokady Brute-Force
    if ip in FAILED_LOGINS:
        attempts, last_time = FAILED_LOGINS[ip]
        if attempts >= MAX_ATTEMPTS and (now - last_time) < LOCKOUT_SECONDS:
            err = '<div class="mb-4 p-3 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs">Zbyt wiele nieudanych prób. Spróbuj ponownie za 5 minut.</div>'
            return HTMLResponse(LOGIN_HTML.format(error_block=err), status_code=429)
        elif (now - last_time) >= LOCKOUT_SECONDS:
            del FAILED_LOGINS[ip]

    valid_user = secrets.compare_digest(username, APP_USERNAME)
    valid_pass = secrets.compare_digest(password, APP_PASSWORD)

    if valid_user and valid_pass:
        FAILED_LOGINS.pop(ip, None)
        token = serializer.dumps({"user": username})
        response = RedirectResponse(url="/", status_code=303)
        response.set_cookie(
            key="session_token",
            value=token,
            httponly=True,
            samesite="lax",
            max_age=SESSION_MAX_AGE
        )
        return response

    attempts = FAILED_LOGINS.get(ip, [0, now])[0] + 1
    FAILED_LOGINS[ip] = [attempts, now]
    err = '<div class="mb-4 p-3 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs">Nieprawidłowy login lub hasło.</div>'
    return HTMLResponse(LOGIN_HTML.format(error_block=err), status_code=401)


@app.get("/logout")
async def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("session_token")
    return response


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    try:
        verify_session(request)
    except HTTPException:
        return RedirectResponse(url="/login", status_code=303)
    return DASHBOARD_HTML


@app.post("/api/inspect")
async def inspect_csv(file: UploadFile = File(...), user: str = Depends(verify_session)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), nrows=5000)
    except Exception:
        df = pd.read_csv(io.BytesIO(content), sep=";", nrows=5000)

    cols_info = {}
    for col in df.columns:
        unique_vals = [str(v) for v in df[col].dropna().unique() if str(v) not in ["?", "Unknown/Invalid"]]
        cols_info[col] = sorted(unique_vals[:50])

    return JSONResponse({"columns": cols_info})


@app.post("/api/analyze")
async def analyze_data(
        file: UploadFile = File(...),
        protected_col: str = Form(...),
        privileged_val: str = Form(...),
        target_col: str = Form(...),
        positive_target_val: str = Form(...),
        model_choice: str = Form(...),
        user: str = Depends(verify_session)
):
    session_id = str(uuid.uuid4())
    temp_csv = f"/tmp/{session_id}.csv"
    tradeoff_png = f"/tmp/{session_id}_tradeoff.png"
    comp_png = f"/tmp/{session_id}_comp.png"

    try:
        with open(temp_csv, "wb") as f:
            f.write(await file.read())

        ingestion = DataIngestionModule(protected_attribute=protected_col, target_attribute=target_col)
        X, y, s, features = ingestion.load_from_csv(
            csv_path=temp_csv,
            privileged_value=privileged_val,
            positive_target_value=positive_target_val
        )

        X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
            X, y, s, test_size=0.3, random_state=42, stratify=y
        )

        def create_model():
            if model_choice == "lr":
                return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
            return RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)

        auditor = FairnessAuditorModule()
        mitigation = MitigationEngine()
        viz = VisualizationSubsystem()

        # 1. Model Bazowy
        base_model = create_model()
        base_model.fit(X_train, y_train)
        base_metrics = auditor.evaluate_fairness(y_test, base_model.predict(X_test), s_test)

        # 2. Model po mitygacji (Reweighing)
        X_tr_rew, y_tr_rew, weights = mitigation.apply_reweighing(X_train, y_train, s_train)
        pre_model = create_model()
        pre_model.fit(X_tr_rew, y_tr_rew, sample_weight=weights)
        pre_metrics = auditor.evaluate_fairness(y_test, pre_model.predict(X_test), s_test)

        results = {"baseline": base_metrics, "pre_processing": pre_metrics}
        hypotheses = HypothesisTester(results).evaluate_all_hypotheses()

        viz.plot_accuracy_fairness_tradeoff(results, save_path=tradeoff_png)
        viz.plot_metrics_comparison(results, save_path=comp_png)

        with open(tradeoff_png, "rb") as f:
            tradeoff_b64 = base64.b64encode(f.read()).decode("utf-8")
        with open(comp_png, "rb") as f:
            comp_b64 = base64.b64encode(f.read()).decode("utf-8")

        return JSONResponse({
            "info": {
                "rows": int(X.shape[0]),
                "features": int(X.shape[1]),
                "pos_rate": f"{np.mean(y) * 100:.2f}",
                "priv_rate": f"{np.mean(s) * 100:.2f}"
            },
            "metrics": results,
            "hypotheses": hypotheses,
            "plots": {
                "tradeoff": tradeoff_b64,
                "comparison": comp_b64
            }
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        # Sprzątanie plików tymczasowych z dysku serwera
        for p in [temp_csv, tradeoff_png, comp_png]:
            if os.path.exists(p):
                os.remove(p)