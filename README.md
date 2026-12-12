# System Audytu i Redukcji Biasu Algorytmicznego (EHR)

Aplikacja webowa służąca do automatycznego wykrywania, oceny oraz matematycznej redukcji uprzedzeń (*algorithmic bias*) w medycznych zbiorach danych tabelarycznych (EHR). System wykorzystuje autorski potok analityczny oparty na bibliotekach `Pandas`, `Scikit-learn` oraz `Matplotlib`, udostępniony poprzez zabezpieczony interfejs webowy **FastAPI**.

## Główne funkcjonalności

* **Uniwersalna ingestia danych CSV:** Automatyczne wykrywanie separatorów (`,` oraz `;`), obsługa brakujących wartości (`?`, `NaN`), odrzucanie kolumn z nadmiarem braków (>40%), kodowanie *One-Hot Encoding* oraz standaryzacja cech.
* **Audyt sprawiedliwości (*Fairness Audit*):** Obliczanie metryk klasyfikacji klinicznej (`Accuracy`, `F1-Score`, `Sensitivity/TPR`, `Specificity/TNR`) oraz wskaźników sprawiedliwości (`Statistical Parity Difference – SPD`, `Disparate Impact – DI`, `Equalized Odds Difference – EOD`).
* **Mitygacja biasu (*Pre-processing*):** Redukcja uprzedzeń metodą **Reweighing** (Kamiran & Calders) poprzez dynamiczne wyznaczanie wag próbek treningowych bez ingerencji w wartości kliniczne pacjentów.
* **Automatyczna weryfikacja hipotez (H1 oraz H2)** oraz generowanie wykresów kompromisu dokładność–sprawiedliwość (*Accuracy vs Fairness Trade-Off*).
* **Zabezpieczony dostęp webowy:** Autoryzacja sesyjna oparta o podpisane ciasteczka `HttpOnly`, ochrona przed atakami *Brute-Force* oraz konfiguracja poświadczeń przez zmienne środowiskowe.

---

## Struktura projektu

```text
.
├── main.py              # Silnik analityczny (ingestia, audyt, Reweighing, wizualizacje)
├── web_app.py           # Aplikacja webowa FastAPI z ekranem logowania i panelem GUI
├── Dockerfile           # Konfiguracja obrazu kontenera Docker
├── requirements.txt     # Zależności Pythona
└── README.md            # Dokumentacja wdrożeniowa
```

---

## Wymagania wstępne

* **Docker Engine** (wersja 20.10+) — do uruchomienia w kontenerze.
* *(Opcjonalnie)* **Python 3.10+** — do uruchomienia bezpośrednio w środowisku wirtualnym bez Dockera.
* *(Opcjonalnie dla VPS)* **Nginx** lub **Caddy** wraz z **Certbot (Let's Encrypt)** do wystawienia aplikacji pod szyfrowanym protokołem HTTPS.

---

## Szybki start z Dockerem (Zalecane)

### 1. Budowanie obrazu Dockera

W głównym katalogu projektu (tam, gdzie znajduje się `Dockerfile`) wykonaj polecenie:

```bash
docker build -t ehr-bias-web .
```

### 2. Uruchomienie kontenera (Środowisko lokalne)

Aby przetestować aplikację lokalnie na swoim komputerze:

```bash
docker run -d \
  --name ehr-auditor \
  -p 8000:8000 \
  -e APP_USERNAME="admin" \
  -e APP_PASSWORD="ZmienToHaslo2026!" \
  -e SECRET_KEY="losowy-dlugi-klucz-sesji" \
  ehr-bias-web
```

Aplikacja będzie dostępna w przeglądarce pod adresem: **`http://localhost:8000`**

### 3. Uruchomienie produkcyjne na serwerze VPS

Na serwerze produkcyjnym **nie wystawiaj** portu `8000` bezpośrednio na publiczny adres IP bez szyfrowania. Powiąż kontener z interfejsem lokalnym (`127.0.0.1`) i wygeneruj kryptograficzny klucz sesji:

```bash
docker run -d \
  --name ehr-auditor \
  --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e APP_USERNAME="twoj_login" \
  -e APP_PASSWORD="TwojeBardzoSilneHaslo#2026" \
  -e SECRET_KEY="$(openssl rand -hex 32)" \
  ehr-bias-web
```

---

## Konfiguracja Reverse Proxy (HTTPS na VPS)

Aby udostępnić aplikację bezpiecznie przez domenę (np. `https://audyt-ehr.twojadomena.pl`), skonfiguruj **Nginx** jako *Reverse Proxy*:

1. Utwórz plik konfiguracyjny `/etc/nginx/sites-available/ehr-auditor`:

```nginx
server {
    listen 80;
    server_name audyt-ehr.twojadomena.pl;

    # Zwiększenie limitu rozmiaru przesyłanych plików CSV (np. diabetic_data.csv)
    client_max_body_size 100M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

2. Aktywuj konfigurację i wygeneruj darmowy certyfikat SSL:

```bash
sudo ln -s /etc/nginx/sites-available/ehr-auditor /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d audyt-ehr.twojadomena.pl
```

---

## Zmienne środowiskowe

| Zmienna | Opis | Wartość domyślna |
| :--- | :--- | :--- |
| `APP_USERNAME` | Login administratora wymagany na ekranie `/login` | `admin` |
| `APP_PASSWORD` | Hasło dostępu do aplikacji webowej | `ZmienToHaslo2026!` |
| `SECRET_KEY` | Tajny klucz używany do podpisywania ciasteczek sesyjnych | Generowany losowo przy starcie |

---

## Zarządzanie kontenerem

* **Podgląd logów aplikacji w czasie rzeczywiskym:**
  ```bash
  docker logs -f ehr-auditor
  ```
* **Zatrzymanie kontenera:**
  ```bash
  docker stop ehr-auditor
  ```
* **Ponowne uruchomienie zatrzymanego kontenera:**
  ```bash
  docker start ehr-auditor
  ```
* **Aktualizacja aplikacji po zmianach w kodzie:**
  ```bash
  docker rm -f ehr-auditor
  docker build -t ehr-bias-web .
  # Następnie uruchom ponownie komendę docker run z sekcji 3
  ```
* **Całkowite usunięcie kontenera i obrazu z dysku:**
  ```bash
  docker rm -f ehr-auditor
  docker rmi ehr-bias-web
  ```

---

## Uruchomienie lokalne bez Dockera (Tryb deweloperski)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn web_app:app --reload
```

Aplikacja uruchomi się pod adresem `http://127.0.0.1:8000`.

---

## Rozwiązywanie problemów

* **`permission denied while trying to connect to the docker API`**
  Dodaj bieżącego użytkownika systemu Linux do grupy `docker` i odśwież uprawnienia:
  ```bash
  sudo usermod -aG docker $USER
  newgrp docker
  ```
* **Błąd `413 Request Entity Too Large` przy wgrywaniu dużego pliku CSV na VPS**
  Upewnij się, że w konfiguracji serwera Nginx znajduje się dyrektywa `client_max_body_size 100M;`.
