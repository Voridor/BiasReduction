# Algorithmic Bias Audit and Mitigation System (EHR)

A web-based application designed for automated detection, evaluation, and mathematical mitigation of algorithmic bias in medical tabular datasets (Electronic Health Records – EHR). The system utilizes a custom analytical pipeline built with `Pandas`, `Scikit-learn`, and `Matplotlib`, exposed via a secure **FastAPI** web interface.

## Key Features

* **Universal CSV Data Ingestion:** Automatic delimiter detection (`,` and `;`), missing value handling (`?`, `NaN`), dropping columns with excessive missing data (>40%), *One-Hot Encoding*, and feature standardization.
* **Fairness Audit:** Calculation of clinical classification metrics (`Accuracy`, `F1-Score`, `Sensitivity/TPR`, `Specificity/TNR`) alongside algorithmic fairness metrics (`Statistical Parity Difference – SPD`, `Disparate Impact – DI`, `Equalized Odds Difference – EOD`).
* **Bias Mitigation (*Pre-processing*):** Bias reduction using the **Reweighing** algorithm (Kamiran & Calders) by dynamically computing training sample weights without altering patients' clinical feature values.
* **Automated Hypothesis Verification (H1 & H2)** and generation of *Accuracy vs. Fairness Trade-Off* and metric comparison charts.
* **Secured Web Access:** Session-based authentication using signed `HttpOnly` cookies, built-in *Brute-Force* protection, and credential management via environment variables.

## Project Structure

```text
.
├── main.py              # Analytical engine (ingestion, audit, Reweighing, visualizations)
├── web_app.py           # FastAPI web application with login screen and dashboard UI
├── Dockerfile           # Docker container image configuration
├── requirements.txt     # Python dependencies
├── README.md            # Deployment documentation (Polish)
└── README_ENG.md        # Deployment documentation (English)
```

## Prerequisites

* **Docker Engine** (version 20.10+) — for containerized deployment.
* *(Optional)* **Python 3.10+** — for running locally in a virtual environment without Docker.
* *(Optional for VPS)* **Nginx** or **Caddy** with **Certbot (Let's Encrypt)** to serve the application over encrypted HTTPS.

## Quick Start with Docker (Recommended)

### 1. Build the Docker Image

In the root directory of the project (where the `Dockerfile` is located), run:

```bash
docker build -t ehr-bias-web .
```

### 2. Run the Container (Local Environment)

To test the application locally on your machine:

```bash
docker run -d \
  --name ehr-auditor \
  -p 8000:8000 \
  -e APP_USERNAME="admin" \
  -e APP_PASSWORD="ChangeThisPassword2026!" \
  -e SECRET_KEY="random-long-session-secret-key" \
  ehr-bias-web
```

The application will be accessible in your browser at: **`http://localhost:8000`**

### 3. Production Deployment on a VPS

On a production server, **do not expose** port `8000` directly to a public IP address without encryption. Bind the container to the local loopback interface (`127.0.0.1`) and generate a cryptographically secure session key:

```bash
docker run -d \
  --name ehr-auditor \
  --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e APP_USERNAME="your_username" \
  -e APP_PASSWORD="YourVeryStrongPassword#2026" \
  -e SECRET_KEY="$(openssl rand -hex 32)" \
  ehr-bias-web
```

## Reverse Proxy Configuration (HTTPS on VPS)

To securely expose the application under a custom domain (e.g., `https://ehr-audit.yourdomain.com`), configure **Nginx** as a *Reverse Proxy*:

1. Create a configuration file at `/etc/nginx/sites-available/ehr-auditor`:

```nginx
server {
    listen 80;
    server_name ehr-audit.yourdomain.com;

    # Increase upload size limit for large CSV datasets (e.g., diabetic_data.csv)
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

2. Enable the configuration and obtain a free SSL certificate:

```bash
sudo ln -s /etc/nginx/sites-available/ehr-auditor /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d ehr-audit.yourdomain.com
```

## Environment Variables

| Variable | Description | Default Value |
| :--- | :--- | :--- |
| `APP_USERNAME` | Administrator login required on the `/login` screen | `admin` |
| `APP_PASSWORD` | Password for web application access | `ZmienToHaslo2026!` |
| `SECRET_KEY` | Secret key used for signing session cookies | Randomly generated at startup |

## Container Management

* **View real-time application logs:**
  ```bash
  docker logs -f ehr-auditor
  ```
* **Stop the container:**
  ```bash
  docker stop ehr-auditor
  ```
* **Restart a stopped container:**
  ```bash
  docker start ehr-auditor
  ```
* **Update the application after code changes:**
  ```bash
  docker rm -f ehr-auditor
  docker build -t ehr-bias-web .
  # Then re-run the docker run command from Section 3
  ```
* **Completely remove the container and image from disk:**
  ```bash
  docker rm -f ehr-auditor
  docker rmi ehr-bias-web
  ```

## Local Development Without Docker

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn web_app:app --reload
```

The server will start at `http://127.0.0.1:8000`.

## Troubleshooting

* **`permission denied while trying to connect to the docker API`**
  Add your current Linux user to the `docker` group and refresh permissions:
  ```bash
  sudo usermod -aG docker $USER
  newgrp docker
  ```
* **`413 Request Entity Too Large` error when uploading a large CSV file on VPS**
  Ensure the `client_max_body_size 100M;` directive is included in your Nginx server block.
