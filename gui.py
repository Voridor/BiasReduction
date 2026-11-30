import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk  # Jeśli nie masz Pillow, zignoruj — skrypt ma wbudowany fallback
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Import Twoich istniejących klas z pliku main.py
from main import (
    DataIngestionModule,
    FairnessAuditorModule,
    MitigationEngine,
    VisualizationSubsystem,
    HypothesisTester
)


class FairnessGUIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("System Audytu i Redukcji Biasu Algorytmicznego (EHR)")
        self.root.geometry("1150x780")
        self.root.minsize(1000, 700)

        self.df_preview = None
        self.csv_path = tk.StringVar()
        self.protected_col = tk.StringVar()
        self.privileged_val = tk.StringVar()
        self.target_col = tk.StringVar()
        self.positive_target_val = tk.StringVar()
        self.model_choice = tk.StringVar(value="Random Forest (Balanced)")

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Header.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Subheader.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Run.TButton", font=("Segoe UI", 10, "bold"), padding=8)

    def _build_ui(self):
        # Główny podział okna: Lewy panel (Konfiguracja) | Prawy panel (Wyniki i Wykresy)
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ==================== LEWY PANEL: KONFIGURACJA ====================
        left_frame = ttk.Frame(main_paned, padding=10, width=370)
        main_paned.add(left_frame, weight=1)

        ttk.Label(left_frame, text="1. Wybór zbioru danych (CSV)", style="Header.TLabel").pack(anchor="w", pady=(0, 8))

        file_frame = ttk.Frame(left_frame)
        file_frame.pack(fill=tk.X, pady=(0, 15))
        ttk.Entry(file_frame, textvariable=self.csv_path, state="readonly").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        ttk.Button(file_frame, text="Przeglądaj...", command=self._browse_file).pack(side=tk.RIGHT)

        # Sekcja wyboru cech
        ttk.Label(left_frame, text="2. Konfiguracja atrybutów", style="Header.TLabel").pack(anchor="w", pady=(5, 8))

        # Cecha chroniona
        ttk.Label(left_frame, text="Cecha chroniona (np. płeć, rasa):", style="Subheader.TLabel").pack(anchor="w")
        self.cb_protected = ttk.Combobox(left_frame, textvariable=self.protected_col, state="readonly")
        self.cb_protected.pack(fill=tk.X, pady=(2, 10))
        self.cb_protected.bind("<<ComboboxSelected>>", self._on_protected_selected)

        # Wartość uprzywilejowana
        ttk.Label(left_frame, text="Wartość grupy uprzywilejowanej:", style="Subheader.TLabel").pack(anchor="w")
        self.cb_privileged = ttk.Combobox(left_frame, textvariable=self.privileged_val, state="readonly")
        self.cb_privileged.pack(fill=tk.X, pady=(2, 15))

        # Zmienna docelowa (Target)
        ttk.Label(left_frame, text="Zmienna docelowa / diagnoza (Target):", style="Subheader.TLabel").pack(anchor="w")
        self.cb_target = ttk.Combobox(left_frame, textvariable=self.target_col, state="readonly")
        self.cb_target.pack(fill=tk.X, pady=(2, 10))
        self.cb_target.bind("<<ComboboxSelected>>", self._on_target_selected)

        # Wartość pozytywna zmiennej docelowej
        ttk.Label(left_frame, text="Wartość pozytywna diagnozy (= 1):", style="Subheader.TLabel").pack(anchor="w")
        self.cb_positive_target = ttk.Combobox(left_frame, textvariable=self.positive_target_val, state="readonly")
        self.cb_positive_target.pack(fill=tk.X, pady=(2, 15))

        # Wybór klasyfikatora
        ttk.Label(left_frame, text="3. Model klasyfikacji", style="Header.TLabel").pack(anchor="w", pady=(5, 8))
        self.cb_model = ttk.Combobox(
            left_frame,
            textvariable=self.model_choice,
            values=["Random Forest (Balanced)", "Logistic Regression (Balanced)"],
            state="readonly"
        )
        self.cb_model.pack(fill=tk.X, pady=(2, 20))

        # Przycisk uruchomienia
        self.btn_run = ttk.Button(
            left_frame,
            text="▶ URUCHOM ANALIZĘ I REDUKCJĘ BIASU",
            style="Run.TButton",
            command=self._start_analysis_thread,
            state="disabled"
        )
        self.btn_run.pack(fill=tk.X, pady=(5, 10))

        # Pasek postępu i status
        self.progress = ttk.Progressbar(left_frame, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(5, 5))

        self.status_label = ttk.Label(left_frame, text="Wybierz plik CSV, aby rozpocząć.", foreground="gray")
        self.status_label.pack(anchor="w")

        # ==================== PRAWY PANEL: ZAKŁADKI WYNIKÓW ====================
        right_frame = ttk.Frame(main_paned, padding=5)
        main_paned.add(right_frame, weight=3)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Zakładka 1: Raport i Hipotezy
        tab_report = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab_report, text="📊 Raport Metryk i Hipotezy")

        self.txt_output = tk.Text(tab_report, wrap=tk.WORD, font=("Consolas", 10), bg="#f8f9fa", relief=tk.FLAT)
        scrollbar = ttk.Scrollbar(tab_report, command=self.txt_output.yview)
        self.txt_output.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Zakładka 2: Wykres Trade-Off
        self.tab_tradeoff = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_tradeoff, text="📈 Wykres: Accuracy vs Fairness")
        self.lbl_img_tradeoff = ttk.Label(self.tab_tradeoff, text="Wykres pojawi się po uruchomieniu analizy.")
        self.lbl_img_tradeoff.pack(expand=True)

        # Zakładka 3: Wykres Porównania Metryk
        self.tab_comparison = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_comparison, text="📉 Wykres: Porównanie Metryk")
        self.lbl_img_comparison = ttk.Label(self.tab_comparison, text="Wykres pojawi się po uruchomieniu analizy.")
        self.lbl_img_comparison.pack(expand=True)

    # ==================== OBSŁUGA PLIKU I LIST ROZWIJANYCH ====================

    def _browse_file(self):
        filepath = filedialog.askopenfilename(
            title="Wybierz plik bazy danych CSV",
            filetypes=[("Pliki CSV", "*.csv"), ("Wszystkie pliki", "*.*")]
        )
        if not filepath:
            return

        self.csv_path.set(filepath)
        self.status_label.config(text="Wczytywanie podglądu kolumn...", foreground="blue")
        self.root.update_idletasks()

        try:
            # Wczytujemy tylko pierwsze 5000 wierszy do błyskawicznego wykrycia unikalnych wartości w kolumnach
            try:
                self.df_preview = pd.read_csv(filepath, nrows=5000)
            except Exception:
                self.df_preview = pd.read_csv(filepath, sep=";", nrows=5000)

            columns = list(self.df_preview.columns)
            self.cb_protected["values"] = columns
            self.cb_target["values"] = columns

            # Inteligentne podpowiadanie kolumn jeśli istnieją
            for candidate in ["gender", "sex", "race", "age"]:
                if candidate in columns:
                    self.protected_col.set(candidate)
                    self._on_protected_selected()
                    break

            for candidate in ["readmitted", "diagnosis", "target", "outcome", "stroke", "HeartDisease"]:
                if candidate in columns:
                    self.target_col.set(candidate)
                    self._on_target_selected()
                    break

            self.btn_run.config(state="normal")
            self.status_label.config(text=f"Załadowano schemat pliku ({len(columns)} kolumn).", foreground="green")

        except Exception as e:
            messagebox.showerror("Błąd odczytu pliku", f"Nie udało się odczytać pliku CSV:\n{e}")
            self.status_label.config(text="Błąd wczytywania pliku.", foreground="red")

    def _on_protected_selected(self, event=None):
        col = self.protected_col.get()
        if self.df_preview is not None and col in self.df_preview.columns:
            unique_vals = [str(v) for v in self.df_preview[col].dropna().unique() if str(v) not in ["?", "Unknown/Invalid"]]
            unique_vals = sorted(unique_vals[:50])  # Ograniczenie do 50 unikalnych wartości dla czytelności
            self.cb_privileged["values"] = unique_vals
            if unique_vals:
                self.privileged_val.set(unique_vals[0])

    def _on_target_selected(self, event=None):
        col = self.target_col.get()
        if self.df_preview is not None and col in self.df_preview.columns:
            unique_vals = [str(v) for v in self.df_preview[col].dropna().unique() if str(v) != "?"]
            unique_vals = sorted(unique_vals[:30])
            self.cb_positive_target["values"] = unique_vals
            if "<30" in unique_vals:
                self.positive_target_val.set("<30")
            elif "1" in unique_vals:
                self.positive_target_val.set("1")
            elif unique_vals:
                self.positive_target_val.set(unique_vals[-1])

    # ==================== URUCHOMIENIE ANALIZY W TLE ====================

    def _start_analysis_thread(self):
        if not self.csv_path.get() or not self.protected_col.get() or not self.target_col.get():
            messagebox.showwarning("Brakujące dane", "Wybierz plik, cechę chronioną oraz zmienną docelową.")
            return

        if self.protected_col.get() == self.target_col.get():
            messagebox.showwarning("Błąd wyboru", "Cecha chroniona i zmienna docelowa muszą być różnymi kolumnami!")
            return

        self.btn_run.config(state="disabled")
        self.progress.start(10)
        self.status_label.config(text="Trwa przetwarzanie danych i trenowanie modeli...", foreground="blue")
        self.txt_output.delete("1.0", tk.END)

        thread = threading.Thread(target=self._run_pipeline, daemon=True)
        thread.start()

    def _universal_load_and_prepare(self, csv_path, protected_attr, target_attr, priv_val, pos_target_val):
        """
        Uniwersalny loader działający z dowolnym plikiem CSV oraz klasycznym diabetic_data.csv.
        """
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            df = pd.read_csv(csv_path, sep=";")

        # Czyszczenie kolumn specyficznych dla diabetic_data lub zawierających >50% braków
        df = df.replace("?", np.nan)
        cols_to_drop = [c for c in df.columns if df[c].isna().mean() > 0.4 and c not in [protected_attr, target_attr]]
        id_cols = [c for c in ["encounter_id", "patient_nbr", "id", "ID"] if c in df.columns and c not in [protected_attr, target_attr]]
        df = df.drop(columns=list(set(cols_to_drop + id_cols)), errors="ignore")

        df = df[df[protected_attr].astype(str) != "Unknown/Invalid"]
        df = df.dropna(subset=[protected_attr, target_attr]).copy()

        # Mapowanie zmiennej docelowej (Target -> 0 lub 1)
        pos_str = str(pos_target_val).strip().lower()
        df[target_attr] = (df[target_attr].astype(str).str.strip().str.lower() == pos_str).astype(int)

        # Mapowanie cechy chronionej (Protected -> 1 = uprzywilejowana, 0 = nieuprzywilejowana)
        priv_str = str(priv_val).strip().lower()
        df[protected_attr] = (df[protected_attr].astype(str).str.strip().str.lower() == priv_str).astype(int)

        df = df.dropna().copy()

        y = df[target_attr].values.astype(int)
        s = df[protected_attr].values.astype(int)

        X_df = df.drop(columns=[target_attr, protected_attr])
        X_df = pd.get_dummies(X_df, drop_first=True)

        ingestion = DataIngestionModule(protected_attribute=protected_attr, target_attribute=target_attr)
        X_scaled = ingestion.scaler.fit_transform(X_df)

        return X_scaled, y, s, list(X_df.columns)

    def _run_pipeline(self):
        try:
            csv_file = self.csv_path.get()
            prot_col = self.protected_col.get()
            priv_val = self.privileged_val.get()
            targ_col = self.target_col.get()
            pos_val = self.positive_target_val.get()

            self._log(f"=== WCZYTYWANIE DANYCH: {os.path.basename(csv_file)} ===\n")
            self._log(f"Cecha chroniona: '{prot_col}' (Grupa uprzywilejowana = '{priv_val}')\n")
            self._log(f"Zmienna docelowa: '{targ_col}' (Klasa pozytywna = '{pos_val}')\n\n")

            X, y, s, features = self._universal_load_and_prepare(csv_file, prot_col, targ_col, priv_val, pos_val)
            self._log(f"Pomyślnie przetworzono: {X.shape[0]} rekordów oraz {X.shape[1]} cech.\n")
            self._log(f"Udział klasy pozytywnej (Y=1): {np.mean(y)*100:.2f}% | Grupy uprzywilejowanej (S=1): {np.mean(s)*100:.2f}%\n")
            self._log("=" * 65 + "\n")

            X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
                X, y, s, test_size=0.3, random_state=42, stratify=y
            )

            def create_model():
                if "Logistic" in self.model_choice.get():
                    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
                return RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)

            auditor = FairnessAuditorModule()
            mitigation = MitigationEngine()
            viz = VisualizationSubsystem()

            # 1. Model Bazowy
            base_model = create_model()
            base_model.fit(X_train, y_train)
            y_pred_base = base_model.predict(X_test)
            base_metrics = auditor.evaluate_fairness(y_test, y_pred_base, s_test)

            # 2. Model po mitygacji (Reweighing)
            X_tr_rew, y_tr_rew, weights = mitigation.apply_reweighing(X_train, y_train, s_train)
            pre_model = create_model()
            pre_model.fit(X_tr_rew, y_tr_rew, sample_weight=weights)
            y_pred_pre = pre_model.predict(X_test)
            pre_metrics = auditor.evaluate_fairness(y_test, y_pred_pre, s_test)

            results = {
                "baseline": base_metrics,
                "pre_processing": pre_metrics
            }

            # 3. Ewaluacja Hipotez
            tester = HypothesisTester(results)
            hypothesis_report = tester.evaluate_all_hypotheses()

            # 4. Generowanie wykresów
            tradeoff_path = "gui_wykres_tradeoff.png"
            comparison_path = "gui_wykres_porownanie.png"
            viz.plot_accuracy_fairness_tradeoff(results, save_path=tradeoff_path)
            viz.plot_metrics_comparison(results, save_path=comparison_path)

            # Wyświetlenie podsumowania w polu tekstowym
            self._print_results_to_gui(results, hypothesis_report)

            # Odświeżenie obrazków w głównym wątku GUI
            self.root.after(0, lambda: self._display_images(tradeoff_path, comparison_path))
            self.root.after(0, lambda: self.status_label.config(text="Analiza zakończona sukcesem!", foreground="green"))

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Błąd podczas obliczeń", str(e)))
            self.root.after(0, lambda: self.status_label.config(text="Wystąpił błąd podczas analizy.", foreground="red"))
        finally:
            self.root.after(0, self.progress.stop)
            self.root.after(0, lambda: self.btn_run.config(state="normal"))

    def _print_results_to_gui(self, results, hypothesis_report):
        self._log("\n>>> WYNIKI EWALUACJI HIPOTEZ BADAWCZYCH <<<\n")
        for h_key, h_data in hypothesis_report.items():
            status = "POTWIERDZONA [POSITIVE]" if h_data["status"] else "ODRZUCONA [NEGATIVE]"
            self._log(f"\n[{h_key}] {h_data['name']}\n")
            self._log(f"  Status:      {status}\n")
            self._log(f"  Uzasadnienie: {h_data['reason']}\n")

        self._log("\n" + "=" * 65 + "\n")
        self._log(">>> PORÓWNANIE METRYK MODELI <<<\n")

        for method, m in results.items():
            self._log(f"\n--- {method.upper()} ---\n")
            self._log(f"  Accuracy (Dokładność):          {m['Accuracy']:.4f}\n")
            self._log(f"  F1-Score:                       {m['F1_Score']:.4f}\n")
            self._log(f"  Sensitivity / TPR (Czułość):    {m['Sensitivity_TPR']:.4f}\n")
            self._log(f"  Specificity / TNR (Swoistość):  {m['Specificity_TNR']:.4f}\n")
            self._log(f"  SPD (Statistical Parity Diff):  {m['SPD']:.4f}  (ideał: 0.0)\n")
            self._log(f"  DI  (Disparate Impact):         {m['Disparate_Impact']:.4f}  (ideał: 1.0, norma: 0.8 - 1.25)\n")
            self._log(f"  EOD (Equalized Odds Diff):      {m['Equalized_Odds_Diff']:.4f}  (ideał: 0.0)\n")

    def _display_images(self, tradeoff_path, comparison_path):
        self._load_image_to_label(tradeoff_path, self.lbl_img_tradeoff, max_w=720, max_h=520)
        self._load_image_to_label(comparison_path, self.lbl_img_comparison, max_w=740, max_h=450)

    def _load_image_to_label(self, path, label_widget, max_w, max_h):
        if not os.path.exists(path):
            return
        try:
            img = Image.open(path)
            img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            label_widget.config(image=photo, text="")
            label_widget.image = photo
        except Exception:
            # Fallback gdyby biblioteka Pillow nie była zainstalowana
            photo = tk.PhotoImage(file=path)
            label_widget.config(image=photo, text="")
            label_widget.image = photo

    def _log(self, text):
        self.root.after(0, lambda: self.txt_output.insert(tk.END, text))


if __name__ == "__main__":
    root = tk.Tk()
    app = FairnessGUIApp(root)
    root.mainloop()