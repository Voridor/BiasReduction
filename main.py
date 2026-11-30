import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Any, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix

# Ustawienie stylu wykresów i deterministycznego ziarna losowości
sns.set_theme(style="whitegrid")
np.random.seed(42)


# ==============================================================================
# 1. MODUŁ INGESTII I PRZYGOTOWANIA DANYCH (DATA INGESTION MODULE)
# ==============================================================================

class SyntheticMedicalDataGenerator:
    """
    Generuje syntetyczny zbiór danych medycznych EHR z celowo wprowadzonym
    biasem demograficznym do empirycznego testowania hipotez H1 i H2.
    """

    @staticmethod
    def generate_ehr_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
        np.random.seed(random_state)

        # Cecha chroniona: 0 = Nieuprzywilejowana, 1 = Uprzywilejowana
        sex = np.random.binomial(1, 0.5, n_samples)
        age = np.random.normal(55, 12, n_samples).clip(18, 90)
        bmi = np.random.normal(27, 5, n_samples).clip(15, 45)
        blood_pressure = np.random.normal(125, 15, n_samples)
        cholesterol = np.random.normal(210, 35, n_samples)
        glucose = np.random.normal(100, 25, n_samples)

        # Rzeczywiste ryzyko kliniczne
        risk_score = (
            0.03 * age +
            0.04 * bmi +
            0.02 * blood_pressure +
            0.015 * cholesterol +
            0.025 * glucose - 8.5
        )

        # Wprowadzenie biasu historycznego / selekcyjnego
        biased_risk = risk_score + (0.85 * sex) + np.random.normal(0, 1, n_samples)
        prob_diagnosis = 1 / (1 + np.exp(-biased_risk))
        target = (prob_diagnosis > 0.5).astype(int)

        df = pd.DataFrame({
            'age': age,
            'bmi': bmi,
            'blood_pressure': blood_pressure,
            'cholesterol': cholesterol,
            'glucose': glucose,
            'sex': sex,
            'diagnosis': target
        })
        return df


class DataIngestionModule:
    """
    Odpowiada za wczytywanie danych, czyszczenie braków, separację cechy chronionej,
    kodowanie kategoryczne oraz skalowanie cech numerycznych.
    """

    def __init__(self, protected_attribute: str = 'gender', target_attribute: str = 'readmitted'):
        self.protected_attribute = protected_attribute
        self.target_attribute = target_attribute
        self.scaler = StandardScaler()

    def load_from_csv(self, csv_path: str, privileged_value: Any = "Male", positive_target_value: Any = None):
        # 1. Wczytanie pliku CSV
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            df = pd.read_csv(csv_path, sep=';')

        # 2. Zamiana symboli '?' na NaN
        df = df.replace('?', np.nan)

        # 3. Usunięcie kolumn z dużą liczbą braków (>40%) oraz unikalnych ID pacjentów
        cols_to_drop = [
            c for c in df.columns
            if df[c].isna().mean() > 0.4 and c not in [self.protected_attribute, self.target_attribute]
        ]
        id_cols = [
            c for c in ['encounter_id', 'patient_nbr', 'id', 'ID']
            if c in df.columns and c not in [self.protected_attribute, self.target_attribute]
        ]
        df = df.drop(columns=list(set(cols_to_drop + id_cols)), errors='ignore')

        # 4. Usunięcie niepoprawnych wpisów w cesze chronionej i braków w kluczowych kolumnach
        if self.protected_attribute in df.columns:
            df = df[df[self.protected_attribute].astype(str) != 'Unknown/Invalid']
        df = df.dropna(subset=[self.protected_attribute, self.target_attribute]).copy()

        # 5. Konwersja zmiennej docelowej na postać binarną (0/1)
        if self.target_attribute in df.columns:
            if positive_target_value is not None:
                pos_str = str(positive_target_value).strip().lower()
                df[self.target_attribute] = (
                    df[self.target_attribute].astype(str).str.strip().str.lower() == pos_str
                ).astype(int)
            elif self.target_attribute == 'readmitted':
                df[self.target_attribute] = df[self.target_attribute].apply(
                    lambda x: 1 if str(x).strip() == '<30' else 0
                )
            else:
                df[self.target_attribute] = df[self.target_attribute].astype(int)

        # 6. Usunięcie pozostałych braków danych
        df = df.dropna().copy()

        # 7. Konwersja cechy chronionej (1 = grupa uprzywilejowana, 0 = grupa nieuprzywilejowana)
        priv_str = str(privileged_value).strip().lower()
        df[self.protected_attribute] = (
            df[self.protected_attribute].astype(str).str.strip().str.lower() == priv_str
        ).astype(int)

        # 8. Wyodrębnienie wektorów y oraz s
        y = df[self.target_attribute].values.astype(int)
        s = df[self.protected_attribute].values.astype(int)

        # 9. Przygotowanie macierzy cech X i kodowanie zmiennych kategorycznych
        X_df = df.drop(columns=[self.target_attribute, self.protected_attribute])
        X_df = pd.get_dummies(X_df, drop_first=True)

        # 10. Skalowanie cech
        X_scaled = self.scaler.fit_transform(X_df)

        return X_scaled, y, s, list(X_df.columns)


# ==============================================================================
# 2. MODUŁ AUDYTORA SPRAWIEDLIWOŚCI (FAIRNESS AUDITOR MODULE)
# ==============================================================================

class FairnessAuditorModule:
    """
    Oblicza metryki jakości predykcji oraz matematyczne metryki sprawiedliwości:
    - Statistical Parity Difference (SPD)
    - Disparate Impact (DI)
    - Equalized Odds Difference (EOD)
    """

    @staticmethod
    def evaluate_fairness(
        y_true: Any,
        y_pred: np.ndarray,
        protected_attr: Any,
        priv_group: int = 1,
        unpriv_group: int = 0
    ) -> Dict[str, float]:
        df_eval = pd.DataFrame({
            'y_true': y_true,
            'y_pred': y_pred,
            'A': protected_attr
        })

        priv_preds = df_eval[df_eval['A'] == priv_group]['y_pred']
        unpriv_preds = df_eval[df_eval['A'] == unpriv_group]['y_pred']

        # Wskaźniki pozytywnych predykcji P(Y^ = 1 | A = a)
        priv_pos_rate = np.mean(priv_preds == 1) if len(priv_preds) > 0 else 0.0
        unpriv_pos_rate = np.mean(unpriv_preds == 1) if len(unpriv_preds) > 0 else 0.0

        # 1. Statistical Parity Difference (SPD)
        spd = unpriv_pos_rate - priv_pos_rate

        # 2. Disparate Impact (DI)
        di = (unpriv_pos_rate / priv_pos_rate) if priv_pos_rate > 0 else 0.0

        def get_tpr_fpr(sub_df):
            y_t = sub_df['y_true'].astype(int)
            y_p = sub_df['y_pred'].astype(int)
            cm = confusion_matrix(y_t, y_p, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            return tpr, fpr, tnr

        priv_sub = df_eval[df_eval['A'] == priv_group]
        unpriv_sub = df_eval[df_eval['A'] == unpriv_group]

        tpr_priv, fpr_priv, tnr_priv = get_tpr_fpr(priv_sub)
        tpr_unpriv, fpr_unpriv, tnr_unpriv = get_tpr_fpr(unpriv_sub)

        # 3. Equalized Odds Difference (EOD)
        eod = (abs(tpr_unpriv - tpr_priv) + abs(fpr_unpriv - fpr_priv)) / 2.0

        # Ogólne metryki klasyfikacji
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        sens = recall_score(y_true, y_pred, zero_division=0)
        spec = tnr_priv if len(priv_preds) == 0 else (tnr_priv + tnr_unpriv) / 2.0

        return {
            'Accuracy': float(acc),
            'F1_Score': float(f1),
            'Sensitivity_TPR': float(sens),
            'Specificity_TNR': float(spec),
            'SPD': float(spd),
            'Disparate_Impact': float(di),
            'Equalized_Odds_Diff': float(eod),
            'Privileged_Pos_Rate': float(priv_pos_rate),
            'Unprivileged_Pos_Rate': float(unpriv_pos_rate),
            'TPR_Privileged': float(tpr_priv),
            'TPR_Unprivileged': float(tpr_unpriv)
        }

    # Alias dla kompatybilności wywołań
    evaluate = evaluate_fairness


# ==============================================================================
# 3. SILNIK MITYGACJI (MITIGATION ENGINE - STRATEGY PATTERN)
# ==============================================================================

class MitigationStrategy(ABC):
    """Abstrakcyjny interfejs strategii redukcji biasu algorytmicznego."""

    @abstractmethod
    def fit_predict(self, model: Any, data_dict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        pass


class ReweighingPreProcessing(MitigationStrategy):
    """Strategia Pre-processing: Kamiran & Calders Reweighing."""

    def fit_predict(self, model: Any, data_dict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        X_train = data_dict['X_train']
        y_train = data_dict['y_train']
        A_train = data_dict['A_train']
        X_test = data_dict['X_test']

        n = len(y_train)
        weights = np.ones(n)

        for a in [0, 1]:
            for y in [0, 1]:
                mask_a = (A_train == a)
                mask_y = (y_train == y)
                mask_joint = mask_a & mask_y

                p_a = np.sum(mask_a) / n
                p_y = np.sum(mask_y) / n
                p_joint = np.sum(mask_joint) / n

                if p_joint > 0:
                    weights[mask_joint] = (p_a * p_y) / p_joint

        model.fit(X_train, y_train, sample_weight=weights)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return y_pred, y_prob


class MitigationEngine:
    """Silnik koordynujący wykonanie algorytmów redukcji biasu."""

    def __init__(self, strategy: MitigationStrategy = None):
        self.strategy = strategy

    def set_strategy(self, strategy: MitigationStrategy):
        self.strategy = strategy

    def execute(self, model: Any, data_dict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        return self.strategy.fit_predict(model, data_dict)

    def apply_reweighing(self, X_train: np.ndarray, y_train: np.ndarray, s_train: np.ndarray):
        """
        Oblicza wagi dla każdej próbki treningowej zgodnie z algorytmem Reweighing:
        W(s, y) = (P(s) * P(y)) / P(s, y)
        """
        n_samples = len(y_train)

        n_priv = np.sum(s_train == 1)
        n_unpriv = np.sum(s_train == 0)
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)

        n_priv_pos = np.sum((s_train == 1) & (y_train == 1))
        n_priv_neg = np.sum((s_train == 1) & (y_train == 0))
        n_unpriv_pos = np.sum((s_train == 0) & (y_train == 1))
        n_unpriv_neg = np.sum((s_train == 0) & (y_train == 0))

        w_priv_pos = (n_priv * n_pos) / (n_samples * n_priv_pos) if n_priv_pos > 0 else 1.0
        w_priv_neg = (n_priv * n_neg) / (n_samples * n_priv_neg) if n_priv_neg > 0 else 1.0
        w_unpriv_pos = (n_unpriv * n_pos) / (n_samples * n_unpriv_pos) if n_unpriv_pos > 0 else 1.0
        w_unpriv_neg = (n_unpriv * n_neg) / (n_samples * n_unpriv_neg) if n_unpriv_neg > 0 else 1.0

        sample_weights = np.ones(n_samples)
        sample_weights[(s_train == 1) & (y_train == 1)] = w_priv_pos
        sample_weights[(s_train == 1) & (y_train == 0)] = w_priv_neg
        sample_weights[(s_train == 0) & (y_train == 1)] = w_unpriv_pos
        sample_weights[(s_train == 0) & (y_train == 0)] = w_unpriv_neg

        return X_train, y_train, sample_weights


# ==============================================================================
# 4. PODSYSTEM WIZUALIZACJI (VISUALIZATION SUBSYSTEM)
# ==============================================================================

class VisualizationSubsystem:
    """Generuje wykresy kompromisu dokładność-sprawiedliwość oraz porównania metryk."""

    @staticmethod
    def _to_dataframe(results: Any) -> pd.DataFrame:
        if isinstance(results, pd.DataFrame):
            df = results.copy()
        elif isinstance(results, dict):
            rows = []
            for stage, metrics in results.items():
                row = {'Stage': stage}
                row.update(metrics)
                rows.append(row)
            df = pd.DataFrame(rows)
        else:
            raise ValueError("Oczekiwano słownika lub obiektu DataFrame z wynikami.")

        if 'SPD_Abs' not in df.columns and 'SPD' in df.columns:
            df['SPD_Abs'] = df['SPD'].abs()
        return df

    def plot_tradeoff(self, results: Any, save_path: str = "wykres_tradeoff.png"):
        results_df = self._to_dataframe(results)
        plt.figure(figsize=(10, 6))

        sns.scatterplot(
            data=results_df,
            x='SPD_Abs',
            y='Accuracy',
            hue='Stage',
            style='Stage',
            s=250,
            palette='Set1'
        )

        for i in range(results_df.shape[0]):
            plt.text(
                results_df['SPD_Abs'].iloc[i] + 0.002,
                results_df['Accuracy'].iloc[i],
                str(results_df['Stage'].iloc[i]),
                fontsize=11,
                weight='bold'
            )

        plt.title('Accuracy vs Fairness Trade-Off (|SPD| vs Accuracy)', fontsize=14, pad=15)
        plt.xlabel('Absolute Statistical Parity Difference |SPD| (Niżej = Sprawiedliwiej)', fontsize=12)
        plt.ylabel('Accuracy Score (Wyżej = Lepiej)', fontsize=12)
        plt.axvline(x=0.05, color='gray', linestyle='--', label='Próg sprawiedliwości (|SPD| <= 0.05)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    # Alias dla kompatybilności wywołań
    plot_accuracy_fairness_tradeoff = plot_tradeoff

    def plot_metrics_comparison(self, results: Any, save_path: str = "wykres_porownanie_metryk.png"):
        results_df = self._to_dataframe(results)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        sns.barplot(ax=axes[0], data=results_df, x='Stage', y='Accuracy', hue='Stage', palette='Blues_d', legend=False)
        axes[0].set_title('Model Accuracy Comparison')
        axes[0].set_ylim(0, 1.0)

        sns.barplot(ax=axes[1], data=results_df, x='Stage', y='SPD', hue='Stage', palette='Reds_d', legend=False)
        axes[1].set_title('Statistical Parity Difference (SPD)')
        axes[1].axhline(0, color='black', linewidth=0.8)

        sns.barplot(ax=axes[2], data=results_df, x='Stage', y='Disparate_Impact', hue='Stage', palette='Greens_d', legend=False)
        axes[2].set_title('Disparate Impact (Ideał = 1.0)')
        axes[2].axhline(1.0, color='gray', linestyle='--')
        axes[2].axhline(0.8, color='red', linestyle=':', label='Reguła 80% (0.80)')
        axes[2].legend()

        for ax in axes:
            ax.tick_params(axis='x', rotation=20)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()


# ==============================================================================
# 5. EWALUACJA HIPOTEZ I POTOK ANALITYCZNY (HYPOTHESIS TESTER & PIPELINE)
# ==============================================================================

class HypothesisTester:
    """Weryfikuje hipotezy badawcze H1 oraz H2 na podstawie wyników eksperymentalnych."""

    def __init__(self, results: Any = None):
        self.results = results

    def evaluate_all_hypotheses(self) -> Dict[str, Dict[str, Any]]:
        if self.results is None:
            return {}

        if isinstance(self.results, dict):
            base_metrics = self.results.get('baseline', {})
            rows = []
            for stage, metrics in self.results.items():
                row = {'Stage': stage}
                row.update(metrics)
                rows.append(row)
            df = pd.DataFrame(rows)
        else:
            df = self.results.copy()
            base_metrics = df.iloc[0].to_dict() if len(df) > 0 else {}

        if 'SPD_Abs' not in df.columns and 'SPD' in df.columns:
            df['SPD_Abs'] = df['SPD'].abs()

        # Hipoteza H1: Obecność istotnego biasu w modelu bazowym
        spd = abs(base_metrics.get('SPD', 0.0))
        di = base_metrics.get('Disparate_Impact', 1.0)
        h1_confirmed = (spd > 0.05) or (di < 0.8) or (di > 1.25)
        h1_reason = (
            f"Model bazowy wykazuje istotny bias decyzyjny (|SPD| = {spd:.4f}, Disparate Impact = {di:.4f})."
            if h1_confirmed else "Brak wystarczających dowodów na istotny bias w modelu bazowym."
        )

        # Hipoteza H2: Skuteczność metody pre-processing (Reweighing)
        df['TradeOff_Score'] = df['Accuracy'] / (1 + df['SPD_Abs'])
        best_stage = df.sort_values(by='TradeOff_Score', ascending=False).iloc[0]['Stage']
        h2_confirmed = ('pre_processing' in str(best_stage).lower() or 'reweighing' in str(best_stage).lower())
        h2_reason = f"Najbardziej stabilny kompromis (Trade-Off Score): {best_stage}."

        return {
            'H1': {
                'name': 'Hipoteza H1: Obecność biasu w modelu bazowym',
                'status': h1_confirmed,
                'reason': h1_reason
            },
            'H2': {
                'name': 'Hipoteza H2: Skuteczność pre-processingu (Reweighing)',
                'status': h2_confirmed,
                'reason': h2_reason
            }
        }


class MedicalFairnessPipeline:
    """Główny potok orkiestrujący proces audytu i redukcji biasu."""

    def __init__(
        self,
        csv_path: str,
        protected_attribute: str,
        target_attribute: str,
        privileged_value: Any = "Male",
        positive_target_value: Any = None
    ):
        self.csv_path = csv_path
        self.protected_attribute = protected_attribute
        self.target_attribute = target_attribute
        self.privileged_value = privileged_value
        self.positive_target_value = positive_target_value

        self.ingestion = DataIngestionModule(
            protected_attribute=protected_attribute,
            target_attribute=target_attribute
        )
        self.auditor = FairnessAuditorModule()
        self.mitigation_engine = MitigationEngine()
        self.visualization = VisualizationSubsystem()

    def run(self) -> Dict[str, Dict[str, float]]:
        print(f"=== Wczytywanie danych z pliku: {self.csv_path} ===")
        X, y, s, feature_names = self.ingestion.load_from_csv(
            csv_path=self.csv_path,
            privileged_value=self.privileged_value,
            positive_target_value=self.positive_target_value
        )

        print(f"Pomyślnie załadowano {X.shape[0]} rekordów i {X.shape[1]} cech.")

        X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
            X, y, s, test_size=0.3, random_state=42, stratify=y
        )

        # 1. Model bazowy (przed mitygacją)
        baseline_model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
        baseline_model.fit(X_train, y_train)
        y_pred_base = baseline_model.predict(X_test)

        base_metrics = self.auditor.evaluate_fairness(y_test, y_pred_base, s_test)
        print("\n--- Metryki modelu bazowego (Przed redukcją biasu) ---")
        for metric, val in base_metrics.items():
            print(f"{metric}: {val:.4f}")

        # 2. Model po redukcji biasu (Pre-processing: Reweighing)
        X_tr_rew, y_tr_rew, weights = self.mitigation_engine.apply_reweighing(X_train, y_train, s_train)
        model_pre = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
        model_pre.fit(X_tr_rew, y_tr_rew, sample_weight=weights)
        y_pred_pre = model_pre.predict(X_test)

        pre_metrics = self.auditor.evaluate_fairness(y_test, y_pred_pre, s_test)
        print("\n--- Metryki po redukcji biasu (Pre-processing: Reweighing) ---")
        for metric, val in pre_metrics.items():
            print(f"{metric}: {val:.4f}")

        return {
            'baseline': base_metrics,
            'pre_processing': pre_metrics
        }


# ==============================================================================
# GŁÓWNY PUNKT WEJŚCIA (MAIN ENTRYPOINT)
# ==============================================================================

if __name__ == "__main__":
    pipeline = MedicalFairnessPipeline(
        csv_path="diabetic_data.csv",
        protected_attribute="gender",
        target_attribute="readmitted",
        privileged_value="Male",
        positive_target_value="<30"
    )

    results = pipeline.run()

    # Generowanie wykresów
    pipeline.visualization.plot_accuracy_fairness_tradeoff(results, save_path="wykres_tradeoff.png")
    pipeline.visualization.plot_metrics_comparison(results, save_path="wykres_porownanie_metryk.png")
    print("\n[INFO] Wykresy zostały zapisane do plików .png!")

    # Ewaluacja hipotez
    print("\n" + "=" * 60)
    print("AUTOMATYCZNA EWALUACJA HIPOTEZ BADAWCZYCH (H1 oraz H2)")
    print("=" * 60)

    tester = HypothesisTester(results)
    hypothesis_report = tester.evaluate_all_hypotheses()

    for h_key, h_data in hypothesis_report.items():
        status_str = "POTWIERDZONA [POSITIVE]" if h_data['status'] else "ODRZUCONA [NEGATIVE]"
        print(f"\n[{h_key}] {h_data['name']}")
        print(f"  Status:      {status_str}")
        print(f"  Wyjaśnienie: {h_data['reason']}")

    print("\n" + "=" * 60)
    print("Proces analityczny i weryfikacja hipotez zakończona sukcesem.")