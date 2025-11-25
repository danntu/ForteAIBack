from catboost import CatBoostClassifier
import os

class FraudEngine:
    def __init__(self):
        self.model_s1 = CatBoostClassifier()
        self.model_s2 = CatBoostClassifier()
        self.thresh_s1 = 0.5
        self.thresh_s2 = 0.5
        self._load_resources()

    def _load_resources(self):
        base_path = "models"
        if os.path.exists(f"{base_path}/fraud_model_stage1.cbm"):
            self.model_s1.load_model(f"{base_path}/fraud_model_stage1.cbm")
        if os.path.exists(f"{base_path}/fraud_model_stage2.cbm"):
            self.model_s2.load_model(f"{base_path}/fraud_model_stage2.cbm")

        if os.path.exists(f"{base_path}/thresholds.txt"):
            with open(f"{base_path}/thresholds.txt", 'r') as f:
                lines = f.readlines()
                if len(lines) >= 2:
                    self.thresh_s1 = float(lines[0].strip())
                    self.thresh_s2 = float(lines[1].strip())

    def predict(self, features_df):
        cols = self.model_s1.feature_names_
        X = features_df[cols]

        prob1 = self.model_s1.predict_proba(X)[0][1]

        status = "GREEN"
        final_prob = prob1

        if prob1 >= self.thresh_s1:
            prob2 = self.model_s2.predict_proba(X)[0][1]
            final_prob = prob2
            if prob2 >= self.thresh_s2:
                status = "RED"
            else:
                status = "YELLOW"

        return status, final_prob


ml_engine = FraudEngine()