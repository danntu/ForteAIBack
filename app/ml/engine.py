from catboost import CatBoostClassifier
import os
import numpy as np


class FraudEngine:
    def __init__(self):
        self.model_s1 = CatBoostClassifier()
        self.model_s2 = CatBoostClassifier()
        self.thresh_s1 = 0.5
        self.thresh_s2 = 0.5
        self.has_stage2 = False
        self._load_resources()

    def _load_resources(self):
        base_path = "models"
        s1_path = f"{base_path}/fraud_model_stage1.cbm"
        s2_path = f"{base_path}/fraud_model_stage2.cbm"
        if os.path.exists(s1_path):
            self.model_s1.load_model(s1_path)
        if os.path.exists(s2_path):
            self.model_s2.load_model(s2_path)
            self.has_stage2 = True
        thresholds_path = f"{base_path}/thresholds.txt"
        if os.path.exists(thresholds_path):
            with open(thresholds_path, "r") as f:
                lines = f.readlines()
                if len(lines) >= 2:
                    self.thresh_s1 = float(lines[0].strip())
                    self.thresh_s2 = float(lines[1].strip())

    def predict(self, features_df, with_shap: bool = False):
        cols = self.model_s1.feature_names_
        X = features_df[cols]
        prob1 = float(self.model_s1.predict_proba(X)[0][1])
        status = "GREEN"
        final_prob = prob1
        model_used = "s1"
        if prob1 >= self.thresh_s1 and self.has_stage2:
            prob2 = float(self.model_s2.predict_proba(X)[0][1])
            final_prob = prob2
            model_used = "s2"
            if prob2 >= self.thresh_s2:
                status = "RED"
            else:
                status = "YELLOW"
        if not with_shap:
            return status, final_prob
        if model_used == "s2" and self.has_stage2:
            shap_raw = self.model_s2.get_feature_importance(data=X, type="ShapValues")
        else:
            shap_raw = self.model_s1.get_feature_importance(data=X, type="ShapValues")
        shap_raw = np.array(shap_raw)
        base_value = float(shap_raw[0, -1])
        shap_vals = shap_raw[0, :-1]
        shap_dict = {name: float(val) for name, val in zip(cols, shap_vals)}
        explanation = {"expected_value": base_value, "shap_values": shap_dict}
        return status, final_prob, explanation


ml_engine = FraudEngine()