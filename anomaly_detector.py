"""
Anomaly Detection Logic using Isolation Forest and Statistical Methods
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class AnomalyDetector:
    """
    Detect anomalous transactions using multiple methods:
    1. Isolation Forest (ML-based)
    2. Statistical outliers (Z-score)
    3. Interquartile Range (IQR)
    """
    
    def __init__(self, contamination=0.1):
        """
        Initialize the detector
        
        Args:
            contamination: Expected proportion of anomalies (0.1 = 10%)
        """
        self.contamination = contamination
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.scaler = StandardScaler()
    
    def detect_anomalies(self, df):
        """
        Detect anomalies in transaction data
        
        Args:
            df: DataFrame with 'amount' column
        
        Returns:
            DataFrame with original data + 'anomaly' column (1 = anomaly, 0 = normal)
        """
        result_df = df.copy()
        
        # Extract amount feature
        amounts = result_df["amount"].values.reshape(-1, 1)
        
        # Normalize the amounts
        amounts_scaled = self.scaler.fit_transform(amounts)
        
        # Use multiple detection methods
        iso_forest_anomalies = self._isolation_forest_detection(amounts_scaled)
        statistical_anomalies = self._statistical_detection(result_df["amount"].values)
        iqr_anomalies = self._iqr_detection(result_df["amount"].values)
        
        # Combine results (flag as anomaly if detected by at least 2 methods)
        combined_anomalies = (
            iso_forest_anomalies +
            statistical_anomalies +
            iqr_anomalies
        )
        
        result_df["anomaly"] = (combined_anomalies >= 2).astype(int)
        result_df["anomaly_score"] = combined_anomalies / 3.0  # Score from 0 to 1
        
        return result_df
    
    def _isolation_forest_detection(self, X_scaled):
        """Isolation Forest: ML-based anomaly detection"""
        predictions = self.isolation_forest.fit_predict(X_scaled)
        # Convert -1 (anomaly) to 1, 1 (normal) to 0
        return np.where(predictions == -1, 1, 0)
    
    def _statistical_detection(self, amounts):
        """
        Z-score based statistical detection
        Threshold: |z-score| > 2.5 (more strict than typical 3)
        """
        mean = np.mean(amounts)
        std = np.std(amounts)
        
        if std == 0:
            return np.zeros(len(amounts), dtype=int)
        
        z_scores = np.abs((amounts - mean) / std)
        return (z_scores > 2.5).astype(int)
    
    def _iqr_detection(self, amounts):
        """
        Interquartile Range (IQR) based detection
        Anomalies: values > Q3 + 1.5*IQR or < Q1 - 1.5*IQR
        """
        Q1 = np.percentile(amounts, 25)
        Q3 = np.percentile(amounts, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        return ((amounts < lower_bound) | (amounts > upper_bound)).astype(int)
