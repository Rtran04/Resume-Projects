import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import pickle

class team_strength_predictor:
    """
    Machine learning model to predict LoL team's strength based on past performance
    """
    
    def __init__(self, model_type='random_forest'):  # ✅ FIXED: was 'random_foresst'
        self.model_type = model_type
        self.scaler = StandardScaler()  # ✅ FIXED: was 'scalar'
        self.model = None
        self.feature_importance = None
        self.feature_names = None

        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                random_state=42
            )
        else:
            raise ValueError("model_type must be 'random_forest' or 'gradient_boosting'")
    
    def load_data(self, csv_path=None, df=None):
        """Load data from CSV file or pandas DataFrame."""
        if df is not None:
            return df
        elif csv_path is not None:
            return pd.read_csv(csv_path)
        else: 
            raise ValueError("provide either csv_path or df")  # ✅ FIXED: was 'valueError'
        
    def prepare_features(self, df):
        """
        Prepare features for training the model.
        Pick relevant stats and handle missing values.

        Args: 
            df: pandas DataFrame with team stats

        Returns: 
            X: feature matrix
            y: win rate
            team_names: list of team names
        """
        
        # Combat effectiveness
        combat_features = ['K:D', 'Kills / game', 'Deaths / game', 'FB%']

        # Economic advantage
        economy_features = ['GPM', 'GDM', 'GD@15', 'CSM']

        # Objective control
        objective_features = ['Towers killed', 'Towers lost', 'DRAPG', 'DRA%', 'HER%',
                             'NASHPG', 'NASH%', 'FT%', 'FOS%']
        
        # Early game strength (first 15 minutes - VERY IMPORTANT)
        early_game_features = ['DRA@15', 'TD@15', 'GD@15']

        # Vision control
        vision_features = ['VGPG', 'WPM', 'VWPM', 'WCPM']
        
        # Game pace 
        pace_features = ['Game duration', 'DPM', 'PPG']
        
        # Special features 
        special_features = ['ATAKHAN%']
        
        # Combine all features
        feature_cols = (combat_features + economy_features + objective_features + 
                       early_game_features + vision_features + pace_features + 
                       special_features)

        # Clean the data
        df_clean = df.copy()
        
        # FIRST: Replace dashes with NaN (missing values)
        df_clean = df_clean.replace('-', pd.NA)
        df_clean = df_clean.replace('', pd.NA)
        
        # Handle percentage columns - remove % sign and convert to float
        percentage_cols = ['Win rate', 'FB%', 'FT%', 'FOS%', 'DRA%', 'HER%', 
                          'ATAKHAN%', 'NASH%']
        for col in percentage_cols:
            if col in df_clean.columns:
                # Check if it's a string with % sign
                if df_clean[col].dtype == 'object':
                    # Remove % and convert to float
                    df_clean[col] = df_clean[col].astype(str).str.rstrip('%')
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

        # Convert game duration to minutes
        if 'Game duration' in df_clean.columns:
            df_clean['Game duration'] = df_clean['Game duration'].apply(self._convert_time_to_minutes)

        # Handle missing values
        for col in feature_cols:
            if col in df_clean.columns:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')  # ✅ FIXED: was 'erros' and 'coerece'
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

        # Extract features and target
        X = df_clean[feature_cols].values
        
        # Get win rate - it's already cleaned above, so just convert
        y = df_clean['Win rate'].values  # Already converted from % format
        team_names = df_clean['Name'].values

        self.feature_names = feature_cols
        return X, y, team_names

    def _convert_time_to_minutes(self, time_str):
        """Convert time string HH:MM:SS to total minutes."""    
        try:
            if isinstance(time_str, str):
                parts = time_str.split(':')
                if len(parts) == 3:
                    h, m, s = map(int, parts)
                    return h * 60 + m + s / 60
                elif len(parts) == 2:
                    m, s = map(int, parts)
                    return m + s / 60
            return float(time_str)
        except:
            return 33.0  # Default average game duration in minutes

    def train(self, X, y, test_size=0.2):
        """
        Train the model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with training metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred)
        }
        
        # Cross-validation score
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train, 
            cv=5, scoring='neg_mean_squared_error'
        )
        metrics['cv_rmse'] = np.sqrt(-cv_scores.mean())
        metrics['cv_rmse_std'] = np.sqrt(cv_scores.std())
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        return metrics
    
    def predict_team_strength(self, X):
        """
        Predict team strength (win rate) for given features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted win rates
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def rank_teams(self, df):
        """
        Rank all teams by predicted strength.
        
        Args:
            df: DataFrame with team statistics
            
        Returns:
            DataFrame with teams ranked by predicted strength
        """
        X, y_actual, team_names = self.prepare_features(df)
        y_pred = self.predict_team_strength(X)
        
        results = pd.DataFrame({
            'Team': team_names,
            'Region': df['Region'].values,
            'Actual_WinRate': y_actual,
            'Predicted_Strength': y_pred,
            'Difference': y_pred - y_actual
        })
        
        results = results.sort_values('Predicted_Strength', ascending=False)
        results['Rank'] = range(1, len(results) + 1)
        
        return results
    
    def get_top_features(self, n=10):
        """
        Get the top N most important features.
        
        Args:
            n: Number of features to return
            
        Returns:
            DataFrame with top features
        """
        if self.feature_importance is None:
            raise ValueError("Model must be trained first")
        
        return self.feature_importance.head(n)
    
    def check_data_quality(self, df):
        """
        Check if we have enough high-quality data for good predictions.
        
        Args:
            df: DataFrame with team statistics
            
        Returns:
            Dictionary with data quality metrics
        """
        quality_report = {
            'total_teams': len(df),
            'total_games': df['Games'].sum(),
            'avg_games_per_team': df['Games'].mean(),
            'teams_with_few_games': len(df[df['Games'] < 10]),
            'recommended_min_games': 2000,
            'data_sufficient': df['Games'].sum() >= 2000
        }
        
        # Check for missing data
        missing_data = {}
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_data[col] = missing_count
        
        quality_report['missing_data'] = missing_data
        quality_report['data_quality_score'] = self._calculate_quality_score(df)
        
        return quality_report
    
    def _calculate_quality_score(self, df):
        """Calculate overall data quality score (0-100)."""
        score = 100
        
        # Penalty for insufficient games
        total_games = df['Games'].sum()
        if total_games < 2000:
            score -= (2000 - total_games) / 2000 * 30
        
        # Penalty for teams with very few games
        few_games = len(df[df['Games'] < 10])
        if few_games > 0:
            score -= (few_games / len(df)) * 20
        
        # Penalty for missing data
        missing_pct = df.isna().sum().sum() / (len(df) * len(df.columns))
        score -= missing_pct * 50
        
        return max(0, score)
    
    def save_model(self, filepath='team_strength_model.pkl'):
        """Save the trained model to disk."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'model_type': self.model_type
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='team_strength_model.pkl'):
        """Load a trained model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data['feature_importance']
        self.model_type = model_data['model_type']
        print(f"Model loaded from {filepath}")


# Example usage
if __name__ == "__main__":
    print("✅ team_strength_predictor class loaded successfully!")
    print("\nTo use:")
    print("1. predictor = team_strength_predictor(model_type='random_forest')")
    print("2. df = pd.read_csv('your_data.csv')")
    print("3. X, y, teams = predictor.prepare_features(df)")
    print("4. metrics = predictor.train(X, y)")
    print("5. rankings = predictor.rank_teams(df)")