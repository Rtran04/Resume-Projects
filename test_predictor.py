"""
QUICK TEST - Run your predictor on your data
Save this as: quick_test.py
"""

import pandas as pd
from lol_wrlds_predctr import team_strength_predictor

print("=" * 60)
print("QUICK TEST - LoL Worlds Predictor")
print("=" * 60)
print()

# Load data
print("Loading data...")
df = pd.read_csv('gol_gg_teams_data.csv')
print(f"✅ Loaded {len(df)} teams")
print()

# Create predictor
print("Creating predictor...")
predictor = team_strength_predictor(model_type='random_forest')
print("✅ Predictor created")
print()

# Check data quality
print("Checking data quality...")
quality = predictor.check_data_quality(df)
print(f"Total games: {quality['total_games']}")
print(f"Data quality score: {quality['data_quality_score']:.1f}/100")
print()

# Prepare features
print("Preparing features...")
X, y, teams = predictor.prepare_features(df)
print(f"✅ Prepared {len(X)} teams with {X.shape[1]} features")
print()

# Train model
print("Training model (this takes 10-30 seconds)...")
metrics = predictor.train(X, y)
print()
print("✅ TRAINING COMPLETE!")
print()
print(f"Test R² Score: {metrics['test_r2']:.3f}")
print(f"Test RMSE: {metrics['test_rmse']:.2f}%")
print(f"Test MAE: {metrics['test_mae']:.2f}%")
print()

# Top features
print("Top 5 Most Important Features:")
top_features = predictor.get_top_features(5)
for i, row in top_features.iterrows():
    print(f"  {row['feature']:20s} - {row['importance']:.4f}")
print()

# Rankings
print("Top 10 Teams:")
rankings = predictor.rank_teams(df)
print()
for i, row in rankings.head(10).iterrows():
    print(f"{int(row['Rank']):2d}. {row['Team']:30s} - {row['Predicted_Strength']:.1f}%")
print()

# Save model
print("Saving model...")
predictor.save_model('trained_model.pkl')
print()
print("=" * 60)
print("✅ TEST COMPLETE!")
print("=" * 60)