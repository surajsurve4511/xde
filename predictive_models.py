"""
Predictive Models Module for Financial Forecasting
Implements advanced machine learning models for stock price prediction and market forecasting
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, List, Tuple, Optional, Union
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# Machine Learning imports
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor

# Deep Learning imports (optional)
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not available. Deep learning models will be disabled.")

# Technical Analysis
import talib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialPredictiveModels:
    """
    Advanced predictive models for financial forecasting
    """
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.model_performance = {}
        
    def prepare_features(self, symbol: str, start_date: str = None, end_date: str = None, 
                        lookback_days: int = 60) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for machine learning models
        
        Args:
            symbol: Stock symbol
            start_date: Start date for data
            end_date: End date for data
            lookback_days: Number of days to look back for features
            
        Returns:
            Tuple of features DataFrame and target Series
        """
        try:
            # Set default dates
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
            # Fetch data
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=end_date)
            
            if data.empty:
                raise ValueError(f"No data found for {symbol}")
            
            # Calculate technical indicators
            features = self._calculate_technical_indicators(data)
            
            # Add fundamental features
            features = self._add_fundamental_features(features, symbol)
            
            # Add market features
            features = self._add_market_features(features)
            
            # Add time-based features
            features = self._add_time_features(features)
            
            # Create target variable (next day's return)
            features['target'] = features['Close'].shift(-1) / features['Close'] - 1
            
            # Remove rows with NaN values
            features = features.dropna()
            
            # Separate features and target
            feature_columns = [col for col in features.columns if col != 'target']
            X = features[feature_columns]
            y = features['target']
            
            return X, y
            
        except Exception as e:
            logger.error(f"Feature preparation error: {e}")
            return pd.DataFrame(), pd.Series()
    
    def _calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
        df = data.copy()
        
        # Price-based indicators
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # RSI
        df['RSI'] = self._calculate_rsi(df['Close'], 14)
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Stochastic Oscillator
        df['Stoch_K'] = self._calculate_stochastic(df['High'], df['Low'], df['Close'], 14)
        df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Price momentum
        df['Momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
        df['Momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
        df['Momentum_20'] = df['Close'] / df['Close'].shift(20) - 1
        
        # Volatility
        df['Volatility_10'] = df['Close'].rolling(window=10).std()
        df['Volatility_20'] = df['Close'].rolling(window=20).std()
        
        # Price patterns
        df['High_Low_Ratio'] = df['High'] / df['Low']
        df['Close_Open_Ratio'] = df['Close'] / df['Open']
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Stochastic Oscillator"""
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        return k_percent
    
    def _add_fundamental_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Add fundamental analysis features"""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Add fundamental ratios
            df['PE_Ratio'] = info.get('trailingPE', 0)
            df['PB_Ratio'] = info.get('priceToBook', 0)
            df['PS_Ratio'] = info.get('priceToSalesTrailing12Months', 0)
            df['PEG_Ratio'] = info.get('pegRatio', 0)
            df['Dividend_Yield'] = info.get('dividendYield', 0)
            df['Market_Cap'] = info.get('marketCap', 0)
            
            # Financial health indicators
            df['Debt_to_Equity'] = info.get('debtToEquity', 0)
            df['Current_Ratio'] = info.get('currentRatio', 0)
            df['ROE'] = info.get('returnOnEquity', 0)
            df['ROA'] = info.get('returnOnAssets', 0)
            df['Profit_Margin'] = info.get('profitMargins', 0)
            
            return df
            
        except Exception as e:
            logger.warning(f"Could not add fundamental features: {e}")
            return df
    
    def _add_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market-wide features"""
        try:
            # S&P 500 as market proxy
            market = yf.Ticker("^GSPC")
            market_data = market.history(start=df.index[0], end=df.index[-1])
            
            # Market returns
            df['Market_Return_1d'] = market_data['Close'].pct_change()
            df['Market_Return_5d'] = market_data['Close'].pct_change(5)
            df['Market_Return_20d'] = market_data['Close'].pct_change(20)
            
            # Market volatility
            df['Market_Volatility'] = market_data['Close'].rolling(window=20).std()
            
            # Beta calculation (simplified)
            stock_returns = df['Close'].pct_change()
            market_returns = market_data['Close'].pct_change()
            
            # Align dates
            common_dates = stock_returns.index.intersection(market_returns.index)
            if len(common_dates) > 20:
                stock_aligned = stock_returns.loc[common_dates]
                market_aligned = market_returns.loc[common_dates]
                
                covariance = np.cov(stock_aligned.dropna(), market_aligned.dropna())[0, 1]
                market_variance = np.var(market_aligned.dropna())
                beta = covariance / market_variance if market_variance > 0 else 1.0
                
                df['Beta'] = beta
            
            return df
            
        except Exception as e:
            logger.warning(f"Could not add market features: {e}")
            return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        df['Day_of_Week'] = df.index.dayofweek
        df['Month'] = df.index.month
        df['Quarter'] = df.index.quarter
        df['Year'] = df.index.year
        
        # Cyclical encoding
        df['Day_of_Week_sin'] = np.sin(2 * np.pi * df['Day_of_Week'] / 7)
        df['Day_of_Week_cos'] = np.cos(2 * np.pi * df['Day_of_Week'] / 7)
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        return df
    
    def train_ensemble_models(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict[str, any]:
        """
        Train ensemble of machine learning models
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with model performance and predictions
        """
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            self.scalers['standard'] = scaler
            
            # Define models
            models = {
                'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
                'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
                'LinearRegression': LinearRegression(),
                'Ridge': Ridge(alpha=1.0),
                'Lasso': Lasso(alpha=0.1),
                'SVR': SVR(kernel='rbf', C=1.0, gamma='scale'),
                'MLP': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
            }
            
            # Train models
            predictions = {}
            performance = {}
            
            for name, model in models.items():
                try:
                    # Train model
                    if name in ['SVR', 'MLP']:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                    
                    # Calculate performance metrics
                    mse = mean_squared_error(y_test, y_pred)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    
                    # Cross-validation score
                    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
                    cv_mean = -cv_scores.mean()
                    cv_std = cv_scores.std()
                    
                    performance[name] = {
                        'MSE': mse,
                        'MAE': mae,
                        'R2': r2,
                        'CV_MSE_mean': cv_mean,
                        'CV_MSE_std': cv_std
                    }
                    
                    predictions[name] = y_pred
                    self.models[name] = model
                    
                    logger.info(f"{name} trained successfully - R2: {r2:.4f}")
                    
                except Exception as e:
                    logger.error(f"Error training {name}: {e}")
            
            # Ensemble prediction (simple average)
            if predictions:
                ensemble_pred = np.mean(list(predictions.values()), axis=0)
                ensemble_mse = mean_squared_error(y_test, ensemble_pred)
                ensemble_mae = mean_absolute_error(y_test, ensemble_pred)
                ensemble_r2 = r2_score(y_test, ensemble_pred)
                
                performance['Ensemble'] = {
                    'MSE': ensemble_mse,
                    'MAE': ensemble_mae,
                    'R2': ensemble_r2
                }
                
                predictions['Ensemble'] = ensemble_pred
            
            # Feature importance (for tree-based models)
            self._calculate_feature_importance(X.columns)
            
            self.model_performance = performance
            
            return {
                'performance': performance,
                'predictions': predictions,
                'y_test': y_test,
                'feature_names': X.columns.tolist(),
                'feature_importance': self.feature_importance
            }
            
        except Exception as e:
            logger.error(f"Model training error: {e}")
            return {'error': str(e)}
    
    def _calculate_feature_importance(self, feature_names: List[str]):
        """Calculate feature importance for tree-based models"""
        self.feature_importance = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                self.feature_importance[name] = dict(zip(feature_names, importance))
    
    def train_lstm_model(self, X: pd.DataFrame, y: pd.Series, sequence_length: int = 60, 
                        test_size: float = 0.2) -> Dict[str, any]:
        """
        Train LSTM model for time series prediction
        
        Args:
            X: Feature matrix
            y: Target variable
            sequence_length: Length of input sequences
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with LSTM model results
        """
        if not TF_AVAILABLE:
            return {'error': 'TensorFlow not available'}
        
        try:
            # Prepare sequences
            X_seq, y_seq = self._create_sequences(X.values, y.values, sequence_length)
            
            # Split data
            split_idx = int(len(X_seq) * (1 - test_size))
            X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
            y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
            
            # Scale features
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
            X_test_scaled = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
            
            self.scalers['lstm'] = scaler
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(sequence_length, X.shape[1])),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
            
            # Train model
            history = model.fit(
                X_train_scaled, y_train,
                epochs=50,
                batch_size=32,
                validation_split=0.2,
                verbose=0
            )
            
            # Make predictions
            y_pred = model.predict(X_test_scaled)
            
            # Calculate performance
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            self.models['LSTM'] = model
            
            return {
                'model': model,
                'history': history.history,
                'performance': {
                    'MSE': mse,
                    'MAE': mae,
                    'R2': r2
                },
                'predictions': y_pred.flatten(),
                'y_test': y_test
            }
            
        except Exception as e:
            logger.error(f"LSTM training error: {e}")
            return {'error': str(e)}
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM"""
        X_seq, y_seq = [], []
        
        for i in range(sequence_length, len(X)):
            X_seq.append(X[i-sequence_length:i])
            y_seq.append(y[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def predict_future_prices(self, symbol: str, days_ahead: int = 5, 
                             model_name: str = 'Ensemble') -> Dict[str, any]:
        """
        Predict future stock prices
        
        Args:
            symbol: Stock symbol
            days_ahead: Number of days to predict ahead
            model_name: Name of the model to use
            
        Returns:
            Dictionary with predictions and confidence intervals
        """
        try:
            if model_name not in self.models:
                return {'error': f'Model {model_name} not found'}
            
            # Get recent data
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
            X, y = self.prepare_features(symbol, start_date, end_date)
            
            if X.empty:
                return {'error': 'Could not prepare features'}
            
            # Get latest features
            latest_features = X.iloc[-1:].values
            
            # Make predictions
            model = self.models[model_name]
            
            if model_name == 'LSTM':
                # For LSTM, we need sequences
                sequence_length = 60
                if len(X) >= sequence_length:
                    latest_sequence = X.iloc[-sequence_length:].values
                    latest_sequence = latest_sequence.reshape(1, sequence_length, -1)
                    
                    if 'lstm' in self.scalers:
                        scaler = self.scalers['lstm']
                        latest_sequence = scaler.transform(
                            latest_sequence.reshape(-1, latest_sequence.shape[-1])
                        ).reshape(latest_sequence.shape)
                    
                    prediction = model.predict(latest_sequence)[0][0]
                else:
                    return {'error': 'Insufficient data for LSTM prediction'}
            else:
                if model_name in ['SVR', 'MLP'] and 'standard' in self.scalers:
                    scaler = self.scalers['standard']
                    latest_features = scaler.transform(latest_features)
                
                prediction = model.predict(latest_features)[0]
            
            # Calculate confidence interval (simplified)
            confidence_interval = self._calculate_confidence_interval(prediction, model_name)
            
            # Get current price for context
            ticker = yf.Ticker(symbol)
            current_price = ticker.history(period="1d")['Close'].iloc[-1]
            
            # Convert return prediction to price prediction
            predicted_price = current_price * (1 + prediction)
            
            return {
                'symbol': symbol,
                'current_price': current_price,
                'predicted_return': prediction,
                'predicted_price': predicted_price,
                'confidence_interval': confidence_interval,
                'model_used': model_name,
                'prediction_date': datetime.now().isoformat(),
                'days_ahead': days_ahead
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {'error': str(e)}
    
    def _calculate_confidence_interval(self, prediction: float, model_name: str) -> Dict[str, float]:
        """Calculate confidence interval for prediction"""
        # Simplified confidence interval calculation
        if model_name in self.model_performance:
            mse = self.model_performance[model_name].get('MSE', 0.01)
            std_error = np.sqrt(mse)
            
            # 95% confidence interval
            margin_of_error = 1.96 * std_error
            
            return {
                'lower_bound': prediction - margin_of_error,
                'upper_bound': prediction + margin_of_error,
                'confidence_level': 0.95
            }
        else:
            # Default confidence interval
            margin_of_error = 0.05  # 5% margin
            
            return {
                'lower_bound': prediction - margin_of_error,
                'upper_bound': prediction + margin_of_error,
                'confidence_level': 0.95
            }
    
    def generate_prediction_report(self, symbol: str, predictions: Dict[str, any]) -> str:
        """Generate a comprehensive prediction report"""
        try:
            report = []
            report.append("=" * 60)
            report.append("STOCK PRICE PREDICTION REPORT")
            report.append("=" * 60)
            report.append(f"Symbol: {symbol}")
            report.append(f"Prediction Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
            
            # Current Information
            report.append("CURRENT INFORMATION")
            report.append("-" * 20)
            report.append(f"Current Price: ${predictions.get('current_price', 'N/A'):.2f}")
            report.append(f"Model Used: {predictions.get('model_used', 'N/A')}")
            report.append("")
            
            # Predictions
            report.append("PREDICTIONS")
            report.append("-" * 12)
            report.append(f"Predicted Return: {predictions.get('predicted_return', 0):.2%}")
            report.append(f"Predicted Price: ${predictions.get('predicted_price', 0):.2f}")
            
            # Confidence Interval
            ci = predictions.get('confidence_interval', {})
            if ci:
                report.append(f"Confidence Interval: {ci.get('confidence_level', 0):.1%}")
                report.append(f"Lower Bound: ${predictions.get('current_price', 0) * (1 + ci.get('lower_bound', 0)):.2f}")
                report.append(f"Upper Bound: ${predictions.get('current_price', 0) * (1 + ci.get('upper_bound', 0)):.2f}")
            
            report.append("")
            
            # Model Performance
            if hasattr(self, 'model_performance') and predictions.get('model_used') in self.model_performance:
                perf = self.model_performance[predictions.get('model_used')]
                report.append("MODEL PERFORMANCE")
                report.append("-" * 18)
                report.append(f"R² Score: {perf.get('R2', 0):.4f}")
                report.append(f"Mean Squared Error: {perf.get('MSE', 0):.6f}")
                report.append(f"Mean Absolute Error: {perf.get('MAE', 0):.6f}")
                report.append("")
            
            # Risk Assessment
            report.append("RISK ASSESSMENT")
            report.append("-" * 16)
            predicted_return = predictions.get('predicted_return', 0)
            if predicted_return > 0.05:
                risk_level = "High Risk - High Reward"
            elif predicted_return > 0.02:
                risk_level = "Medium Risk"
            elif predicted_return > -0.02:
                risk_level = "Low Risk"
            else:
                risk_level = "High Risk - Potential Loss"
            
            report.append(f"Risk Level: {risk_level}")
            report.append("")
            
            # Disclaimer
            report.append("DISCLAIMER")
            report.append("-" * 10)
            report.append("This prediction is for informational purposes only.")
            report.append("Past performance does not guarantee future results.")
            report.append("Always consult with a financial advisor before making investment decisions.")
            
            report.append("=" * 60)
            
            return "\n".join(report)
            
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return f"Error generating report: {str(e)}"

# Example usage
if __name__ == "__main__":
    # Initialize predictive models
    predictor = FinancialPredictiveModels()
    
    # Prepare features for a stock
    symbol = "AAPL"
    X, y = predictor.prepare_features(symbol)
    
    if not X.empty:
        print(f"Prepared {len(X)} samples with {len(X.columns)} features")
        
        # Train ensemble models
        results = predictor.train_ensemble_models(X, y)
        
        if 'error' not in results:
            print("Model Training Results:")
            for model_name, performance in results['performance'].items():
                print(f"{model_name}: R² = {performance['R2']:.4f}")
            
            # Make prediction
            prediction = predictor.predict_future_prices(symbol, days_ahead=5)
            
            if 'error' not in prediction:
                # Generate report
                report = predictor.generate_prediction_report(symbol, prediction)
                print("\n" + report)
            else:
                print(f"Prediction error: {prediction['error']}")
        else:
            print(f"Training error: {results['error']}")
    else:
        print("Could not prepare features")
