"""
REST API Server for Financial Insights Assistant
Provides RESTful API endpoints for external integrations and automation
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
import os
from typing import Dict, List, Optional, Any
import yfinance as yf
import io
import base64
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Import our modules
from advanced_financial_llm import AdvancedFinancialLLM
from portfolio_analyzer import AdvancedPortfolioAnalyzer
from predictive_models import FinancialPredictiveModels
from risk_management import RiskManager, AlertType, RiskLevel
from backtesting_system import BacktestingEngine, TradingStrategies

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances (in production, use dependency injection)
financial_llm = None
portfolio_analyzer = None
predictive_models = None
risk_manager = None
backtesting_engine = None

def initialize_components():
    """Initialize all components"""
    global financial_llm, portfolio_analyzer, predictive_models, risk_manager, backtesting_engine
    
    try:
        financial_llm = AdvancedFinancialLLM()
        portfolio_analyzer = AdvancedPortfolioAnalyzer()
        predictive_models = FinancialPredictiveModels()
        risk_manager = RiskManager()
        backtesting_engine = BacktestingEngine()
        
        logger.info("All components initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Component initialization error: {e}")
        return False

# Initialize components on startup
if not initialize_components():
    logger.error("Failed to initialize components")

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# Health check endpoint
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'components': {
            'financial_llm': financial_llm is not None,
            'portfolio_analyzer': portfolio_analyzer is not None,
            'predictive_models': predictive_models is not None,
            'risk_manager': risk_manager is not None,
            'backtesting_engine': backtesting_engine is not None
        }
    })

# Sentiment Analysis API
@app.route('/api/sentiment/analyze', methods=['POST'])
def analyze_sentiment():
    """Analyze sentiment of financial text"""
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Text is required'}), 400
        
        text = data['text']
        include_technical = data.get('include_technical', True)
        
        result = financial_llm.analyze_sentiment_advanced(text, include_technical)
        
        return jsonify({
            'success': True,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Sentiment analysis error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/sentiment/news', methods=['POST'])
def analyze_news_sentiment():
    """Analyze sentiment of financial news"""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400
        
        query = data['query']
        max_articles = data.get('max_articles', 20)
        
        # This would need the enhanced Gemini agent
        # For now, return a placeholder
        result = {
            'query': query,
            'total_articles': 0,
            'overall_sentiment': 'neutral',
            'sentiment_score': 0.0,
            'message': 'News sentiment analysis requires Gemini agent integration'
        }
        
        return jsonify({
            'success': True,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"News sentiment analysis error: {e}")
        return jsonify({'error': str(e)}), 500

# Portfolio Analysis API
@app.route('/api/portfolio/analyze', methods=['POST'])
def analyze_portfolio():
    """Analyze portfolio performance and risk"""
    try:
        data = request.get_json()
        
        if not data or 'symbols' not in data:
            return jsonify({'error': 'Symbols are required'}), 400
        
        symbols = data['symbols']
        weights = data.get('weights', None)
        start_date = data.get('start_date', None)
        end_date = data.get('end_date', None)
        
        result = portfolio_analyzer.analyze_portfolio(symbols, weights, start_date, end_date)
        
        return jsonify({
            'success': True,
            'result': result,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Portfolio analysis error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/portfolio/optimize', methods=['POST'])
def optimize_portfolio():
    """Get portfolio optimization suggestions"""
    try:
        data = request.get_json()
        
        if not data or 'symbols' not in data:
            return jsonify({'error': 'Symbols are required'}), 400
        
        symbols = data['symbols']
        current_weights = data.get('weights', None)
        
        # Get market data for optimization
        market_data = {}
        for symbol in symbols:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="1y")
            if not df.empty:
                market_data[symbol] = df
        
        if not market_data:
            return jsonify({'error': 'No market data available'}), 400
        
        # Perform optimization analysis
        if current_weights is None:
            current_weights = [1.0 / len(symbols)] * len(symbols)
        
        analysis = portfolio_analyzer.analyze_portfolio(symbols, current_weights)
        optimization = analysis.get('optimization_suggestions', {})
        
        return jsonify({
            'success': True,
            'result': optimization,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Portfolio optimization error: {e}")
        return jsonify({'error': str(e)}), 500

# Predictive Models API
@app.route('/api/predict/price', methods=['POST'])
def predict_price():
    """Predict future stock price"""
    try:
        data = request.get_json()
        
        if not data or 'symbol' not in data:
            return jsonify({'error': 'Symbol is required'}), 400
        
        symbol = data['symbol']
        days_ahead = data.get('days_ahead', 5)
        model_type = data.get('model_type', 'Ensemble')
        
        # Prepare features
        X, y = predictive_models.prepare_features(symbol)
        
        if X.empty:
            return jsonify({'error': 'Insufficient data for prediction'}), 400
        
        # Train models
        training_results = predictive_models.train_ensemble_models(X, y)
        
        if 'error' in training_results:
            return jsonify({'error': training_results['error']}), 400
        
        # Make prediction
        prediction = predictive_models.predict_future_prices(symbol, days_ahead, model_type)
        
        return jsonify({
            'success': True,
            'result': prediction,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Price prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/train', methods=['POST'])
def train_models():
    """Train predictive models for a symbol"""
    try:
        data = request.get_json()
        
        if not data or 'symbol' not in data:
            return jsonify({'error': 'Symbol is required'}), 400
        
        symbol = data['symbol']
        test_size = data.get('test_size', 0.2)
        
        # Prepare features
        X, y = predictive_models.prepare_features(symbol)
        
        if X.empty:
            return jsonify({'error': 'Insufficient data for training'}), 400
        
        # Train models
        results = predictive_models.train_ensemble_models(X, y, test_size)
        
        return jsonify({
            'success': True,
            'result': results,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Model training error: {e}")
        return jsonify({'error': str(e)}), 500

# Risk Management API
@app.route('/api/risk/monitor', methods=['POST'])
def start_risk_monitoring():
    """Start risk monitoring for symbols"""
    try:
        data = request.get_json()
        
        if not data or 'symbols' not in data:
            return jsonify({'error': 'Symbols are required'}), 400
        
        symbols = data['symbols']
        interval_minutes = data.get('interval_minutes', 15)
        
        # Add symbols to monitoring
        for symbol in symbols:
            risk_manager.add_monitoring_symbol(symbol)
        
        # Start monitoring
        risk_manager.start_monitoring(interval_minutes)
        
        return jsonify({
            'success': True,
            'message': f'Started monitoring {len(symbols)} symbols',
            'symbols': symbols,
            'interval_minutes': interval_minutes,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Risk monitoring error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/risk/alerts', methods=['GET'])
def get_risk_alerts():
    """Get active risk alerts"""
    try:
        symbol = request.args.get('symbol', None)
        risk_level = request.args.get('risk_level', None)
        
        # Convert risk_level string to enum if provided
        if risk_level:
            try:
                risk_level = RiskLevel(risk_level)
            except ValueError:
                return jsonify({'error': 'Invalid risk level'}), 400
        
        alerts = risk_manager.get_active_alerts(symbol, risk_level)
        
        # Convert alerts to JSON-serializable format
        alerts_data = []
        for alert in alerts:
            alerts_data.append({
                'id': alert.id,
                'symbol': alert.symbol,
                'alert_type': alert.alert_type.value,
                'risk_level': alert.risk_level.value,
                'message': alert.message,
                'timestamp': alert.timestamp.isoformat(),
                'data': alert.data,
                'acknowledged': alert.acknowledged,
                'resolved': alert.resolved
            })
        
        return jsonify({
            'success': True,
            'alerts': alerts_data,
            'count': len(alerts_data),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Get alerts error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/risk/summary', methods=['GET'])
def get_risk_summary():
    """Get risk summary"""
    try:
        summary = risk_manager.get_risk_summary()
        
        return jsonify({
            'success': True,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Risk summary error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/risk/acknowledge', methods=['POST'])
def acknowledge_alert():
    """Acknowledge a risk alert"""
    try:
        data = request.get_json()
        
        if not data or 'alert_id' not in data:
            return jsonify({'error': 'Alert ID is required'}), 400
        
        alert_id = data['alert_id']
        risk_manager.acknowledge_alert(alert_id)
        
        return jsonify({
            'success': True,
            'message': f'Alert {alert_id} acknowledged',
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Acknowledge alert error: {e}")
        return jsonify({'error': str(e)}), 500

# Backtesting API
@app.route('/api/backtest/run', methods=['POST'])
def run_backtest():
    """Run backtest for a strategy"""
    try:
        data = request.get_json()
        
        if not data or 'strategy' not in data or 'symbols' not in data:
            return jsonify({'error': 'Strategy and symbols are required'}), 400
        
        strategy_name = data['strategy']
        symbols = data['symbols']
        start_date = data.get('start_date', '2023-01-01')
        end_date = data.get('end_date', '2024-01-01')
        initial_capital = data.get('initial_capital', 100000)
        
        # Get strategy function
        strategy_map = {
            'buy_and_hold': TradingStrategies.buy_and_hold_strategy,
            'momentum': TradingStrategies.momentum_strategy,
            'mean_reversion': TradingStrategies.mean_reversion_strategy,
            'moving_average_crossover': TradingStrategies.moving_average_crossover_strategy,
            'rsi_strategy': TradingStrategies.rsi_strategy
        }
        
        if strategy_name not in strategy_map:
            return jsonify({'error': f'Unknown strategy: {strategy_name}'}), 400
        
        strategy_func = strategy_map[strategy_name]
        
        # Fetch data
        market_data = {}
        for symbol in symbols:
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            if not df.empty:
                market_data[symbol] = df
        
        if not market_data:
            return jsonify({'error': 'No market data available'}), 400
        
        # Run backtest
        engine = BacktestingEngine(initial_capital=initial_capital)
        result = engine.run_backtest(strategy_func, market_data, start_date, end_date)
        
        # Convert result to JSON-serializable format
        result_data = {
            'strategy_name': result.strategy_name,
            'start_date': result.start_date.isoformat(),
            'end_date': result.end_date.isoformat(),
            'initial_capital': result.initial_capital,
            'final_capital': result.final_capital,
            'total_return': result.total_return,
            'annualized_return': result.annualized_return,
            'volatility': result.volatility,
            'sharpe_ratio': result.sharpe_ratio,
            'max_drawdown': result.max_drawdown,
            'win_rate': result.win_rate,
            'total_trades': result.total_trades,
            'benchmark_return': result.benchmark_return,
            'alpha': result.alpha,
            'beta': result.beta,
            'information_ratio': result.information_ratio
        }
        
        return jsonify({
            'success': True,
            'result': result_data,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Backtest error: {e}")
        return jsonify({'error': str(e)}), 500

# Market Data API
@app.route('/api/market/quote', methods=['GET'])
def get_stock_quote():
    """Get real-time stock quote"""
    try:
        symbol = request.args.get('symbol')
        
        if not symbol:
            return jsonify({'error': 'Symbol is required'}), 400
        
        ticker = yf.Ticker(symbol)
        info = ticker.info
        data = ticker.history(period="1d")
        
        if data.empty:
            return jsonify({'error': 'No data available for symbol'}), 404
        
        quote = {
            'symbol': symbol,
            'price': float(data['Close'].iloc[-1]),
            'change': float(data['Close'].iloc[-1] - data['Open'].iloc[0]),
            'change_percent': float((data['Close'].iloc[-1] / data['Open'].iloc[0] - 1) * 100),
            'volume': int(data['Volume'].iloc[-1]),
            'high': float(data['High'].iloc[-1]),
            'low': float(data['Low'].iloc[-1]),
            'open': float(data['Open'].iloc[-1]),
            'market_cap': info.get('marketCap', 0),
            'pe_ratio': info.get('trailingPE', 0),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify({
            'success': True,
            'quote': quote,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Stock quote error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/market/history', methods=['GET'])
def get_stock_history():
    """Get historical stock data"""
    try:
        symbol = request.args.get('symbol')
        period = request.args.get('period', '1y')
        
        if not symbol:
            return jsonify({'error': 'Symbol is required'}), 400
        
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        if data.empty:
            return jsonify({'error': 'No data available for symbol'}), 404
        
        # Convert to JSON-serializable format
        history = []
        for date, row in data.iterrows():
            history.append({
                'date': date.isoformat(),
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': int(row['Volume'])
            })
        
        return jsonify({
            'success': True,
            'symbol': symbol,
            'period': period,
            'data': history,
            'count': len(history),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Stock history error: {e}")
        return jsonify({'error': str(e)}), 500

# Chart Generation API
@app.route('/api/charts/price', methods=['GET'])
def generate_price_chart():
    """Generate price chart"""
    try:
        symbol = request.args.get('symbol')
        period = request.args.get('period', '1mo')
        
        if not symbol:
            return jsonify({'error': 'Symbol is required'}), 400
        
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        if data.empty:
            return jsonify({'error': 'No data available for symbol'}), 404
        
        # Create chart
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data['Close'], linewidth=2, label='Close Price')
        plt.title(f'{symbol} Price Chart ({period})')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save to bytes
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        img_buffer.seek(0)
        
        # Convert to base64
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        
        plt.close()
        
        return jsonify({
            'success': True,
            'symbol': symbol,
            'period': period,
            'chart': f'data:image/png;base64,{img_base64}',
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Chart generation error: {e}")
        return jsonify({'error': str(e)}), 500

# Utility API
@app.route('/api/utils/symbols', methods=['GET'])
def get_available_symbols():
    """Get list of available symbols"""
    try:
        # Common symbols for demonstration
        symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX',
            'AMD', 'INTC', 'CRM', 'ADBE', 'PYPL', 'UBER', 'LYFT', 'SQ',
            'ROKU', 'ZM', 'PTON', 'DOCU', 'SNOW', 'PLTR', 'CRWD', 'OKTA'
        ]
        
        return jsonify({
            'success': True,
            'symbols': symbols,
            'count': len(symbols),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Get symbols error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/utils/strategies', methods=['GET'])
def get_available_strategies():
    """Get list of available trading strategies"""
    try:
        strategies = [
            {
                'name': 'buy_and_hold',
                'description': 'Buy and hold strategy',
                'parameters': []
            },
            {
                'name': 'momentum',
                'description': 'Momentum-based strategy',
                'parameters': ['lookback', 'threshold']
            },
            {
                'name': 'mean_reversion',
                'description': 'Mean reversion using Bollinger Bands',
                'parameters': ['lookback', 'threshold']
            },
            {
                'name': 'moving_average_crossover',
                'description': 'Moving average crossover strategy',
                'parameters': ['fast_period', 'slow_period']
            },
            {
                'name': 'rsi_strategy',
                'description': 'RSI-based strategy',
                'parameters': ['oversold', 'overbought']
            }
        ]
        
        return jsonify({
            'success': True,
            'strategies': strategies,
            'count': len(strategies),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Get strategies error: {e}")
        return jsonify({'error': str(e)}), 500

# Documentation endpoint
@app.route('/api/docs', methods=['GET'])
def api_documentation():
    """API documentation"""
    docs = {
        'title': 'Financial Insights Assistant API',
        'version': '1.0.0',
        'description': 'RESTful API for financial analysis, prediction, and risk management',
        'endpoints': {
            'sentiment': {
                '/api/sentiment/analyze': 'POST - Analyze sentiment of financial text',
                '/api/sentiment/news': 'POST - Analyze sentiment of financial news'
            },
            'portfolio': {
                '/api/portfolio/analyze': 'POST - Analyze portfolio performance',
                '/api/portfolio/optimize': 'POST - Get portfolio optimization suggestions'
            },
            'predict': {
                '/api/predict/price': 'POST - Predict future stock price',
                '/api/predict/train': 'POST - Train predictive models'
            },
            'risk': {
                '/api/risk/monitor': 'POST - Start risk monitoring',
                '/api/risk/alerts': 'GET - Get active risk alerts',
                '/api/risk/summary': 'GET - Get risk summary',
                '/api/risk/acknowledge': 'POST - Acknowledge risk alert'
            },
            'backtest': {
                '/api/backtest/run': 'POST - Run backtest for strategy'
            },
            'market': {
                '/api/market/quote': 'GET - Get real-time stock quote',
                '/api/market/history': 'GET - Get historical stock data'
            },
            'charts': {
                '/api/charts/price': 'GET - Generate price chart'
            },
            'utils': {
                '/api/utils/symbols': 'GET - Get available symbols',
                '/api/utils/strategies': 'GET - Get available strategies'
            }
        },
        'authentication': 'None (for demo purposes)',
        'rate_limits': 'None (for demo purposes)',
        'timestamp': datetime.now().isoformat()
    }
    
    return jsonify(docs)

if __name__ == '__main__':
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    print(f"Starting Financial Insights Assistant API server...")
    print(f"Server will be available at: http://localhost:{port}")
    print(f"API documentation: http://localhost:{port}/api/docs")
    print(f"Health check: http://localhost:{port}/health")
    
    app.run(host='0.0.0.0', port=port, debug=debug)
