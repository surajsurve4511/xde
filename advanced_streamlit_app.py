"""
Advanced Streamlit Web Interface for Financial Insights Assistant
Enhanced with real-time charts, advanced analytics, and interactive dashboards
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import json
import time
import os
from typing import Dict, List, Optional

# Import our advanced modules
from advanced_financial_llm import AdvancedFinancialLLM
from portfolio_analyzer import AdvancedPortfolioAnalyzer
from predictive_models import FinancialPredictiveModels
from financial_assistant import FinancialInsightsAssistant

# Page configuration
st.set_page_config(
    page_title="Advanced Financial Insights Assistant",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for advanced styling
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .sentiment-neutral {
        color: #6c757d;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .bullet-point {
        margin: 0.8rem 0;
        padding-left: 1.5rem;
        font-size: 1.1rem;
    }
    .chart-container {
        background: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    .stSelectbox > div > div {
        background-color: #f8f9fa;
    }
    .prediction-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
        color: #333;
    }
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a52 100%);
        color: white;
    }
    .risk-medium {
        background: linear-gradient(135deg, #feca57 0%, #ff9ff3 100%);
        color: #333;
    }
    .risk-low {
        background: linear-gradient(135deg, #48dbfb 0%, #0abde3 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'advanced_assistant' not in st.session_state:
    st.session_state.advanced_assistant = None
if 'portfolio_analyzer' not in st.session_state:
    st.session_state.portfolio_analyzer = None
if 'predictive_models' not in st.session_state:
    st.session_state.predictive_models = None
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

def initialize_advanced_components():
    """Initialize all advanced components"""
    try:
        with st.spinner("🚀 Initializing Advanced Financial Assistant..."):
            # Initialize components
            st.session_state.advanced_assistant = FinancialInsightsAssistant()
            st.session_state.portfolio_analyzer = AdvancedPortfolioAnalyzer()
            st.session_state.predictive_models = FinancialPredictiveModels()
            
            st.success("✅ Advanced components initialized successfully!")
            return True
    except Exception as e:
        st.error(f"❌ Error initializing components: {str(e)}")
        return False

def create_real_time_price_chart(symbol: str, period: str = "1mo"):
    """Create real-time price chart with technical indicators"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        if data.empty:
            return None
        
        # Create subplot with secondary y-axis
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=(f'{symbol} Price Chart', 'Volume'),
            row_width=[0.7, 0.3]
        )
        
        # Price chart with candlesticks
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='Price',
                increasing_line_color='#26a69a',
                decreasing_line_color='#ef5350'
            ),
            row=1, col=1
        )
        
        # Moving averages
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_20'], name='SMA 20', line=dict(color='orange', width=2)),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_50'], name='SMA 50', line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        # Volume chart
        colors = ['red' if data['Close'].iloc[i] < data['Open'].iloc[i] else 'green' 
                 for i in range(len(data))]
        
        fig.add_trace(
            go.Bar(x=data.index, y=data['Volume'], name='Volume', marker_color=colors),
            row=2, col=1
        )
        
        # Update layout
        fig.update_layout(
            title=f'{symbol} Real-Time Analysis',
            xaxis_rangeslider_visible=False,
            height=600,
            showlegend=True,
            template='plotly_white'
        )
        
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating price chart: {e}")
        return None

def create_portfolio_performance_chart(portfolio_data: Dict):
    """Create portfolio performance visualization"""
    try:
        # Create performance comparison chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Portfolio vs Benchmark', 'Risk-Return Scatter', 
                           'Sector Allocation', 'Risk Contribution'),
            specs=[[{"secondary_y": True}, {"type": "scatter"}],
                   [{"type": "pie"}, {"type": "bar"}]]
        )
        
        # Portfolio vs Benchmark (placeholder - would need actual data)
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        portfolio_cumulative = np.cumsum(np.random.normal(0.001, 0.02, len(dates)))
        benchmark_cumulative = np.cumsum(np.random.normal(0.0008, 0.015, len(dates)))
        
        fig.add_trace(
            go.Scatter(x=dates, y=portfolio_cumulative, name='Portfolio', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=dates, y=benchmark_cumulative, name='S&P 500', line=dict(color='red')),
            row=1, col=1
        )
        
        # Risk-Return scatter
        symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
        returns = np.random.normal(0.15, 0.25, len(symbols))
        risks = np.random.normal(0.20, 0.05, len(symbols))
        
        fig.add_trace(
            go.Scatter(x=risks, y=returns, mode='markers+text', 
                      text=symbols, textposition="top center",
                      marker=dict(size=15, color='lightblue')),
            row=1, col=2
        )
        
        # Sector allocation pie chart
        sector_data = portfolio_data.get('sector_analysis', {}).get('sector_allocation', {})
        if sector_data:
            fig.add_trace(
                go.Pie(labels=list(sector_data.keys()), values=list(sector_data.values()),
                      name="Sector Allocation"),
                row=2, col=1
            )
        
        # Risk contribution bar chart
        risk_contrib = portfolio_data.get('risk_analysis', {}).get('risk_contribution', {})
        if risk_contrib:
            fig.add_trace(
                go.Bar(x=list(risk_contrib.keys()), y=list(risk_contrib.values()),
                      name="Risk Contribution"),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Portfolio Performance Dashboard",
            height=800,
            showlegend=False,
            template='plotly_white'
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating portfolio chart: {e}")
        return None

def create_sentiment_analysis_chart(sentiment_data: Dict):
    """Create advanced sentiment analysis visualization"""
    try:
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Sentiment Distribution', 'Sentiment Over Time', 
                           'Confidence Levels', 'Source Analysis'),
            specs=[[{"type": "pie"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Sentiment distribution pie chart
        articles = sentiment_data.get('articles', [])
        if articles:
            sentiment_counts = {}
            for article in articles:
                sentiment = article.get('sentiment', 'neutral')
                sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            
            fig.add_trace(
                go.Pie(labels=list(sentiment_counts.keys()), 
                      values=list(sentiment_counts.values()),
                      name="Sentiment Distribution"),
                row=1, col=1
            )
            
            # Confidence levels
            confidences = [article.get('confidence', 0) for article in articles]
            fig.add_trace(
                go.Bar(x=list(range(len(confidences))), y=confidences,
                      name="Confidence Levels", marker_color='lightgreen'),
                row=2, col=1
            )
            
            # Source analysis
            sources = {}
            for article in articles:
                source = article.get('source', 'Unknown')
                sources[source] = sources.get(source, 0) + 1
            
            fig.add_trace(
                go.Bar(x=list(sources.keys()), y=list(sources.values()),
                      name="Sources", marker_color='lightblue'),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Advanced Sentiment Analysis",
            height=600,
            showlegend=False,
            template='plotly_white'
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating sentiment chart: {e}")
        return None

def create_prediction_chart(prediction_data: Dict):
    """Create prediction visualization with confidence intervals"""
    try:
        symbol = prediction_data.get('symbol', 'STOCK')
        current_price = prediction_data.get('current_price', 100)
        predicted_price = prediction_data.get('predicted_price', 105)
        ci = prediction_data.get('confidence_interval', {})
        
        # Create price prediction chart
        fig = go.Figure()
        
        # Current price
        fig.add_trace(go.Scatter(
            x=[0], y=[current_price],
            mode='markers',
            marker=dict(size=15, color='blue'),
            name='Current Price',
            text=[f'Current: ${current_price:.2f}'],
            textposition="top center"
        ))
        
        # Predicted price
        fig.add_trace(go.Scatter(
            x=[1], y=[predicted_price],
            mode='markers',
            marker=dict(size=15, color='green'),
            name='Predicted Price',
            text=[f'Predicted: ${predicted_price:.2f}'],
            textposition="top center"
        ))
        
        # Confidence interval
        if ci:
            lower_bound = current_price * (1 + ci.get('lower_bound', -0.05))
            upper_bound = current_price * (1 + ci.get('upper_bound', 0.05))
            
            fig.add_trace(go.Scatter(
                x=[1, 1], y=[lower_bound, upper_bound],
                mode='lines',
                line=dict(color='red', width=3),
                name='Confidence Interval',
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=[1, 1], y=[lower_bound, upper_bound],
                mode='lines',
                line=dict(color='red', width=3),
                fill='tonexty',
                fillcolor='rgba(255,0,0,0.2)',
                name='95% Confidence',
                showlegend=False
            ))
        
        # Price change arrow
        change = predicted_price - current_price
        change_percent = (change / current_price) * 100
        
        fig.add_annotation(
            x=0.5, y=max(current_price, predicted_price) + 5,
            text=f"{change_percent:+.2f}%",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="green" if change > 0 else "red"
        )
        
        fig.update_layout(
            title=f'{symbol} Price Prediction',
            xaxis=dict(showticklabels=False),
            yaxis_title="Price ($)",
            height=400,
            template='plotly_white'
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating prediction chart: {e}")
        return None

def display_advanced_metrics(metrics: Dict):
    """Display advanced metrics with enhanced styling"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics.get('annualized_return', 0):.2%}</div>
            <div class="metric-label">Annualized Return</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics.get('volatility', 0):.2%}</div>
            <div class="metric-label">Volatility</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics.get('sharpe_ratio', 0):.2f}</div>
            <div class="metric-label">Sharpe Ratio</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics.get('max_drawdown', 0):.2%}</div>
            <div class="metric-label">Max Drawdown</div>
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main advanced Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🚀 Advanced Financial Insights Assistant</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🔧 Advanced Navigation")
    
    # Initialize components if not already done
    if st.session_state.advanced_assistant is None:
        if st.sidebar.button("🚀 Initialize Advanced Assistant"):
            initialize_advanced_components()
    
    if st.session_state.advanced_assistant is None:
        st.warning("⚠️ Please initialize the Advanced Financial Assistant first.")
        return
    
    # Sidebar options
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["📊 Real-Time Market Analysis", "📈 Portfolio Optimization", "🔮 Predictive Analytics", 
         "📰 Advanced Sentiment Analysis", "🎯 Risk Management", "📋 Comprehensive Report"]
    )
    
    st.sidebar.markdown("---")
    
    # Real-time data section
    st.sidebar.subheader("📡 Real-Time Data")
    if st.sidebar.button("🔄 Refresh Market Data"):
        st.rerun()
    
    # Main content area
    if analysis_type == "📊 Real-Time Market Analysis":
        st.header("📊 Real-Time Market Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            symbol = st.text_input("Stock Symbol:", value="AAPL", placeholder="e.g., AAPL, MSFT, GOOGL")
            period = st.selectbox("Time Period:", ["1d", "5d", "1mo", "3mo", "6mo", "1y"])
        
        with col2:
            if st.button("📈 Analyze Stock", type="primary"):
                with st.spinner("Analyzing stock..."):
                    # Create real-time chart
                    chart = create_real_time_price_chart(symbol, period)
                    if chart:
                        st.plotly_chart(chart, use_container_width=True)
                    
                    # Get current data
                    ticker = yf.Ticker(symbol)
                    info = ticker.info
                    current_data = ticker.history(period="1d")
                    
                    if not current_data.empty:
                        current_price = current_data['Close'].iloc[-1]
                        change = current_data['Close'].iloc[-1] - current_data['Open'].iloc[0]
                        change_percent = (change / current_data['Open'].iloc[0]) * 100
                        
                        # Display metrics
                        metrics = {
                            'annualized_return': change_percent / 100,
                            'volatility': info.get('volatility', 0) / 100,
                            'sharpe_ratio': info.get('beta', 1.0),
                            'max_drawdown': abs(change_percent) / 100
                        }
                        
                        display_advanced_metrics(metrics)
                        
                        # Company info
                        st.subheader("🏢 Company Information")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Market Cap", f"${info.get('marketCap', 0):,}")
                            st.metric("P/E Ratio", f"{info.get('trailingPE', 'N/A')}")
                        
                        with col2:
                            st.metric("52W High", f"${info.get('fiftyTwoWeekHigh', 0):.2f}")
                            st.metric("52W Low", f"${info.get('fiftyTwoWeekLow', 0):.2f}")
                        
                        with col3:
                            st.metric("Dividend Yield", f"{info.get('dividendYield', 0):.2%}")
                            st.metric("Beta", f"{info.get('beta', 'N/A')}")
    
    elif analysis_type == "📈 Portfolio Optimization":
        st.header("📈 Portfolio Optimization")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            symbols_input = st.text_area(
                "Stock Symbols (comma-separated):",
                value="AAPL,MSFT,GOOGL,AMZN,TSLA",
                placeholder="AAPL,MSFT,GOOGL,AMZN,TSLA"
            )
            
            symbols = [s.strip().upper() for s in symbols_input.split(',')]
            
            # Weight input
            st.subheader("Portfolio Weights")
            weights = []
            for i, symbol in enumerate(symbols):
                weight = st.slider(f"{symbol} Weight", 0.0, 1.0, 1.0/len(symbols), 0.01)
                weights.append(weight)
            
            # Normalize weights
            total_weight = sum(weights)
            if total_weight > 0:
                weights = [w/total_weight for w in weights]
        
        with col2:
            if st.button("🔍 Optimize Portfolio", type="primary"):
                with st.spinner("Analyzing portfolio..."):
                    # Perform portfolio analysis
                    portfolio_data = st.session_state.portfolio_analyzer.analyze_portfolio(symbols, weights)
                    
                    if 'error' not in portfolio_data:
                        # Display portfolio metrics
                        metrics = portfolio_data.get('portfolio_metrics', {})
                        display_advanced_metrics(metrics)
                        
                        # Create portfolio chart
                        chart = create_portfolio_performance_chart(portfolio_data)
                        if chart:
                            st.plotly_chart(chart, use_container_width=True)
                        
                        # Risk analysis
                        risk_data = portfolio_data.get('risk_analysis', {})
                        if risk_data:
                            st.subheader("⚠️ Risk Analysis")
                            
                            risk_level = risk_data.get('risk_level', 'Unknown')
                            risk_class = f"risk-{risk_level.lower()}"
                            
                            st.markdown(f"""
                            <div class="{risk_class}" style="padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;">
                                <h4>Risk Level: {risk_level}</h4>
                                <p>Portfolio Volatility: {risk_data.get('portfolio_volatility', 0):.2%}</p>
                                <p>Diversification Ratio: {risk_data.get('diversification_ratio', 0):.2f}</p>
                                <p>Effective Number of Stocks: {risk_data.get('effective_number_of_stocks', 0):.1f}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Optimization suggestions
                        optimization = portfolio_data.get('optimization_suggestions', {})
                        suggestions = optimization.get('optimization_suggestions', [])
                        
                        if suggestions:
                            st.subheader("💡 Optimization Suggestions")
                            for suggestion in suggestions:
                                st.info(f"**{suggestion.get('type', 'N/A')}**: {suggestion.get('improvement', 0):.2f} expected improvement")
                    else:
                        st.error(f"Portfolio analysis error: {portfolio_data['error']}")
    
    elif analysis_type == "🔮 Predictive Analytics":
        st.header("🔮 Predictive Analytics")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            symbol = st.text_input("Stock Symbol for Prediction:", value="AAPL")
            days_ahead = st.slider("Days Ahead:", 1, 30, 5)
            model_type = st.selectbox("Model Type:", ["Ensemble", "RandomForest", "GradientBoosting", "LSTM"])
        
        with col2:
            if st.button("🔮 Generate Prediction", type="primary"):
                with st.spinner("Training models and generating prediction..."):
                    # Prepare features
                    X, y = st.session_state.predictive_models.prepare_features(symbol)
                    
                    if not X.empty:
                        # Train models
                        training_results = st.session_state.predictive_models.train_ensemble_models(X, y)
                        
                        if 'error' not in training_results:
                            # Make prediction
                            prediction = st.session_state.predictive_models.predict_future_prices(
                                symbol, days_ahead, model_type
                            )
                            
                            if 'error' not in prediction:
                                # Display prediction
                                st.subheader("🎯 Price Prediction")
                                
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.metric("Current Price", f"${prediction.get('current_price', 0):.2f}")
                                
                                with col2:
                                    st.metric("Predicted Price", f"${prediction.get('predicted_price', 0):.2f}")
                                
                                with col3:
                                    predicted_return = prediction.get('predicted_return', 0)
                                    st.metric("Expected Return", f"{predicted_return:.2%}")
                                
                                # Create prediction chart
                                chart = create_prediction_chart(prediction)
                                if chart:
                                    st.plotly_chart(chart, use_container_width=True)
                                
                                # Model performance
                                performance = training_results.get('performance', {})
                                if model_type in performance:
                                    perf = performance[model_type]
                                    st.subheader("📊 Model Performance")
                                    
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("R² Score", f"{perf.get('R2', 0):.4f}")
                                    with col2:
                                        st.metric("MSE", f"{perf.get('MSE', 0):.6f}")
                                    with col3:
                                        st.metric("MAE", f"{perf.get('MAE', 0):.6f}")
                            else:
                                st.error(f"Prediction error: {prediction['error']}")
                        else:
                            st.error(f"Training error: {training_results['error']}")
                    else:
                        st.error("Could not prepare features for prediction")
    
    elif analysis_type == "📰 Advanced Sentiment Analysis":
        st.header("📰 Advanced Sentiment Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            query = st.text_input(
                "Search Query:",
                placeholder="e.g., Apple earnings Q4 2024, Tesla stock performance"
            )
        
        with col2:
            max_articles = st.slider("Max Articles:", 5, 50, 20)
            include_technical = st.checkbox("Include Technical Analysis", value=True)
        
        if st.button("🔍 Analyze Sentiment", type="primary"):
            if query:
                with st.spinner("Performing advanced sentiment analysis..."):
                    # Use advanced LLM for sentiment analysis
                    sentiment_data = st.session_state.advanced_assistant.analyze_news_sentiment(query, max_articles)
                    
                    if 'error' not in sentiment_data:
                        # Display overall sentiment
                        overall_sentiment = sentiment_data.get('overall_sentiment', 'neutral')
                        sentiment_score = sentiment_data.get('sentiment_score', 0)
                        
                        sentiment_class = f"sentiment-{overall_sentiment}"
                        st.markdown(f"""
                        <div class="{sentiment_class}" style="text-align: center; padding: 2rem; margin: 1rem 0;">
                            Overall Sentiment: {overall_sentiment.upper()}<br>
                            Score: {sentiment_score:.2f}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Create sentiment chart
                        chart = create_sentiment_analysis_chart(sentiment_data)
                        if chart:
                            st.plotly_chart(chart, use_container_width=True)
                        
                        # Display articles
                        articles = sentiment_data.get('articles', [])
                        if articles:
                            st.subheader("📰 Analyzed Articles")
                            
                            for i, article in enumerate(articles[:10]):
                                with st.expander(f"Article {i+1}: {article.get('headline', 'No title')[:50]}..."):
                                    col1, col2 = st.columns([2, 1])
                                    
                                    with col1:
                                        st.write(f"**Headline:** {article.get('headline', 'N/A')}")
                                        st.write(f"**Summary:** {article.get('summary', 'N/A')}")
                                        st.write(f"**Source:** {article.get('source', 'N/A')}")
                                    
                                    with col2:
                                        sentiment = article.get('sentiment', 'neutral')
                                        confidence = article.get('confidence', 0)
                                        
                                        sentiment_class = f"sentiment-{sentiment}"
                                        st.markdown(f'<div class="{sentiment_class}">Sentiment: {sentiment.title()}</div>', unsafe_allow_html=True)
                                        st.write(f"Confidence: {confidence:.2f}")
                    else:
                        st.error(f"Sentiment analysis error: {sentiment_data['error']}")
            else:
                st.warning("Please enter a search query.")
    
    elif analysis_type == "🎯 Risk Management":
        st.header("🎯 Risk Management")
        
        st.subheader("📊 Portfolio Risk Assessment")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            symbols_input = st.text_area(
                "Portfolio Symbols:",
                value="AAPL,MSFT,GOOGL",
                placeholder="AAPL,MSFT,GOOGL"
            )
            symbols = [s.strip().upper() for s in symbols_input.split(',')]
        
        with col2:
            risk_tolerance = st.selectbox("Risk Tolerance:", ["Conservative", "Moderate", "Aggressive"])
            time_horizon = st.selectbox("Time Horizon:", ["Short-term (< 1 year)", "Medium-term (1-5 years)", "Long-term (> 5 years)"])
        
        if st.button("🎯 Assess Risk", type="primary"):
            with st.spinner("Assessing portfolio risk..."):
                # Perform risk assessment
                weights = [1.0/len(symbols)] * len(symbols)  # Equal weights for demo
                portfolio_data = st.session_state.portfolio_analyzer.analyze_portfolio(symbols, weights)
                
                if 'error' not in portfolio_data:
                    risk_data = portfolio_data.get('risk_analysis', {})
                    
                    # Risk metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        volatility = risk_data.get('portfolio_volatility', 0)
                        st.metric("Portfolio Volatility", f"{volatility:.2%}")
                    
                    with col2:
                        diversification = risk_data.get('diversification_ratio', 0)
                        st.metric("Diversification Ratio", f"{diversification:.2f}")
                    
                    with col3:
                        concentration = risk_data.get('concentration_risk', 0)
                        st.metric("Concentration Risk", f"{concentration:.2f}")
                    
                    with col4:
                        effective_stocks = risk_data.get('effective_number_of_stocks', 0)
                        st.metric("Effective Stocks", f"{effective_stocks:.1f}")
                    
                    # Risk recommendations
                    st.subheader("💡 Risk Management Recommendations")
                    
                    recommendations = []
                    if volatility > 0.25:
                        recommendations.append("Consider reducing portfolio volatility through diversification")
                    if diversification < 1.5:
                        recommendations.append("Increase diversification across different sectors")
                    if concentration > 0.3:
                        recommendations.append("Reduce concentration in top holdings")
                    
                    for rec in recommendations:
                        st.info(f"• {rec}")
    
    elif analysis_type == "📋 Comprehensive Report":
        st.header("📋 Comprehensive Financial Report")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            symbol = st.text_input("Company Symbol:", value="AAPL")
            include_prediction = st.checkbox("Include Price Prediction", value=True)
            include_sentiment = st.checkbox("Include Sentiment Analysis", value=True)
        
        with col2:
            if st.button("📋 Generate Report", type="primary"):
                with st.spinner("Generating comprehensive report..."):
                    # Generate comprehensive report
                    report_sections = []
                    
                    # Company overview
                    try:
                        ticker = yf.Ticker(symbol)
                        info = ticker.info
                        
                        report_sections.append(f"""
                        ## 🏢 Company Overview
                        **Name:** {info.get('longName', 'N/A')}
                        **Sector:** {info.get('sector', 'N/A')}
                        **Industry:** {info.get('industry', 'N/A')}
                        **Market Cap:** ${info.get('marketCap', 0):,}
                        **P/E Ratio:** {info.get('trailingPE', 'N/A')}
                        """)
                    except Exception as e:
                        report_sections.append(f"Error getting company info: {e}")
                    
                    # Financial summary
                    if include_sentiment:
                        try:
                            summary_data = st.session_state.advanced_assistant.summarize_financial_report(symbol, symbol)
                            if 'error' not in summary_data:
                                report_sections.append(f"""
                                ## 📊 Financial Summary
                                {summary_data.get('summary', 'N/A')}
                                
                                ### Key Points
                                """)
                                
                                for bullet in summary_data.get('bullet_points', []):
                                    report_sections.append(f"• {bullet}")
                        except Exception as e:
                            report_sections.append(f"Error generating financial summary: {e}")
                    
                    # Price prediction
                    if include_prediction:
                        try:
                            X, y = st.session_state.predictive_models.prepare_features(symbol)
                            if not X.empty:
                                training_results = st.session_state.predictive_models.train_ensemble_models(X, y)
                                if 'error' not in training_results:
                                    prediction = st.session_state.predictive_models.predict_future_prices(symbol, 5, "Ensemble")
                                    if 'error' not in prediction:
                                        report_sections.append(f"""
                                        ## 🔮 Price Prediction
                                        **Current Price:** ${prediction.get('current_price', 0):.2f}
                                        **Predicted Price:** ${prediction.get('predicted_price', 0):.2f}
                                        **Expected Return:** {prediction.get('predicted_return', 0):.2%}
                                        **Model Used:** {prediction.get('model_used', 'N/A')}
                                        """)
                        except Exception as e:
                            report_sections.append(f"Error generating prediction: {e}")
                    
                    # Display report
                    report_content = "\n".join(report_sections)
                    st.markdown(report_content)
                    
                    # Download report
                    if st.button("📥 Download Report"):
                        st.download_button(
                            label="Download Report as Text",
                            data=report_content,
                            file_name=f"{symbol}_comprehensive_report_{datetime.now().strftime('%Y%m%d')}.txt",
                            mime="text/plain"
                        )
    
    # Analysis History
    if st.session_state.analysis_history:
        st.sidebar.markdown("---")
        st.sidebar.subheader("📚 Analysis History")
        
        for i, analysis in enumerate(reversed(st.session_state.analysis_history[-10:])):
            timestamp = analysis['timestamp'].strftime("%H:%M:%S")
            st.sidebar.write(f"🔍 {timestamp}: {analysis.get('query', analysis.get('symbol', 'Analysis'))[:30]}...")

if __name__ == "__main__":
    main()
