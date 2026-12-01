import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from newsapi import NewsApiClient
import requests
import json
from datetime import datetime, timedelta
import scipy.stats as stats
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

# Import Gemini for advanced AI insights
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Set page config
st.set_page_config(
    page_title="Comprehensive Financial Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .statistical-insight {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
    }
    .gemini-insight {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }
    .risk-high {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .risk-medium {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    .risk-low {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📊 Comprehensive Financial Dashboard</h1>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.title("🔧 Configuration")
st.sidebar.markdown("---")

# API Keys
st.sidebar.subheader("📡 API Keys")
alpha_vantage_key = st.sidebar.text_input("Alpha Vantage API Key", type="password")
news_api_key = st.sidebar.text_input("NewsAPI Key", type="password")
gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password")

# Initialize Gemini
if GEMINI_AVAILABLE and gemini_api_key:
    try:
        genai.configure(api_key=gemini_api_key)
        model = genai.GenerativeModel('gemini-pro')
        GEMINI_READY = True
    except Exception as e:
        st.sidebar.error(f"Gemini setup failed: {str(e)}")
        GEMINI_READY = False
else:
    GEMINI_READY = False

# Data fetching functions
@st.cache_data(ttl=300)
def get_real_stock_data(symbol, period="1y"):
    """Get real stock data from Yahoo Finance"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        if data.empty:
            return None
        return data
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {str(e)}")
        return None

@st.cache_data(ttl=900)
def get_financial_news(api_key, symbol=None, limit=10):
    """Get real financial news from NewsAPI"""
    if not api_key:
        return []
    
    try:
        newsapi = NewsApiClient(api_key=api_key)
        
        if symbol:
            articles = newsapi.get_everything(
                q=f"{symbol} OR {symbol} stock",
                language='en',
                sort_by='publishedAt',
                page_size=limit
            )
        else:
            articles = newsapi.get_everything(
                q='finance OR stock market OR economy',
                language='en',
                sort_by='publishedAt',
                page_size=limit
            )
        
        if articles['status'] == 'ok':
            news_data = []
            for article in articles['articles']:
                title = article['title'].lower()
                content = article.get('description', '').lower()
                
                positive_words = ['up', 'rise', 'gain', 'profit', 'growth', 'positive', 'strong', 'beat', 'exceed']
                negative_words = ['down', 'fall', 'loss', 'decline', 'negative', 'weak', 'miss', 'below']
                
                pos_count = sum(1 for word in positive_words if word in title or word in content)
                neg_count = sum(1 for word in negative_words if word in title or word in content)
                
                if pos_count > neg_count:
                    sentiment = "Positive"
                elif neg_count > pos_count:
                    sentiment = "Negative"
                else:
                    sentiment = "Neutral"
                
                news_data.append({
                    'title': article['title'],
                    'description': article.get('description', ''),
                    'url': article['url'],
                    'publishedAt': article['publishedAt'],
                    'sentiment': sentiment,
                    'source': article['source']['name']
                })
            
            return news_data
    except Exception as e:
        st.error(f"Error fetching news: {str(e)}")
    
    return []

def get_company_info(symbol):
    """Get company information from Yahoo Finance"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        return {
            'name': info.get('longName', symbol),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'market_cap': info.get('marketCap', 0),
            'pe_ratio': info.get('trailingPE', 0),
            'dividend_yield': info.get('dividendYield', 0),
            'beta': info.get('beta', 0)
        }
    except Exception as e:
        st.error(f"Error fetching company info: {str(e)}")
        return None

# Advanced Statistical Analysis Class
class ComprehensiveFinancialAnalyzer:
    def __init__(self, data):
        self.data = data
        self.prices = data['Close'].values
        self.returns = data['Close'].pct_change().dropna().values
        self.volume = data['Volume'].values
        
    def calculate_comprehensive_metrics(self):
        """Calculate all financial metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['current_price'] = self.prices[-1]
        metrics['price_change'] = self.prices[-1] - self.prices[-2] if len(self.prices) > 1 else 0
        metrics['price_change_pct'] = (metrics['price_change'] / self.prices[-2]) * 100 if len(self.prices) > 1 else 0
        
        # Risk metrics
        metrics['volatility'] = np.std(self.returns) * np.sqrt(252)
        metrics['sharpe_ratio'] = (np.mean(self.returns) * 252) / (np.std(self.returns) * np.sqrt(252))
        metrics['max_drawdown'] = self.calculate_max_drawdown()
        metrics['var_95'] = np.percentile(self.returns, 5)
        metrics['var_99'] = np.percentile(self.returns, 1)
        metrics['cvar_95'] = np.mean(self.returns[self.returns <= metrics['var_95']])
        
        # Statistical metrics
        metrics['skewness'] = stats.skew(self.returns)
        metrics['kurtosis'] = stats.kurtosis(self.returns)
        metrics['jarque_bera_stat'] = stats.jarque_bera(self.returns)[0]
        metrics['jarque_bera_pvalue'] = stats.jarque_bera(self.returns)[1]
        
        # Momentum metrics
        metrics['momentum_1m'] = (self.prices[-1] / self.prices[-22] - 1) * 100 if len(self.prices) >= 22 else 0
        metrics['momentum_3m'] = (self.prices[-1] / self.prices[-66] - 1) * 100 if len(self.prices) >= 66 else 0
        metrics['momentum_6m'] = (self.prices[-1] / self.prices[-132] - 1) * 100 if len(self.prices) >= 132 else 0
        
        # Volume metrics
        metrics['volume_ratio'] = np.mean(self.volume[-5:]) / np.mean(self.volume[-20:]) if len(self.volume) >= 20 else 1
        metrics['volume_trend'] = self.calculate_volume_trend()
        
        # Technical indicators
        metrics.update(self.calculate_technical_indicators())
        
        return metrics
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        cumulative = (1 + self.returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def calculate_volume_trend(self):
        """Calculate volume trend"""
        if len(self.volume) < 20:
            return 0
        
        x = np.arange(len(self.volume))
        y = self.volume
        slope, _, r_value, _, _ = stats.linregress(x, y)
        return r_value ** 2
    
    def calculate_technical_indicators(self):
        """Calculate technical indicators"""
        indicators = {}
        
        # Moving averages
        indicators['sma_20'] = self.data['Close'].rolling(window=20).mean().iloc[-1]
        indicators['sma_50'] = self.data['Close'].rolling(window=50).mean().iloc[-1]
        indicators['ema_12'] = self.data['Close'].ewm(span=12).mean().iloc[-1]
        indicators['ema_26'] = self.data['Close'].ewm(span=26).mean().iloc[-1]
        
        # MACD
        macd = indicators['ema_12'] - indicators['ema_26']
        macd_signal = self.data['Close'].ewm(span=12).mean().iloc[-1] - self.data['Close'].ewm(span=26).mean().iloc[-1]
        macd_signal = macd_signal.ewm(span=9).mean().iloc[-1]
        indicators['macd'] = macd
        indicators['macd_signal'] = macd_signal
        indicators['macd_histogram'] = macd - macd_signal
        
        # RSI
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean().iloc[-1]
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().iloc[-1]
        rs = gain / loss if loss != 0 else 0
        indicators['rsi'] = 100 - (100 / (1 + rs)) if rs != 0 else 50
        
        # Bollinger Bands
        bb_middle = self.data['Close'].rolling(window=20).mean().iloc[-1]
        bb_std = self.data['Close'].rolling(window=20).std().iloc[-1]
        indicators['bb_upper'] = bb_middle + (bb_std * 2)
        indicators['bb_lower'] = bb_middle - (bb_std * 2)
        indicators['bb_position'] = (self.prices[-1] - indicators['bb_lower']) / (indicators['bb_upper'] - indicators['bb_lower'])
        
        # Stochastic
        low_14 = self.data['Low'].rolling(window=14).min().iloc[-1]
        high_14 = self.data['High'].rolling(window=14).max().iloc[-1]
        indicators['stoch_k'] = 100 * ((self.prices[-1] - low_14) / (high_14 - low_14)) if high_14 != low_14 else 50
        indicators['stoch_d'] = self.data['Close'].rolling(window=3).mean().iloc[-1]
        
        return indicators
    
    def calculate_regime_analysis(self):
        """Identify market regimes"""
        regimes = {}
        
        # Volatility regime
        rolling_vol = pd.Series(self.returns).rolling(window=20).std()
        vol_percentile = rolling_vol.rank(pct=True).iloc[-1]
        
        if vol_percentile > 0.8:
            regimes['volatility_regime'] = 'High Volatility'
            regimes['volatility_score'] = 'High Risk'
        elif vol_percentile < 0.2:
            regimes['volatility_regime'] = 'Low Volatility'
            regimes['volatility_score'] = 'Low Risk'
        else:
            regimes['volatility_regime'] = 'Normal Volatility'
            regimes['volatility_score'] = 'Medium Risk'
        
        # Trend regime
        x = np.arange(len(self.data))
        y = self.data['Close'].values
        slope, _, r_value, _, _ = stats.linregress(x, y)
        trend_strength = r_value ** 2
        
        if trend_strength > 0.7:
            regimes['trend_regime'] = 'Strong Trend'
            regimes['trend_direction'] = 'Upward' if slope > 0 else 'Downward'
        elif trend_strength < 0.3:
            regimes['trend_regime'] = 'Sideways'
            regimes['trend_direction'] = 'Neutral'
        else:
            regimes['trend_regime'] = 'Weak Trend'
            regimes['trend_direction'] = 'Upward' if slope > 0 else 'Downward'
        
        return regimes

def get_gemini_comprehensive_analysis(symbol, data, company_info, news_data, metrics, regimes):
    """Get comprehensive AI analysis from Gemini"""
    if not GEMINI_READY:
        return "Gemini AI not available. Please configure API key."
    
    try:
        # Prepare comprehensive context
        context = f"""
        Provide a comprehensive financial analysis for {symbol}:
        
        COMPANY PROFILE:
        - Name: {company_info.get('name', symbol)}
        - Sector: {company_info.get('sector', 'N/A')}
        - Industry: {company_info.get('industry', 'N/A')}
        - Market Cap: ${company_info.get('market_cap', 0)/1e9:.1f}B
        - P/E Ratio: {company_info.get('pe_ratio', 0):.2f}
        - Beta: {company_info.get('beta', 0):.2f}
        - Dividend Yield: {company_info.get('dividend_yield', 0)*100:.2f}%
        
        FINANCIAL METRICS:
        - Current Price: ${metrics.get('current_price', 0):.2f}
        - Daily Change: {metrics.get('price_change_pct', 0):+.2f}%
        - Volatility (Annualized): {metrics.get('volatility', 0):.2%}
        - Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
        - Maximum Drawdown: {metrics.get('max_drawdown', 0):.2%}
        - Value at Risk (95%): {metrics.get('var_95', 0):.2%}
        - Skewness: {metrics.get('skewness', 0):.2f}
        - Kurtosis: {metrics.get('kurtosis', 0):.2f}
        
        TECHNICAL ANALYSIS:
        - RSI: {metrics.get('rsi', 0):.1f}
        - MACD: {metrics.get('macd', 0):.3f}
        - Bollinger Band Position: {metrics.get('bb_position', 0):.2f}
        - Stochastic %K: {metrics.get('stoch_k', 0):.1f}
        
        MOMENTUM ANALYSIS:
        - 1-Month Momentum: {metrics.get('momentum_1m', 0):.2f}%
        - 3-Month Momentum: {metrics.get('momentum_3m', 0):.2f}%
        - 6-Month Momentum: {metrics.get('momentum_6m', 0):.2f}%
        
        MARKET REGIME:
        - Volatility Regime: {regimes.get('volatility_regime', 'N/A')}
        - Trend Regime: {regimes.get('trend_regime', 'N/A')}
        - Trend Direction: {regimes.get('trend_direction', 'N/A')}
        
        NEWS SENTIMENT:
        - Positive Articles: {len([n for n in news_data if n['sentiment'] == 'Positive'])}
        - Negative Articles: {len([n for n in news_data if n['sentiment'] == 'Negative'])}
        - Neutral Articles: {len([n for n in news_data if n['sentiment'] == 'Neutral'])}
        
        Please provide:
        1. Executive Summary
        2. Investment Thesis
        3. Risk Assessment
        4. Technical Outlook
        5. Market Sentiment Analysis
        6. Investment Recommendation (Buy/Hold/Sell)
        7. Key Risks and Opportunities
        8. Price Target and Time Horizon
        
        Format your response with clear sections and actionable insights.
        """
        
        response = model.generate_content(context)
        return response.text
    except Exception as e:
        return f"Error generating Gemini analysis: {str(e)}"

# Main Dashboard
def main():
    # Stock selection
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        symbol = st.text_input("Enter Stock Symbol", value="AAPL", help="Enter a stock symbol (e.g., AAPL, MSFT, GOOGL)")
    
    with col2:
        period = st.selectbox("Time Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"])
    
    with col3:
        analyze_button = st.button("🔍 Analyze", type="primary")
    
    if analyze_button and symbol:
        with st.spinner("Performing comprehensive analysis..."):
            # Get data
            data = get_real_stock_data(symbol, period)
            company_info = get_company_info(symbol)
            news_data = get_financial_news(news_api_key, symbol, 15) if news_api_key else []
            
            if data is not None:
                # Perform comprehensive analysis
                analyzer = ComprehensiveFinancialAnalyzer(data)
                metrics = analyzer.calculate_comprehensive_metrics()
                regimes = analyzer.calculate_regime_analysis()
                
                # Store in session state
                st.session_state.symbol = symbol
                st.session_state.data = data
                st.session_state.company_info = company_info
                st.session_state.news_data = news_data
                st.session_state.metrics = metrics
                st.session_state.regimes = regimes
                
                st.success(f"✅ Analysis complete for {symbol}")
            else:
                st.error(f"Could not fetch data for {symbol}")
    
    # Display results if analysis is complete
    if hasattr(st.session_state, 'symbol') and st.session_state.symbol:
        symbol = st.session_state.symbol
        data = st.session_state.data
        company_info = st.session_state.company_info
        news_data = st.session_state.news_data
        metrics = st.session_state.metrics
        regimes = st.session_state.regimes
        
        # Company Overview
        st.subheader(f"🏢 {company_info['name']} ({symbol})")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write(f"**Sector:** {company_info['sector']}")
            st.write(f"**Industry:** {company_info['industry']}")
        
        with col2:
            st.write(f"**Market Cap:** ${company_info['market_cap']/1e9:.1f}B")
            st.write(f"**P/E Ratio:** {company_info['pe_ratio']:.2f}")
        
        with col3:
            st.write(f"**Beta:** {company_info['beta']:.2f}")
            st.write(f"**Dividend Yield:** {company_info['dividend_yield']*100:.2f}%")
        
        # Key Metrics Dashboard
        st.subheader("📊 Key Financial Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"${metrics['current_price']:.2f}", f"{metrics['price_change_pct']:+.2f}%")
            st.metric("Volatility", f"{metrics['volatility']:.2%}")
        
        with col2:
            st.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
            st.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
        
        with col3:
            st.metric("VaR (95%)", f"{metrics['var_95']:.2%}")
            st.metric("Skewness", f"{metrics['skewness']:.2f}")
        
        with col4:
            st.metric("Kurtosis", f"{metrics['kurtosis']:.2f}")
            st.metric("Volume Ratio", f"{metrics['volume_ratio']:.2f}x")
        
        # Risk Assessment
        st.subheader("⚠️ Risk Assessment")
        
        risk_level = "Low"
        risk_class = "risk-low"
        if metrics['volatility'] > 0.3:
            risk_level = "High"
            risk_class = "risk-high"
        elif metrics['volatility'] > 0.15:
            risk_level = "Medium"
            risk_class = "risk-medium"
        
        st.markdown(f'<div class="metric-card {risk_class}"><strong>Overall Risk Level:</strong> {risk_level}</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f'<div class="metric-card"><strong>Volatility Regime:</strong> {regimes["volatility_regime"]}</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown(f'<div class="metric-card"><strong>Trend Regime:</strong> {regimes["trend_regime"]}</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown(f'<div class="metric-card"><strong>Trend Direction:</strong> {regimes["trend_direction"]}</div>', unsafe_allow_html=True)
        
        # Technical Analysis
        st.subheader("📈 Technical Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            rsi = metrics['rsi']
            st.metric("RSI", f"{rsi:.1f}")
            if rsi > 70:
                st.warning("Overbought")
            elif rsi < 30:
                st.success("Oversold")
            else:
                st.info("Neutral")
        
        with col2:
            macd = metrics['macd']
            macd_signal = metrics['macd_signal']
            st.metric("MACD", f"{macd:.3f}")
            if macd > macd_signal:
                st.success("Bullish Signal")
            else:
                st.warning("Bearish Signal")
        
        with col3:
            bb_pos = metrics['bb_position']
            st.metric("BB Position", f"{bb_pos:.2f}")
            if bb_pos > 0.8:
                st.warning("Near Upper Band")
            elif bb_pos < 0.2:
                st.success("Near Lower Band")
            else:
                st.info("Middle Range")
        
        with col4:
            stoch = metrics['stoch_k']
            st.metric("Stochastic %K", f"{stoch:.1f}")
            if stoch > 80:
                st.warning("Overbought")
            elif stoch < 20:
                st.success("Oversold")
            else:
                st.info("Neutral")
        
        # Momentum Analysis
        st.subheader("🚀 Momentum Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("1-Month Momentum", f"{metrics['momentum_1m']:.2f}%")
        
        with col2:
            st.metric("3-Month Momentum", f"{metrics['momentum_3m']:.2f}%")
        
        with col3:
            st.metric("6-Month Momentum", f"{metrics['momentum_6m']:.2f}%")
        
        # Advanced Charts
        st.subheader("📊 Advanced Charts")
        
        # Create comprehensive chart
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=('Price with Moving Averages', 'MACD', 'RSI', 'Volume'),
            vertical_spacing=0.08,
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # Price chart
        fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close Price', line=dict(color='blue')), row=1, col=1)
        
        # Moving averages
        sma_20 = data['Close'].rolling(window=20).mean()
        sma_50 = data['Close'].rolling(window=50).mean()
        fig.add_trace(go.Scatter(x=data.index, y=sma_20, name='SMA 20', line=dict(color='orange')), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=sma_50, name='SMA 50', line=dict(color='red')), row=1, col=1)
        
        # MACD
        ema_12 = data['Close'].ewm(span=12).mean()
        ema_26 = data['Close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        macd_histogram = macd - macd_signal
        
        fig.add_trace(go.Scatter(x=data.index, y=macd, name='MACD', line=dict(color='blue')), row=2, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=macd_signal, name='Signal', line=dict(color='red')), row=2, col=1)
        fig.add_trace(go.Bar(x=data.index, y=macd_histogram, name='Histogram'), row=2, col=1)
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        fig.add_trace(go.Scatter(x=data.index, y=rsi, name='RSI', line=dict(color='purple')), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
        
        # Volume
        fig.add_trace(go.Bar(x=data.index, y=data['Volume'], name='Volume'), row=4, col=1)
        
        fig.update_layout(height=1000, showlegend=True, title_text=f"Comprehensive Analysis for {symbol}")
        st.plotly_chart(fig, use_container_width=True)
        
        # News Sentiment Analysis
        if news_data:
            st.subheader("📰 News Sentiment Analysis")
            
            sentiment_counts = {}
            for article in news_data:
                sentiment_counts[article['sentiment']] = sentiment_counts.get(article['sentiment'], 0) + 1
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Sentiment Distribution")
                if sentiment_counts:
                    fig_sentiment = px.pie(
                        values=list(sentiment_counts.values()),
                        names=list(sentiment_counts.keys()),
                        color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'}
                    )
                    st.plotly_chart(fig_sentiment, use_container_width=True)
            
            with col2:
                st.subheader("Sentiment Metrics")
                total_articles = sum(sentiment_counts.values())
                positive_pct = (sentiment_counts.get('Positive', 0) / total_articles) * 100
                negative_pct = (sentiment_counts.get('Negative', 0) / total_articles) * 100
                
                st.metric("Positive Sentiment", f"{positive_pct:.1f}%")
                st.metric("Negative Sentiment", f"{negative_pct:.1f}%")
                
                if positive_pct > negative_pct:
                    st.success("📈 Overall Sentiment: Positive")
                elif negative_pct > positive_pct:
                    st.error("📉 Overall Sentiment: Negative")
                else:
                    st.info("⚖️ Overall Sentiment: Neutral")
        
        # Gemini AI Analysis
        if GEMINI_READY:
            st.subheader("🤖 AI-Powered Comprehensive Analysis")
            
            if st.button("Generate AI Analysis"):
                with st.spinner("Generating comprehensive AI analysis..."):
                    ai_analysis = get_gemini_comprehensive_analysis(symbol, data, company_info, news_data, metrics, regimes)
                    
                    st.markdown(f'<div class="gemini-insight">{ai_analysis}</div>', unsafe_allow_html=True)
        else:
            st.info("Configure Gemini API key to get AI-powered analysis")
        
        # Statistical Insights
        st.subheader("📊 Statistical Insights")
        
        # Normality test
        jb_stat = metrics['jarque_bera_stat']
        jb_pvalue = metrics['jarque_bera_pvalue']
        
        st.markdown(f'<div class="statistical-insight"><strong>Normality Test (Jarque-Bera):</strong> Statistic = {jb_stat:.2f}, p-value = {jb_pvalue:.4f}</div>', unsafe_allow_html=True)
        
        if jb_pvalue < 0.05:
            st.warning("⚠️ Returns are not normally distributed (p < 0.05)")
        else:
            st.success("✅ Returns appear to be normally distributed")
        
        # Risk interpretation
        volatility = metrics['volatility']
        sharpe = metrics['sharpe_ratio']
        
        if volatility > 0.3 and sharpe < 0.5:
            st.error("🚨 High Risk, Low Return - Consider risk management")
        elif volatility < 0.2 and sharpe > 1.0:
            st.success("✅ Low Risk, High Return - Excellent risk-adjusted performance")
        elif sharpe > 1.0:
            st.success("✅ Good risk-adjusted performance")
        else:
            st.warning("⚠️ Moderate risk-adjusted performance")
        
        # Download data
        st.subheader("📥 Download Analysis")
        
        # Create summary DataFrame
        summary_data = {
            'Metric': ['Current Price', 'Daily Change %', 'Volatility', 'Sharpe Ratio', 'Max Drawdown', 
                      'VaR 95%', 'Skewness', 'Kurtosis', 'RSI', 'MACD', '1M Momentum', '3M Momentum'],
            'Value': [metrics['current_price'], metrics['price_change_pct'], metrics['volatility'], 
                     metrics['sharpe_ratio'], metrics['max_drawdown'], metrics['var_95'], 
                     metrics['skewness'], metrics['kurtosis'], metrics['rsi'], metrics['macd'],
                     metrics['momentum_1m'], metrics['momentum_3m']]
        }
        
        summary_df = pd.DataFrame(summary_data)
        
        csv = summary_df.to_csv(index=False)
        st.download_button(
            label="Download Analysis Summary",
            data=csv,
            file_name=f"{symbol}_analysis_summary.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
