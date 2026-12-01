import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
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
    st.warning("Gemini AI not available. Install with: pip install google-generativeai")

# Set page config
st.set_page_config(
    page_title="Advanced Financial Chatbot & Analytics",
    page_icon="🤖",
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
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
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
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🤖 Advanced Financial Chatbot & Analytics</h1>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.title("🔧 Configuration")
st.sidebar.markdown("---")

# API Keys
st.sidebar.subheader("📡 API Keys")
alpha_vantage_key = st.sidebar.text_input("Alpha Vantage API Key", type="password")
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

# Data fetching functions (reusing from existing app)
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

def get_gemini_news_analysis(symbol, gemini_api_key):
    """Get news analysis using Gemini AI"""
    if not gemini_api_key or not GEMINI_READY:
        return []
    
    try:
        # Use Gemini to analyze recent news about the stock
        prompt = f"""
        Analyze recent news and market sentiment for {symbol}. Provide:
        1. Recent news headlines (5-10 items)
        2. Sentiment analysis for each news item (Positive/Negative/Neutral)
        3. Overall market sentiment
        4. Key factors affecting the stock
        
        Format as a structured analysis with clear sections.
        """
        
        response = model.generate_content(prompt)
        
        # Parse the response to extract news items
        news_data = []
        response_text = response.text
        
        # Simple parsing - in a real implementation, you'd use more sophisticated parsing
        lines = response_text.split('\n')
        current_news = {}
        
        for line in lines:
            line = line.strip()
            if line.startswith('1.') or line.startswith('2.') or line.startswith('3.') or line.startswith('4.') or line.startswith('5.'):
                if current_news:
                    news_data.append(current_news)
                current_news = {
                    'title': line,
                    'description': line,
                    'url': '',
                    'publishedAt': datetime.now().strftime('%Y-%m-%d'),
                    'sentiment': 'Neutral',  # Default sentiment
                    'source': 'Gemini AI Analysis'
                }
            elif 'positive' in line.lower():
                if current_news:
                    current_news['sentiment'] = 'Positive'
            elif 'negative' in line.lower():
                if current_news:
                    current_news['sentiment'] = 'Negative'
        
        if current_news:
            news_data.append(current_news)
        
        # If no structured news found, create a summary
        if not news_data:
            news_data = [{
                'title': f'Gemini Analysis for {symbol}',
                'description': response_text[:200] + '...',
                'url': '',
                'publishedAt': datetime.now().strftime('%Y-%m-%d'),
                'sentiment': 'Neutral',
                'source': 'Gemini AI Analysis'
            }]
        
        return news_data
        
    except Exception as e:
        st.error(f"Error getting Gemini news analysis: {str(e)}")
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

# Advanced Statistical Analysis Functions
class AdvancedFinancialAnalyzer:
    def __init__(self, data):
        self.data = data
        self.prices = data['Close'].values
        self.returns = data['Close'].pct_change().dropna().values
        self.volume = data['Volume'].values
        
    def calculate_technical_indicators(self):
        """Calculate advanced technical indicators"""
        indicators = {}
        
        # Moving Averages
        indicators['SMA_20'] = self.data['Close'].rolling(window=20).mean()
        indicators['SMA_50'] = self.data['Close'].rolling(window=50).mean()
        indicators['EMA_12'] = self.data['Close'].ewm(span=12).mean()
        indicators['EMA_26'] = self.data['Close'].ewm(span=26).mean()
        
        # MACD
        indicators['MACD'] = indicators['EMA_12'] - indicators['EMA_26']
        indicators['MACD_Signal'] = indicators['MACD'].ewm(span=9).mean()
        indicators['MACD_Histogram'] = indicators['MACD'] - indicators['MACD_Signal']
        
        # RSI
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        indicators['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        indicators['BB_Middle'] = self.data['Close'].rolling(window=20).mean()
        bb_std = self.data['Close'].rolling(window=20).std()
        indicators['BB_Upper'] = indicators['BB_Middle'] + (bb_std * 2)
        indicators['BB_Lower'] = indicators['BB_Middle'] - (bb_std * 2)
        
        # Stochastic Oscillator
        low_14 = self.data['Low'].rolling(window=14).min()
        high_14 = self.data['High'].rolling(window=14).max()
        indicators['Stoch_K'] = 100 * ((self.data['Close'] - low_14) / (high_14 - low_14))
        indicators['Stoch_D'] = indicators['Stoch_K'].rolling(window=3).mean()
        
        return indicators
    
    def calculate_risk_metrics(self):
        """Calculate comprehensive risk metrics"""
        risk_metrics = {}
        
        # Basic Risk Metrics
        risk_metrics['Volatility'] = np.std(self.returns) * np.sqrt(252)  # Annualized
        risk_metrics['Sharpe_Ratio'] = (np.mean(self.returns) * 252) / (np.std(self.returns) * np.sqrt(252))
        risk_metrics['Max_Drawdown'] = self.calculate_max_drawdown()
        
        # Advanced Risk Metrics
        risk_metrics['VaR_95'] = np.percentile(self.returns, 5)  # Value at Risk 95%
        risk_metrics['VaR_99'] = np.percentile(self.returns, 1)  # Value at Risk 99%
        risk_metrics['CVaR_95'] = np.mean(self.returns[self.returns <= risk_metrics['VaR_95']])  # Conditional VaR
        
        # Skewness and Kurtosis
        risk_metrics['Skewness'] = stats.skew(self.returns)
        risk_metrics['Kurtosis'] = stats.kurtosis(self.returns)
        
        # Tail Risk
        risk_metrics['Tail_Risk'] = risk_metrics['Kurtosis'] - 3  # Excess kurtosis
        
        return risk_metrics
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        cumulative = (1 + self.returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def calculate_momentum_metrics(self):
        """Calculate momentum and trend metrics"""
        momentum = {}
        
        # Price Momentum
        momentum['Price_Momentum_1M'] = (self.data['Close'].iloc[-1] / self.data['Close'].iloc[-22] - 1) * 100 if len(self.data) >= 22 else 0
        momentum['Price_Momentum_3M'] = (self.data['Close'].iloc[-1] / self.data['Close'].iloc[-66] - 1) * 100 if len(self.data) >= 66 else 0
        momentum['Price_Momentum_6M'] = (self.data['Close'].iloc[-1] / self.data['Close'].iloc[-132] - 1) * 100 if len(self.data) >= 132 else 0
        
        # Volume Momentum
        momentum['Volume_Momentum'] = np.mean(self.volume[-5:]) / np.mean(self.volume[-20:]) if len(self.volume) >= 20 else 1
        
        # Trend Strength
        momentum['Trend_Strength'] = self.calculate_trend_strength()
        
        return momentum
    
    def calculate_trend_strength(self):
        """Calculate trend strength using linear regression"""
        if len(self.data) < 20:
            return 0
        
        x = np.arange(len(self.data))
        y = self.data['Close'].values
        slope, _, r_value, _, _ = stats.linregress(x, y)
        return r_value ** 2  # R-squared
    
    def calculate_correlation_analysis(self, benchmark_symbol='^GSPC'):
        """Calculate correlation with market benchmark"""
        try:
            benchmark_data = get_real_stock_data(benchmark_symbol, "1y")
            if benchmark_data is not None and not benchmark_data.empty:
                benchmark_returns = benchmark_data['Close'].pct_change().dropna()
                
                # Align dates
                common_dates = self.data.index.intersection(benchmark_data.index)
                if len(common_dates) > 30:
                    stock_returns_aligned = self.data.loc[common_dates, 'Close'].pct_change().dropna()
                    benchmark_returns_aligned = benchmark_data.loc[common_dates, 'Close'].pct_change().dropna()
                    
                    correlation = np.corrcoef(stock_returns_aligned, benchmark_returns_aligned)[0, 1]
                    return correlation
        except Exception as e:
            st.warning(f"Could not calculate correlation with benchmark: {str(e)}")
        
        return None
    
    def calculate_regime_analysis(self):
        """Identify market regimes using statistical methods"""
        regimes = {}
        
        # Volatility Regime
        rolling_vol = pd.Series(self.returns).rolling(window=20).std()
        vol_percentile = rolling_vol.rank(pct=True).iloc[-1]
        
        if vol_percentile > 0.8:
            regimes['Volatility_Regime'] = 'High Volatility'
        elif vol_percentile < 0.2:
            regimes['Volatility_Regime'] = 'Low Volatility'
        else:
            regimes['Volatility_Regime'] = 'Normal Volatility'
        
        # Trend Regime
        trend_strength = self.calculate_trend_strength()
        if trend_strength > 0.7:
            regimes['Trend_Regime'] = 'Strong Trend'
        elif trend_strength < 0.3:
            regimes['Trend_Regime'] = 'Sideways'
        else:
            regimes['Trend_Regime'] = 'Weak Trend'
        
        return regimes

# Chatbot Functions
def get_gemini_insights(symbol, data, company_info, news_data, statistical_analysis):
    """Get AI-powered insights from Gemini"""
    if not GEMINI_READY:
        return "Gemini AI not available. Please configure API key."
    
    try:
        # Prepare context for Gemini
        context = f"""
        Analyze this financial data for {symbol}:
        
        Company: {company_info.get('name', symbol)}
        Sector: {company_info.get('sector', 'N/A')}
        Industry: {company_info.get('industry', 'N/A')}
        Market Cap: ${company_info.get('market_cap', 0)/1e9:.1f}B
        P/E Ratio: {company_info.get('pe_ratio', 0):.2f}
        Beta: {company_info.get('beta', 0):.2f}
        
        Statistical Analysis:
        - Volatility: {statistical_analysis.get('Volatility', 0):.2%}
        - Sharpe Ratio: {statistical_analysis.get('Sharpe_Ratio', 0):.2f}
        - Max Drawdown: {statistical_analysis.get('Max_Drawdown', 0):.2%}
        - Skewness: {statistical_analysis.get('Skewness', 0):.2f}
        - Kurtosis: {statistical_analysis.get('Kurtosis', 0):.2f}
        
        Recent News Sentiment: {len([n for n in news_data if n['sentiment'] == 'Positive'])} positive, {len([n for n in news_data if n['sentiment'] == 'Negative'])} negative
        
        Provide comprehensive investment insights, risk assessment, and market outlook for this stock.
        """
        
        response = model.generate_content(context)
        return response.text
    except Exception as e:
        return f"Error generating Gemini insights: {str(e)}"

def process_chatbot_query(query, symbol=None, data=None, company_info=None, news_data=None, statistical_analysis=None):
    """Process chatbot queries with advanced analysis"""
    query_lower = query.lower()
    
    responses = []
    
    # Price and basic info queries
    if any(word in query_lower for word in ['price', 'cost', 'value', 'current']):
        if symbol and data is not None:
            current_price = data['Close'].iloc[-1]
            prev_price = data['Close'].iloc[-2] if len(data) > 1 else current_price
            change = current_price - prev_price
            change_pct = (change / prev_price) * 100 if prev_price != 0 else 0
            
            responses.append(f"**Current Price Analysis for {symbol}:**")
            responses.append(f"💰 Current Price: ${current_price:.2f}")
            responses.append(f"📈 Daily Change: ${change:.2f} ({change_pct:+.2f}%)")
            
            if company_info:
                responses.append(f"🏢 Company: {company_info['name']}")
                responses.append(f"🏭 Sector: {company_info['sector']}")
                responses.append(f"💼 Industry: {company_info['industry']}")
    
    # Statistical analysis queries
    if any(word in query_lower for word in ['risk', 'volatility', 'statistics', 'analysis']):
        if statistical_analysis:
            responses.append("**📊 Advanced Statistical Analysis:**")
            responses.append(f"📉 Volatility (Annualized): {statistical_analysis.get('Volatility', 0):.2%}")
            responses.append(f"⚖️ Sharpe Ratio: {statistical_analysis.get('Sharpe_Ratio', 0):.2f}")
            responses.append(f"📉 Maximum Drawdown: {statistical_analysis.get('Max_Drawdown', 0):.2%}")
            responses.append(f"📊 Value at Risk (95%): {statistical_analysis.get('VaR_95', 0):.2%}")
            responses.append(f"📈 Skewness: {statistical_analysis.get('Skewness', 0):.2f}")
            responses.append(f"📊 Kurtosis: {statistical_analysis.get('Kurtosis', 0):.2f}")
            
            # Risk interpretation
            volatility = statistical_analysis.get('Volatility', 0)
            if volatility > 0.3:
                responses.append("⚠️ **High Risk Stock** - High volatility detected")
            elif volatility < 0.15:
                responses.append("✅ **Low Risk Stock** - Low volatility detected")
            else:
                responses.append("⚖️ **Medium Risk Stock** - Moderate volatility")
    
    # News and sentiment queries
    if any(word in query_lower for word in ['news', 'sentiment', 'opinion', 'latest']):
        if news_data:
            positive_count = len([n for n in news_data if n['sentiment'] == 'Positive'])
            negative_count = len([n for n in news_data if n['sentiment'] == 'Negative'])
            neutral_count = len([n for n in news_data if n['sentiment'] == 'Neutral'])
            
            responses.append("**📰 News Sentiment Analysis:**")
            responses.append(f"✅ Positive: {positive_count} articles")
            responses.append(f"❌ Negative: {negative_count} articles")
            responses.append(f"⚪ Neutral: {neutral_count} articles")
            
            if positive_count > negative_count:
                responses.append("📈 **Overall Sentiment: Positive** - Market sentiment is bullish")
            elif negative_count > positive_count:
                responses.append("📉 **Overall Sentiment: Negative** - Market sentiment is bearish")
            else:
                responses.append("⚖️ **Overall Sentiment: Neutral** - Mixed market sentiment")
    
    # Technical analysis queries
    if any(word in query_lower for word in ['technical', 'indicators', 'trend', 'momentum']):
        if data is not None:
            analyzer = AdvancedFinancialAnalyzer(data)
            momentum = analyzer.calculate_momentum_metrics()
            
            responses.append("**📈 Technical Analysis:**")
            responses.append(f"🚀 1-Month Momentum: {momentum.get('Price_Momentum_1M', 0):.2f}%")
            responses.append(f"📊 3-Month Momentum: {momentum.get('Price_Momentum_3M', 0):.2f}%")
            responses.append(f"📈 6-Month Momentum: {momentum.get('Price_Momentum_6M', 0):.2f}%")
            responses.append(f"📊 Trend Strength: {momentum.get('Trend_Strength', 0):.2f}")
            responses.append(f"📈 Volume Momentum: {momentum.get('Volume_Momentum', 0):.2f}x")
    
    # Investment advice queries
    if any(word in query_lower for word in ['invest', 'buy', 'sell', 'recommendation', 'advice']):
        responses.append("**💡 Investment Insights:**")
        responses.append("⚠️ **Disclaimer:** This is not financial advice. Always consult with a qualified financial advisor.")
        
        if statistical_analysis:
            sharpe = statistical_analysis.get('Sharpe_Ratio', 0)
            volatility = statistical_analysis.get('Volatility', 0)
            
            if sharpe > 1.0 and volatility < 0.25:
                responses.append("✅ **Risk-Adjusted Performance: Excellent** - Good risk-return profile")
            elif sharpe > 0.5:
                responses.append("⚖️ **Risk-Adjusted Performance: Good** - Decent risk-return profile")
            else:
                responses.append("⚠️ **Risk-Adjusted Performance: Poor** - Consider risk management")
    
    # Gemini AI insights
    if any(word in query_lower for word in ['ai', 'gemini', 'insights', 'analysis', 'outlook']):
        if GEMINI_READY and symbol and data is not None:
            responses.append("**🤖 AI-Powered Insights (Gemini):**")
            gemini_response = get_gemini_insights(symbol, data, company_info, news_data, statistical_analysis)
            responses.append(gemini_response)
    
    # Default response
    if not responses:
        responses.append("**🤖 Financial Chatbot:**")
        responses.append("I can help you with:")
        responses.append("• 📊 Stock price analysis")
        responses.append("• 📈 Technical indicators")
        responses.append("• 📉 Risk assessment")
        responses.append("• 📰 News sentiment")
        responses.append("• 💡 Investment insights")
        responses.append("• 🤖 AI-powered analysis")
        responses.append("\nTry asking: 'What's the risk analysis for AAPL?' or 'Show me technical indicators'")
    
    return "\n\n".join(responses)

# Main App Interface
def main():
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🤖 Chatbot", "📊 Advanced Analytics", "📈 Technical Analysis", "📰 News & Sentiment"])
    
    with tab1:
        st.header("🤖 Advanced Financial Chatbot")
        
        # Chat interface
        col1, col2 = st.columns([3, 1])
        
        with col1:
            symbol_input = st.text_input("Stock Symbol", value="AAPL", help="Enter stock symbol for analysis")
        
        with col2:
            analyze_button = st.button("🔍 Analyze Stock")
        
        # Initialize session state for chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Analyze stock when button is clicked
        if analyze_button and symbol_input:
            with st.spinner("Analyzing stock and preparing data..."):
                # Get data
                data = get_real_stock_data(symbol_input, "1y")
                company_info = get_company_info(symbol_input)
                news_data = get_gemini_news_analysis(symbol_input, gemini_api_key)
                
                if data is not None:
                    # Perform statistical analysis
                    analyzer = AdvancedFinancialAnalyzer(data)
                    statistical_analysis = analyzer.calculate_risk_metrics()
                    momentum_metrics = analyzer.calculate_momentum_metrics()
                    statistical_analysis.update(momentum_metrics)
                    
                    # Store in session state
                    st.session_state.current_symbol = symbol_input
                    st.session_state.current_data = data
                    st.session_state.current_company_info = company_info
                    st.session_state.current_news_data = news_data
                    st.session_state.current_statistical_analysis = statistical_analysis
                    
                    # Add welcome message
                    welcome_msg = f"✅ **Analysis Complete for {symbol_input}**\n\nI've analyzed {symbol_input} and loaded all data. You can now ask me questions about:\n• Price analysis\n• Risk metrics\n• Technical indicators\n• News sentiment\n• Investment insights\n• AI-powered analysis"
                    st.session_state.chat_history.append({"role": "bot", "message": welcome_msg})
        
        # Chat interface
        st.subheader("💬 Chat with the Financial Assistant")
        
        # Display chat history
        for chat in st.session_state.chat_history:
            if chat["role"] == "user":
                st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {chat["message"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-message bot-message"><strong>Bot:</strong> {chat["message"]}</div>', unsafe_allow_html=True)
        
        # Chat input
        user_input = st.text_input("Ask me anything about the stock:", placeholder="e.g., What's the risk analysis? Show me technical indicators")
        
        if st.button("Send") and user_input:
            # Add user message to history
            st.session_state.chat_history.append({"role": "user", "message": user_input})
            
            # Process query
            if hasattr(st.session_state, 'current_symbol'):
                response = process_chatbot_query(
                    user_input,
                    st.session_state.current_symbol,
                    st.session_state.current_data,
                    st.session_state.current_company_info,
                    st.session_state.current_news_data,
                    st.session_state.current_statistical_analysis
                )
            else:
                response = "Please analyze a stock first by entering a symbol and clicking 'Analyze Stock'."
            
            # Add bot response to history
            st.session_state.chat_history.append({"role": "bot", "message": response})
            
            # Rerun to update chat display
            st.rerun()
    
    with tab2:
        st.header("📊 Advanced Statistical Analytics")
        
        if hasattr(st.session_state, 'current_data') and st.session_state.current_data is not None:
            data = st.session_state.current_data
            symbol = st.session_state.current_symbol
            
            # Create analyzer
            analyzer = AdvancedFinancialAnalyzer(data)
            
            # Calculate all metrics
            risk_metrics = analyzer.calculate_risk_metrics()
            momentum_metrics = analyzer.calculate_momentum_metrics()
            technical_indicators = analyzer.calculate_technical_indicators()
            regime_analysis = analyzer.calculate_regime_analysis()
            
            # Display metrics in columns
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Volatility", f"{risk_metrics['Volatility']:.2%}")
                st.metric("Sharpe Ratio", f"{risk_metrics['Sharpe_Ratio']:.2f}")
                st.metric("Max Drawdown", f"{risk_metrics['Max_Drawdown']:.2%}")
            
            with col2:
                st.metric("VaR (95%)", f"{risk_metrics['VaR_95']:.2%}")
                st.metric("Skewness", f"{risk_metrics['Skewness']:.2f}")
                st.metric("Kurtosis", f"{risk_metrics['Kurtosis']:.2f}")
            
            with col3:
                st.metric("1M Momentum", f"{momentum_metrics['Price_Momentum_1M']:.2f}%")
                st.metric("3M Momentum", f"{momentum_metrics['Price_Momentum_3M']:.2f}%")
                st.metric("Trend Strength", f"{momentum_metrics['Trend_Strength']:.2f}")
            
            with col4:
                st.metric("Volume Momentum", f"{momentum_metrics['Volume_Momentum']:.2f}x")
                st.metric("Volatility Regime", regime_analysis['Volatility_Regime'])
                st.metric("Trend Regime", regime_analysis['Trend_Regime'])
            
            # Advanced charts
            st.subheader("📈 Advanced Price Analysis")
            
            # Create subplots
            fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=('Price with Moving Averages', 'MACD', 'RSI'),
                vertical_spacing=0.08,
                row_heights=[0.5, 0.25, 0.25]
            )
            
            # Price chart with moving averages
            fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close Price', line=dict(color='blue')), row=1, col=1)
            fig.add_trace(go.Scatter(x=data.index, y=technical_indicators['SMA_20'], name='SMA 20', line=dict(color='orange')), row=1, col=1)
            fig.add_trace(go.Scatter(x=data.index, y=technical_indicators['SMA_50'], name='SMA 50', line=dict(color='red')), row=1, col=1)
            
            # MACD
            fig.add_trace(go.Scatter(x=data.index, y=technical_indicators['MACD'], name='MACD', line=dict(color='blue')), row=2, col=1)
            fig.add_trace(go.Scatter(x=data.index, y=technical_indicators['MACD_Signal'], name='Signal', line=dict(color='red')), row=2, col=1)
            fig.add_trace(go.Bar(x=data.index, y=technical_indicators['MACD_Histogram'], name='Histogram'), row=2, col=1)
            
            # RSI
            fig.add_trace(go.Scatter(x=data.index, y=technical_indicators['RSI'], name='RSI', line=dict(color='purple')), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
            
            fig.update_layout(height=800, showlegend=True, title_text=f"Advanced Technical Analysis for {symbol}")
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk analysis chart
            st.subheader("📉 Risk Analysis")
            
            # Returns distribution
            returns = data['Close'].pct_change().dropna()
            
            fig_risk = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Returns Distribution', 'Rolling Volatility', 'Drawdown', 'Q-Q Plot'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # Returns histogram
            fig_risk.add_trace(go.Histogram(x=returns, nbinsx=50, name='Returns'), row=1, col=1)
            
            # Rolling volatility
            rolling_vol = returns.rolling(window=20).std() * np.sqrt(252)
            fig_risk.add_trace(go.Scatter(x=data.index[20:], y=rolling_vol[20:], name='Rolling Volatility'), row=1, col=2)
            
            # Drawdown
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            fig_risk.add_trace(go.Scatter(x=data.index, y=drawdown, name='Drawdown', fill='tonexty'), row=2, col=1)
            
            # Q-Q Plot
            from scipy import stats
            qq_data = stats.probplot(returns, dist="norm")
            fig_risk.add_trace(go.Scatter(x=qq_data[0][0], y=qq_data[0][1], mode='markers', name='Q-Q Plot'), row=2, col=2)
            
            fig_risk.update_layout(height=600, showlegend=True, title_text=f"Risk Analysis for {symbol}")
            st.plotly_chart(fig_risk, use_container_width=True)
            
        else:
            st.info("Please analyze a stock in the Chatbot tab first to see advanced analytics.")
    
    with tab3:
        st.header("📈 Technical Analysis Dashboard")
        
        if hasattr(st.session_state, 'current_data') and st.session_state.current_data is not None:
            data = st.session_state.current_data
            symbol = st.session_state.current_symbol
            
            analyzer = AdvancedFinancialAnalyzer(data)
            indicators = analyzer.calculate_technical_indicators()
            
            # Bollinger Bands
            st.subheader("📊 Bollinger Bands")
            fig_bb = go.Figure()
            
            fig_bb.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close Price', line=dict(color='blue')))
            fig_bb.add_trace(go.Scatter(x=data.index, y=indicators['BB_Upper'], name='Upper Band', line=dict(color='red', dash='dash')))
            fig_bb.add_trace(go.Scatter(x=data.index, y=indicators['BB_Middle'], name='Middle Band', line=dict(color='orange')))
            fig_bb.add_trace(go.Scatter(x=data.index, y=indicators['BB_Lower'], name='Lower Band', line=dict(color='red', dash='dash')))
            
            fig_bb.update_layout(title=f"Bollinger Bands for {symbol}", height=400)
            st.plotly_chart(fig_bb, use_container_width=True)
            
            # Stochastic Oscillator
            st.subheader("📊 Stochastic Oscillator")
            fig_stoch = go.Figure()
            
            fig_stoch.add_trace(go.Scatter(x=data.index, y=indicators['Stoch_K'], name='%K', line=dict(color='blue')))
            fig_stoch.add_trace(go.Scatter(x=data.index, y=indicators['Stoch_D'], name='%D', line=dict(color='red')))
            fig_stoch.add_hline(y=80, line_dash="dash", line_color="red")
            fig_stoch.add_hline(y=20, line_dash="dash", line_color="green")
            
            fig_stoch.update_layout(title=f"Stochastic Oscillator for {symbol}", height=400)
            st.plotly_chart(fig_stoch, use_container_width=True)
            
            # Technical indicators summary
            st.subheader("📊 Technical Indicators Summary")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                current_rsi = indicators['RSI'].iloc[-1]
                st.metric("RSI", f"{current_rsi:.1f}")
                if current_rsi > 70:
                    st.warning("Overbought")
                elif current_rsi < 30:
                    st.success("Oversold")
                else:
                    st.info("Neutral")
            
            with col2:
                current_stoch = indicators['Stoch_K'].iloc[-1]
                st.metric("Stochastic %K", f"{current_stoch:.1f}")
                if current_stoch > 80:
                    st.warning("Overbought")
                elif current_stoch < 20:
                    st.success("Oversold")
                else:
                    st.info("Neutral")
            
            with col3:
                macd_current = indicators['MACD'].iloc[-1]
                macd_signal = indicators['MACD_Signal'].iloc[-1]
                st.metric("MACD", f"{macd_current:.3f}")
                if macd_current > macd_signal:
                    st.success("Bullish Signal")
                else:
                    st.warning("Bearish Signal")
        
        else:
            st.info("Please analyze a stock in the Chatbot tab first to see technical analysis.")
    
    with tab4:
        st.header("📰 News & Sentiment Analysis")
        
        if hasattr(st.session_state, 'current_news_data') and st.session_state.current_news_data:
            news_data = st.session_state.current_news_data
            symbol = st.session_state.current_symbol
            
            # Sentiment summary
            sentiment_counts = {}
            for article in news_data:
                sentiment_counts[article['sentiment']] = sentiment_counts.get(article['sentiment'], 0) + 1
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Sentiment Distribution")
                if sentiment_counts:
                    fig_sentiment = px.pie(
                        values=list(sentiment_counts.values()),
                        names=list(sentiment_counts.keys()),
                        color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'}
                    )
                    st.plotly_chart(fig_sentiment, use_container_width=True)
            
            with col2:
                st.subheader("📈 Sentiment Metrics")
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
            
            # News articles
            st.subheader("📰 Latest News Articles")
            
            for i, article in enumerate(news_data):
                with st.expander(f"📰 {article['title'][:80]}..."):
                    st.write(f"**Source:** {article['source']}")
                    st.write(f"**Published:** {article['publishedAt'][:10]}")
                    st.write(f"**Description:** {article['description']}")
                    
                    # Sentiment display
                    sentiment = article['sentiment']
                    if sentiment == "Positive":
                        st.success(f"✅ Sentiment: {sentiment}")
                    elif sentiment == "Negative":
                        st.error(f"❌ Sentiment: {sentiment}")
                    else:
                        st.info(f"⚪ Sentiment: {sentiment}")
                    
                    if article['url']:
                        st.markdown(f"[Read Full Article]({article['url']})")
        
        else:
            st.info("Please analyze a stock in the Chatbot tab first to see news analysis.")

if __name__ == "__main__":
    main()
