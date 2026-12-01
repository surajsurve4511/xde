import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
import json
import yfinance as yf
from newsapi import NewsApiClient
import time

# Set page config
st.set_page_config(
    page_title="Financial Insights Assistant",
    page_icon="💰",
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
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #6c757d;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">💰 Financial Insights Assistant</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🔧 Configuration")
st.sidebar.markdown("---")

# API Configuration
st.sidebar.subheader("📡 API Keys")
alpha_vantage_key = st.sidebar.text_input("Alpha Vantage API Key", type="password", help="Get free key from https://www.alphavantage.co/support/#api-key")
news_api_key = st.sidebar.text_input("NewsAPI Key", type="password", help="Get free key from https://newsapi.org/register")
gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Get free key from https://makersuite.google.com/app/apikey")

# Real-time data functions
@st.cache_data(ttl=300)  # Cache for 5 minutes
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

@st.cache_data(ttl=600)  # Cache for 10 minutes
def get_alpha_vantage_data(symbol, api_key):
    """Get real-time data from Alpha Vantage"""
    if not api_key:
        return None
    
    try:
        # Get real-time quote
        url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
        response = requests.get(url)
        data = response.json()
        
        if 'Global Quote' in data:
            quote = data['Global Quote']
            return {
                'price': float(quote['05. price']),
                'change': float(quote['09. change']),
                'change_percent': float(quote['10. change percent'].replace('%', '')),
                'volume': int(quote['06. volume']),
                'high': float(quote['03. high']),
                'low': float(quote['04. low'])
            }
    except Exception as e:
        st.error(f"Error fetching Alpha Vantage data: {str(e)}")
    return None

@st.cache_data(ttl=900)  # Cache for 15 minutes
def get_financial_news(api_key, symbol=None, limit=10):
    """Get real financial news from NewsAPI"""
    if not api_key:
        return []
    
    try:
        newsapi = NewsApiClient(api_key=api_key)
        
        if symbol:
            # Get news for specific company
            articles = newsapi.get_everything(
                q=f"{symbol} OR {symbol} stock",
                language='en',
                sort_by='publishedAt',
                page_size=limit
            )
        else:
            # Get general financial news
            articles = newsapi.get_everything(
                q='finance OR stock market OR economy',
                language='en',
                sort_by='publishedAt',
                page_size=limit
            )
        
        if articles['status'] == 'ok':
            news_data = []
            for article in articles['articles']:
                # Simple sentiment analysis based on keywords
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

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Market Analysis", "📰 News Sentiment", "💬 Q&A Assistant", "📈 Portfolio Insights"])

with tab1:
    st.header("📊 Market Analysis")
    
    # Stock symbol input
    symbol = st.text_input("Enter Stock Symbol", value="AAPL", help="Enter a stock symbol (e.g., AAPL, MSFT, GOOGL)")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        period = st.selectbox("Time Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"])
    with col2:
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
    
    if st.button("Analyze Stock") or symbol:
        with st.spinner("Fetching real-time data..."):
            # Get real stock data
            stock_data = get_real_stock_data(symbol, period)
            
            if stock_data is not None and not stock_data.empty:
                # Get company info
                company_info = get_company_info(symbol)
                
                # Display company info
                if company_info:
                    st.subheader(f"📈 {company_info['name']} ({symbol})")
                    st.write(f"**Sector:** {company_info['sector']} | **Industry:** {company_info['industry']}")
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                
                current_price = stock_data['Close'].iloc[-1]
                prev_price = stock_data['Close'].iloc[-2] if len(stock_data) > 1 else current_price
                price_change = current_price - prev_price
                price_change_pct = (price_change / prev_price) * 100 if prev_price != 0 else 0
                
                with col1:
                    st.metric("Current Price", f"${current_price:.2f}", f"{price_change_pct:.2f}%")
                
                with col2:
                    st.metric("Volume", f"{stock_data['Volume'].iloc[-1]:,}")
                
                with col3:
                    st.metric("52W High", f"${stock_data['High'].max():.2f}")
                
                with col4:
                    st.metric("52W Low", f"${stock_data['Low'].min():.2f}")
                
                # Additional metrics
                if company_info:
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        market_cap = company_info['market_cap']
                        if market_cap > 0:
                            st.metric("Market Cap", f"${market_cap/1e9:.1f}B")
                    
                    with col2:
                        pe_ratio = company_info['pe_ratio']
                        if pe_ratio > 0:
                            st.metric("P/E Ratio", f"{pe_ratio:.2f}")
                    
                    with col3:
                        beta = company_info['beta']
                        if beta > 0:
                            st.metric("Beta", f"{beta:.2f}")
                    
                    with col4:
                        dividend_yield = company_info['dividend_yield']
                        if dividend_yield > 0:
                            st.metric("Dividend Yield", f"{dividend_yield*100:.2f}%")
                
                # Price chart
                fig = go.Figure(data=go.Candlestick(
                    x=stock_data.index,
                    open=stock_data['Open'],
                    high=stock_data['High'],
                    low=stock_data['Low'],
                    close=stock_data['Close'],
                    name=symbol
                ))
                
                fig.update_layout(
                    title=f"{symbol} Stock Price ({period})",
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    height=500,
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Volume chart
                fig_volume = go.Figure(data=go.Bar(
                    x=stock_data.index,
                    y=stock_data['Volume'],
                    name='Volume'
                ))
                
                fig_volume.update_layout(
                    title=f"{symbol} Trading Volume",
                    xaxis_title="Date",
                    yaxis_title="Volume",
                    height=300
                )
                
                st.plotly_chart(fig_volume, use_container_width=True)
                
            else:
                st.error(f"Could not fetch data for {symbol}. Please check the symbol and try again.")

with tab2:
    st.header("📰 News Sentiment Analysis")
    
    # News options
    col1, col2 = st.columns([2, 1])
    with col1:
        news_symbol = st.text_input("Company Symbol (optional)", placeholder="AAPL", help="Leave empty for general financial news")
    with col2:
        news_limit = st.selectbox("Number of Articles", [5, 10, 15, 20])
    
    if st.button("📰 Get Latest News"):
        if news_api_key:
            with st.spinner("Fetching latest financial news..."):
                news_data = get_financial_news(news_api_key, news_symbol if news_symbol else None, news_limit)
                
                if news_data:
                    st.success(f"Found {len(news_data)} articles")
                    
                    # Display news articles
                    for i, article in enumerate(news_data):
                        with st.expander(f"📰 {article['title'][:80]}..."):
                            st.write(f"**Source:** {article['source']}")
                            st.write(f"**Published:** {article['publishedAt'][:10]}")
                            st.write(f"**Description:** {article['description']}")
                            
                            # Sentiment display
                            sentiment = article['sentiment']
                            if sentiment == "Positive":
                                st.markdown(f'<p class="sentiment-positive">Sentiment: {sentiment} ✅</p>', unsafe_allow_html=True)
                            elif sentiment == "Negative":
                                st.markdown(f'<p class="sentiment-negative">Sentiment: {sentiment} ❌</p>', unsafe_allow_html=True)
                            else:
                                st.markdown(f'<p class="sentiment-neutral">Sentiment: {sentiment} ⚪</p>', unsafe_allow_html=True)
                            
                            if article['url']:
                                st.markdown(f"[Read Full Article]({article['url']})")
                    
                    # Sentiment summary
                    sentiment_counts = {}
                    for article in news_data:
                        sentiment_counts[article['sentiment']] = sentiment_counts.get(article['sentiment'], 0) + 1
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Sentiment Distribution")
                        if sentiment_counts:
                            fig = px.pie(values=list(sentiment_counts.values()), 
                                        names=list(sentiment_counts.keys()),
                                        color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545', 'Neutral': '#6c757d'})
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("Sentiment Summary")
                        for sentiment, count in sentiment_counts.items():
                            st.write(f"**{sentiment}:** {count} articles")
                        
                        # Overall sentiment
                        if sentiment_counts:
                            total_articles = sum(sentiment_counts.values())
                            positive_pct = (sentiment_counts.get('Positive', 0) / total_articles) * 100
                            negative_pct = (sentiment_counts.get('Negative', 0) / total_articles) * 100
                            
                            st.metric("Overall Sentiment", 
                                     "Positive" if positive_pct > negative_pct else "Negative" if negative_pct > positive_pct else "Neutral",
                                     f"{max(positive_pct, negative_pct):.1f}%")
                else:
                    st.warning("No news articles found. Please check your API key and try again.")
        else:
            st.error("Please enter your NewsAPI key in the sidebar to fetch real-time news.")

with tab3:
    st.header("💬 Q&A Assistant")
    
    question = st.text_area("Ask a financial question:", 
                           placeholder="e.g., What is the current market trend for technology stocks?")
    
    # Add context from current data
    if symbol and stock_data is not None:
        st.info(f"💡 **Context:** You can ask questions about {symbol} or general financial topics.")
    
    if st.button("Get Answer"):
        if question:
            with st.spinner("Analyzing your question..."):
                # Simple keyword-based responses for demonstration
                # In a real implementation, you would use a proper LLM here
                question_lower = question.lower()
                
                if any(word in question_lower for word in ['trend', 'market', 'direction']):
                    if symbol and stock_data is not None:
                        current_price = stock_data['Close'].iloc[-1]
                        prev_price = stock_data['Close'].iloc[-2] if len(stock_data) > 1 else current_price
                        trend = "upward" if current_price > prev_price else "downward"
                        answer = f"Based on recent data for {symbol}, the trend appears to be {trend}. Current price: ${current_price:.2f}"
                    else:
                        answer = "Market trends vary by sector and individual stocks. Please analyze specific stocks for detailed trend information."
                
                elif any(word in question_lower for word in ['price', 'cost', 'value']):
                    if symbol and stock_data is not None:
                        current_price = stock_data['Close'].iloc[-1]
                        answer = f"The current price of {symbol} is ${current_price:.2f}. This is based on the latest market data."
                    else:
                        answer = "Please specify a stock symbol to get current price information."
                
                elif any(word in question_lower for word in ['news', 'sentiment', 'opinion']):
                    if news_api_key:
                        answer = "News sentiment analysis is available in the News Sentiment tab. You can get real-time financial news and sentiment analysis there."
                    else:
                        answer = "News sentiment analysis requires a NewsAPI key. Please add your API key in the sidebar to access this feature."
                
                elif any(word in question_lower for word in ['portfolio', 'diversification', 'risk']):
                    answer = "Portfolio analysis and risk assessment tools are available in the Portfolio Insights tab. You can analyze your portfolio composition and risk metrics there."
                
                elif any(word in question_lower for word in ['earnings', 'revenue', 'profit']):
                    if symbol and company_info:
                        answer = f"For {symbol}, you can find detailed financial metrics in the Market Analysis tab, including P/E ratio, market cap, and other key indicators."
                    else:
                        answer = "Financial metrics and earnings information are available in the Market Analysis tab. Please select a stock symbol to view detailed financial data."
                
                else:
                    answer = "I can help you with stock analysis, market trends, news sentiment, and portfolio insights. Please use the specific tabs for detailed analysis or ask more specific questions about stocks, markets, or financial topics."
                
                st.success(f"**Answer:** {answer}")
                
                # Additional insights
                st.info("💡 **Note:** This is a simplified Q&A system. For more detailed analysis, use the specific tabs above. Always consult with a financial advisor for investment decisions.")
        else:
            st.warning("Please enter a question to get an answer.")

with tab4:
    st.header("📈 Portfolio Insights")
    
    # Portfolio input
    st.subheader("Portfolio Composition")
    
    col1, col2 = st.columns(2)
    
    with col1:
        symbols = st.text_area("Enter Stock Symbols (one per line):", 
                              value="AAPL\nMSFT\nGOOGL\nTSLA\nAMZN", 
                              help="Enter stock symbols separated by new lines")
    
    with col2:
        weights = st.text_area("Enter Weights (one per line):", 
                              value="0.2\n0.2\n0.2\n0.2\n0.2", 
                              help="Enter portfolio weights separated by new lines")
    
    if st.button("📊 Analyze Portfolio"):
        symbol_list = [s.strip() for s in symbols.split('\n') if s.strip()]
        weight_list = [float(w.strip()) for w in weights.split('\n') if w.strip()]
        
        if len(symbol_list) == len(weight_list):
            with st.spinner("Analyzing portfolio..."):
                # Create portfolio DataFrame
                portfolio_df = pd.DataFrame({
                    'Symbol': symbol_list,
                    'Weight': weight_list
                })
                
                # Get real data for each stock
                portfolio_data = []
                total_value = 0
                
                for i, symbol in enumerate(symbol_list):
                    stock_data = get_real_stock_data(symbol, "1mo")
                    if stock_data is not None and not stock_data.empty:
                        current_price = stock_data['Close'].iloc[-1]
                        weight = weight_list[i]
                        value = current_price * weight * 1000  # Assuming 1000 shares per stock
                        total_value += value
                        
                        portfolio_data.append({
                            'Symbol': symbol,
                            'Weight': weight,
                            'Current Price': current_price,
                            'Value': value,
                            'Change': stock_data['Close'].iloc[-1] - stock_data['Close'].iloc[-2] if len(stock_data) > 1 else 0
                        })
                
                if portfolio_data:
                    portfolio_df = pd.DataFrame(portfolio_data)
                    
                    # Display portfolio
                    st.subheader("Portfolio Composition")
                    st.dataframe(portfolio_df, use_container_width=True)
                    
                    # Portfolio metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Weight", f"{sum(weight_list):.1%}")
                    
                    with col2:
                        st.metric("Number of Stocks", len(symbol_list))
                    
                    with col3:
                        st.metric("Portfolio Value", f"${total_value:,.0f}")
                    
                    with col4:
                        # Calculate portfolio change
                        total_change = sum(row['Change'] * row['Weight'] for row in portfolio_data)
                        st.metric("Portfolio Change", f"${total_change:.2f}")
                    
                    # Portfolio allocation chart
                    fig = px.pie(portfolio_df, values='Weight', names='Symbol', 
                                title="Portfolio Allocation by Weight")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Portfolio value chart
                    fig_value = px.pie(portfolio_df, values='Value', names='Symbol', 
                                      title="Portfolio Allocation by Value")
                    st.plotly_chart(fig_value, use_container_width=True)
                    
                    # Risk analysis
                    st.subheader("📊 Risk Analysis")
                    
                    # Calculate portfolio beta (simplified)
                    portfolio_beta = 0
                    for row in portfolio_data:
                        # Get company info for beta
                        company_info = get_company_info(row['Symbol'])
                        if company_info and company_info['beta'] > 0:
                            portfolio_beta += company_info['beta'] * row['Weight']
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Portfolio Beta", f"{portfolio_beta:.2f}")
                    
                    with col2:
                        # Diversification score based on number of stocks
                        diversification_score = min(100, len(symbol_list) * 20)
                        st.metric("Diversification Score", f"{diversification_score:.0f}")
                    
                    with col3:
                        # Risk level based on beta
                        if portfolio_beta < 0.8:
                            risk_level = "Low"
                        elif portfolio_beta < 1.2:
                            risk_level = "Medium"
                        else:
                            risk_level = "High"
                        st.metric("Risk Level", risk_level)
                    
                    # Performance comparison
                    st.subheader("📈 Performance Comparison")
                    
                    # Create a simple performance chart
                    performance_data = []
                    for row in portfolio_data:
                        symbol = row['Symbol']
                        stock_data = get_real_stock_data(symbol, "3mo")
                        if stock_data is not None and not stock_data.empty:
                            # Calculate 3-month return
                            start_price = stock_data['Close'].iloc[0]
                            end_price = stock_data['Close'].iloc[-1]
                            return_pct = ((end_price - start_price) / start_price) * 100
                            performance_data.append({
                                'Symbol': symbol,
                                'Return (%)': return_pct,
                                'Weight': row['Weight']
                            })
                    
                    if performance_data:
                        perf_df = pd.DataFrame(performance_data)
                        
                        # Weighted portfolio return
                        weighted_return = sum(row['Return (%)'] * row['Weight'] for row in performance_data)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("Portfolio Return (3M)", f"{weighted_return:.2f}%")
                        
                        with col2:
                            fig_perf = px.bar(perf_df, x='Symbol', y='Return (%)', 
                                            title="Individual Stock Performance (3M)")
                            st.plotly_chart(fig_perf, use_container_width=True)
                
                else:
                    st.error("Could not fetch data for any of the stocks. Please check the symbols and try again.")
            
        else:
            st.error("Number of symbols and weights must match!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6c757d;'>
    <p>💰 Financial Insights Assistant | Built with Streamlit | Real-Time Data</p>
    <p><small>Powered by Yahoo Finance, Alpha Vantage, and NewsAPI. Always consult with a financial advisor for investment decisions.</small></p>
</div>
""", unsafe_allow_html=True)
