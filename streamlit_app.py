"""
Streamlit Web Interface for Financial Insights Assistant
Provides an interactive web interface for all financial analysis capabilities
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import time
import os

# Import our financial assistant
from financial_assistant import FinancialInsightsAssistant

# Page configuration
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
    .bullet-point {
        margin: 0.5rem 0;
        padding-left: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'assistant' not in st.session_state:
    st.session_state.assistant = None
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

def initialize_assistant():
    """Initialize the financial assistant"""
    try:
        with st.spinner("Initializing Financial Insights Assistant..."):
            assistant = FinancialInsightsAssistant()
            st.session_state.assistant = assistant
            st.success("✅ Financial Assistant initialized successfully!")
            return assistant
    except Exception as e:
        st.error(f"❌ Error initializing assistant: {str(e)}")
        return None

def display_sentiment_analysis(sentiment_data):
    """Display sentiment analysis results"""
    st.subheader("📊 Sentiment Analysis Results")
    
    # Overall sentiment
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Overall Sentiment",
            value=sentiment_data.get('overall_sentiment', 'N/A').title(),
            delta=f"Score: {sentiment_data.get('sentiment_score', 0):.2f}"
        )
    
    with col2:
        st.metric(
            label="Total Articles",
            value=sentiment_data.get('total_articles', 0)
        )
    
    with col3:
        st.metric(
            label="Analysis Time",
            value=datetime.now().strftime("%H:%M:%S")
        )
    
    # Sentiment distribution
    if sentiment_data.get('articles'):
        sentiment_counts = {}
        for article in sentiment_data['articles']:
            sentiment = article.get('sentiment', 'neutral')
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
        
        if sentiment_counts:
            fig = px.pie(
                values=list(sentiment_counts.values()),
                names=list(sentiment_counts.keys()),
                title="Sentiment Distribution",
                color_discrete_map={
                    'positive': '#28a745',
                    'negative': '#dc3545',
                    'neutral': '#6c757d'
                }
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Articles list
    st.subheader("📰 Analyzed Articles")
    
    for i, article in enumerate(sentiment_data.get('articles', [])[:10]):  # Show first 10
        with st.expander(f"Article {i+1}: {article.get('headline', 'No title')[:50]}..."):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Headline:** {article.get('headline', 'N/A')}")
                st.write(f"**Summary:** {article.get('summary', 'N/A')}")
                st.write(f"**Source:** {article.get('source', 'N/A')}")
                if article.get('url'):
                    st.write(f"**URL:** {article.get('url', 'N/A')}")
            
            with col2:
                sentiment = article.get('sentiment', 'neutral')
                confidence = article.get('confidence', 0)
                
                sentiment_class = f"sentiment-{sentiment}"
                st.markdown(f'<div class="{sentiment_class}">Sentiment: {sentiment.title()}</div>', unsafe_allow_html=True)
                st.write(f"Confidence: {confidence:.2f}")

def display_financial_summary(summary_data):
    """Display financial summary results"""
    st.subheader("📈 Financial Summary")
    
    # Company info
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write(f"**Company:** {summary_data.get('company_name', 'N/A')}")
        st.write(f"**Symbol:** {summary_data.get('symbol', 'N/A')}")
    
    with col2:
        st.write(f"**Analysis Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Summary text
    st.subheader("📋 Executive Summary")
    st.write(summary_data.get('summary', 'No summary available'))
    
    # Bullet points
    if summary_data.get('bullet_points'):
        st.subheader("🎯 Key Points")
        for bullet in summary_data['bullet_points']:
            st.markdown(f'<div class="bullet-point">{bullet}</div>', unsafe_allow_html=True)
    
    # Key metrics
    if summary_data.get('key_metrics'):
        st.subheader("📊 Key Financial Metrics")
        
        metrics = summary_data['key_metrics']
        cols = st.columns(len(metrics))
        
        for i, (key, value) in enumerate(metrics.items()):
            with cols[i % len(cols)]:
                st.metric(
                    label=key.replace('_', ' ').title(),
                    value=value
                )
    
    # Market data visualization
    if summary_data.get('market_data'):
        market_data = summary_data['market_data']
        
        if market_data.get('quote'):
            quote = market_data['quote']
            
            # Price chart placeholder
            st.subheader("📈 Stock Performance")
            
            # Create a simple price indicator
            price = quote.get('price', 0)
            change = quote.get('change', 0)
            change_percent = quote.get('change_percent', '0%')
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Current Price", f"${price}")
            
            with col2:
                st.metric("Change", f"${change}")
            
            with col3:
                st.metric("Change %", change_percent)

def display_qa_results(qa_data):
    """Display Q&A results"""
    st.subheader("❓ Question & Answer")
    
    # Question
    st.write(f"**Question:** {qa_data.get('question', 'N/A')}")
    
    # Answer
    st.write(f"**Answer:** {qa_data.get('answer', 'N/A')}")
    
    # Confidence
    confidence = qa_data.get('confidence', 0)
    st.write(f"**Confidence:** {confidence:.2f}")
    
    # Sources
    if qa_data.get('sources_used'):
        st.subheader("📚 Sources Used")
        for source in qa_data['sources_used']:
            st.write(f"• {source}")

def display_market_insights(insights_data):
    """Display market insights"""
    st.subheader("🌍 Market Insights")
    
    # Market movers
    if insights_data.get('market_movers'):
        movers = insights_data['market_movers']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📈 Top Gainers")
            if movers.get('top_gainers'):
                for gainer in movers['top_gainers'][:5]:
                    st.write(f"• {gainer.get('ticker', 'N/A')}: {gainer.get('change_percentage', 'N/A')}")
        
        with col2:
            st.subheader("📉 Top Losers")
            if movers.get('top_losers'):
                for loser in movers['top_losers'][:5]:
                    st.write(f"• {loser.get('ticker', 'N/A')}: {loser.get('change_percentage', 'N/A')}")
        
        with col3:
            st.subheader("📊 Most Active")
            if movers.get('most_actively_traded'):
                for active in movers['most_actively_traded'][:5]:
                    st.write(f"• {active.get('ticker', 'N/A')}: {active.get('volume', 'N/A')}")
    
    # Sentiment analysis
    if insights_data.get('sentiment_analysis'):
        sentiment = insights_data['sentiment_analysis']
        st.subheader("😊 Market Sentiment")
        
        sentiment_score = sentiment.get('sentiment_score', 0)
        st.write(f"**Sentiment Score:** {sentiment_score}")
        
        if sentiment.get('key_themes'):
            st.write("**Key Themes:**")
            for theme in sentiment['key_themes']:
                st.write(f"• {theme}")

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">💰 Financial Insights Assistant</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🔧 Navigation")
    
    # Initialize assistant if not already done
    if st.session_state.assistant is None:
        if st.sidebar.button("🚀 Initialize Assistant"):
            initialize_assistant()
    
    if st.session_state.assistant is None:
        st.warning("⚠️ Please initialize the Financial Assistant first using the button in the sidebar.")
        return
    
    assistant = st.session_state.assistant
    
    # Sidebar options
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["News Sentiment Analysis", "Financial Report Summary", "Financial Q&A", "Market Insights"]
    )
    
    st.sidebar.markdown("---")
    
    # Database stats
    st.sidebar.subheader("📊 Database Statistics")
    stats = assistant.get_database_stats()
    
    for key, value in stats.items():
        st.sidebar.write(f"**{key.replace('_', ' ').title()}:** {value}")
    
    # Main content area
    if analysis_type == "News Sentiment Analysis":
        st.header("📰 News Sentiment Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            query = st.text_input(
                "Enter search query for financial news:",
                placeholder="e.g., Apple earnings Q4 2024, Tesla stock performance"
            )
        
        with col2:
            max_articles = st.slider("Maximum articles to analyze:", 5, 50, 20)
        
        if st.button("🔍 Analyze News Sentiment", type="primary"):
            if query:
                with st.spinner("Analyzing news sentiment..."):
                    result = assistant.analyze_news_sentiment(query, max_articles)
                    st.session_state.analysis_history.append({
                        'type': 'sentiment',
                        'query': query,
                        'result': result,
                        'timestamp': datetime.now()
                    })
                    display_sentiment_analysis(result)
            else:
                st.warning("Please enter a search query.")
    
    elif analysis_type == "Financial Report Summary":
        st.header("📈 Financial Report Summary")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            company_name = st.text_input(
                "Company Name:",
                placeholder="e.g., Apple Inc., Microsoft Corporation"
            )
        
        with col2:
            symbol = st.text_input(
                "Stock Symbol (optional):",
                placeholder="e.g., AAPL, MSFT"
            )
        
        if st.button("📊 Generate Summary", type="primary"):
            if company_name:
                with st.spinner("Generating financial summary..."):
                    result = assistant.summarize_financial_report(company_name, symbol or None)
                    st.session_state.analysis_history.append({
                        'type': 'summary',
                        'company': company_name,
                        'symbol': symbol,
                        'result': result,
                        'timestamp': datetime.now()
                    })
                    display_financial_summary(result)
            else:
                st.warning("Please enter a company name.")
    
    elif analysis_type == "Financial Q&A":
        st.header("❓ Financial Question & Answer")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            question = st.text_area(
                "Enter your financial question:",
                placeholder="e.g., What is Apple's current stock price? How is Tesla performing? What are the latest market trends?"
            )
        
        with col2:
            context_type = st.selectbox(
                "Context Type:",
                ["general", "news", "reports", "market"]
            )
        
        if st.button("💡 Get Answer", type="primary"):
            if question:
                with st.spinner("Processing your question..."):
                    result = assistant.answer_financial_question(question, context_type)
                    st.session_state.analysis_history.append({
                        'type': 'qa',
                        'question': question,
                        'context_type': context_type,
                        'result': result,
                        'timestamp': datetime.now()
                    })
                    display_qa_results(result)
            else:
                st.warning("Please enter a question.")
    
    elif analysis_type == "Market Insights":
        st.header("🌍 Market Insights")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            sector = st.text_input(
                "Market Sector (optional):",
                placeholder="e.g., technology, healthcare, finance"
            )
        
        with col2:
            timeframe = st.selectbox(
                "Analysis Timeframe:",
                ["7 days", "1 month", "3 months"]
            )
        
        if st.button("🌐 Get Market Insights", type="primary"):
            with st.spinner("Analyzing market insights..."):
                result = assistant.get_market_insights(sector or None, timeframe)
                st.session_state.analysis_history.append({
                    'type': 'market',
                    'sector': sector,
                    'timeframe': timeframe,
                    'result': result,
                    'timestamp': datetime.now()
                })
                display_market_insights(result)
    
    # Analysis History
    if st.session_state.analysis_history:
        st.sidebar.markdown("---")
        st.sidebar.subheader("📚 Analysis History")
        
        for i, analysis in enumerate(reversed(st.session_state.analysis_history[-10:])):  # Show last 10
            timestamp = analysis['timestamp'].strftime("%H:%M:%S")
            
            if analysis['type'] == 'sentiment':
                st.sidebar.write(f"🔍 {timestamp}: {analysis['query'][:30]}...")
            elif analysis['type'] == 'summary':
                st.sidebar.write(f"📊 {timestamp}: {analysis['company']}")
            elif analysis['type'] == 'qa':
                st.sidebar.write(f"❓ {timestamp}: {analysis['question'][:30]}...")
            elif analysis['type'] == 'market':
                sector = analysis['sector'] or 'General'
                st.sidebar.write(f"🌍 {timestamp}: {sector} Market")
    
    # Export functionality
    st.sidebar.markdown("---")
    if st.sidebar.button("📥 Export Analysis Data"):
        with st.spinner("Exporting data..."):
            export_results = assistant.export_analysis_data()
            
            success_count = sum(export_results.values())
            total_count = len(export_results)
            
            if success_count == total_count:
                st.sidebar.success(f"✅ Exported {success_count}/{total_count} collections")
            else:
                st.sidebar.warning(f"⚠️ Exported {success_count}/{total_count} collections")

if __name__ == "__main__":
    main()

