"""
Demo Script for Financial Insights Assistant
Demonstrates all major features with sample data
"""

import time
import json
from datetime import datetime
from financial_assistant import FinancialInsightsAssistant

def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def print_section(title):
    """Print a formatted section header"""
    print(f"\n📊 {title}")
    print("-" * 40)

def demo_sentiment_analysis(assistant):
    """Demo sentiment analysis feature"""
    print_header("NEWS SENTIMENT ANALYSIS DEMO")
    
    # Sample queries for demonstration
    queries = [
        "Apple earnings Q4 2024",
        "Tesla stock performance",
        "Federal Reserve interest rates"
    ]
    
    for query in queries:
        print_section(f"Analyzing: {query}")
        
        try:
            result = assistant.analyze_news_sentiment(query, max_articles=5)
            
            print(f"✅ Query: {result['query']}")
            print(f"📰 Articles Analyzed: {result['total_articles']}")
            print(f"😊 Overall Sentiment: {result['overall_sentiment'].upper()}")
            print(f"📈 Sentiment Score: {result['sentiment_score']:.2f}")
            print(f"📝 Summary: {result['sentiment_summary']}")
            
            if result.get('articles'):
                print(f"\n📋 Sample Articles:")
                for i, article in enumerate(result['articles'][:3]):
                    print(f"  {i+1}. {article.get('headline', 'No title')[:50]}...")
                    print(f"     Sentiment: {article.get('sentiment', 'N/A')} (Confidence: {article.get('confidence', 0):.2f})")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        time.sleep(2)  # Pause between queries

def demo_financial_summary(assistant):
    """Demo financial summary feature"""
    print_header("FINANCIAL REPORT SUMMARY DEMO")
    
    # Sample companies for demonstration
    companies = [
        ("Apple Inc.", "AAPL"),
        ("Microsoft Corporation", "MSFT"),
        ("Tesla Inc.", "TSLA")
    ]
    
    for company_name, symbol in companies:
        print_section(f"Summarizing: {company_name} ({symbol})")
        
        try:
            result = assistant.summarize_financial_report(company_name, symbol)
            
            print(f"✅ Company: {result['company_name']}")
            print(f"📊 Symbol: {result['symbol']}")
            print(f"📝 Summary: {result['summary'][:200]}...")
            
            if result.get('bullet_points'):
                print(f"\n🎯 Key Points:")
                for bullet in result['bullet_points'][:5]:
                    print(f"  {bullet}")
            
            if result.get('key_metrics'):
                print(f"\n📈 Key Metrics:")
                for metric, value in result['key_metrics'].items():
                    print(f"  {metric.replace('_', ' ').title()}: {value}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        time.sleep(3)  # Pause between companies

def demo_qa_system(assistant):
    """Demo Q&A system"""
    print_header("FINANCIAL Q&A SYSTEM DEMO")
    
    # Sample questions for demonstration
    questions = [
        "What is Apple's current stock price?",
        "How is Tesla performing in the market?",
        "What are the latest Federal Reserve policies?",
        "Explain the concept of P/E ratio",
        "What factors affect stock market volatility?"
    ]
    
    for question in questions:
        print_section(f"Question: {question}")
        
        try:
            result = assistant.answer_financial_question(question, "general")
            
            print(f"❓ Question: {result['question']}")
            print(f"💡 Answer: {result['answer']}")
            print(f"🎯 Confidence: {result['confidence']:.2f}")
            print(f"📚 Context Type: {result['context_type']}")
            
            if result.get('sources_used'):
                print(f"\n📖 Sources Used:")
                for source in result['sources_used']:
                    print(f"  • {source}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        time.sleep(2)  # Pause between questions

def demo_market_insights(assistant):
    """Demo market insights feature"""
    print_header("MARKET INSIGHTS DEMO")
    
    # Sample market sectors
    sectors = ["technology", "healthcare", "finance"]
    
    for sector in sectors:
        print_section(f"Market Analysis: {sector.title()} Sector")
        
        try:
            result = assistant.get_market_insights(sector, "7 days")
            
            print(f"🌍 Sector: {result['sector']}")
            print(f"⏰ Timeframe: {result['timeframe']}")
            
            if result.get('market_movers'):
                movers = result['market_movers']
                
                if movers.get('top_gainers'):
                    print(f"\n📈 Top Gainers:")
                    for gainer in movers['top_gainers'][:3]:
                        print(f"  • {gainer.get('ticker', 'N/A')}: {gainer.get('change_percentage', 'N/A')}")
                
                if movers.get('top_losers'):
                    print(f"\n📉 Top Losers:")
                    for loser in movers['top_losers'][:3]:
                        print(f"  • {loser.get('ticker', 'N/A')}: {loser.get('change_percentage', 'N/A')}")
            
            if result.get('sentiment_analysis'):
                sentiment = result['sentiment_analysis']
                print(f"\n😊 Market Sentiment Score: {sentiment.get('sentiment_score', 'N/A')}")
                
                if sentiment.get('key_themes'):
                    print(f"🎯 Key Themes:")
                    for theme in sentiment['key_themes'][:5]:
                        print(f"  • {theme}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        time.sleep(3)  # Pause between sectors

def demo_database_stats(assistant):
    """Demo database statistics"""
    print_header("DATABASE STATISTICS DEMO")
    
    try:
        stats = assistant.get_database_stats()
        
        print_section("Database Overview")
        print(f"📊 Total Documents: {stats.get('total_documents', 0)}")
        print(f"📰 News Articles: {stats.get('news_articles', 0)}")
        print(f"📈 Company Reports: {stats.get('company_reports', 0)}")
        print(f"🌍 Market Analyses: {stats.get('market_analyses', 0)}")
        print(f"📚 Knowledge Entries: {stats.get('knowledge_entries', 0)}")
        
        # Export functionality demo
        print_section("Data Export Demo")
        export_results = assistant.export_analysis_data("./demo_exports")
        
        print(f"📥 Export Results:")
        for collection, success in export_results.items():
            status = "✅ Success" if success else "❌ Failed"
            print(f"  • {collection}: {status}")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")

def main():
    """Main demo function"""
    print_header("FINANCIAL INSIGHTS ASSISTANT - COMPREHENSIVE DEMO")
    print(f"🚀 Demo started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Initialize the assistant
    print_section("Initializing Financial Assistant")
    try:
        assistant = FinancialInsightsAssistant()
        print("✅ Financial Assistant initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize assistant: {str(e)}")
        return
    
    # Run all demos
    try:
        demo_sentiment_analysis(assistant)
        demo_financial_summary(assistant)
        demo_qa_system(assistant)
        demo_market_insights(assistant)
        demo_database_stats(assistant)
        
        print_header("DEMO COMPLETED SUCCESSFULLY")
        print("🎉 All features demonstrated successfully!")
        print("📊 Check the Streamlit interface for interactive usage:")
        print("   streamlit run streamlit_app.py")
        
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo error: {str(e)}")

if __name__ == "__main__":
    main()

