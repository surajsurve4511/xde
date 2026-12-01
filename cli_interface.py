"""
Command Line Interface for Financial Insights Assistant
Provides a simple CLI for testing and automation
"""

import argparse
import json
import sys
from datetime import datetime
from financial_assistant import FinancialInsightsAssistant

def print_result(title, data, max_length=200):
    """Print formatted result"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, str) and len(value) > max_length:
                print(f"{key}: {value[:max_length]}...")
            else:
                print(f"{key}: {value}")
    else:
        print(data)

def sentiment_analysis_cli(assistant, query, max_articles):
    """CLI for sentiment analysis"""
    print(f"\n🔍 Analyzing sentiment for: {query}")
    print(f"📊 Maximum articles: {max_articles}")
    
    result = assistant.analyze_news_sentiment(query, max_articles)
    
    print_result("SENTIMENT ANALYSIS RESULTS", {
        "Query": result.get('query', 'N/A'),
        "Total Articles": result.get('total_articles', 0),
        "Overall Sentiment": result.get('overall_sentiment', 'N/A'),
        "Sentiment Score": f"{result.get('sentiment_score', 0):.2f}",
        "Summary": result.get('sentiment_summary', 'N/A')
    })
    
    if result.get('articles'):
        print(f"\n📰 Sample Articles:")
        for i, article in enumerate(result['articles'][:3]):
            print(f"  {i+1}. {article.get('headline', 'No title')[:50]}...")
            print(f"     Sentiment: {article.get('sentiment', 'N/A')} (Confidence: {article.get('confidence', 0):.2f})")

def financial_summary_cli(assistant, company_name, symbol):
    """CLI for financial summary"""
    print(f"\n📊 Generating financial summary for: {company_name}")
    if symbol:
        print(f"📈 Symbol: {symbol}")
    
    result = assistant.summarize_financial_report(company_name, symbol)
    
    print_result("FINANCIAL SUMMARY", {
        "Company": result.get('company_name', 'N/A'),
        "Symbol": result.get('symbol', 'N/A'),
        "Summary": result.get('summary', 'N/A')
    })
    
    if result.get('bullet_points'):
        print(f"\n🎯 Key Points:")
        for bullet in result['bullet_points']:
            print(f"  {bullet}")
    
    if result.get('key_metrics'):
        print(f"\n📈 Key Metrics:")
        for metric, value in result['key_metrics'].items():
            print(f"  {metric.replace('_', ' ').title()}: {value}")

def qa_cli(assistant, question, context_type):
    """CLI for Q&A"""
    print(f"\n❓ Answering question: {question}")
    print(f"📚 Context type: {context_type}")
    
    result = assistant.answer_financial_question(question, context_type)
    
    print_result("Q&A RESULTS", {
        "Question": result.get('question', 'N/A'),
        "Answer": result.get('answer', 'N/A'),
        "Confidence": f"{result.get('confidence', 0):.2f}",
        "Context Type": result.get('context_type', 'N/A')
    })
    
    if result.get('sources_used'):
        print(f"\n📖 Sources Used:")
        for source in result['sources_used']:
            print(f"  • {source}")

def market_insights_cli(assistant, sector, timeframe):
    """CLI for market insights"""
    print(f"\n🌍 Getting market insights for: {sector or 'General Market'}")
    print(f"⏰ Timeframe: {timeframe}")
    
    result = assistant.get_market_insights(sector, timeframe)
    
    print_result("MARKET INSIGHTS", {
        "Sector": result.get('sector', 'N/A'),
        "Timeframe": result.get('timeframe', 'N/A')
    })
    
    if result.get('market_movers'):
        movers = result['market_movers']
        
        if movers.get('top_gainers'):
            print(f"\n📈 Top Gainers:")
            for gainer in movers['top_gainers'][:5]:
                print(f"  • {gainer.get('ticker', 'N/A')}: {gainer.get('change_percentage', 'N/A')}")
        
        if movers.get('top_losers'):
            print(f"\n📉 Top Losers:")
            for loser in movers['top_losers'][:5]:
                print(f"  • {loser.get('ticker', 'N/A')}: {loser.get('change_percentage', 'N/A')}")
    
    if result.get('sentiment_analysis'):
        sentiment = result['sentiment_analysis']
        print(f"\n😊 Market Sentiment Score: {sentiment.get('sentiment_score', 'N/A')}")
        
        if sentiment.get('key_themes'):
            print(f"🎯 Key Themes:")
            for theme in sentiment['key_themes'][:5]:
                print(f"  • {theme}")

def database_stats_cli(assistant):
    """CLI for database statistics"""
    print(f"\n📊 Getting database statistics...")
    
    stats = assistant.get_database_stats()
    
    print_result("DATABASE STATISTICS", {
        "Total Documents": stats.get('total_documents', 0),
        "News Articles": stats.get('news_articles', 0),
        "Company Reports": stats.get('company_reports', 0),
        "Market Analyses": stats.get('market_analyses', 0),
        "Knowledge Entries": stats.get('knowledge_entries', 0)
    })

def export_data_cli(assistant, output_dir):
    """CLI for data export"""
    print(f"\n📥 Exporting data to: {output_dir}")
    
    export_results = assistant.export_analysis_data(output_dir)
    
    print_result("EXPORT RESULTS", export_results)
    
    success_count = sum(export_results.values())
    total_count = len(export_results)
    
    if success_count == total_count:
        print(f"✅ Successfully exported {success_count}/{total_count} collections")
    else:
        print(f"⚠️ Exported {success_count}/{total_count} collections")

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Financial Insights Assistant CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli_interface.py sentiment "Apple earnings" --max-articles 10
  python cli_interface.py summary "Apple Inc." --symbol AAPL
  python cli_interface.py qa "What is Apple's stock price?" --context market
  python cli_interface.py market --sector technology --timeframe "7 days"
  python cli_interface.py stats
  python cli_interface.py export --output-dir ./exports
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Sentiment analysis command
    sentiment_parser = subparsers.add_parser('sentiment', help='Analyze news sentiment')
    sentiment_parser.add_argument('query', help='Search query for financial news')
    sentiment_parser.add_argument('--max-articles', type=int, default=20, help='Maximum articles to analyze')
    
    # Financial summary command
    summary_parser = subparsers.add_parser('summary', help='Generate financial summary')
    summary_parser.add_argument('company_name', help='Company name')
    summary_parser.add_argument('--symbol', help='Stock symbol (optional)')
    
    # Q&A command
    qa_parser = subparsers.add_parser('qa', help='Answer financial questions')
    qa_parser.add_argument('question', help='Financial question')
    qa_parser.add_argument('--context', choices=['general', 'news', 'reports', 'market'], 
                          default='general', help='Context type')
    
    # Market insights command
    market_parser = subparsers.add_parser('market', help='Get market insights')
    market_parser.add_argument('--sector', help='Market sector (optional)')
    market_parser.add_argument('--timeframe', default='7 days', help='Analysis timeframe')
    
    # Database stats command
    stats_parser = subparsers.add_parser('stats', help='Get database statistics')
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export analysis data')
    export_parser.add_argument('--output-dir', default='./exports', help='Output directory')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize assistant
    print("🚀 Initializing Financial Insights Assistant...")
    try:
        assistant = FinancialInsightsAssistant()
        print("✅ Assistant initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize assistant: {str(e)}")
        return
    
    # Execute command
    try:
        if args.command == 'sentiment':
            sentiment_analysis_cli(assistant, args.query, args.max_articles)
        
        elif args.command == 'summary':
            financial_summary_cli(assistant, args.company_name, args.symbol)
        
        elif args.command == 'qa':
            qa_cli(assistant, args.question, args.context)
        
        elif args.command == 'market':
            market_insights_cli(assistant, args.sector, args.timeframe)
        
        elif args.command == 'stats':
            database_stats_cli(assistant)
        
        elif args.command == 'export':
            export_data_cli(assistant, args.output_dir)
        
        print(f"\n🎉 Command completed successfully!")
        print(f"⏰ Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Command interrupted by user")
    except Exception as e:
        print(f"\n❌ Command error: {str(e)}")

if __name__ == "__main__":
    main()

