"""
Main Financial Insights Assistant
Integrates all components: LLM, Market Data, Vector DB, and Gemini Agent
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import json

# Import our custom modules
from financial_llm import FinancialLLM
from market_data import MarketDataProvider
from vector_database import FinancialVectorDB
from enhanced_gemini_agent import FinancialGeminiAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialInsightsAssistant:
    """
    Main Financial Insights Assistant that orchestrates all components
    """
    
    def __init__(self, config: Dict[str, str] = None):
        """
        Initialize the financial assistant with all components
        
        Args:
            config: Configuration dictionary with API keys
        """
        self.config = config or self._load_default_config()
        
        # Initialize components
        logger.info("Initializing Financial Insights Assistant...")
        
        # Financial LLM for sentiment analysis and summarization
        self.financial_llm = FinancialLLM()
        
        # Market data provider
        self.market_data = MarketDataProvider(self.config['alpha_vantage_api_key'])
        
        # Vector database for document storage
        self.vector_db = FinancialVectorDB()
        
        # Enhanced Gemini agent for web scraping
        self.gemini_agent = FinancialGeminiAgent(self.config['gemini_api_key'])
        
        logger.info("All components initialized successfully")
    
    def _load_default_config(self) -> Dict[str, str]:
        """Load default configuration from environment variables"""
        return {
            'gemini_api_key': os.getenv('GEMINI_API_KEY', ''),
            'alpha_vantage_api_key': os.getenv('ALPHA_VANTAGE_API_KEY', 'SGYV1G91FB0O7ONK'),
            'news_api_key': os.getenv('NEWS_API_KEY', 'f511053cc8ef4299a97ad731bd08c620')
        }
    
    def analyze_news_sentiment(self, query: str, max_articles: int = 20) -> Dict[str, Any]:
        """
        Analyze sentiment of financial news articles
        
        Args:
            query: Search query for news
            max_articles: Maximum number of articles to analyze
            
        Returns:
            Dictionary with sentiment analysis results
        """
        try:
            logger.info(f"Analyzing news sentiment for: {query}")
            
            # Search for news articles using Gemini agent
            articles = self.gemini_agent.search_financial_news(query, max_results=max_articles)
            
            if not articles:
                return {
                    'query': query,
                    'total_articles': 0,
                    'sentiment_summary': 'No articles found',
                    'articles': [],
                    'error': 'No articles retrieved'
                }
            
            # Analyze sentiment for each article
            sentiment_results = []
            sentiment_scores = []
            
            for article in articles:
                # Extract text for sentiment analysis
                text = f"{article.get('headline', '')} {article.get('summary', '')}"
                
                # Analyze sentiment using financial LLM
                sentiment = self.financial_llm.analyze_sentiment(text)
                
                # Combine article data with sentiment
                article_with_sentiment = {
                    'headline': article.get('headline', ''),
                    'summary': article.get('summary', ''),
                    'source': article.get('source', ''),
                    'url': article.get('url', ''),
                    'date': article.get('date', ''),
                    'sentiment': sentiment['sentiment'],
                    'confidence': sentiment['confidence'],
                    'sentiment_label': sentiment['label']
                }
                
                sentiment_results.append(article_with_sentiment)
                sentiment_scores.append(sentiment['confidence'] if sentiment['sentiment'] == 'positive' else -sentiment['confidence'])
            
            # Calculate overall sentiment
            if sentiment_scores:
                avg_sentiment_score = sum(sentiment_scores) / len(sentiment_scores)
                overall_sentiment = 'positive' if avg_sentiment_score > 0.1 else 'negative' if avg_sentiment_score < -0.1 else 'neutral'
            else:
                overall_sentiment = 'neutral'
                avg_sentiment_score = 0
            
            # Store articles in vector database
            self.vector_db.add_news_articles(sentiment_results)
            
            return {
                'query': query,
                'total_articles': len(articles),
                'overall_sentiment': overall_sentiment,
                'sentiment_score': avg_sentiment_score,
                'sentiment_summary': f"Overall sentiment is {overall_sentiment} with a score of {avg_sentiment_score:.2f}",
                'articles': sentiment_results,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"News sentiment analysis error: {e}")
            return {
                'query': query,
                'error': str(e),
                'total_articles': 0,
                'sentiment_summary': 'Analysis failed'
            }
    
    def summarize_financial_report(self, company_name: str, symbol: str = None) -> Dict[str, Any]:
        """
        Summarize financial reports for a company
        
        Args:
            company_name: Company name
            symbol: Stock symbol (optional)
            
        Returns:
            Dictionary with financial summary
        """
        try:
            logger.info(f"Summarizing financial report for: {company_name}")
            
            # Get comprehensive financial data
            if symbol:
                market_analysis = self.market_data.get_comprehensive_analysis(symbol)
                company_data = self.gemini_agent.get_company_financial_data(company_name, symbol)
            else:
                market_analysis = {}
                company_data = self.gemini_agent.get_company_financial_data(company_name)
            
            # Combine data sources
            combined_data = {
                'company_name': company_name,
                'symbol': symbol,
                'market_data': market_analysis,
                'web_data': company_data,
                'timestamp': datetime.now().isoformat()
            }
            
            # Create comprehensive text for summarization
            summary_text = self._create_summary_text(combined_data)
            
            # Generate summary using financial LLM
            summary_result = self.financial_llm.summarize_financial_text(summary_text)
            
            # Store in vector database
            report_data = {
                'report_type': 'comprehensive',
                'fiscal_period': 'current',
                'analysis': summary_result['summary'],
                'revenue': market_analysis.get('quote', {}).get('price', ''),
                'net_income': market_analysis.get('income_statement', {}).get('net_income', ''),
                'eps': market_analysis.get('income_statement', {}).get('eps', ''),
                'market_cap': market_analysis.get('overview', {}).get('market_cap', ''),
                'pe_ratio': market_analysis.get('overview', {}).get('pe_ratio', '')
            }
            
            self.vector_db.add_company_report(company_name, symbol or 'N/A', report_data)
            
            return {
                'company_name': company_name,
                'symbol': symbol,
                'summary': summary_result['summary'],
                'bullet_points': summary_result['bullets'],
                'key_metrics': self._extract_key_metrics(combined_data),
                'market_data': market_analysis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Financial report summarization error: {e}")
            return {
                'company_name': company_name,
                'symbol': symbol,
                'error': str(e),
                'summary': 'Unable to generate summary'
            }
    
    def answer_financial_question(self, question: str, context_type: str = "general") -> Dict[str, Any]:
        """
        Answer financial questions using available data sources
        
        Args:
            question: Financial question
            context_type: Type of context to use ("general", "news", "reports", "market")
            
        Returns:
            Dictionary with answer and sources
        """
        try:
            logger.info(f"Answering financial question: {question}")
            
            # Determine context based on question type
            context = self._get_context_for_question(question, context_type)
            
            # Use financial LLM to answer the question
            answer_result = self.financial_llm.answer_financial_question(question, context)
            
            # Enhance answer with additional data if needed
            enhanced_answer = self._enhance_answer_with_data(answer_result, question)
            
            return {
                'question': question,
                'answer': enhanced_answer['answer'],
                'confidence': enhanced_answer['confidence'],
                'context_type': context_type,
                'sources_used': enhanced_answer.get('sources', []),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Financial Q&A error: {e}")
            return {
                'question': question,
                'answer': 'I apologize, but I encountered an error while processing your question. Please try again.',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def get_market_insights(self, sector: str = None, timeframe: str = "7 days") -> Dict[str, Any]:
        """
        Get comprehensive market insights
        
        Args:
            sector: Market sector to analyze (optional)
            timeframe: Analysis timeframe
            
        Returns:
            Dictionary with market insights
        """
        try:
            logger.info(f"Getting market insights for sector: {sector}")
            
            # Get top gainers and losers
            market_movers = self.market_data.get_top_gainers_losers()
            
            # Analyze market sentiment
            sentiment_query = f"market analysis {sector}" if sector else "market analysis"
            sentiment_analysis = self.gemini_agent.analyze_market_sentiment(sentiment_query, timeframe)
            
            # Get economic indicators
            economic_data = self.gemini_agent.get_economic_indicators()
            
            # Create market analysis
            market_analysis = {
                'title': f'Market Insights - {sector or "General Market"}',
                'summary': sentiment_analysis.get('raw_response', '')[:500],
                'key_points': sentiment_analysis.get('key_themes', []),
                'indicators': economic_data.get('indicators', {}),
                'type': 'market_analysis',
                'sector': sector or 'general',
                'sentiment': sentiment_analysis.get('sentiment_score', 0),
                'confidence': 0.7
            }
            
            # Store in vector database
            self.vector_db.add_market_analysis(market_analysis)
            
            return {
                'sector': sector,
                'timeframe': timeframe,
                'market_movers': market_movers,
                'sentiment_analysis': sentiment_analysis,
                'economic_indicators': economic_data,
                'market_summary': market_analysis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Market insights error: {e}")
            return {
                'sector': sector,
                'error': str(e),
                'market_summary': 'Unable to generate market insights'
            }
    
    def _create_summary_text(self, data: Dict[str, Any]) -> str:
        """Create comprehensive text for summarization"""
        text_parts = []
        
        # Add company information
        text_parts.append(f"Company: {data['company_name']}")
        if data.get('symbol'):
            text_parts.append(f"Symbol: {data['symbol']}")
        
        # Add market data
        market_data = data.get('market_data', {})
        if market_data:
            quote = market_data.get('quote', {})
            if quote:
                text_parts.append(f"Current Price: ${quote.get('price', 'N/A')}")
                text_parts.append(f"Change: {quote.get('change_percent', 'N/A')}")
            
            overview = market_data.get('overview', {})
            if overview:
                text_parts.append(f"Market Cap: {overview.get('market_cap', 'N/A')}")
                text_parts.append(f"P/E Ratio: {overview.get('pe_ratio', 'N/A')}")
                text_parts.append(f"Sector: {overview.get('sector', 'N/A')}")
            
            income = market_data.get('income_statement', {})
            if income:
                text_parts.append(f"Revenue: {income.get('total_revenue', 'N/A')}")
                text_parts.append(f"Net Income: {income.get('net_income', 'N/A')}")
                text_parts.append(f"EPS: {income.get('eps', 'N/A')}")
        
        # Add web data
        web_data = data.get('web_data', {})
        if web_data.get('raw_response'):
            text_parts.append(f"Additional Analysis: {web_data['raw_response'][:500]}")
        
        return " ".join(text_parts)
    
    def _extract_key_metrics(self, data: Dict[str, Any]) -> Dict[str, str]:
        """Extract key financial metrics"""
        metrics = {}
        
        market_data = data.get('market_data', {})
        if market_data:
            quote = market_data.get('quote', {})
            overview = market_data.get('overview', {})
            income = market_data.get('income_statement', {})
            
            if quote:
                metrics['current_price'] = f"${quote.get('price', 'N/A')}"
                metrics['price_change'] = quote.get('change_percent', 'N/A')
            
            if overview:
                metrics['market_cap'] = overview.get('market_cap', 'N/A')
                metrics['pe_ratio'] = overview.get('pe_ratio', 'N/A')
                metrics['sector'] = overview.get('sector', 'N/A')
            
            if income:
                metrics['revenue'] = income.get('total_revenue', 'N/A')
                metrics['net_income'] = income.get('net_income', 'N/A')
                metrics['eps'] = income.get('eps', 'N/A')
        
        return metrics
    
    def _get_context_for_question(self, question: str, context_type: str) -> str:
        """Get relevant context for answering a question"""
        context_parts = []
        
        if context_type == "news":
            # Search news for context
            news_results = self.vector_db.search_news(question, n_results=5)
            for article in news_results:
                context_parts.append(article['content'][:200])
        
        elif context_type == "reports":
            # Search company reports for context
            report_results = self.vector_db.search_company_reports(question, n_results=3)
            for report in report_results:
                context_parts.append(report['content'][:200])
        
        elif context_type == "market":
            # Search market data for context
            market_results = self.vector_db.search_market_data(question, n_results=3)
            for data in market_results:
                context_parts.append(data['content'][:200])
        
        return " ".join(context_parts)
    
    def _enhance_answer_with_data(self, answer_result: Dict[str, Any], question: str) -> Dict[str, Any]:
        """Enhance answer with additional data sources"""
        enhanced_answer = answer_result.copy()
        sources = []
        
        # Add relevant data based on question type
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['stock', 'price', 'quote']):
            # Add stock data if available
            symbols = self._extract_symbols_from_question(question)
            if symbols:
                for symbol in symbols:
                    quote = self.market_data.get_stock_quote(symbol)
                    if quote:
                        sources.append(f"Current {symbol} price: ${quote.get('price', 'N/A')}")
        
        if any(word in question_lower for word in ['earnings', 'revenue', 'profit']):
            # Add earnings data if available
            symbols = self._extract_symbols_from_question(question)
            if symbols:
                for symbol in symbols:
                    income = self.market_data.get_income_statement(symbol)
                    if income:
                        sources.append(f"{symbol} revenue: {income.get('total_revenue', 'N/A')}")
        
        enhanced_answer['sources'] = sources
        return enhanced_answer
    
    def _extract_symbols_from_question(self, question: str) -> List[str]:
        """Extract stock symbols from question"""
        # Simple symbol extraction - in production, use more sophisticated NLP
        symbols = []
        words = question.upper().split()
        
        # Common stock symbols
        common_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC']
        
        for word in words:
            if word in common_symbols:
                symbols.append(word)
        
        return symbols
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get comprehensive database statistics"""
        return self.vector_db.get_collection_stats()
    
    def export_analysis_data(self, output_dir: str = "./exports") -> Dict[str, bool]:
        """Export all analysis data"""
        os.makedirs(output_dir, exist_ok=True)
        
        export_results = {}
        
        # Export each collection
        collections = ['financial_news', 'company_reports', 'market_data']
        
        for collection in collections:
            output_file = os.path.join(output_dir, f"{collection}_export.json")
            success = self.vector_db.export_data(collection, output_file)
            export_results[collection] = success
        
        return export_results

# Example usage
if __name__ == "__main__":
    # Initialize the financial assistant
    assistant = FinancialInsightsAssistant()
    
    # Test news sentiment analysis
    print("Testing news sentiment analysis...")
    sentiment_result = assistant.analyze_news_sentiment("Apple earnings Q4 2024", max_articles=5)
    print(f"Sentiment Analysis: {sentiment_result['sentiment_summary']}")
    print(f"Total articles analyzed: {sentiment_result['total_articles']}")
    
    # Test financial report summarization
    print("\nTesting financial report summarization...")
    summary_result = assistant.summarize_financial_report("Apple Inc.", "AAPL")
    print(f"Company: {summary_result['company_name']}")
    print(f"Summary: {summary_result['summary'][:200]}...")
    
    # Test Q&A
    print("\nTesting financial Q&A...")
    qa_result = assistant.answer_financial_question("What is Apple's current stock price?", "market")
    print(f"Question: {qa_result['question']}")
    print(f"Answer: {qa_result['answer']}")
    
    # Test market insights
    print("\nTesting market insights...")
    market_result = assistant.get_market_insights("technology", "7 days")
    print(f"Market insights generated for: {market_result['sector']}")
    
    # Get database statistics
    print("\nDatabase statistics:")
    stats = assistant.get_database_stats()
    print(f"Total documents: {stats.get('total_documents', 0)}")
    print(f"News articles: {stats.get('news_articles', 0)}")
    print(f"Company reports: {stats.get('company_reports', 0)}")
    print(f"Market analyses: {stats.get('market_analyses', 0)}")

