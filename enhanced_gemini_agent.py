"""
Enhanced Gemini Agent for Financial Web Scraping and Analysis
Extends the base Gemini agent with financial-specific capabilities
"""

import os
import base64
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Optional, Tuple
import logging
from datetime import datetime, timedelta
import json
import time

from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialGeminiAgent:
    """
    Enhanced Gemini agent specialized for financial data collection and analysis
    """
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-2.5-pro"
        
        # Financial news sources
        self.news_sources = [
            "https://finance.yahoo.com",
            "https://www.reuters.com/business",
            "https://www.bloomberg.com",
            "https://www.marketwatch.com",
            "https://seekingalpha.com",
            "https://www.fool.com",
            "https://www.cnbc.com"
        ]
        
        # Financial data sources
        self.data_sources = [
            "https://www.sec.gov",
            "https://finance.yahoo.com/quote",
            "https://www.macrotrends.net",
            "https://www.gurufocus.com"
        ]
    
    def _generate_with_tools(self, prompt: str, system_instruction: str = "") -> str:
        """Generate response using Gemini with tools"""
        try:
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)],
                ),
            ]
            
            tools = [
                types.Tool(url_context=types.UrlContext()),
                types.Tool(code_execution=types.ToolCodeExecution),
                types.Tool(googleSearch=types.GoogleSearch()),
            ]
            
            generate_content_config = types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=-1),
                tools=tools,
                system_instruction=[
                    types.Part.from_text(text=system_instruction or self._get_financial_system_instruction())
                ],
            )
            
            response_text = ""
            for chunk in self.client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=generate_content_config,
            ):
                if (
                    chunk.candidates is None
                    or chunk.candidates[0].content is None
                    or chunk.candidates[0].content.parts is None
                ):
                    continue
                if chunk.candidates[0].content.parts[0].text:
                    response_text += chunk.candidates[0].content.parts[0].text
                if chunk.candidates[0].content.parts[0].executable_code:
                    response_text += str(chunk.candidates[0].content.parts[0].executable_code)
                if chunk.candidates[0].content.parts[0].code_execution_result:
                    response_text += str(chunk.candidates[0].content.parts[0].code_execution_result)
            
            return response_text
            
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            return f"Error generating response: {str(e)}"
    
    def _get_financial_system_instruction(self) -> str:
        """Get system instruction for financial analysis"""
        return """
        You are a financial analysis expert with access to real-time web data. Your capabilities include:
        
        1. Financial News Analysis: Extract and analyze financial news, earnings reports, and market updates
        2. Company Research: Gather comprehensive company information, financial statements, and metrics
        3. Market Data Collection: Retrieve real-time stock prices, market trends, and economic indicators
        4. Sentiment Analysis: Analyze market sentiment from news articles and social media
        5. Financial Calculations: Perform financial ratio analysis, growth calculations, and valuations
        
        When analyzing financial data:
        - Always verify information from multiple sources
        - Focus on recent, relevant data (last 30 days preferred)
        - Provide specific numbers, percentages, and dates
        - Include context and implications of the data
        - Be objective and cite sources when possible
        
        For web searches, prioritize:
        - Official company websites and SEC filings
        - Reputable financial news sources
        - Real-time market data platforms
        - Financial analysis websites
        """
    
    def search_financial_news(self, query: str, max_results: int = 10) -> List[Dict[str, str]]:
        """
        Search for financial news articles
        
        Args:
            query: Search query (e.g., "Apple earnings Q4 2024")
            max_results: Maximum number of results to return
            
        Returns:
            List of news articles with metadata
        """
        try:
            search_prompt = f"""
            Search for recent financial news about: {query}
            
            Please find and summarize the top {max_results} most relevant and recent news articles.
            For each article, provide:
            1. Headline
            2. Summary (2-3 sentences)
            3. Source/URL
            4. Publication date
            5. Key financial metrics mentioned (if any)
            
            Focus on articles from the last 30 days and prioritize:
            - Earnings reports
            - Financial results
            - Market analysis
            - Company announcements
            """
            
            response = self._generate_with_tools(search_prompt)
            
            # Parse response to extract structured data
            articles = self._parse_news_response(response)
            
            return articles
            
        except Exception as e:
            logger.error(f"News search error: {e}")
            return []
    
    def get_company_financial_data(self, company_name: str, symbol: str = None) -> Dict[str, any]:
        """
        Get comprehensive financial data for a company
        
        Args:
            company_name: Company name (e.g., "Apple Inc.")
            symbol: Stock symbol (e.g., "AAPL")
            
        Returns:
            Dictionary with comprehensive financial data
        """
        try:
            search_query = f"{company_name} financial data earnings revenue profit"
            if symbol:
                search_query += f" {symbol}"
            
            prompt = f"""
            Gather comprehensive financial data for {company_name} ({symbol if symbol else 'N/A'}).
            
            Please find and extract:
            
            1. Recent Earnings Reports (last 4 quarters):
               - Revenue, Net Income, EPS
               - Growth rates (YoY, QoQ)
               - Guidance and outlook
            
            2. Key Financial Metrics:
               - Market Cap, P/E Ratio, P/B Ratio
               - Debt-to-Equity, Current Ratio
               - ROE, ROA, Profit Margins
            
            3. Stock Performance:
               - Current price and recent trends
               - 52-week high/low
               - Volume and volatility
            
            4. Business Segments:
               - Revenue by segment
               - Geographic revenue breakdown
               - Key products/services
            
            5. Recent News and Events:
               - Major announcements
               - Analyst ratings
               - Market sentiment
            
            Provide specific numbers, dates, and sources for all data.
            """
            
            response = self._generate_with_tools(prompt)
            
            # Parse and structure the response
            financial_data = self._parse_financial_response(response, company_name, symbol)
            
            return financial_data
            
        except Exception as e:
            logger.error(f"Financial data collection error: {e}")
            return {}
    
    def analyze_market_sentiment(self, topic: str, timeframe: str = "7 days") -> Dict[str, any]:
        """
        Analyze market sentiment for a specific topic
        
        Args:
            topic: Topic to analyze (e.g., "AI stocks", "Federal Reserve", "Tesla")
            timeframe: Timeframe for analysis (e.g., "7 days", "1 month")
            
        Returns:
            Dictionary with sentiment analysis results
        """
        try:
            prompt = f"""
            Analyze market sentiment for: {topic}
            Timeframe: {timeframe}
            
            Please search for and analyze:
            
            1. News Sentiment:
               - Recent news articles about {topic}
               - Sentiment tone (positive/negative/neutral)
               - Key themes and concerns
            
            2. Social Media Sentiment:
               - Twitter/X discussions
               - Reddit r/investing and r/stocks
               - Financial forums
            
            3. Analyst Opinions:
               - Recent analyst reports
               - Rating changes
               - Price target updates
            
            4. Market Indicators:
               - Related stock performance
               - Sector performance
               - Volatility indicators
            
            5. Summary:
               - Overall sentiment score (-100 to +100)
               - Key drivers of sentiment
               - Potential impact on markets
            
            Provide specific examples and sources for your analysis.
            """
            
            response = self._generate_with_tools(prompt)
            
            # Parse sentiment analysis
            sentiment_data = self._parse_sentiment_response(response, topic)
            
            return sentiment_data
            
        except Exception as e:
            logger.error(f"Sentiment analysis error: {e}")
            return {}
    
    def get_economic_indicators(self, country: str = "US") -> Dict[str, any]:
        """
        Get current economic indicators
        
        Args:
            country: Country to analyze (default: US)
            
        Returns:
            Dictionary with economic indicators
        """
        try:
            prompt = f"""
            Find current economic indicators for {country}:
            
            1. Key Economic Data:
               - GDP growth rate
               - Inflation rate (CPI)
               - Unemployment rate
               - Interest rates (Federal Funds Rate)
               - Consumer confidence index
            
            2. Market Indicators:
               - Stock market indices (S&P 500, Dow Jones, NASDAQ)
               - Bond yields (10-year Treasury)
               - Currency strength (USD index)
               - Commodity prices (Gold, Oil)
            
            3. Recent Economic Events:
               - Federal Reserve announcements
               - Economic policy changes
               - Trade data
               - Employment reports
            
            4. Outlook and Forecasts:
               - Economic growth projections
               - Inflation expectations
               - Interest rate outlook
            
            Provide current values, recent changes, and dates for all indicators.
            """
            
            response = self._generate_with_tools(prompt)
            
            # Parse economic data
            economic_data = self._parse_economic_response(response, country)
            
            return economic_data
            
        except Exception as e:
            logger.error(f"Economic indicators error: {e}")
            return {}
    
    def _parse_news_response(self, response: str) -> List[Dict[str, str]]:
        """Parse news response into structured format"""
        articles = []
        try:
            # Simple parsing - in production, use more sophisticated NLP
            lines = response.split('\n')
            current_article = {}
            
            for line in lines:
                line = line.strip()
                if line.startswith('Headline:') or line.startswith('Title:'):
                    if current_article:
                        articles.append(current_article)
                    current_article = {'headline': line.split(':', 1)[1].strip()}
                elif line.startswith('Summary:'):
                    current_article['summary'] = line.split(':', 1)[1].strip()
                elif line.startswith('Source:') or line.startswith('URL:'):
                    current_article['source'] = line.split(':', 1)[1].strip()
                elif line.startswith('Date:'):
                    current_article['date'] = line.split(':', 1)[1].strip()
            
            if current_article:
                articles.append(current_article)
                
        except Exception as e:
            logger.error(f"News parsing error: {e}")
        
        return articles
    
    def _parse_financial_response(self, response: str, company_name: str, symbol: str) -> Dict[str, any]:
        """Parse financial response into structured format"""
        try:
            return {
                'company_name': company_name,
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'raw_response': response,
                'parsed_data': self._extract_financial_metrics(response)
            }
        except Exception as e:
            logger.error(f"Financial parsing error: {e}")
            return {'company_name': company_name, 'symbol': symbol, 'error': str(e)}
    
    def _parse_sentiment_response(self, response: str, topic: str) -> Dict[str, any]:
        """Parse sentiment response into structured format"""
        try:
            return {
                'topic': topic,
                'timestamp': datetime.now().isoformat(),
                'raw_response': response,
                'sentiment_score': self._extract_sentiment_score(response),
                'key_themes': self._extract_key_themes(response)
            }
        except Exception as e:
            logger.error(f"Sentiment parsing error: {e}")
            return {'topic': topic, 'error': str(e)}
    
    def _parse_economic_response(self, response: str, country: str) -> Dict[str, any]:
        """Parse economic response into structured format"""
        try:
            return {
                'country': country,
                'timestamp': datetime.now().isoformat(),
                'raw_response': response,
                'indicators': self._extract_economic_indicators(response)
            }
        except Exception as e:
            logger.error(f"Economic parsing error: {e}")
            return {'country': country, 'error': str(e)}
    
    def _extract_financial_metrics(self, text: str) -> Dict[str, str]:
        """Extract financial metrics from text"""
        metrics = {}
        # Simple regex patterns for common financial metrics
        import re
        
        patterns = {
            'revenue': r'revenue[:\s]*\$?([0-9,\.]+[BMK]?)',
            'net_income': r'net income[:\s]*\$?([0-9,\.]+[BMK]?)',
            'eps': r'EPS[:\s]*\$?([0-9,\.]+)',
            'pe_ratio': r'P/E[:\s]*([0-9,\.]+)',
            'market_cap': r'market cap[:\s]*\$?([0-9,\.]+[BMK]?)'
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metrics[key] = match.group(1)
        
        return metrics
    
    def _extract_sentiment_score(self, text: str) -> float:
        """Extract sentiment score from text"""
        try:
            # Look for sentiment score patterns
            import re
            score_match = re.search(r'sentiment score[:\s]*([+-]?[0-9]+)', text, re.IGNORECASE)
            if score_match:
                return float(score_match.group(1))
            
            # Simple keyword-based scoring
            positive_words = ['positive', 'bullish', 'growth', 'strong', 'excellent']
            negative_words = ['negative', 'bearish', 'decline', 'weak', 'poor']
            
            text_lower = text.lower()
            positive_count = sum(1 for word in positive_words if word in text_lower)
            negative_count = sum(1 for word in negative_words if word in text_lower)
            
            if positive_count > negative_count:
                return 50.0
            elif negative_count > positive_count:
                return -50.0
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"Sentiment score extraction error: {e}")
            return 0.0
    
    def _extract_key_themes(self, text: str) -> List[str]:
        """Extract key themes from text"""
        themes = []
        # Simple keyword extraction
        keywords = ['earnings', 'revenue', 'growth', 'profit', 'market', 'stock', 'investment']
        
        for keyword in keywords:
            if keyword in text.lower():
                themes.append(keyword)
        
        return themes
    
    def _extract_economic_indicators(self, text: str) -> Dict[str, str]:
        """Extract economic indicators from text"""
        indicators = {}
        # Simple pattern matching for economic data
        import re
        
        patterns = {
            'gdp_growth': r'GDP growth[:\s]*([0-9,\.]+%)',
            'inflation': r'inflation[:\s]*([0-9,\.]+%)',
            'unemployment': r'unemployment[:\s]*([0-9,\.]+%)',
            'interest_rate': r'interest rate[:\s]*([0-9,\.]+%)'
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                indicators[key] = match.group(1)
        
        return indicators

# Example usage
if __name__ == "__main__":
    # Initialize the agent
    api_key = os.getenv("GEMINI_API_KEY", "")  # Replace with your API key
    agent = FinancialGeminiAgent(api_key)
    
    # Test news search
    print("Searching for Apple financial news...")
    news = agent.search_financial_news("Apple earnings Q4 2024", max_results=5)
    for article in news:
        print(f"Headline: {article.get('headline', 'N/A')}")
        print(f"Summary: {article.get('summary', 'N/A')}")
        print("---")
    
    # Test company data
    print("\nGetting Apple financial data...")
    company_data = agent.get_company_financial_data("Apple Inc.", "AAPL")
    print(f"Company: {company_data.get('company_name', 'N/A')}")
    print(f"Symbol: {company_data.get('symbol', 'N/A')}")
    
    # Test sentiment analysis
    print("\nAnalyzing AI stocks sentiment...")
    sentiment = agent.analyze_market_sentiment("AI stocks", "7 days")
    print(f"Topic: {sentiment.get('topic', 'N/A')}")
    print(f"Sentiment Score: {sentiment.get('sentiment_score', 'N/A')}")

