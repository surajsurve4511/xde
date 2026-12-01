"""
Market Data Module - Integration with Alpha Vantage API
Provides real-time market data, stock information, and financial metrics
"""

import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketDataProvider:
    """
    Market data provider using Alpha Vantage API
    """
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"
        self.rate_limit_delay = 12  # Alpha Vantage free tier: 5 calls per minute
        
    def _make_request(self, params: Dict[str, str]) -> Dict:
        """Make API request with error handling"""
        try:
            params['apikey'] = self.api_key
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API errors
            if 'Error Message' in data:
                raise ValueError(f"API Error: {data['Error Message']}")
            if 'Note' in data:
                logger.warning(f"API Note: {data['Note']}")
                time.sleep(self.rate_limit_delay)
                return self._make_request(params)
            
            return data
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {e}")
            return {}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {}
    
    def get_stock_quote(self, symbol: str) -> Dict[str, any]:
        """
        Get real-time stock quote
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL', 'MSFT')
            
        Returns:
            Dictionary with stock quote data
        """
        params = {
            'function': 'GLOBAL_QUOTE',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if 'Global Quote' in data:
            quote = data['Global Quote']
            return {
                'symbol': symbol,
                'price': float(quote.get('05. price', 0)),
                'change': float(quote.get('09. change', 0)),
                'change_percent': quote.get('10. change percent', '0%'),
                'volume': int(quote.get('06. volume', 0)),
                'high': float(quote.get('03. high', 0)),
                'low': float(quote.get('04. low', 0)),
                'open': float(quote.get('02. open', 0)),
                'previous_close': float(quote.get('08. previous close', 0)),
                'timestamp': datetime.now().isoformat()
            }
        else:
            logger.error(f"No quote data found for {symbol}")
            return {}
    
    def get_company_overview(self, symbol: str) -> Dict[str, any]:
        """
        Get company overview and fundamentals
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company information
        """
        params = {
            'function': 'OVERVIEW',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if data and 'Symbol' in data:
            return {
                'symbol': data.get('Symbol', ''),
                'name': data.get('Name', ''),
                'description': data.get('Description', ''),
                'sector': data.get('Sector', ''),
                'industry': data.get('Industry', ''),
                'market_cap': data.get('MarketCapitalization', ''),
                'pe_ratio': data.get('PERatio', ''),
                'peg_ratio': data.get('PEGRatio', ''),
                'dividend_yield': data.get('DividendYield', ''),
                'eps': data.get('EPS', ''),
                'revenue_ttm': data.get('RevenueTTM', ''),
                'profit_margin': data.get('ProfitMargin', ''),
                'return_on_equity': data.get('ReturnOnEquityTTM', ''),
                '52_week_high': data.get('52WeekHigh', ''),
                '52_week_low': data.get('52WeekLow', ''),
                'beta': data.get('Beta', ''),
                'analyst_target_price': data.get('AnalystTargetPrice', '')
            }
        else:
            logger.error(f"No overview data found for {symbol}")
            return {}
    
    def get_income_statement(self, symbol: str) -> Dict[str, any]:
        """
        Get annual income statement
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with income statement data
        """
        params = {
            'function': 'INCOME_STATEMENT',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if 'annualReports' in data and data['annualReports']:
            latest_report = data['annualReports'][0]
            return {
                'symbol': symbol,
                'fiscal_date': latest_report.get('fiscalDateEnding', ''),
                'total_revenue': latest_report.get('totalRevenue', ''),
                'cost_of_revenue': latest_report.get('costOfRevenue', ''),
                'gross_profit': latest_report.get('grossProfit', ''),
                'operating_income': latest_report.get('operatingIncome', ''),
                'net_income': latest_report.get('netIncome', ''),
                'ebitda': latest_report.get('ebitda', ''),
                'eps': latest_report.get('reportedEPS', ''),
                'revenue_growth': self._calculate_growth_rate(data['annualReports'], 'totalRevenue')
            }
        else:
            logger.error(f"No income statement data found for {symbol}")
            return {}
    
    def get_balance_sheet(self, symbol: str) -> Dict[str, any]:
        """
        Get annual balance sheet
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with balance sheet data
        """
        params = {
            'function': 'BALANCE_SHEET',
            'symbol': symbol
        }
        
        data = self._make_request(params)
        
        if 'annualReports' in data and data['annualReports']:
            latest_report = data['annualReports'][0]
            return {
                'symbol': symbol,
                'fiscal_date': latest_report.get('fiscalDateEnding', ''),
                'total_assets': latest_report.get('totalAssets', ''),
                'total_liabilities': latest_report.get('totalLiabilities', ''),
                'total_equity': latest_report.get('totalShareholderEquity', ''),
                'cash_and_equivalents': latest_report.get('cashAndCashEquivalentsAtCarryingValue', ''),
                'total_debt': latest_report.get('totalDebt', ''),
                'current_assets': latest_report.get('totalCurrentAssets', ''),
                'current_liabilities': latest_report.get('totalCurrentLiabilities', ''),
                'working_capital': self._calculate_working_capital(latest_report)
            }
        else:
            logger.error(f"No balance sheet data found for {symbol}")
            return {}
    
    def get_time_series_daily(self, symbol: str, outputsize: str = "compact") -> pd.DataFrame:
        """
        Get daily time series data
        
        Args:
            symbol: Stock symbol
            outputsize: 'compact' (100 days) or 'full' (20+ years)
            
        Returns:
            DataFrame with daily price data
        """
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': outputsize
        }
        
        data = self._make_request(params)
        
        if 'Time Series (Daily)' in data:
            time_series = data['Time Series (Daily)']
            df = pd.DataFrame.from_dict(time_series, orient='index')
            df.index = pd.to_datetime(df.index)
            df.columns = ['open', 'high', 'low', 'close', 'volume']
            df = df.astype(float)
            df = df.sort_index()
            
            # Calculate additional metrics
            df['daily_return'] = df['close'].pct_change()
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()
            df['volatility'] = df['daily_return'].rolling(window=20).std()
            
            return df
        else:
            logger.error(f"No time series data found for {symbol}")
            return pd.DataFrame()
    
    def get_news_sentiment(self, symbol: str, limit: int = 50) -> List[Dict[str, any]]:
        """
        Get news sentiment for a stock
        
        Args:
            symbol: Stock symbol
            limit: Number of news articles to retrieve
            
        Returns:
            List of news articles with sentiment
        """
        params = {
            'function': 'NEWS_SENTIMENT',
            'tickers': symbol,
            'limit': limit
        }
        
        data = self._make_request(params)
        
        if 'feed' in data:
            articles = []
            for article in data['feed']:
                articles.append({
                    'title': article.get('title', ''),
                    'summary': article.get('summary', ''),
                    'url': article.get('url', ''),
                    'time_published': article.get('time_published', ''),
                    'overall_sentiment_score': article.get('overall_sentiment_score', 0),
                    'overall_sentiment_label': article.get('overall_sentiment_label', 'neutral'),
                    'ticker_sentiment': article.get('ticker_sentiment', [])
                })
            return articles
        else:
            logger.error(f"No news data found for {symbol}")
            return []
    
    def get_top_gainers_losers(self) -> Dict[str, List[Dict]]:
        """
        Get top gainers and losers
        
        Returns:
            Dictionary with top gainers and losers
        """
        params = {
            'function': 'TOP_GAINERS_LOSERS'
        }
        
        data = self._make_request(params)
        
        if data:
            return {
                'top_gainers': data.get('top_gainers', []),
                'top_losers': data.get('top_losers', []),
                'most_actively_traded': data.get('most_actively_traded', [])
            }
        else:
            logger.error("No market data found")
            return {'top_gainers': [], 'top_losers': [], 'most_actively_traded': []}
    
    def _calculate_growth_rate(self, reports: List[Dict], metric: str) -> float:
        """Calculate year-over-year growth rate"""
        try:
            if len(reports) >= 2:
                current = float(reports[0].get(metric, 0))
                previous = float(reports[1].get(metric, 0))
                if previous != 0:
                    return ((current - previous) / previous) * 100
            return 0.0
        except (ValueError, TypeError):
            return 0.0
    
    def _calculate_working_capital(self, balance_sheet: Dict) -> str:
        """Calculate working capital"""
        try:
            current_assets = float(balance_sheet.get('totalCurrentAssets', 0))
            current_liabilities = float(balance_sheet.get('totalCurrentLiabilities', 0))
            working_capital = current_assets - current_liabilities
            return str(working_capital)
        except (ValueError, TypeError):
            return "0"
    
    def get_comprehensive_analysis(self, symbol: str) -> Dict[str, any]:
        """
        Get comprehensive analysis combining multiple data sources
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with comprehensive analysis
        """
        logger.info(f"Getting comprehensive analysis for {symbol}")
        
        # Get all data
        quote = self.get_stock_quote(symbol)
        overview = self.get_company_overview(symbol)
        income = self.get_income_statement(symbol)
        balance = self.get_balance_sheet(symbol)
        news = self.get_news_sentiment(symbol, limit=10)
        
        # Calculate key metrics
        analysis = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'quote': quote,
            'overview': overview,
            'income_statement': income,
            'balance_sheet': balance,
            'recent_news': news,
            'key_metrics': self._calculate_key_metrics(quote, overview, income, balance)
        }
        
        return analysis
    
    def _calculate_key_metrics(self, quote: Dict, overview: Dict, income: Dict, balance: Dict) -> Dict[str, any]:
        """Calculate key financial metrics"""
        metrics = {}
        
        try:
            # Price metrics
            if quote.get('price'):
                metrics['current_price'] = quote['price']
                metrics['price_change'] = quote.get('change', 0)
                metrics['price_change_percent'] = quote.get('change_percent', '0%')
            
            # Valuation metrics
            if overview.get('pe_ratio'):
                metrics['pe_ratio'] = overview['pe_ratio']
            if overview.get('market_cap'):
                metrics['market_cap'] = overview['market_cap']
            
            # Growth metrics
            if income.get('revenue_growth'):
                metrics['revenue_growth'] = income['revenue_growth']
            
            # Profitability metrics
            if income.get('net_income'):
                metrics['net_income'] = income['net_income']
            if overview.get('profit_margin'):
                metrics['profit_margin'] = overview['profit_margin']
            
            # Financial health
            if balance.get('total_debt') and balance.get('total_equity'):
                try:
                    debt_equity = float(balance['total_debt']) / float(balance['total_equity'])
                    metrics['debt_to_equity'] = round(debt_equity, 2)
                except (ValueError, ZeroDivisionError):
                    pass
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
        
        return metrics

# Example usage
if __name__ == "__main__":
    # Initialize with API key
    api_key = "SGYV1G91FB0O7ONK"  # Replace with your API key
    market_data = MarketDataProvider(api_key)
    
    # Test with Apple stock
    symbol = "AAPL"
    
    # Get stock quote
    quote = market_data.get_stock_quote(symbol)
    print(f"Stock Quote for {symbol}:", quote)
    
    # Get comprehensive analysis
    analysis = market_data.get_comprehensive_analysis(symbol)
    print(f"Comprehensive Analysis for {symbol}:")
    print(f"Current Price: ${analysis['quote'].get('price', 'N/A')}")
    print(f"Market Cap: {analysis['overview'].get('market_cap', 'N/A')}")
    print(f"P/E Ratio: {analysis['overview'].get('pe_ratio', 'N/A')}")
    print(f"Revenue Growth: {analysis['income_statement'].get('revenue_growth', 'N/A')}%")

