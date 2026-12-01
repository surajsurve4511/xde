"""
Vector Database Module - Using ChromaDB for financial document storage and retrieval
Provides semantic search capabilities for financial documents and news
"""

import chromadb
from chromadb.config import Settings
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from datetime import datetime
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialVectorDB:
    """
    Vector database for financial documents using ChromaDB
    """
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize ChromaDB client
        
        Args:
            persist_directory: Directory to persist the database
        """
        self.persist_directory = persist_directory
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize collections
        self._initialize_collections()
        
        logger.info(f"Vector database initialized at {persist_directory}")
    
    def _initialize_collections(self):
        """Initialize database collections"""
        try:
            # News articles collection
            self.news_collection = self.client.get_or_create_collection(
                name="financial_news",
                metadata={"description": "Financial news articles and analysis"}
            )
            
            # Company reports collection
            self.reports_collection = self.client.get_or_create_collection(
                name="company_reports",
                metadata={"description": "Company financial reports and earnings"}
            )
            
            # Market data collection
            self.market_collection = self.client.get_or_create_collection(
                name="market_data",
                metadata={"description": "Market data and analysis"}
            )
            
            # Financial knowledge base
            self.knowledge_collection = self.client.get_or_create_collection(
                name="financial_knowledge",
                metadata={"description": "General financial knowledge and concepts"}
            )
            
            logger.info("All collections initialized successfully")
            
        except Exception as e:
            logger.error(f"Collection initialization error: {e}")
            raise
    
    def add_news_articles(self, articles: List[Dict[str, str]]) -> bool:
        """
        Add news articles to the vector database
        
        Args:
            articles: List of news articles with metadata
            
        Returns:
            Boolean indicating success
        """
        try:
            if not articles:
                return False
            
            # Prepare data for ChromaDB
            ids = []
            documents = []
            metadatas = []
            
            for i, article in enumerate(articles):
                # Generate unique ID
                article_id = f"news_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i}"
                ids.append(article_id)
                
                # Combine title and content for document
                document_text = f"{article.get('title', '')}\n{article.get('content', '')}\n{article.get('summary', '')}"
                documents.append(document_text)
                
                # Prepare metadata
                metadata = {
                    'title': article.get('title', ''),
                    'source': article.get('source', ''),
                    'url': article.get('url', ''),
                    'published_date': article.get('published_date', ''),
                    'sentiment': article.get('sentiment', 'neutral'),
                    'category': article.get('category', 'general'),
                    'timestamp': datetime.now().isoformat()
                }
                metadatas.append(metadata)
            
            # Add to collection
            self.news_collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(articles)} news articles to database")
            return True
            
        except Exception as e:
            logger.error(f"Error adding news articles: {e}")
            return False
    
    def add_company_report(self, company_name: str, symbol: str, report_data: Dict[str, any]) -> bool:
        """
        Add company financial report to the database
        
        Args:
            company_name: Company name
            symbol: Stock symbol
            report_data: Financial report data
            
        Returns:
            Boolean indicating success
        """
        try:
            # Generate unique ID
            report_id = f"report_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Prepare document text
            document_text = f"""
            Company: {company_name} ({symbol})
            
            Financial Overview:
            Revenue: {report_data.get('revenue', 'N/A')}
            Net Income: {report_data.get('net_income', 'N/A')}
            EPS: {report_data.get('eps', 'N/A')}
            Market Cap: {report_data.get('market_cap', 'N/A')}
            P/E Ratio: {report_data.get('pe_ratio', 'N/A')}
            
            Analysis: {report_data.get('analysis', '')}
            """
            
            # Prepare metadata
            metadata = {
                'company_name': company_name,
                'symbol': symbol,
                'report_type': report_data.get('report_type', 'quarterly'),
                'fiscal_period': report_data.get('fiscal_period', ''),
                'revenue': report_data.get('revenue', ''),
                'net_income': report_data.get('net_income', ''),
                'eps': report_data.get('eps', ''),
                'market_cap': report_data.get('market_cap', ''),
                'pe_ratio': report_data.get('pe_ratio', ''),
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to collection
            self.reports_collection.add(
                ids=[report_id],
                documents=[document_text],
                metadatas=[metadata]
            )
            
            logger.info(f"Added report for {company_name} ({symbol}) to database")
            return True
            
        except Exception as e:
            logger.error(f"Error adding company report: {e}")
            return False
    
    def add_market_analysis(self, analysis_data: Dict[str, any]) -> bool:
        """
        Add market analysis to the database
        
        Args:
            analysis_data: Market analysis data
            
        Returns:
            Boolean indicating success
        """
        try:
            # Generate unique ID
            analysis_id = f"market_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Prepare document text
            document_text = f"""
            Market Analysis: {analysis_data.get('title', 'Market Update')}
            
            Summary: {analysis_data.get('summary', '')}
            
            Key Points:
            {analysis_data.get('key_points', '')}
            
            Market Indicators:
            {analysis_data.get('indicators', '')}
            
            Outlook: {analysis_data.get('outlook', '')}
            """
            
            # Prepare metadata
            metadata = {
                'title': analysis_data.get('title', ''),
                'analysis_type': analysis_data.get('type', 'general'),
                'market_sector': analysis_data.get('sector', ''),
                'sentiment': analysis_data.get('sentiment', 'neutral'),
                'confidence': analysis_data.get('confidence', 0.5),
                'timestamp': datetime.now().isoformat()
            }
            
            # Add to collection
            self.market_collection.add(
                ids=[analysis_id],
                documents=[document_text],
                metadatas=[metadata]
            )
            
            logger.info(f"Added market analysis to database")
            return True
            
        except Exception as e:
            logger.error(f"Error adding market analysis: {e}")
            return False
    
    def search_news(self, query: str, n_results: int = 10, filters: Dict = None) -> List[Dict[str, any]]:
        """
        Search news articles using semantic similarity
        
        Args:
            query: Search query
            n_results: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of relevant news articles
        """
        try:
            # Perform semantic search
            results = self.news_collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filters
            )
            
            # Format results
            articles = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    article = {
                        'content': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'] and results['distances'][0] else 0,
                        'id': results['ids'][0][i] if results['ids'] and results['ids'][0] else ''
                    }
                    articles.append(article)
            
            logger.info(f"Found {len(articles)} relevant news articles")
            return articles
            
        except Exception as e:
            logger.error(f"News search error: {e}")
            return []
    
    def search_company_reports(self, company_query: str, n_results: int = 5) -> List[Dict[str, any]]:
        """
        Search company reports using semantic similarity
        
        Args:
            company_query: Company name or symbol to search for
            n_results: Number of results to return
            
        Returns:
            List of relevant company reports
        """
        try:
            # Perform semantic search
            results = self.reports_collection.query(
                query_texts=[company_query],
                n_results=n_results
            )
            
            # Format results
            reports = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    report = {
                        'content': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'] and results['distances'][0] else 0,
                        'id': results['ids'][0][i] if results['ids'] and results['ids'][0] else ''
                    }
                    reports.append(report)
            
            logger.info(f"Found {len(reports)} relevant company reports")
            return reports
            
        except Exception as e:
            logger.error(f"Company reports search error: {e}")
            return []
    
    def search_market_data(self, query: str, n_results: int = 5) -> List[Dict[str, any]]:
        """
        Search market data and analysis
        
        Args:
            query: Search query
            n_results: Number of results to return
            
        Returns:
            List of relevant market data
        """
        try:
            # Perform semantic search
            results = self.market_collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            # Format results
            market_data = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    data = {
                        'content': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else {},
                        'distance': results['distances'][0][i] if results['distances'] and results['distances'][0] else 0,
                        'id': results['ids'][0][i] if results['ids'] and results['ids'][0] else ''
                    }
                    market_data.append(data)
            
            logger.info(f"Found {len(market_data)} relevant market data entries")
            return market_data
            
        except Exception as e:
            logger.error(f"Market data search error: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, int]:
        """
        Get statistics about database collections
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            stats = {}
            
            # Get counts for each collection
            stats['news_articles'] = self.news_collection.count()
            stats['company_reports'] = self.reports_collection.count()
            stats['market_analyses'] = self.market_collection.count()
            stats['knowledge_entries'] = self.knowledge_collection.count()
            
            stats['total_documents'] = sum(stats.values())
            
            logger.info(f"Database statistics: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {}
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection from the database
        
        Args:
            collection_name: Name of collection to delete
            
        Returns:
            Boolean indicating success
        """
        try:
            self.client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection: {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting collection {collection_name}: {e}")
            return False
    
    def reset_database(self) -> bool:
        """
        Reset the entire database
        
        Returns:
            Boolean indicating success
        """
        try:
            self.client.reset()
            self._initialize_collections()
            logger.info("Database reset successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            return False
    
    def export_data(self, collection_name: str, output_file: str) -> bool:
        """
        Export collection data to JSON file
        
        Args:
            collection_name: Name of collection to export
            output_file: Output file path
            
        Returns:
            Boolean indicating success
        """
        try:
            # Get collection
            collection = self.client.get_collection(name=collection_name)
            
            # Get all data
            results = collection.get()
            
            # Prepare export data
            export_data = {
                'collection_name': collection_name,
                'export_timestamp': datetime.now().isoformat(),
                'total_documents': len(results['ids']),
                'documents': []
            }
            
            # Format documents
            for i, doc_id in enumerate(results['ids']):
                document = {
                    'id': doc_id,
                    'content': results['documents'][i] if results['documents'] else '',
                    'metadata': results['metadatas'][i] if results['metadatas'] else {}
                }
                export_data['documents'].append(document)
            
            # Write to file
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Exported {len(results['ids'])} documents to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting data: {e}")
            return False

# Example usage
if __name__ == "__main__":
    # Initialize vector database
    vector_db = FinancialVectorDB()
    
    # Add sample news articles
    sample_articles = [
        {
            'title': 'Apple Reports Strong Q4 Earnings',
            'content': 'Apple Inc. reported strong fourth quarter earnings with revenue growth of 8% year-over-year.',
            'summary': 'Apple shows strong performance in Q4',
            'source': 'Reuters',
            'url': 'https://reuters.com/apple-earnings',
            'published_date': '2024-01-15',
            'sentiment': 'positive',
            'category': 'earnings'
        },
        {
            'title': 'Tesla Stock Drops on Delivery Concerns',
            'content': 'Tesla shares fell 5% after the company reported lower than expected delivery numbers.',
            'summary': 'Tesla faces delivery challenges',
            'source': 'Bloomberg',
            'url': 'https://bloomberg.com/tesla-deliveries',
            'published_date': '2024-01-16',
            'sentiment': 'negative',
            'category': 'stock_movement'
        }
    ]
    
    # Add articles to database
    success = vector_db.add_news_articles(sample_articles)
    print(f"Added articles: {success}")
    
    # Search for Apple-related news
    apple_news = vector_db.search_news("Apple earnings performance", n_results=5)
    print(f"Found {len(apple_news)} Apple-related articles")
    
    # Add sample company report
    apple_report = {
        'report_type': 'quarterly',
        'fiscal_period': 'Q4 2024',
        'revenue': '$94.8B',
        'net_income': '$23.6B',
        'eps': '$1.52',
        'market_cap': '$3.2T',
        'pe_ratio': '28.5',
        'analysis': 'Strong performance across all product categories'
    }
    
    success = vector_db.add_company_report("Apple Inc.", "AAPL", apple_report)
    print(f"Added Apple report: {success}")
    
    # Search for Apple reports
    apple_reports = vector_db.search_company_reports("Apple financial performance", n_results=3)
    print(f"Found {len(apple_reports)} Apple reports")
    
    # Get database statistics
    stats = vector_db.get_collection_stats()
    print(f"Database statistics: {stats}")
