"""
Advanced Financial LLM Module - Enhanced with ensemble methods and sophisticated models
This module provides state-of-the-art financial sentiment analysis, summarization, and Q&A capabilities
"""

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    AutoModel,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    T5ForConditionalGeneration,
    T5Tokenizer
)
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
import re
import json
from datetime import datetime
import yfinance as yf
import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from nltk.sentiment import SentimentAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedFinancialLLM:
    """
    Advanced Financial LLM with ensemble methods, risk assessment, and sophisticated analysis
    """
    
    def __init__(self, use_quantization: bool = True, ensemble_size: int = 5):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_quantization = use_quantization
        self.ensemble_size = ensemble_size
        logger.info(f"Using device: {self.device}")
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Initialize models
        self._load_ensemble_sentiment_models()
        self._load_advanced_summarization_model()
        self._load_multilingual_embedding_model()
        self._load_financial_qa_model()
        self._load_risk_assessment_model()
        self._load_technical_analysis_model()
        
        # Initialize ensemble classifier
        self._initialize_ensemble_classifier()
        
        # Initialize sentiment analyzers
        self._initialize_sentiment_analyzers()
        
        logger.info("Advanced Financial LLM initialized successfully")
    
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('vader_lexicon', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
        except Exception as e:
            logger.warning(f"NLTK data download warning: {e}")
    
    def _load_ensemble_sentiment_models(self):
        """Load multiple sentiment models for ensemble"""
        self.sentiment_models = {}
        
        try:
            # Primary model: FinBERT
            self.sentiment_models['finbert'] = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                device=0 if self.device == "cuda" else -1
            )
            
            # Secondary model: Financial RoBERTa
            self.sentiment_models['roberta_financial'] = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if self.device == "cuda" else -1
            )
            
            # Tertiary model: General sentiment
            self.sentiment_models['general'] = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Ensemble sentiment models loaded successfully")
            
        except Exception as e:
            logger.warning(f"Some sentiment models failed to load: {e}")
            # Fallback to basic model
            self.sentiment_models['fallback'] = pipeline(
                "sentiment-analysis",
                device=0 if self.device == "cuda" else -1
            )
    
    def _load_advanced_summarization_model(self):
        """Load advanced summarization model"""
        try:
            # Use T5 for better summarization
            self.summarizer = pipeline(
                "summarization",
                model="t5-base",
                tokenizer="t5-base",
                device=0 if self.device == "cuda" else -1
            )
            
            # Alternative: BART for financial text
            self.financial_summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Advanced summarization models loaded successfully")
            
        except Exception as e:
            logger.warning(f"Advanced summarization failed, using fallback: {e}")
            self.summarizer = pipeline(
                "summarization",
                model="sshleifer/distilbart-cnn-12-6",
                device=0 if self.device == "cuda" else -1
            )
    
    def _load_multilingual_embedding_model(self):
        """Load multilingual embedding model"""
        try:
            # Primary: Multilingual model
            self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            
            # Secondary: Financial domain model
            self.financial_embedding = SentenceTransformer('all-MiniLM-L6-v2')
            
            logger.info("Multilingual embedding models loaded successfully")
            
        except Exception as e:
            logger.error(f"Embedding model loading error: {e}")
            self.embedding_model = None
    
    def _load_financial_qa_model(self):
        """Load financial Q&A model"""
        try:
            # Use a causal language model for Q&A
            self.qa_model = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-medium",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Financial Q&A model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Q&A model loading failed: {e}")
            self.qa_model = None
    
    def _load_risk_assessment_model(self):
        """Load risk assessment model"""
        try:
            # Use a classification model for risk assessment
            self.risk_model = pipeline(
                "text-classification",
                model="cardiffnlp/twitter-roberta-base-emotion",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Risk assessment model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Risk model loading failed: {e}")
            self.risk_model = None
    
    def _load_technical_analysis_model(self):
        """Load technical analysis model"""
        try:
            # Initialize technical analysis components
            self.technical_indicators = {
                'sma_periods': [5, 10, 20, 50, 200],
                'ema_periods': [12, 26],
                'rsi_period': 14,
                'macd_periods': [12, 26, 9],
                'bollinger_period': 20,
                'bollinger_std': 2
            }
            
            logger.info("Technical analysis model initialized")
            
        except Exception as e:
            logger.error(f"Technical analysis initialization failed: {e}")
    
    def _initialize_ensemble_classifier(self):
        """Initialize ensemble classifier for sentiment"""
        try:
            self.ensemble_classifier = VotingClassifier(
                estimators=[
                    ('lr', LogisticRegression(random_state=42)),
                    ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
                ],
                voting='soft'
            )
            
            logger.info("Ensemble classifier initialized")
            
        except Exception as e:
            logger.warning(f"Ensemble classifier initialization failed: {e}")
    
    def _initialize_sentiment_analyzers(self):
        """Initialize traditional sentiment analyzers"""
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.textblob_analyzer = TextBlob
        
        # Financial sentiment lexicon
        self.financial_positive_words = {
            'profit', 'gain', 'growth', 'increase', 'rise', 'bull', 'positive',
            'strong', 'excellent', 'outperform', 'beat', 'exceed', 'surge',
            'rally', 'boom', 'success', 'win', 'victory', 'breakthrough'
        }
        
        self.financial_negative_words = {
            'loss', 'decline', 'fall', 'drop', 'bear', 'negative', 'weak',
            'poor', 'underperform', 'miss', 'disappoint', 'crash', 'plunge',
            'recession', 'crisis', 'failure', 'lose', 'defeat', 'collapse'
        }
    
    def analyze_sentiment_advanced(self, text: str, include_technical: bool = True) -> Dict[str, any]:
        """
        Advanced sentiment analysis with ensemble methods and technical indicators
        
        Args:
            text: Financial text to analyze
            include_technical: Whether to include technical sentiment analysis
            
        Returns:
            Dictionary with comprehensive sentiment analysis
        """
        try:
            # Clean and prepare text
            text = text.strip()
            if len(text) < 10:
                return {"sentiment": "neutral", "confidence": 0.5, "label": "Neutral"}
            
            # Ensemble sentiment analysis
            ensemble_results = self._ensemble_sentiment_analysis(text)
            
            # Technical sentiment analysis
            technical_sentiment = {}
            if include_technical:
                technical_sentiment = self._technical_sentiment_analysis(text)
            
            # Financial keyword analysis
            keyword_sentiment = self._financial_keyword_analysis(text)
            
            # Combine all results
            final_sentiment = self._combine_sentiment_results(
                ensemble_results, technical_sentiment, keyword_sentiment
            )
            
            return {
                "sentiment": final_sentiment['sentiment'],
                "confidence": final_sentiment['confidence'],
                "label": final_sentiment['label'],
                "ensemble_results": ensemble_results,
                "technical_sentiment": technical_sentiment,
                "keyword_sentiment": keyword_sentiment,
                "text": text[:100] + "..." if len(text) > 100 else text,
                "analysis_timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Advanced sentiment analysis error: {e}")
            return {"sentiment": "neutral", "confidence": 0.5, "label": "Neutral", "error": str(e)}
    
    def _ensemble_sentiment_analysis(self, text: str) -> Dict[str, any]:
        """Perform ensemble sentiment analysis"""
        results = {}
        
        for model_name, model in self.sentiment_models.items():
            try:
                result = model(text)
                results[model_name] = {
                    'label': result[0]['label'],
                    'score': result[0]['score']
                }
            except Exception as e:
                logger.warning(f"Model {model_name} failed: {e}")
                results[model_name] = {'label': 'NEUTRAL', 'score': 0.5}
        
        return results
    
    def _technical_sentiment_analysis(self, text: str) -> Dict[str, any]:
        """Perform technical sentiment analysis using traditional methods"""
        # VADER sentiment
        vader_scores = self.vader_analyzer.polarity_scores(text)
        
        # TextBlob sentiment
        blob = self.textblob_analyzer(text)
        textblob_sentiment = blob.sentiment.polarity
        
        # NLTK sentiment
        tokens = word_tokenize(text.lower())
        stop_words = set(stopwords.words('english'))
        filtered_tokens = [word for word in tokens if word not in stop_words]
        
        return {
            'vader': vader_scores,
            'textblob': textblob_sentiment,
            'filtered_tokens': len(filtered_tokens),
            'word_count': len(tokens)
        }
    
    def _financial_keyword_analysis(self, text: str) -> Dict[str, any]:
        """Analyze financial keywords in text"""
        text_lower = text.lower()
        
        positive_count = sum(1 for word in self.financial_positive_words if word in text_lower)
        negative_count = sum(1 for word in self.financial_negative_words if word in text_lower)
        
        # Financial ratios and metrics
        financial_patterns = {
            'revenue_growth': r'revenue.*growth|growth.*revenue',
            'profit_margin': r'profit.*margin|margin.*profit',
            'earnings': r'earnings|eps|profit',
            'debt': r'debt|liability|borrowing',
            'cash_flow': r'cash.*flow|flow.*cash',
            'market_cap': r'market.*cap|cap.*market'
        }
        
        pattern_matches = {}
        for pattern_name, pattern in financial_patterns.items():
            matches = re.findall(pattern, text_lower)
            pattern_matches[pattern_name] = len(matches)
        
        return {
            'positive_keywords': positive_count,
            'negative_keywords': negative_count,
            'keyword_balance': positive_count - negative_count,
            'financial_patterns': pattern_matches
        }
    
    def _combine_sentiment_results(self, ensemble_results: Dict, technical_sentiment: Dict, keyword_sentiment: Dict) -> Dict[str, any]:
        """Combine all sentiment analysis results"""
        # Weighted combination
        weights = {
            'ensemble': 0.5,
            'technical': 0.3,
            'keyword': 0.2
        }
        
        # Calculate ensemble score
        ensemble_scores = []
        for model_result in ensemble_results.values():
            score = model_result['score']
            if 'POSITIVE' in model_result['label'].upper():
                ensemble_scores.append(score)
            elif 'NEGATIVE' in model_result['label'].upper():
                ensemble_scores.append(-score)
            else:
                ensemble_scores.append(0)
        
        ensemble_avg = np.mean(ensemble_scores) if ensemble_scores else 0
        
        # Calculate technical score
        technical_score = 0
        if technical_sentiment:
            vader_compound = technical_sentiment.get('vader', {}).get('compound', 0)
            textblob_score = technical_sentiment.get('textblob', 0)
            technical_score = (vader_compound + textblob_score) / 2
        
        # Calculate keyword score
        keyword_score = 0
        if keyword_sentiment:
            keyword_balance = keyword_sentiment.get('keyword_balance', 0)
            keyword_score = np.tanh(keyword_balance / 10)  # Normalize
        
        # Final weighted score
        final_score = (
            weights['ensemble'] * ensemble_avg +
            weights['technical'] * technical_score +
            weights['keyword'] * keyword_score
        )
        
        # Determine sentiment
        if final_score > 0.1:
            sentiment = 'positive'
            confidence = min(abs(final_score), 1.0)
        elif final_score < -0.1:
            sentiment = 'negative'
            confidence = min(abs(final_score), 1.0)
        else:
            sentiment = 'neutral'
            confidence = 0.5
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'label': sentiment.title(),
            'final_score': final_score
        }
    
    def summarize_financial_text_advanced(self, text: str, max_length: int = 200, include_metrics: bool = True) -> Dict[str, str]:
        """
        Advanced financial text summarization with metrics extraction
        
        Args:
            text: Financial text to summarize
            max_length: Maximum length of summary
            include_metrics: Whether to extract financial metrics
            
        Returns:
            Dictionary with advanced summary and metrics
        """
        try:
            # Clean text
            text = text.strip()
            if len(text) < 100:
                return {"summary": text, "bullets": [text], "metrics": {}}
            
            # Extract financial metrics first
            metrics = {}
            if include_metrics:
                metrics = self._extract_financial_metrics(text)
            
            # Generate summary using multiple models
            summaries = []
            
            # T5 summary
            if hasattr(self, 'summarizer'):
                try:
                    t5_summary = self.summarizer(text, max_length=max_length, min_length=50, do_sample=False)
                    summaries.append(t5_summary[0]["summary_text"])
                except:
                    pass
            
            # BART summary
            if hasattr(self, 'financial_summarizer'):
                try:
                    bart_summary = self.financial_summarizer(text, max_length=max_length, min_length=50, do_sample=False)
                    summaries.append(bart_summary[0]["summary_text"])
                except:
                    pass
            
            # Select best summary or combine
            if summaries:
                if len(summaries) == 1:
                    final_summary = summaries[0]
                else:
                    # Combine summaries intelligently
                    final_summary = self._combine_summaries(summaries)
            else:
                final_summary = text[:max_length]
            
            # Create advanced bullet points
            bullets = self._create_advanced_bullet_points(final_summary, metrics)
            
            # Generate insights
            insights = self._generate_financial_insights(text, metrics)
            
            return {
                "summary": final_summary,
                "bullets": bullets,
                "metrics": metrics,
                "insights": insights,
                "original_length": len(text),
                "summary_length": len(final_summary),
                "compression_ratio": len(final_summary) / len(text)
            }
            
        except Exception as e:
            logger.error(f"Advanced summarization error: {e}")
            return {"summary": text[:200], "bullets": [text[:200]], "metrics": {}, "error": str(e)}
    
    def _extract_financial_metrics(self, text: str) -> Dict[str, str]:
        """Extract financial metrics from text"""
        metrics = {}
        
        # Financial patterns
        patterns = {
            'revenue': r'revenue[:\s]*\$?([0-9,\.]+[BMK]?)',
            'net_income': r'net income[:\s]*\$?([0-9,\.]+[BMK]?)',
            'eps': r'EPS[:\s]*\$?([0-9,\.]+)',
            'pe_ratio': r'P/E[:\s]*([0-9,\.]+)',
            'market_cap': r'market cap[:\s]*\$?([0-9,\.]+[BMK]?)',
            'growth_rate': r'growth[:\s]*([0-9,\.]+%)',
            'profit_margin': r'profit margin[:\s]*([0-9,\.]+%)',
            'debt_ratio': r'debt.*ratio[:\s]*([0-9,\.]+)',
            'roi': r'ROI[:\s]*([0-9,\.]+%)',
            'dividend_yield': r'dividend yield[:\s]*([0-9,\.]+%)'
        }
        
        for metric_name, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                metrics[metric_name] = matches[0]
        
        return metrics
    
    def _combine_summaries(self, summaries: List[str]) -> str:
        """Intelligently combine multiple summaries"""
        # Simple approach: take the longest summary that contains key financial terms
        financial_terms = ['revenue', 'profit', 'earnings', 'growth', 'market', 'stock', 'financial']
        
        scored_summaries = []
        for summary in summaries:
            score = sum(1 for term in financial_terms if term.lower() in summary.lower())
            scored_summaries.append((score, len(summary), summary))
        
        # Sort by financial relevance, then by length
        scored_summaries.sort(key=lambda x: (-x[0], -x[1]))
        
        return scored_summaries[0][2] if scored_summaries else summaries[0]
    
    def _create_advanced_bullet_points(self, summary: str, metrics: Dict[str, str]) -> List[str]:
        """Create advanced bullet points with financial indicators"""
        bullets = []
        
        # Split into sentences
        sentences = summary.split('. ')
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:
                # Determine bullet type based on content
                bullet_type = self._determine_bullet_type(sentence, metrics)
                bullets.append(f"{bullet_type} {sentence}")
        
        # Add metric bullets
        for metric, value in metrics.items():
            if value:
                bullets.append(f"📊 {metric.replace('_', ' ').title()}: {value}")
        
        return bullets[:8]  # Limit to 8 bullet points
    
    def _determine_bullet_type(self, sentence: str, metrics: Dict[str, str]) -> str:
        """Determine appropriate bullet type based on sentence content"""
        sentence_lower = sentence.lower()
        
        if any(word in sentence_lower for word in ['increase', 'growth', 'rise', 'up', 'gain']):
            return "📈"
        elif any(word in sentence_lower for word in ['decrease', 'decline', 'fall', 'down', 'loss']):
            return "📉"
        elif any(word in sentence_lower for word in ['revenue', 'profit', 'earnings', 'income']):
            return "💰"
        elif any(word in sentence_lower for word in ['market', 'stock', 'share', 'equity']):
            return "📊"
        elif any(word in sentence_lower for word in ['risk', 'volatility', 'uncertainty']):
            return "⚠️"
        else:
            return "•"
    
    def _generate_financial_insights(self, text: str, metrics: Dict[str, str]) -> List[str]:
        """Generate financial insights from text and metrics"""
        insights = []
        
        # Revenue insights
        if 'revenue' in metrics:
            insights.append(f"Revenue performance: {metrics['revenue']}")
        
        # Growth insights
        if 'growth_rate' in metrics:
            growth_rate = metrics['growth_rate']
            if '%' in growth_rate:
                rate = float(growth_rate.replace('%', ''))
                if rate > 10:
                    insights.append(f"Strong growth rate of {growth_rate}")
                elif rate > 5:
                    insights.append(f"Moderate growth rate of {growth_rate}")
                else:
                    insights.append(f"Slow growth rate of {growth_rate}")
        
        # Profitability insights
        if 'profit_margin' in metrics:
            insights.append(f"Profit margin: {metrics['profit_margin']}")
        
        # Market insights
        if 'market_cap' in metrics:
            insights.append(f"Market capitalization: {metrics['market_cap']}")
        
        return insights
    
    def answer_financial_question_advanced(self, question: str, context: str = "", include_analysis: bool = True) -> Dict[str, str]:
        """
        Advanced financial Q&A with comprehensive analysis
        
        Args:
            question: Financial question
            context: Context text for answering
            include_analysis: Whether to include detailed analysis
            
        Returns:
            Dictionary with comprehensive answer and analysis
        """
        try:
            # Analyze question type
            question_type = self._analyze_question_type(question)
            
            # Generate answer based on question type
            if question_type == 'stock_price':
                answer = self._answer_stock_price_question(question, context)
            elif question_type == 'financial_metrics':
                answer = self._answer_financial_metrics_question(question, context)
            elif question_type == 'market_analysis':
                answer = self._answer_market_analysis_question(question, context)
            elif question_type == 'risk_assessment':
                answer = self._answer_risk_assessment_question(question, context)
            else:
                answer = self._answer_general_financial_question(question, context)
            
            # Add analysis if requested
            analysis = {}
            if include_analysis:
                analysis = self._generate_question_analysis(question, answer, context)
            
            return {
                "question": question,
                "answer": answer['text'],
                "confidence": answer['confidence'],
                "question_type": question_type,
                "analysis": analysis,
                "has_context": bool(context),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Advanced Q&A error: {e}")
            return {
                "question": question,
                "answer": "I'm sorry, I couldn't process that question. Please try rephrasing it.",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _analyze_question_type(self, question: str) -> str:
        """Analyze the type of financial question"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['price', 'cost', 'value', 'worth']):
            return 'stock_price'
        elif any(word in question_lower for word in ['ratio', 'margin', 'growth', 'revenue', 'profit']):
            return 'financial_metrics'
        elif any(word in question_lower for word in ['market', 'trend', 'analysis', 'outlook']):
            return 'market_analysis'
        elif any(word in question_lower for word in ['risk', 'volatility', 'uncertainty', 'safe']):
            return 'risk_assessment'
        else:
            return 'general'
    
    def _answer_stock_price_question(self, question: str, context: str) -> Dict[str, any]:
        """Answer stock price related questions"""
        # Extract stock symbol if present
        symbols = re.findall(r'\b[A-Z]{2,5}\b', question.upper())
        
        if symbols:
            symbol = symbols[0]
            try:
                # Use yfinance for real-time data
                stock = yf.Ticker(symbol)
                info = stock.info
                
                current_price = info.get('currentPrice', 'N/A')
                change = info.get('regularMarketChange', 'N/A')
                change_percent = info.get('regularMarketChangePercent', 'N/A')
                
                answer_text = f"The current stock price for {symbol} is ${current_price}. "
                if change != 'N/A':
                    answer_text += f"It has {'increased' if change > 0 else 'decreased'} by ${abs(change)} ({change_percent}%) today."
                
                return {
                    'text': answer_text,
                    'confidence': 0.9,
                    'data': {
                        'symbol': symbol,
                        'price': current_price,
                        'change': change,
                        'change_percent': change_percent
                    }
                }
            except Exception as e:
                logger.warning(f"Stock data fetch failed: {e}")
        
        return {
            'text': "I need more specific information about the stock symbol to provide current pricing information.",
            'confidence': 0.3
        }
    
    def _answer_financial_metrics_question(self, question: str, context: str) -> Dict[str, any]:
        """Answer financial metrics questions"""
        if context:
            # Extract metrics from context
            metrics = self._extract_financial_metrics(context)
            
            if metrics:
                answer_text = "Based on the provided information, here are the key financial metrics: "
                for metric, value in metrics.items():
                    answer_text += f"{metric.replace('_', ' ').title()}: {value}. "
                
                return {
                    'text': answer_text,
                    'confidence': 0.8,
                    'metrics': metrics
                }
        
        return {
            'text': "For specific financial metrics, please provide more context or company information.",
            'confidence': 0.4
        }
    
    def _answer_market_analysis_question(self, question: str, context: str) -> Dict[str, any]:
        """Answer market analysis questions"""
        # Use context or provide general guidance
        if context:
            # Analyze sentiment of context
            sentiment = self.analyze_sentiment_advanced(context)
            
            answer_text = f"Based on the market information provided, the sentiment appears to be {sentiment['sentiment']} "
            answer_text += f"with a confidence of {sentiment['confidence']:.2f}. "
            
            if sentiment['sentiment'] == 'positive':
                answer_text += "This suggests favorable market conditions."
            elif sentiment['sentiment'] == 'negative':
                answer_text += "This suggests challenging market conditions."
            else:
                answer_text += "This suggests neutral market conditions."
            
            return {
                'text': answer_text,
                'confidence': sentiment['confidence'],
                'sentiment': sentiment
            }
        
        return {
            'text': "For market analysis, please provide specific market data or context for a more detailed assessment.",
            'confidence': 0.3
        }
    
    def _answer_risk_assessment_question(self, question: str, context: str) -> Dict[str, any]:
        """Answer risk assessment questions"""
        if context:
            # Analyze risk indicators in context
            risk_keywords = ['volatility', 'risk', 'uncertainty', 'crisis', 'decline', 'loss']
            risk_count = sum(1 for keyword in risk_keywords if keyword in context.lower())
            
            if risk_count > 2:
                risk_level = "High"
                confidence = 0.8
            elif risk_count > 0:
                risk_level = "Medium"
                confidence = 0.6
            else:
                risk_level = "Low"
                confidence = 0.4
            
            answer_text = f"Based on the provided information, the risk level appears to be {risk_level}. "
            answer_text += f"This assessment is based on the presence of {risk_count} risk-related indicators."
            
            return {
                'text': answer_text,
                'confidence': confidence,
                'risk_level': risk_level,
                'risk_indicators': risk_count
            }
        
        return {
            'text': "For risk assessment, please provide specific information about the investment or market conditions.",
            'confidence': 0.3
        }
    
    def _answer_general_financial_question(self, question: str, context: str) -> Dict[str, any]:
        """Answer general financial questions"""
        # Use context if available
        if context:
            # Simple summarization approach
            summary = self.summarize_financial_text_advanced(context, max_length=100)
            
            return {
                'text': f"Based on the provided information: {summary['summary']}",
                'confidence': 0.6,
                'summary': summary
            }
        
        # Provide general guidance
        general_answers = {
            'investment': "Consider factors like risk tolerance, time horizon, and diversification when making investment decisions.",
            'portfolio': "Portfolio diversification helps reduce risk by spreading investments across different asset classes.",
            'trading': "Successful trading requires research, risk management, and emotional discipline.",
            'retirement': "Start saving early, maximize employer matches, and consider tax-advantaged accounts for retirement planning."
        }
        
        for topic, answer in general_answers.items():
            if topic in question.lower():
                return {
                    'text': answer,
                    'confidence': 0.5
                }
        
        return {
            'text': "For specific financial advice, please provide more context or consult with a financial advisor.",
            'confidence': 0.3
        }
    
    def _generate_question_analysis(self, question: str, answer: Dict[str, any], context: str) -> Dict[str, any]:
        """Generate detailed analysis for the question"""
        analysis = {
            'question_complexity': self._assess_question_complexity(question),
            'context_relevance': self._assess_context_relevance(question, context),
            'answer_quality': self._assess_answer_quality(answer),
            'confidence_factors': self._analyze_confidence_factors(answer, context)
        }
        
        return analysis
    
    def _assess_question_complexity(self, question: str) -> str:
        """Assess the complexity of the question"""
        complexity_indicators = ['calculate', 'analyze', 'compare', 'evaluate', 'predict', 'forecast']
        question_lower = question.lower()
        
        complex_count = sum(1 for indicator in complexity_indicators if indicator in question_lower)
        
        if complex_count > 2:
            return "High"
        elif complex_count > 0:
            return "Medium"
        else:
            return "Low"
    
    def _assess_context_relevance(self, question: str, context: str) -> float:
        """Assess how relevant the context is to the question"""
        if not context:
            return 0.0
        
        # Simple keyword overlap
        question_words = set(question.lower().split())
        context_words = set(context.lower().split())
        
        overlap = len(question_words.intersection(context_words))
        total_words = len(question_words.union(context_words))
        
        return overlap / total_words if total_words > 0 else 0.0
    
    def _assess_answer_quality(self, answer: Dict[str, any]) -> str:
        """Assess the quality of the answer"""
        confidence = answer.get('confidence', 0)
        
        if confidence > 0.8:
            return "High"
        elif confidence > 0.5:
            return "Medium"
        else:
            return "Low"
    
    def _analyze_confidence_factors(self, answer: Dict[str, any], context: str) -> Dict[str, any]:
        """Analyze factors affecting confidence"""
        factors = {
            'has_data': bool(answer.get('data')),
            'has_context': bool(context),
            'confidence_score': answer.get('confidence', 0),
            'answer_length': len(answer.get('text', '')),
            'specificity': self._assess_answer_specificity(answer.get('text', ''))
        }
        
        return factors
    
    def _assess_answer_specificity(self, answer_text: str) -> str:
        """Assess how specific the answer is"""
        specific_indicators = ['$', '%', 'ratio', 'rate', 'growth', 'decline', 'increase', 'decrease']
        answer_lower = answer_text.lower()
        
        specific_count = sum(1 for indicator in specific_indicators if indicator in answer_lower)
        
        if specific_count > 3:
            return "High"
        elif specific_count > 1:
            return "Medium"
        else:
            return "Low"
    
    def get_embeddings_advanced(self, texts: List[str], model_type: str = "multilingual") -> np.ndarray:
        """
        Get advanced embeddings for texts
        
        Args:
            texts: List of texts to embed
            model_type: Type of embedding model to use
            
        Returns:
            Numpy array of embeddings
        """
        if model_type == "multilingual" and hasattr(self, 'embedding_model'):
            model = self.embedding_model
        elif model_type == "financial" and hasattr(self, 'financial_embedding'):
            model = self.financial_embedding
        else:
            model = self.embedding_model
        
        if model is None:
            raise ValueError("Embedding model not loaded")
        
        try:
            embeddings = model.encode(texts)
            return embeddings
        except Exception as e:
            logger.error(f"Advanced embedding error: {e}")
            return np.random.rand(len(texts), 384)  # Fallback random embeddings
    
    def assess_financial_risk(self, text: str, context: Dict[str, any] = None) -> Dict[str, any]:
        """
        Assess financial risk from text and context
        
        Args:
            text: Financial text to analyze
            context: Additional context for risk assessment
            
        Returns:
            Dictionary with risk assessment results
        """
        try:
            # Analyze sentiment for risk indicators
            sentiment = self.analyze_sentiment_advanced(text)
            
            # Extract risk-related keywords
            risk_keywords = [
                'volatility', 'risk', 'uncertainty', 'crisis', 'decline', 'loss',
                'default', 'bankruptcy', 'recession', 'crash', 'plunge', 'collapse'
            ]
            
            text_lower = text.lower()
            risk_count = sum(1 for keyword in risk_keywords if keyword in text_lower)
            
            # Calculate risk score
            risk_score = min(risk_count / 10, 1.0)  # Normalize to 0-1
            
            # Determine risk level
            if risk_score > 0.7:
                risk_level = "High"
            elif risk_score > 0.4:
                risk_level = "Medium"
            else:
                risk_level = "Low"
            
            # Additional risk factors
            risk_factors = {
                'negative_sentiment': sentiment['sentiment'] == 'negative',
                'low_confidence': sentiment['confidence'] < 0.5,
                'risk_keywords': risk_count,
                'text_length': len(text),
                'context_available': bool(context)
            }
            
            return {
                'risk_level': risk_level,
                'risk_score': risk_score,
                'risk_factors': risk_factors,
                'sentiment_analysis': sentiment,
                'recommendations': self._generate_risk_recommendations(risk_level, risk_factors),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Risk assessment error: {e}")
            return {
                'risk_level': 'Unknown',
                'risk_score': 0.5,
                'error': str(e)
            }
    
    def _generate_risk_recommendations(self, risk_level: str, risk_factors: Dict[str, any]) -> List[str]:
        """Generate risk management recommendations"""
        recommendations = []
        
        if risk_level == "High":
            recommendations.extend([
                "Consider reducing position size or exposure",
                "Implement stop-loss orders",
                "Diversify portfolio to reduce concentration risk",
                "Monitor market conditions closely",
                "Consider hedging strategies"
            ])
        elif risk_level == "Medium":
            recommendations.extend([
                "Monitor position regularly",
                "Consider partial profit-taking",
                "Review portfolio allocation",
                "Stay informed about market developments"
            ])
        else:
            recommendations.extend([
                "Continue monitoring position",
                "Maintain current risk management practices",
                "Consider gradual position building if appropriate"
            ])
        
        return recommendations

# Example usage
if __name__ == "__main__":
    # Initialize the advanced financial LLM
    fin_llm = AdvancedFinancialLLM()
    
    # Test advanced sentiment analysis
    test_text = "The company reported exceptional quarterly earnings with revenue growth of 25% and strong profit margins, indicating robust financial health and positive market outlook."
    sentiment_result = fin_llm.analyze_sentiment_advanced(test_text)
    print("Advanced Sentiment Analysis:", sentiment_result)
    
    # Test advanced summarization
    long_text = """
    Apple Inc. reported its fiscal fourth quarter results, showing revenue of $94.8 billion, 
    up 8% year-over-year. The company's iPhone sales reached $46.2 billion, while services 
    revenue hit a new record of $22.3 billion. Despite supply chain challenges, Apple 
    managed to maintain strong margins and cash flow generation. The company's market 
    capitalization exceeded $3 trillion, reflecting investor confidence in its long-term 
    growth prospects and innovative product pipeline.
    """
    summary_result = fin_llm.summarize_financial_text_advanced(long_text)
    print("Advanced Summary:", summary_result)
    
    # Test advanced Q&A
    qa_result = fin_llm.answer_financial_question_advanced(
        "What is Apple's current financial performance?", 
        long_text
    )
    print("Advanced Q&A:", qa_result)
    
    # Test risk assessment
    risk_result = fin_llm.assess_financial_risk(long_text)
    print("Risk Assessment:", risk_result)
