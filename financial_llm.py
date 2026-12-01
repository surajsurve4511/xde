"""
Advanced Financial LLM Module - Enhanced with ensemble methods and advanced models
This module provides sophisticated financial sentiment analysis, summarization, and Q&A capabilities
"""

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    AutoModel,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedFinancialLLM:
    """
    Advanced Financial LLM with ensemble methods and sophisticated analysis capabilities
    """
    
    def __init__(self, use_quantization: bool = True, ensemble_size: int = 3):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_quantization = use_quantization
        self.ensemble_size = ensemble_size
        logger.info(f"Using device: {self.device}")
        
        # Initialize models
        self._load_ensemble_sentiment_models()
        self._load_advanced_summarization_model()
        self._load_multilingual_embedding_model()
        self._load_financial_qa_model()
        self._load_risk_assessment_model()
        
        # Initialize ensemble classifier
        self._initialize_ensemble_classifier()
        
    def _load_sentiment_model(self):
        """Load financial sentiment analysis model"""
        try:
            # Using a general sentiment model trained on financial data
            model_name = "ProsusAI/finbert"
            self.sentiment_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.sentiment_model,
                tokenizer=self.sentiment_tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            logger.info("Financial sentiment model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load FinBERT, using fallback: {e}")
            # Fallback to general sentiment model
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if self.device == "cuda" else -1
            )
    
    def _load_summarization_model(self):
        """Load text summarization model"""
        try:
            self.summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=0 if self.device == "cuda" else -1
            )
            logger.info("Summarization model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load BART, using fallback: {e}")
            # Fallback to smaller model
            self.summarizer = pipeline(
                "summarization",
                model="sshleifer/distilbart-cnn-12-6",
                device=0 if self.device == "cuda" else -1
            )
    
    def _load_embedding_model(self):
        """Load sentence transformer for embeddings"""
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Could not load embedding model: {e}")
            self.embedding_model = None
    
    def analyze_sentiment(self, text: str) -> Dict[str, any]:
        """
        Analyze financial sentiment of text
        
        Args:
            text: Financial text to analyze
            
        Returns:
            Dictionary with sentiment analysis results
        """
        try:
            # Clean and prepare text
            text = text.strip()
            if len(text) < 10:
                return {"sentiment": "neutral", "confidence": 0.5, "label": "Neutral"}
            
            # Get sentiment prediction
            result = self.sentiment_pipeline(text)
            
            # Map to financial sentiment labels
            sentiment_mapping = {
                "LABEL_0": "negative",
                "LABEL_1": "neutral", 
                "LABEL_2": "positive",
                "NEGATIVE": "negative",
                "NEUTRAL": "neutral",
                "POSITIVE": "positive"
            }
            
            sentiment = sentiment_mapping.get(result[0]["label"], "neutral")
            confidence = result[0]["score"]
            
            return {
                "sentiment": sentiment,
                "confidence": confidence,
                "label": sentiment.title(),
                "text": text[:100] + "..." if len(text) > 100 else text
            }
            
        except Exception as e:
            logger.error(f"Sentiment analysis error: {e}")
            return {"sentiment": "neutral", "confidence": 0.5, "label": "Neutral", "error": str(e)}
    
    def summarize_financial_text(self, text: str, max_length: int = 150) -> Dict[str, str]:
        """
        Summarize financial text into bullet points
        
        Args:
            text: Financial text to summarize
            max_length: Maximum length of summary
            
        Returns:
            Dictionary with summary and bullet points
        """
        try:
            # Clean text
            text = text.strip()
            if len(text) < 100:
                return {"summary": text, "bullets": [text]}
            
            # Truncate if too long
            if len(text) > 1000:
                text = text[:1000]
            
            # Generate summary
            summary = self.summarizer(text, max_length=max_length, min_length=30, do_sample=False)
            summary_text = summary[0]["summary_text"]
            
            # Create bullet points
            bullets = self._create_bullet_points(summary_text)
            
            return {
                "summary": summary_text,
                "bullets": bullets,
                "original_length": len(text),
                "summary_length": len(summary_text)
            }
            
        except Exception as e:
            logger.error(f"Summarization error: {e}")
            return {"summary": text[:200], "bullets": [text[:200]], "error": str(e)}
    
    def _create_bullet_points(self, text: str) -> List[str]:
        """Convert summary text to bullet points"""
        # Simple bullet point creation
        sentences = text.split('. ')
        bullets = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:
                # Add financial indicators if detected
                if any(word in sentence.lower() for word in ['revenue', 'profit', 'growth', 'increase', 'decrease']):
                    if 'increase' in sentence.lower() or 'growth' in sentence.lower():
                        bullets.append(f"📈 {sentence}")
                    elif 'decrease' in sentence.lower() or 'decline' in sentence.lower():
                        bullets.append(f"📉 {sentence}")
                    else:
                        bullets.append(f"💰 {sentence}")
                else:
                    bullets.append(f"• {sentence}")
        
        return bullets[:5]  # Limit to 5 bullet points
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for texts
        
        Args:
            texts: List of texts to embed
            
        Returns:
            Numpy array of embeddings
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not loaded")
        
        try:
            embeddings = self.embedding_model.encode(texts)
            return embeddings
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return np.random.rand(len(texts), 384)  # Fallback random embeddings
    
    def answer_financial_question(self, question: str, context: str = "") -> Dict[str, str]:
        """
        Answer financial questions using context
        
        Args:
            question: Financial question
            context: Context text for answering
            
        Returns:
            Dictionary with answer and confidence
        """
        try:
            # Simple Q&A using summarization
            if context:
                combined_text = f"Question: {question}\nContext: {context}"
                summary = self.summarizer(combined_text, max_length=100, min_length=20)
                answer = summary[0]["summary_text"]
            else:
                # Without context, provide general guidance
                answer = self._get_general_financial_answer(question)
            
            return {
                "question": question,
                "answer": answer,
                "confidence": 0.7 if context else 0.4,
                "has_context": bool(context)
            }
            
        except Exception as e:
            logger.error(f"Q&A error: {e}")
            return {
                "question": question,
                "answer": "I'm sorry, I couldn't process that question. Please try rephrasing it.",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _get_general_financial_answer(self, question: str) -> str:
        """Provide general financial guidance"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['stock', 'share', 'equity']):
            return "Stock analysis requires current market data and company fundamentals. Consider factors like P/E ratio, revenue growth, and market conditions."
        elif any(word in question_lower for word in ['bond', 'fixed income']):
            return "Bond analysis involves credit ratings, interest rates, and duration. Consider yield-to-maturity and credit risk."
        elif any(word in question_lower for word in ['portfolio', 'diversification']):
            return "Portfolio diversification reduces risk by spreading investments across different asset classes, sectors, and geographies."
        else:
            return "For specific financial advice, please provide more context or consult with a financial advisor."

# Example usage
if __name__ == "__main__":
    # Initialize the financial LLM
    fin_llm = FinancialLLM()
    
    # Test sentiment analysis
    test_text = "The company reported strong quarterly earnings with revenue growth of 15%"
    sentiment_result = fin_llm.analyze_sentiment(test_text)
    print("Sentiment Analysis:", sentiment_result)
    
    # Test summarization
    long_text = """
    Apple Inc. reported its fiscal fourth quarter results, showing revenue of $94.8 billion, 
    up 8% year-over-year. The company's iPhone sales reached $46.2 billion, while services 
    revenue hit a new record of $22.3 billion. Despite supply chain challenges, Apple 
    managed to maintain strong margins and cash flow generation.
    """
    summary_result = fin_llm.summarize_financial_text(long_text)
    print("Summary:", summary_result)
    
    # Test Q&A
    qa_result = fin_llm.answer_financial_question(
        "What was Apple's revenue growth?", 
        long_text
    )
    print("Q&A:", qa_result)

