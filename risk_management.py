"""
Advanced Risk Management and Alerting System
Provides comprehensive risk monitoring, alerts, and management capabilities
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, List, Tuple, Optional, Union, Callable
import logging
from datetime import datetime, timedelta
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
import time
from dataclasses import dataclass
from enum import Enum
import sqlite3
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AlertType(Enum):
    """Types of risk alerts"""
    PRICE_MOVEMENT = "price_movement"
    VOLATILITY_SPIKE = "volatility_spike"
    VOLUME_ANOMALY = "volume_anomaly"
    TECHNICAL_SIGNAL = "technical_signal"
    PORTFOLIO_RISK = "portfolio_risk"
    MARKET_CRASH = "market_crash"
    EARNINGS_ANNOUNCEMENT = "earnings_announcement"
    NEWS_SENTIMENT = "news_sentiment"

class RiskLevel(Enum):
    """Risk levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class RiskAlert:
    """Risk alert data structure"""
    id: str
    symbol: str
    alert_type: AlertType
    risk_level: RiskLevel
    message: str
    timestamp: datetime
    data: Dict
    acknowledged: bool = False
    resolved: bool = False

class RiskManager:
    """
    Advanced risk management system with real-time monitoring and alerting
    """
    
    def __init__(self, db_path: str = "risk_alerts.db"):
        self.db_path = db_path
        self.alerts = []
        self.monitoring_symbols = set()
        self.alert_callbacks = {}
        self.monitoring_active = False
        self.monitoring_thread = None
        
        # Risk thresholds
        self.thresholds = {
            'price_change_daily': 0.05,  # 5% daily price change
            'price_change_weekly': 0.15,  # 15% weekly price change
            'volatility_threshold': 0.30,  # 30% annualized volatility
            'volume_spike': 3.0,  # 3x average volume
            'portfolio_var': 0.02,  # 2% daily VaR
            'correlation_threshold': 0.8,  # 80% correlation
            'drawdown_threshold': 0.10  # 10% drawdown
        }
        
        # Initialize database
        self._init_database()
        
        # Load existing alerts
        self._load_alerts()
    
    def _init_database(self):
        """Initialize SQLite database for alerts"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS risk_alerts (
                    id TEXT PRIMARY KEY,
                    symbol TEXT,
                    alert_type TEXT,
                    risk_level TEXT,
                    message TEXT,
                    timestamp TEXT,
                    data TEXT,
                    acknowledged BOOLEAN,
                    resolved BOOLEAN
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Risk alerts database initialized")
            
        except Exception as e:
            logger.error(f"Database initialization error: {e}")
    
    def _load_alerts(self):
        """Load existing alerts from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM risk_alerts WHERE resolved = 0')
            rows = cursor.fetchall()
            
            for row in rows:
                alert = RiskAlert(
                    id=row[0],
                    symbol=row[1],
                    alert_type=AlertType(row[2]),
                    risk_level=RiskLevel(row[3]),
                    message=row[4],
                    timestamp=datetime.fromisoformat(row[5]),
                    data=json.loads(row[6]),
                    acknowledged=bool(row[7]),
                    resolved=bool(row[8])
                )
                self.alerts.append(alert)
            
            conn.close()
            logger.info(f"Loaded {len(self.alerts)} existing alerts")
            
        except Exception as e:
            logger.error(f"Error loading alerts: {e}")
    
    def _save_alert(self, alert: RiskAlert):
        """Save alert to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO risk_alerts 
                (id, symbol, alert_type, risk_level, message, timestamp, data, acknowledged, resolved)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                alert.id,
                alert.symbol,
                alert.alert_type.value,
                alert.risk_level.value,
                alert.message,
                alert.timestamp.isoformat(),
                json.dumps(alert.data),
                alert.acknowledged,
                alert.resolved
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error saving alert: {e}")
    
    def add_monitoring_symbol(self, symbol: str):
        """Add symbol to monitoring list"""
        self.monitoring_symbols.add(symbol.upper())
        logger.info(f"Added {symbol} to monitoring list")
    
    def remove_monitoring_symbol(self, symbol: str):
        """Remove symbol from monitoring list"""
        self.monitoring_symbols.discard(symbol.upper())
        logger.info(f"Removed {symbol} from monitoring list")
    
    def set_alert_callback(self, alert_type: AlertType, callback: Callable):
        """Set callback function for specific alert type"""
        self.alert_callbacks[alert_type] = callback
        logger.info(f"Set callback for {alert_type.value}")
    
    def create_alert(self, symbol: str, alert_type: AlertType, risk_level: RiskLevel, 
                    message: str, data: Dict = None) -> RiskAlert:
        """Create a new risk alert"""
        alert_id = f"{symbol}_{alert_type.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        alert = RiskAlert(
            id=alert_id,
            symbol=symbol,
            alert_type=alert_type,
            risk_level=risk_level,
            message=message,
            timestamp=datetime.now(),
            data=data or {}
        )
        
        self.alerts.append(alert)
        self._save_alert(alert)
        
        # Trigger callback if set
        if alert_type in self.alert_callbacks:
            try:
                self.alert_callbacks[alert_type](alert)
            except Exception as e:
                logger.error(f"Callback error for {alert_type.value}: {e}")
        
        logger.info(f"Created alert: {alert_id}")
        return alert
    
    def monitor_price_movements(self, symbol: str, lookback_days: int = 30) -> List[RiskAlert]:
        """Monitor price movements for risk alerts"""
        alerts = []
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=f"{lookback_days}d")
            
            if data.empty:
                return alerts
            
            # Calculate daily returns
            data['Returns'] = data['Close'].pct_change()
            
            # Check for significant daily movements
            latest_return = data['Returns'].iloc[-1]
            if abs(latest_return) > self.thresholds['price_change_daily']:
                risk_level = RiskLevel.HIGH if abs(latest_return) > 0.10 else RiskLevel.MEDIUM
                
                alert = self.create_alert(
                    symbol=symbol,
                    alert_type=AlertType.PRICE_MOVEMENT,
                    risk_level=risk_level,
                    message=f"Significant daily price movement: {latest_return:.2%}",
                    data={
                        'daily_return': latest_return,
                        'price': data['Close'].iloc[-1],
                        'volume': data['Volume'].iloc[-1]
                    }
                )
                alerts.append(alert)
            
            # Check for weekly movements
            if len(data) >= 5:
                weekly_return = (data['Close'].iloc[-1] / data['Close'].iloc[-5]) - 1
                if abs(weekly_return) > self.thresholds['price_change_weekly']:
                    risk_level = RiskLevel.HIGH if abs(weekly_return) > 0.20 else RiskLevel.MEDIUM
                    
                    alert = self.create_alert(
                        symbol=symbol,
                        alert_type=AlertType.PRICE_MOVEMENT,
                        risk_level=risk_level,
                        message=f"Significant weekly price movement: {weekly_return:.2%}",
                        data={
                            'weekly_return': weekly_return,
                            'price': data['Close'].iloc[-1]
                        }
                    )
                    alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Price movement monitoring error for {symbol}: {e}")
            return alerts
    
    def monitor_volatility(self, symbol: str, lookback_days: int = 30) -> List[RiskAlert]:
        """Monitor volatility for risk alerts"""
        alerts = []
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=f"{lookback_days}d")
            
            if data.empty:
                return alerts
            
            # Calculate rolling volatility
            data['Returns'] = data['Close'].pct_change()
            data['Volatility'] = data['Returns'].rolling(window=20).std() * np.sqrt(252)
            
            current_volatility = data['Volatility'].iloc[-1]
            avg_volatility = data['Volatility'].mean()
            
            # Check for volatility spike
            if current_volatility > self.thresholds['volatility_threshold']:
                risk_level = RiskLevel.HIGH if current_volatility > 0.50 else RiskLevel.MEDIUM
                
                alert = self.create_alert(
                    symbol=symbol,
                    alert_type=AlertType.VOLATILITY_SPIKE,
                    risk_level=risk_level,
                    message=f"High volatility detected: {current_volatility:.2%}",
                    data={
                        'current_volatility': current_volatility,
                        'average_volatility': avg_volatility,
                        'volatility_ratio': current_volatility / avg_volatility
                    }
                )
                alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Volatility monitoring error for {symbol}: {e}")
            return alerts
    
    def monitor_volume_anomalies(self, symbol: str, lookback_days: int = 30) -> List[RiskAlert]:
        """Monitor volume anomalies for risk alerts"""
        alerts = []
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=f"{lookback_days}d")
            
            if data.empty:
                return alerts
            
            # Calculate average volume
            avg_volume = data['Volume'].rolling(window=20).mean()
            current_volume = data['Volume'].iloc[-1]
            avg_volume_latest = avg_volume.iloc[-1]
            
            # Check for volume spike
            volume_ratio = current_volume / avg_volume_latest if avg_volume_latest > 0 else 1
            
            if volume_ratio > self.thresholds['volume_spike']:
                risk_level = RiskLevel.HIGH if volume_ratio > 5.0 else RiskLevel.MEDIUM
                
                alert = self.create_alert(
                    symbol=symbol,
                    alert_type=AlertType.VOLUME_ANOMALY,
                    risk_level=risk_level,
                    message=f"Volume spike detected: {volume_ratio:.1f}x average",
                    data={
                        'current_volume': current_volume,
                        'average_volume': avg_volume_latest,
                        'volume_ratio': volume_ratio
                    }
                )
                alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Volume monitoring error for {symbol}: {e}")
            return alerts
    
    def monitor_technical_signals(self, symbol: str, lookback_days: int = 60) -> List[RiskAlert]:
        """Monitor technical indicators for risk alerts"""
        alerts = []
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=f"{lookback_days}d")
            
            if data.empty:
                return alerts
            
            # Calculate technical indicators
            data['SMA_20'] = data['Close'].rolling(window=20).mean()
            data['SMA_50'] = data['Close'].rolling(window=50).mean()
            data['RSI'] = self._calculate_rsi(data['Close'], 14)
            
            current_price = data['Close'].iloc[-1]
            sma_20 = data['SMA_20'].iloc[-1]
            sma_50 = data['SMA_50'].iloc[-1]
            rsi = data['RSI'].iloc[-1]
            
            # Check for technical signals
            if pd.notna(rsi):
                if rsi > 80:  # Overbought
                    alert = self.create_alert(
                        symbol=symbol,
                        alert_type=AlertType.TECHNICAL_SIGNAL,
                        risk_level=RiskLevel.MEDIUM,
                        message=f"RSI indicates overbought condition: {rsi:.1f}",
                        data={
                            'rsi': rsi,
                            'signal': 'overbought',
                            'price': current_price
                        }
                    )
                    alerts.append(alert)
                
                elif rsi < 20:  # Oversold
                    alert = self.create_alert(
                        symbol=symbol,
                        alert_type=AlertType.TECHNICAL_SIGNAL,
                        risk_level=RiskLevel.MEDIUM,
                        message=f"RSI indicates oversold condition: {rsi:.1f}",
                        data={
                            'rsi': rsi,
                            'signal': 'oversold',
                            'price': current_price
                        }
                    )
                    alerts.append(alert)
            
            # Check for moving average crossovers
            if pd.notna(sma_20) and pd.notna(sma_50):
                if sma_20 < sma_50 and data['SMA_20'].iloc[-2] >= data['SMA_50'].iloc[-2]:
                    alert = self.create_alert(
                        symbol=symbol,
                        alert_type=AlertType.TECHNICAL_SIGNAL,
                        risk_level=RiskLevel.MEDIUM,
                        message="Bearish moving average crossover detected",
                        data={
                            'sma_20': sma_20,
                            'sma_50': sma_50,
                            'signal': 'bearish_crossover',
                            'price': current_price
                        }
                    )
                    alerts.append(alert)
                
                elif sma_20 > sma_50 and data['SMA_20'].iloc[-2] <= data['SMA_50'].iloc[-2]:
                    alert = self.create_alert(
                        symbol=symbol,
                        alert_type=AlertType.TECHNICAL_SIGNAL,
                        risk_level=RiskLevel.LOW,
                        message="Bullish moving average crossover detected",
                        data={
                            'sma_20': sma_20,
                            'sma_50': sma_50,
                            'signal': 'bullish_crossover',
                            'price': current_price
                        }
                    )
                    alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Technical signal monitoring error for {symbol}: {e}")
            return alerts
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def monitor_portfolio_risk(self, symbols: List[str], weights: List[float] = None) -> List[RiskAlert]:
        """Monitor portfolio-level risk"""
        alerts = []
        
        try:
            if weights is None:
                weights = [1.0 / len(symbols)] * len(symbols)
            
            # Fetch data for all symbols
            returns_data = {}
            for symbol in symbols:
                ticker = yf.Ticker(symbol)
                data = ticker.history(period="30d")
                if not data.empty:
                    returns_data[symbol] = data['Close'].pct_change().fillna(0)
            
            if not returns_data:
                return alerts
            
            # Calculate portfolio metrics
            returns_df = pd.DataFrame(returns_data)
            portfolio_returns = (returns_df * weights).sum(axis=1)
            
            # Calculate VaR
            var_95 = np.percentile(portfolio_returns, 5)
            if abs(var_95) > self.thresholds['portfolio_var']:
                risk_level = RiskLevel.HIGH if abs(var_95) > 0.05 else RiskLevel.MEDIUM
                
                alert = self.create_alert(
                    symbol="PORTFOLIO",
                    alert_type=AlertType.PORTFOLIO_RISK,
                    risk_level=risk_level,
                    message=f"High portfolio VaR: {var_95:.2%}",
                    data={
                        'var_95': var_95,
                        'portfolio_return': portfolio_returns.iloc[-1],
                        'symbols': symbols,
                        'weights': weights
                    }
                )
                alerts.append(alert)
            
            # Calculate correlation risk
            correlation_matrix = returns_df.corr()
            high_correlations = []
            
            for i in range(len(symbols)):
                for j in range(i+1, len(symbols)):
                    corr = correlation_matrix.iloc[i, j]
                    if abs(corr) > self.thresholds['correlation_threshold']:
                        high_correlations.append((symbols[i], symbols[j], corr))
            
            if high_correlations:
                alert = self.create_alert(
                    symbol="PORTFOLIO",
                    alert_type=AlertType.PORTFOLIO_RISK,
                    risk_level=RiskLevel.MEDIUM,
                    message=f"High correlation detected between portfolio holdings",
                    data={
                        'high_correlations': high_correlations,
                        'correlation_threshold': self.thresholds['correlation_threshold']
                    }
                )
                alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Portfolio risk monitoring error: {e}")
            return alerts
    
    def monitor_market_crash(self, market_symbol: str = "^GSPC") -> List[RiskAlert]:
        """Monitor for market crash conditions"""
        alerts = []
        
        try:
            ticker = yf.Ticker(market_symbol)
            data = ticker.history(period="30d")
            
            if data.empty:
                return alerts
            
            # Calculate market metrics
            data['Returns'] = data['Close'].pct_change()
            
            # Check for significant market decline
            recent_returns = data['Returns'].tail(5)
            cumulative_decline = (1 + recent_returns).prod() - 1
            
            if cumulative_decline < -0.10:  # 10% decline in 5 days
                risk_level = RiskLevel.CRITICAL if cumulative_decline < -0.20 else RiskLevel.HIGH
                
                alert = self.create_alert(
                    symbol=market_symbol,
                    alert_type=AlertType.MARKET_CRASH,
                    risk_level=risk_level,
                    message=f"Market crash conditions detected: {cumulative_decline:.2%} decline",
                    data={
                        'cumulative_decline': cumulative_decline,
                        'market_price': data['Close'].iloc[-1],
                        'days_declining': len(recent_returns[recent_returns < 0])
                    }
                )
                alerts.append(alert)
            
            return alerts
            
        except Exception as e:
            logger.error(f"Market crash monitoring error: {e}")
            return alerts
    
    def start_monitoring(self, interval_minutes: int = 15):
        """Start continuous monitoring"""
        if self.monitoring_active:
            logger.warning("Monitoring already active")
            return
        
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(
            target=self._monitoring_loop,
            args=(interval_minutes,),
            daemon=True
        )
        self.monitoring_thread.start()
        logger.info(f"Started monitoring with {interval_minutes} minute intervals")
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
        logger.info("Stopped monitoring")
    
    def _monitoring_loop(self, interval_minutes: int):
        """Main monitoring loop"""
        while self.monitoring_active:
            try:
                logger.info("Running risk monitoring cycle")
                
                # Monitor all symbols
                for symbol in self.monitoring_symbols:
                    # Price movements
                    self.monitor_price_movements(symbol)
                    
                    # Volatility
                    self.monitor_volatility(symbol)
                    
                    # Volume anomalies
                    self.monitor_volume_anomalies(symbol)
                    
                    # Technical signals
                    self.monitor_technical_signals(symbol)
                
                # Monitor market crash
                self.monitor_market_crash()
                
                # Wait for next cycle
                time.sleep(interval_minutes * 60)
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
                time.sleep(60)  # Wait 1 minute before retrying
    
    def get_active_alerts(self, symbol: str = None, risk_level: RiskLevel = None) -> List[RiskAlert]:
        """Get active (non-resolved) alerts"""
        alerts = [alert for alert in self.alerts if not alert.resolved]
        
        if symbol:
            alerts = [alert for alert in alerts if alert.symbol == symbol.upper()]
        
        if risk_level:
            alerts = [alert for alert in alerts if alert.risk_level == risk_level]
        
        return sorted(alerts, key=lambda x: x.timestamp, reverse=True)
    
    def acknowledge_alert(self, alert_id: str):
        """Acknowledge an alert"""
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                self._save_alert(alert)
                logger.info(f"Acknowledged alert: {alert_id}")
                break
    
    def resolve_alert(self, alert_id: str):
        """Resolve an alert"""
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.resolved = True
                self._save_alert(alert)
                logger.info(f"Resolved alert: {alert_id}")
                break
    
    def get_risk_summary(self) -> Dict[str, any]:
        """Get comprehensive risk summary"""
        active_alerts = self.get_active_alerts()
        
        summary = {
            'total_alerts': len(active_alerts),
            'alerts_by_level': {},
            'alerts_by_type': {},
            'alerts_by_symbol': {},
            'critical_alerts': [],
            'recent_alerts': []
        }
        
        # Count by risk level
        for level in RiskLevel:
            count = len([alert for alert in active_alerts if alert.risk_level == level])
            summary['alerts_by_level'][level.value] = count
        
        # Count by alert type
        for alert_type in AlertType:
            count = len([alert for alert in active_alerts if alert.alert_type == alert_type])
            summary['alerts_by_type'][alert_type.value] = count
        
        # Count by symbol
        symbols = set(alert.symbol for alert in active_alerts)
        for symbol in symbols:
            count = len([alert for alert in active_alerts if alert.symbol == symbol])
            summary['alerts_by_symbol'][symbol] = count
        
        # Critical alerts
        summary['critical_alerts'] = [
            {
                'id': alert.id,
                'symbol': alert.symbol,
                'message': alert.message,
                'timestamp': alert.timestamp.isoformat()
            }
            for alert in active_alerts if alert.risk_level == RiskLevel.CRITICAL
        ]
        
        # Recent alerts (last 24 hours)
        recent_cutoff = datetime.now() - timedelta(hours=24)
        summary['recent_alerts'] = [
            {
                'id': alert.id,
                'symbol': alert.symbol,
                'type': alert.alert_type.value,
                'level': alert.risk_level.value,
                'message': alert.message,
                'timestamp': alert.timestamp.isoformat()
            }
            for alert in active_alerts if alert.timestamp > recent_cutoff
        ]
        
        return summary
    
    def send_email_alert(self, alert: RiskAlert, email_config: Dict[str, str]):
        """Send email alert (requires email configuration)"""
        try:
            msg = MIMEMultipart()
            msg['From'] = email_config['from_email']
            msg['To'] = email_config['to_email']
            msg['Subject'] = f"Risk Alert: {alert.symbol} - {alert.risk_level.value.upper()}"
            
            body = f"""
            Risk Alert Details:
            
            Symbol: {alert.symbol}
            Type: {alert.alert_type.value}
            Risk Level: {alert.risk_level.value.upper()}
            Message: {alert.message}
            Timestamp: {alert.timestamp}
            
            Data: {json.dumps(alert.data, indent=2)}
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'])
            server.starttls()
            server.login(email_config['from_email'], email_config['password'])
            text = msg.as_string()
            server.sendmail(email_config['from_email'], email_config['to_email'], text)
            server.quit()
            
            logger.info(f"Email alert sent for {alert.id}")
            
        except Exception as e:
            logger.error(f"Email alert error: {e}")

# Example usage
if __name__ == "__main__":
    # Initialize risk manager
    risk_manager = RiskManager()
    
    # Add symbols to monitor
    symbols = ["AAPL", "MSFT", "GOOGL", "TSLA"]
    for symbol in symbols:
        risk_manager.add_monitoring_symbol(symbol)
    
    # Set up email alerts for critical alerts
    def email_callback(alert: RiskAlert):
        if alert.risk_level == RiskLevel.CRITICAL:
            print(f"CRITICAL ALERT: {alert.message}")
            # In production, you would send actual email here
    
    risk_manager.set_alert_callback(AlertType.MARKET_CRASH, email_callback)
    
    # Run monitoring for demonstration
    print("Running risk monitoring...")
    
    for symbol in symbols:
        # Monitor price movements
        alerts = risk_manager.monitor_price_movements(symbol)
        print(f"Price movement alerts for {symbol}: {len(alerts)}")
        
        # Monitor volatility
        alerts = risk_manager.monitor_volatility(symbol)
        print(f"Volatility alerts for {symbol}: {len(alerts)}")
        
        # Monitor technical signals
        alerts = risk_manager.monitor_technical_signals(symbol)
        print(f"Technical alerts for {symbol}: {len(alerts)}")
    
    # Monitor portfolio risk
    portfolio_alerts = risk_manager.monitor_portfolio_risk(symbols)
    print(f"Portfolio risk alerts: {len(portfolio_alerts)}")
    
    # Monitor market crash
    market_alerts = risk_manager.monitor_market_crash()
    print(f"Market crash alerts: {len(market_alerts)}")
    
    # Get risk summary
    summary = risk_manager.get_risk_summary()
    print(f"Risk Summary: {summary['total_alerts']} active alerts")
    print(f"Critical alerts: {len(summary['critical_alerts'])}")
    
    # Display active alerts
    active_alerts = risk_manager.get_active_alerts()
    print(f"\nActive Alerts ({len(active_alerts)}):")
    for alert in active_alerts[:5]:  # Show first 5
        print(f"- {alert.symbol}: {alert.message} ({alert.risk_level.value})")
