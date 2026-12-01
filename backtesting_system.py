"""
Advanced Backtesting System for Financial Strategies
Provides comprehensive backtesting capabilities for various trading strategies
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, List, Tuple, Optional, Union, Callable
import logging
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StrategyType(Enum):
    """Types of trading strategies"""
    BUY_AND_HOLD = "buy_and_hold"
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    MOVING_AVERAGE_CROSSOVER = "moving_average_crossover"
    RSI_STRATEGY = "rsi_strategy"
    BOLLINGER_BANDS = "bollinger_bands"
    PORTFOLIO_REBALANCING = "portfolio_rebalancing"
    CUSTOM = "custom"

@dataclass
class Trade:
    """Individual trade record"""
    symbol: str
    entry_date: datetime
    exit_date: datetime
    entry_price: float
    exit_price: float
    quantity: float
    side: str  # 'long' or 'short'
    pnl: float
    return_pct: float
    commission: float = 0.0
    slippage: float = 0.0

@dataclass
class BacktestResult:
    """Backtest results container"""
    strategy_name: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    trades: List[Trade]
    equity_curve: pd.Series
    benchmark_return: float
    alpha: float
    beta: float
    information_ratio: float

class BacktestingEngine:
    """
    Advanced backtesting engine for financial strategies
    """
    
    def __init__(self, initial_capital: float = 100000, commission: float = 0.001, 
                 slippage: float = 0.0005):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.current_capital = initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        self.dates = []
        
    def reset(self):
        """Reset the backtesting engine"""
        self.current_capital = self.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        self.dates = []
    
    def run_backtest(self, strategy_func: Callable, data: Dict[str, pd.DataFrame], 
                    start_date: str, end_date: str, **strategy_params) -> BacktestResult:
        """
        Run backtest for a given strategy
        
        Args:
            strategy_func: Strategy function to backtest
            data: Dictionary of symbol -> DataFrame with OHLCV data
            start_date: Start date for backtest
            end_date: End date for backtest
            **strategy_params: Strategy-specific parameters
            
        Returns:
            BacktestResult object with comprehensive results
        """
        try:
            self.reset()
            
            # Prepare data
            prepared_data = self._prepare_data(data, start_date, end_date)
            
            if not prepared_data:
                raise ValueError("No data available for backtest period")
            
            # Get common date range
            common_dates = None
            for symbol, df in prepared_data.items():
                if common_dates is None:
                    common_dates = df.index
                else:
                    common_dates = common_dates.intersection(df.index)
            
            if common_dates.empty:
                raise ValueError("No common dates found across symbols")
            
            # Sort dates
            common_dates = common_dates.sort_values()
            
            # Run strategy
            for date in common_dates:
                self.dates.append(date)
                
                # Get current market data
                current_data = {}
                for symbol, df in prepared_data.items():
                    current_data[symbol] = df.loc[:date]
                
                # Execute strategy
                signals = strategy_func(current_data, self.current_capital, 
                                      self.positions, **strategy_params)
                
                # Process signals
                self._process_signals(signals, current_data, date)
                
                # Update equity curve
                portfolio_value = self._calculate_portfolio_value(current_data, date)
                self.equity_curve.append(portfolio_value)
            
            # Close all positions at the end
            final_data = {}
            for symbol, df in prepared_data.items():
                final_data[symbol] = df.loc[:common_dates[-1]]
            
            self._close_all_positions(final_data, common_dates[-1])
            
            # Calculate final portfolio value
            final_portfolio_value = self._calculate_portfolio_value(final_data, common_dates[-1])
            
            # Create results
            result = self._create_backtest_result(
                strategy_func.__name__, start_date, end_date, 
                final_portfolio_value, prepared_data, common_dates
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Backtest error: {e}")
            raise
    
    def _prepare_data(self, data: Dict[str, pd.DataFrame], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """Prepare and filter data for backtest period"""
        prepared_data = {}
        
        for symbol, df in data.items():
            # Filter by date range
            mask = (df.index >= start_date) & (df.index <= end_date)
            filtered_df = df.loc[mask].copy()
            
            if not filtered_df.empty:
                # Add technical indicators
                filtered_df = self._add_technical_indicators(filtered_df)
                prepared_data[symbol] = filtered_df
        
        return prepared_data
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to data"""
        # Moving averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # RSI
        df['RSI'] = self._calculate_rsi(df['Close'], 14)
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        
        # Returns
        df['Returns'] = df['Close'].pct_change()
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _process_signals(self, signals: Dict[str, Dict], current_data: Dict[str, pd.DataFrame], date: datetime):
        """Process trading signals"""
        for symbol, signal in signals.items():
            if symbol not in current_data:
                continue
            
            action = signal.get('action', 'hold')
            quantity = signal.get('quantity', 0)
            
            if action == 'buy' and quantity > 0:
                self._execute_buy(symbol, quantity, current_data[symbol], date)
            elif action == 'sell' and quantity > 0:
                self._execute_sell(symbol, quantity, current_data[symbol], date)
    
    def _execute_buy(self, symbol: str, quantity: float, data: pd.DataFrame, date: datetime):
        """Execute buy order"""
        if data.empty:
            return
        
        current_price = data['Close'].iloc[-1]
        adjusted_price = current_price * (1 + self.slippage)
        cost = quantity * adjusted_price * (1 + self.commission)
        
        if cost <= self.current_capital:
            self.current_capital -= cost
            
            if symbol in self.positions:
                self.positions[symbol] += quantity
            else:
                self.positions[symbol] = quantity
    
    def _execute_sell(self, symbol: str, quantity: float, data: pd.DataFrame, date: datetime):
        """Execute sell order"""
        if data.empty or symbol not in self.positions:
            return
        
        available_quantity = min(quantity, self.positions[symbol])
        if available_quantity <= 0:
            return
        
        current_price = data['Close'].iloc[-1]
        adjusted_price = current_price * (1 - self.slippage)
        proceeds = available_quantity * adjusted_price * (1 - self.commission)
        
        self.current_capital += proceeds
        self.positions[symbol] -= available_quantity
        
        if self.positions[symbol] <= 0:
            del self.positions[symbol]
    
    def _close_all_positions(self, data: Dict[str, pd.DataFrame], date: datetime):
        """Close all remaining positions"""
        for symbol in list(self.positions.keys()):
            if symbol in data and not data[symbol].empty:
                self._execute_sell(symbol, self.positions[symbol], data[symbol], date)
    
    def _calculate_portfolio_value(self, data: Dict[str, pd.DataFrame], date: datetime) -> float:
        """Calculate total portfolio value"""
        total_value = self.current_capital
        
        for symbol, quantity in self.positions.items():
            if symbol in data and not data[symbol].empty:
                current_price = data[symbol]['Close'].iloc[-1]
                total_value += quantity * current_price
        
        return total_value
    
    def _create_backtest_result(self, strategy_name: str, start_date: str, end_date: str,
                              final_value: float, data: Dict[str, pd.DataFrame], 
                              dates: pd.DatetimeIndex) -> BacktestResult:
        """Create comprehensive backtest result"""
        
        # Calculate returns
        total_return = (final_value / self.initial_capital) - 1
        
        # Calculate annualized return
        days = (datetime.strptime(end_date, '%Y-%m-%d') - datetime.strptime(start_date, '%Y-%m-%d')).days
        annualized_return = (1 + total_return) ** (365 / days) - 1
        
        # Calculate volatility
        equity_series = pd.Series(self.equity_curve, index=self.dates)
        returns = equity_series.pct_change().dropna()
        volatility = returns.std() * np.sqrt(252)
        
        # Calculate Sharpe ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        sharpe_ratio = (annualized_return - risk_free_rate) / volatility if volatility > 0 else 0
        
        # Calculate maximum drawdown
        max_drawdown = self._calculate_max_drawdown(equity_series)
        
        # Calculate win rate
        trade_returns = [trade.return_pct for trade in self.trades]
        win_rate = len([r for r in trade_returns if r > 0]) / len(trade_returns) if trade_returns else 0
        
        # Calculate benchmark metrics
        benchmark_return, alpha, beta, information_ratio = self._calculate_benchmark_metrics(
            equity_series, data, dates
        )
        
        return BacktestResult(
            strategy_name=strategy_name,
            start_date=datetime.strptime(start_date, '%Y-%m-%d'),
            end_date=datetime.strptime(end_date, '%Y-%m-%d'),
            initial_capital=self.initial_capital,
            final_capital=final_value,
            total_return=total_return,
            annualized_return=annualized_return,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            total_trades=len(self.trades),
            trades=self.trades,
            equity_curve=equity_series,
            benchmark_return=benchmark_return,
            alpha=alpha,
            beta=beta,
            information_ratio=information_ratio
        )
    
    def _calculate_max_drawdown(self, equity_curve: pd.Series) -> float:
        """Calculate maximum drawdown"""
        peak = equity_curve.expanding().max()
        drawdown = (equity_curve - peak) / peak
        return drawdown.min()
    
    def _calculate_benchmark_metrics(self, equity_curve: pd.Series, data: Dict[str, pd.DataFrame], 
                                   dates: pd.DatetimeIndex) -> Tuple[float, float, float, float]:
        """Calculate benchmark comparison metrics"""
        try:
            # Use first symbol as benchmark (or S&P 500 if available)
            benchmark_symbol = list(data.keys())[0] if data else "^GSPC"
            
            if benchmark_symbol == "^GSPC" or benchmark_symbol not in data:
                # Fetch S&P 500 data
                benchmark = yf.Ticker("^GSPC")
                benchmark_data = benchmark.history(start=dates[0], end=dates[-1])
            else:
                benchmark_data = data[benchmark_symbol]
            
            if benchmark_data.empty:
                return 0, 0, 0, 0
            
            # Align dates
            benchmark_aligned = benchmark_data.reindex(dates, method='ffill')
            benchmark_returns = benchmark_aligned['Close'].pct_change().dropna()
            
            # Calculate benchmark return
            benchmark_total_return = (benchmark_aligned['Close'].iloc[-1] / benchmark_aligned['Close'].iloc[0]) - 1
            
            # Calculate strategy returns
            strategy_returns = equity_curve.pct_change().dropna()
            
            # Align returns
            common_dates = strategy_returns.index.intersection(benchmark_returns.index)
            if len(common_dates) < 2:
                return benchmark_total_return, 0, 0, 0
            
            strategy_aligned = strategy_returns.loc[common_dates]
            benchmark_aligned_returns = benchmark_returns.loc[common_dates]
            
            # Calculate alpha and beta
            covariance = np.cov(strategy_aligned, benchmark_aligned_returns)[0, 1]
            benchmark_variance = np.var(benchmark_aligned_returns)
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
            
            alpha = strategy_aligned.mean() - beta * benchmark_aligned_returns.mean()
            
            # Calculate information ratio
            excess_returns = strategy_aligned - benchmark_aligned_returns
            information_ratio = excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0
            
            return benchmark_total_return, alpha, beta, information_ratio
            
        except Exception as e:
            logger.error(f"Benchmark calculation error: {e}")
            return 0, 0, 0, 0

# Strategy implementations
class TradingStrategies:
    """Collection of trading strategies for backtesting"""
    
    @staticmethod
    def buy_and_hold_strategy(data: Dict[str, pd.DataFrame], capital: float, 
                             positions: Dict[str, float], **params) -> Dict[str, Dict]:
        """Buy and hold strategy"""
        signals = {}
        
        for symbol in data.keys():
            if symbol not in positions:
                # Buy equal amount of each stock
                allocation = capital / len(data.keys())
                current_price = data[symbol]['Close'].iloc[-1]
                quantity = allocation / current_price
                signals[symbol] = {'action': 'buy', 'quantity': quantity}
            else:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
        
        return signals
    
    @staticmethod
    def momentum_strategy(data: Dict[str, pd.DataFrame], capital: float, 
                        positions: Dict[str, float], lookback: int = 20, 
                        threshold: float = 0.02, **params) -> Dict[str, Dict]:
        """Momentum strategy based on price returns"""
        signals = {}
        
        for symbol, df in data.items():
            if len(df) < lookback + 1:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
                continue
            
            # Calculate momentum
            current_price = df['Close'].iloc[-1]
            past_price = df['Close'].iloc[-lookback-1]
            momentum = (current_price / past_price) - 1
            
            current_position = positions.get(symbol, 0)
            
            if momentum > threshold and current_position == 0:
                # Buy signal
                allocation = capital * 0.1  # 10% allocation per position
                quantity = allocation / current_price
                signals[symbol] = {'action': 'buy', 'quantity': quantity}
            elif momentum < -threshold and current_position > 0:
                # Sell signal
                signals[symbol] = {'action': 'sell', 'quantity': current_position}
            else:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
        
        return signals
    
    @staticmethod
    def mean_reversion_strategy(data: Dict[str, pd.DataFrame], capital: float, 
                              positions: Dict[str, float], lookback: int = 20,
                              threshold: float = 2.0, **params) -> Dict[str, Dict]:
        """Mean reversion strategy using Bollinger Bands"""
        signals = {}
        
        for symbol, df in data.items():
            if len(df) < lookback + 1:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
                continue
            
            current_price = df['Close'].iloc[-1]
            bb_upper = df['BB_Upper'].iloc[-1]
            bb_lower = df['BB_Lower'].iloc[-1]
            bb_middle = df['BB_Middle'].iloc[-1]
            
            current_position = positions.get(symbol, 0)
            
            # Buy when price is below lower band
            if current_price < bb_lower and current_position == 0:
                allocation = capital * 0.1
                quantity = allocation / current_price
                signals[symbol] = {'action': 'buy', 'quantity': quantity}
            # Sell when price is above upper band
            elif current_price > bb_upper and current_position > 0:
                signals[symbol] = {'action': 'sell', 'quantity': current_position}
            else:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
        
        return signals
    
    @staticmethod
    def moving_average_crossover_strategy(data: Dict[str, pd.DataFrame], capital: float,
                                        positions: Dict[str, float], fast_period: int = 20,
                                        slow_period: int = 50, **params) -> Dict[str, Dict]:
        """Moving average crossover strategy"""
        signals = {}
        
        for symbol, df in data.items():
            if len(df) < slow_period + 1:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
                continue
            
            current_price = df['Close'].iloc[-1]
            sma_fast = df['SMA_20'].iloc[-1]
            sma_slow = df['SMA_50'].iloc[-1]
            
            current_position = positions.get(symbol, 0)
            
            # Buy when fast MA crosses above slow MA
            if sma_fast > sma_slow and current_position == 0:
                allocation = capital * 0.1
                quantity = allocation / current_price
                signals[symbol] = {'action': 'buy', 'quantity': quantity}
            # Sell when fast MA crosses below slow MA
            elif sma_fast < sma_slow and current_position > 0:
                signals[symbol] = {'action': 'sell', 'quantity': current_position}
            else:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
        
        return signals
    
    @staticmethod
    def rsi_strategy(data: Dict[str, pd.DataFrame], capital: float,
                    positions: Dict[str, float], oversold: int = 30,
                    overbought: int = 70, **params) -> Dict[str, Dict]:
        """RSI-based strategy"""
        signals = {}
        
        for symbol, df in data.items():
            if len(df) < 15:  # Need enough data for RSI
                signals[symbol] = {'action': 'hold', 'quantity': 0}
                continue
            
            current_price = df['Close'].iloc[-1]
            rsi = df['RSI'].iloc[-1]
            
            current_position = positions.get(symbol, 0)
            
            # Buy when RSI is oversold
            if rsi < oversold and current_position == 0:
                allocation = capital * 0.1
                quantity = allocation / current_price
                signals[symbol] = {'action': 'buy', 'quantity': quantity}
            # Sell when RSI is overbought
            elif rsi > overbought and current_position > 0:
                signals[symbol] = {'action': 'sell', 'quantity': current_position}
            else:
                signals[symbol] = {'action': 'hold', 'quantity': 0}
        
        return signals

class BacktestAnalyzer:
    """Analyzer for backtest results"""
    
    @staticmethod
    def generate_report(result: BacktestResult) -> str:
        """Generate comprehensive backtest report"""
        report = []
        report.append("=" * 60)
        report.append("BACKTEST REPORT")
        report.append("=" * 60)
        report.append(f"Strategy: {result.strategy_name}")
        report.append(f"Period: {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}")
        report.append(f"Initial Capital: ${result.initial_capital:,.2f}")
        report.append(f"Final Capital: ${result.final_capital:,.2f}")
        report.append("")
        
        # Performance metrics
        report.append("PERFORMANCE METRICS")
        report.append("-" * 20)
        report.append(f"Total Return: {result.total_return:.2%}")
        report.append(f"Annualized Return: {result.annualized_return:.2%}")
        report.append(f"Volatility: {result.volatility:.2%}")
        report.append(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
        report.append(f"Maximum Drawdown: {result.max_drawdown:.2%}")
        report.append(f"Win Rate: {result.win_rate:.2%}")
        report.append(f"Total Trades: {result.total_trades}")
        report.append("")
        
        # Benchmark comparison
        report.append("BENCHMARK COMPARISON")
        report.append("-" * 20)
        report.append(f"Benchmark Return: {result.benchmark_return:.2%}")
        report.append(f"Alpha: {result.alpha:.4f}")
        report.append(f"Beta: {result.beta:.2f}")
        report.append(f"Information Ratio: {result.information_ratio:.2f}")
        report.append("")
        
        # Trade analysis
        if result.trades:
            report.append("TRADE ANALYSIS")
            report.append("-" * 15)
            
            winning_trades = [t for t in result.trades if t.pnl > 0]
            losing_trades = [t for t in result.trades if t.pnl < 0]
            
            if winning_trades:
                avg_win = np.mean([t.pnl for t in winning_trades])
                max_win = max([t.pnl for t in winning_trades])
                report.append(f"Average Winning Trade: ${avg_win:.2f}")
                report.append(f"Maximum Winning Trade: ${max_win:.2f}")
            
            if losing_trades:
                avg_loss = np.mean([t.pnl for t in losing_trades])
                max_loss = min([t.pnl for t in losing_trades])
                report.append(f"Average Losing Trade: ${avg_loss:.2f}")
                report.append(f"Maximum Losing Trade: ${max_loss:.2f}")
            
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    @staticmethod
    def plot_results(results: List[BacktestResult], save_path: str = None):
        """Plot backtest results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Equity curves
        ax1 = axes[0, 0]
        for result in results:
            ax1.plot(result.equity_curve.index, result.equity_curve.values, 
                    label=result.strategy_name, linewidth=2)
        ax1.set_title('Equity Curves')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True)
        
        # Returns comparison
        ax2 = axes[0, 1]
        strategies = [r.strategy_name for r in results]
        returns = [r.total_return for r in results]
        bars = ax2.bar(strategies, returns, color=['blue', 'green', 'red', 'orange'])
        ax2.set_title('Total Returns Comparison')
        ax2.set_ylabel('Total Return')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, ret in zip(bars, returns):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{ret:.1%}', ha='center', va='bottom')
        
        # Risk-Return scatter
        ax3 = axes[1, 0]
        volatilities = [r.volatility for r in results]
        annualized_returns = [r.annualized_return for r in results]
        ax3.scatter(volatilities, annualized_returns, s=100, alpha=0.7)
        
        for i, strategy in enumerate(strategies):
            ax3.annotate(strategy, (volatilities[i], annualized_returns[i]),
                        xytext=(5, 5), textcoords='offset points')
        
        ax3.set_xlabel('Volatility')
        ax3.set_ylabel('Annualized Return')
        ax3.set_title('Risk-Return Profile')
        ax3.grid(True)
        
        # Sharpe ratios
        ax4 = axes[1, 1]
        sharpe_ratios = [r.sharpe_ratio for r in results]
        bars = ax4.bar(strategies, sharpe_ratios, color=['purple', 'brown', 'pink', 'gray'])
        ax4.set_title('Sharpe Ratios')
        ax4.set_ylabel('Sharpe Ratio')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, ratio in zip(bars, sharpe_ratios):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{ratio:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

# Example usage
if __name__ == "__main__":
    # Initialize backtesting engine
    engine = BacktestingEngine(initial_capital=100000)
    
    # Fetch data for backtesting
    symbols = ["AAPL", "MSFT", "GOOGL"]
    data = {}
    
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="2y")
        data[symbol] = df
    
    # Define backtest parameters
    start_date = "2023-01-01"
    end_date = "2024-01-01"
    
    # Run different strategies
    strategies = [
        ("Buy and Hold", TradingStrategies.buy_and_hold_strategy),
        ("Momentum", TradingStrategies.momentum_strategy),
        ("Mean Reversion", TradingStrategies.mean_reversion_strategy),
        ("Moving Average Crossover", TradingStrategies.moving_average_crossover_strategy),
        ("RSI Strategy", TradingStrategies.rsi_strategy)
    ]
    
    results = []
    
    for strategy_name, strategy_func in strategies:
        print(f"Running {strategy_name} strategy...")
        
        try:
            result = engine.run_backtest(
                strategy_func, data, start_date, end_date
            )
            results.append(result)
            
            # Generate report
            report = BacktestAnalyzer.generate_report(result)
            print(f"\n{report}\n")
            
        except Exception as e:
            print(f"Error running {strategy_name}: {e}")
    
    # Plot results
    if results:
        BacktestAnalyzer.plot_results(results)
        
        # Summary comparison
        print("\nSTRATEGY COMPARISON SUMMARY")
        print("=" * 50)
        print(f"{'Strategy':<25} {'Return':<10} {'Volatility':<12} {'Sharpe':<8}")
        print("-" * 50)
        
        for result in results:
            print(f"{result.strategy_name:<25} {result.total_return:<10.2%} "
                  f"{result.volatility:<12.2%} {result.sharpe_ratio:<8.2f}")
