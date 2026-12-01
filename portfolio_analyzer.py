"""
Advanced Portfolio Analysis Module
Provides comprehensive portfolio analysis, risk assessment, and optimization capabilities
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, List, Tuple, Optional, Union
import logging
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedPortfolioAnalyzer:
    """
    Advanced portfolio analysis with risk assessment, optimization, and performance metrics
    """
    
    def __init__(self):
        self.risk_free_rate = 0.02  # 2% risk-free rate
        self.market_data = {}
        self.portfolio_data = {}
        
    def analyze_portfolio(self, symbols: List[str], weights: List[float] = None, 
                         start_date: str = None, end_date: str = None) -> Dict[str, any]:
        """
        Comprehensive portfolio analysis
        
        Args:
            symbols: List of stock symbols
            weights: Portfolio weights (if None, equal weights)
            start_date: Start date for analysis (default: 1 year ago)
            end_date: End date for analysis (default: today)
            
        Returns:
            Dictionary with comprehensive portfolio analysis
        """
        try:
            # Set default dates
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
            # Set equal weights if not provided
            if weights is None:
                weights = [1.0 / len(symbols)] * len(symbols)
            
            # Validate inputs
            if len(symbols) != len(weights):
                raise ValueError("Number of symbols must match number of weights")
            
            if abs(sum(weights) - 1.0) > 0.01:
                raise ValueError("Weights must sum to 1.0")
            
            # Fetch market data
            market_data = self._fetch_market_data(symbols, start_date, end_date)
            
            # Calculate portfolio metrics
            portfolio_metrics = self._calculate_portfolio_metrics(market_data, weights)
            
            # Risk analysis
            risk_analysis = self._analyze_portfolio_risk(market_data, weights)
            
            # Performance analysis
            performance_analysis = self._analyze_portfolio_performance(market_data, weights)
            
            # Optimization suggestions
            optimization = self._suggest_portfolio_optimization(market_data, weights)
            
            # Sector analysis
            sector_analysis = self._analyze_sector_allocation(symbols, weights)
            
            return {
                'symbols': symbols,
                'weights': weights,
                'analysis_period': f"{start_date} to {end_date}",
                'portfolio_metrics': portfolio_metrics,
                'risk_analysis': risk_analysis,
                'performance_analysis': performance_analysis,
                'optimization_suggestions': optimization,
                'sector_analysis': sector_analysis,
                'market_data': market_data,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Portfolio analysis error: {e}")
            return {'error': str(e)}
    
    def _fetch_market_data(self, symbols: List[str], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """Fetch market data for all symbols"""
        market_data = {}
        
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(start=start_date, end=end_date)
                
                if data.empty:
                    logger.warning(f"No data found for {symbol}")
                    continue
                
                # Calculate returns
                data['Returns'] = data['Close'].pct_change()
                data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
                
                market_data[symbol] = data
                
            except Exception as e:
                logger.error(f"Error fetching data for {symbol}: {e}")
        
        return market_data
    
    def _calculate_portfolio_metrics(self, market_data: Dict[str, pd.DataFrame], weights: List[float]) -> Dict[str, any]:
        """Calculate comprehensive portfolio metrics"""
        try:
            # Get common date range
            common_dates = None
            for symbol, data in market_data.items():
                if common_dates is None:
                    common_dates = data.index
                else:
                    common_dates = common_dates.intersection(data.index)
            
            if common_dates.empty:
                return {'error': 'No common dates found'}
            
            # Calculate portfolio returns
            portfolio_returns = pd.Series(0, index=common_dates)
            
            for i, (symbol, data) in enumerate(market_data.items()):
                symbol_returns = data.loc[common_dates, 'Returns'].fillna(0)
                portfolio_returns += weights[i] * symbol_returns
            
            # Basic metrics
            total_return = (1 + portfolio_returns).prod() - 1
            annualized_return = (1 + total_return) ** (252 / len(portfolio_returns)) - 1
            volatility = portfolio_returns.std() * np.sqrt(252)
            sharpe_ratio = (annualized_return - self.risk_free_rate) / volatility
            
            # Additional metrics
            max_drawdown = self._calculate_max_drawdown(portfolio_returns)
            var_95 = np.percentile(portfolio_returns, 5)
            var_99 = np.percentile(portfolio_returns, 1)
            
            # Skewness and Kurtosis
            skewness = stats.skew(portfolio_returns.dropna())
            kurtosis = stats.kurtosis(portfolio_returns.dropna())
            
            return {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'var_95': var_95,
                'var_99': var_99,
                'skewness': skewness,
                'kurtosis': kurtosis,
                'positive_days': (portfolio_returns > 0).sum(),
                'negative_days': (portfolio_returns < 0).sum(),
                'win_rate': (portfolio_returns > 0).mean()
            }
            
        except Exception as e:
            logger.error(f"Portfolio metrics calculation error: {e}")
            return {'error': str(e)}
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def _analyze_portfolio_risk(self, market_data: Dict[str, pd.DataFrame], weights: List[float]) -> Dict[str, any]:
        """Analyze portfolio risk factors"""
        try:
            # Calculate correlation matrix
            returns_data = {}
            for symbol, data in market_data.items():
                returns_data[symbol] = data['Returns'].fillna(0)
            
            returns_df = pd.DataFrame(returns_data)
            correlation_matrix = returns_df.corr()
            
            # Calculate portfolio variance
            cov_matrix = returns_df.cov() * 252  # Annualized
            portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            # Risk decomposition
            risk_contribution = {}
            for i, symbol in enumerate(market_data.keys()):
                marginal_risk = np.dot(cov_matrix.iloc[i], weights) / portfolio_volatility
                risk_contribution[symbol] = weights[i] * marginal_risk
            
            # Diversification ratio
            weighted_avg_vol = sum(weights[i] * returns_df.iloc[:, i].std() * np.sqrt(252) 
                                 for i in range(len(weights)))
            diversification_ratio = weighted_avg_vol / portfolio_volatility
            
            # Concentration risk
            concentration_risk = sum(w**2 for w in weights)  # Herfindahl index
            
            return {
                'portfolio_volatility': portfolio_volatility,
                'correlation_matrix': correlation_matrix.to_dict(),
                'risk_contribution': risk_contribution,
                'diversification_ratio': diversification_ratio,
                'concentration_risk': concentration_risk,
                'effective_number_of_stocks': 1 / concentration_risk,
                'risk_level': self._assess_risk_level(portfolio_volatility)
            }
            
        except Exception as e:
            logger.error(f"Risk analysis error: {e}")
            return {'error': str(e)}
    
    def _assess_risk_level(self, volatility: float) -> str:
        """Assess portfolio risk level based on volatility"""
        if volatility < 0.15:
            return "Low"
        elif volatility < 0.25:
            return "Medium"
        else:
            return "High"
    
    def _analyze_portfolio_performance(self, market_data: Dict[str, pd.DataFrame], weights: List[float]) -> Dict[str, any]:
        """Analyze portfolio performance against benchmarks"""
        try:
            # Calculate portfolio returns
            common_dates = None
            for symbol, data in market_data.items():
                if common_dates is None:
                    common_dates = data.index
                else:
                    common_dates = common_dates.intersection(data.index)
            
            portfolio_returns = pd.Series(0, index=common_dates)
            for i, (symbol, data) in enumerate(market_data.items()):
                symbol_returns = data.loc[common_dates, 'Returns'].fillna(0)
                portfolio_returns += weights[i] * symbol_returns
            
            # Benchmark comparison (S&P 500)
            benchmark = yf.Ticker("^GSPC")
            benchmark_data = benchmark.history(start=common_dates[0], end=common_dates[-1])
            benchmark_returns = benchmark_data['Close'].pct_change().fillna(0)
            
            # Align dates
            aligned_dates = portfolio_returns.index.intersection(benchmark_returns.index)
            portfolio_aligned = portfolio_returns.loc[aligned_dates]
            benchmark_aligned = benchmark_returns.loc[aligned_dates]
            
            # Performance metrics
            portfolio_cumulative = (1 + portfolio_aligned).cumprod()
            benchmark_cumulative = (1 + benchmark_aligned).cumprod()
            
            # Alpha and Beta calculation
            excess_returns = portfolio_aligned - benchmark_aligned
            beta = np.cov(portfolio_aligned, benchmark_aligned)[0, 1] / np.var(benchmark_aligned)
            alpha = portfolio_aligned.mean() - beta * benchmark_aligned.mean()
            
            # Tracking error
            tracking_error = excess_returns.std() * np.sqrt(252)
            
            # Information ratio
            information_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
            
            # Relative performance
            relative_performance = (portfolio_cumulative.iloc[-1] / benchmark_cumulative.iloc[-1] - 1) * 100
            
            return {
                'portfolio_cumulative_return': portfolio_cumulative.iloc[-1] - 1,
                'benchmark_cumulative_return': benchmark_cumulative.iloc[-1] - 1,
                'relative_performance': relative_performance,
                'alpha': alpha * 252,  # Annualized
                'beta': beta,
                'tracking_error': tracking_error,
                'information_ratio': information_ratio,
                'outperformance': relative_performance > 0
            }
            
        except Exception as e:
            logger.error(f"Performance analysis error: {e}")
            return {'error': str(e)}
    
    def _suggest_portfolio_optimization(self, market_data: Dict[str, pd.DataFrame], current_weights: List[float]) -> Dict[str, any]:
        """Suggest portfolio optimization improvements"""
        try:
            # Calculate current metrics
            current_metrics = self._calculate_portfolio_metrics(market_data, current_weights)
            
            # Prepare data for optimization
            returns_data = {}
            for symbol, data in market_data.items():
                returns_data[symbol] = data['Returns'].fillna(0)
            
            returns_df = pd.DataFrame(returns_data)
            mean_returns = returns_df.mean() * 252  # Annualized
            cov_matrix = returns_df.cov() * 252  # Annualized
            
            # Markowitz optimization
            optimal_weights = self._markowitz_optimization(mean_returns, cov_matrix)
            
            # Risk parity optimization
            risk_parity_weights = self._risk_parity_optimization(cov_matrix)
            
            # Calculate expected improvements
            optimal_metrics = self._calculate_portfolio_metrics(market_data, optimal_weights)
            risk_parity_metrics = self._calculate_portfolio_metrics(market_data, risk_parity_weights)
            
            suggestions = []
            
            # Compare Sharpe ratios
            if optimal_metrics.get('sharpe_ratio', 0) > current_metrics.get('sharpe_ratio', 0):
                suggestions.append({
                    'type': 'Sharpe Ratio Optimization',
                    'current_sharpe': current_metrics.get('sharpe_ratio', 0),
                    'optimal_sharpe': optimal_metrics.get('sharpe_ratio', 0),
                    'improvement': optimal_metrics.get('sharpe_ratio', 0) - current_metrics.get('sharpe_ratio', 0),
                    'suggested_weights': dict(zip(market_data.keys(), optimal_weights))
                })
            
            # Risk parity suggestion
            if risk_parity_metrics.get('volatility', 0) < current_metrics.get('volatility', 0):
                suggestions.append({
                    'type': 'Risk Parity',
                    'current_volatility': current_metrics.get('volatility', 0),
                    'risk_parity_volatility': risk_parity_metrics.get('volatility', 0),
                    'volatility_reduction': current_metrics.get('volatility', 0) - risk_parity_metrics.get('volatility', 0),
                    'suggested_weights': dict(zip(market_data.keys(), risk_parity_weights))
                })
            
            return {
                'current_metrics': current_metrics,
                'optimization_suggestions': suggestions,
                'optimal_weights': dict(zip(market_data.keys(), optimal_weights)),
                'risk_parity_weights': dict(zip(market_data.keys(), risk_parity_weights))
            }
            
        except Exception as e:
            logger.error(f"Optimization suggestion error: {e}")
            return {'error': str(e)}
    
    def _markowitz_optimization(self, mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> np.ndarray:
        """Markowitz mean-variance optimization"""
        n_assets = len(mean_returns)
        
        def objective(weights):
            portfolio_return = np.dot(weights, mean_returns)
            portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
            return -portfolio_return / np.sqrt(portfolio_variance)  # Negative Sharpe ratio
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n_assets))
        
        initial_weights = np.array([1.0 / n_assets] * n_assets)
        
        result = minimize(objective, initial_weights, method='SLSQP', 
                        bounds=bounds, constraints=constraints)
        
        return result.x if result.success else initial_weights
    
    def _risk_parity_optimization(self, cov_matrix: pd.DataFrame) -> np.ndarray:
        """Risk parity optimization"""
        n_assets = len(cov_matrix)
        
        def objective(weights):
            portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
            risk_contributions = np.array([weights[i] * np.dot(cov_matrix.iloc[i], weights) 
                                         for i in range(n_assets)])
            risk_contributions = risk_contributions / portfolio_variance
            
            # Minimize sum of squared deviations from equal risk contribution
            equal_risk_contribution = 1.0 / n_assets
            return np.sum((risk_contributions - equal_risk_contribution) ** 2)
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n_assets))
        
        initial_weights = np.array([1.0 / n_assets] * n_assets)
        
        result = minimize(objective, initial_weights, method='SLSQP', 
                        bounds=bounds, constraints=constraints)
        
        return result.x if result.success else initial_weights
    
    def _analyze_sector_allocation(self, symbols: List[str], weights: List[float]) -> Dict[str, any]:
        """Analyze sector allocation of the portfolio"""
        try:
            sector_allocation = {}
            
            for symbol, weight in zip(symbols, weights):
                try:
                    ticker = yf.Ticker(symbol)
                    info = ticker.info
                    sector = info.get('sector', 'Unknown')
                    
                    if sector in sector_allocation:
                        sector_allocation[sector] += weight
                    else:
                        sector_allocation[sector] = weight
                        
                except Exception as e:
                    logger.warning(f"Could not get sector info for {symbol}: {e}")
                    if 'Unknown' in sector_allocation:
                        sector_allocation['Unknown'] += weight
                    else:
                        sector_allocation['Unknown'] = weight
            
            # Calculate concentration metrics
            sector_weights = list(sector_allocation.values())
            concentration = sum(w**2 for w in sector_weights)
            effective_sectors = 1 / concentration
            
            return {
                'sector_allocation': sector_allocation,
                'concentration_index': concentration,
                'effective_number_of_sectors': effective_sectors,
                'diversification_score': min(effective_sectors / len(sector_allocation), 1.0),
                'top_sector': max(sector_allocation.items(), key=lambda x: x[1])[0],
                'top_sector_weight': max(sector_allocation.values())
            }
            
        except Exception as e:
            logger.error(f"Sector analysis error: {e}")
            return {'error': str(e)}
    
    def backtest_strategy(self, symbols: List[str], strategy: str = "buy_and_hold", 
                         start_date: str = None, end_date: str = None) -> Dict[str, any]:
        """
        Backtest a portfolio strategy
        
        Args:
            symbols: List of stock symbols
            strategy: Strategy to backtest ("buy_and_hold", "rebalance_monthly", "momentum")
            start_date: Start date for backtest
            end_date: End date for backtest
            
        Returns:
            Dictionary with backtest results
        """
        try:
            # Set default dates
            if end_date is None:
                end_date = datetime.now().strftime('%Y-%m-%d')
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
            # Fetch data
            market_data = self._fetch_market_data(symbols, start_date, end_date)
            
            if strategy == "buy_and_hold":
                return self._backtest_buy_and_hold(market_data)
            elif strategy == "rebalance_monthly":
                return self._backtest_rebalance_monthly(market_data)
            elif strategy == "momentum":
                return self._backtest_momentum(market_data)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
                
        except Exception as e:
            logger.error(f"Backtest error: {e}")
            return {'error': str(e)}
    
    def _backtest_buy_and_hold(self, market_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """Backtest buy and hold strategy"""
        # Equal weight portfolio
        weights = [1.0 / len(market_data)] * len(market_data)
        
        # Calculate portfolio returns
        common_dates = None
        for symbol, data in market_data.items():
            if common_dates is None:
                common_dates = data.index
            else:
                common_dates = common_dates.intersection(data.index)
        
        portfolio_returns = pd.Series(0, index=common_dates)
        for i, (symbol, data) in enumerate(market_data.items()):
            symbol_returns = data.loc[common_dates, 'Returns'].fillna(0)
            portfolio_returns += weights[i] * symbol_returns
        
        # Calculate metrics
        total_return = (1 + portfolio_returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(portfolio_returns)) - 1
        volatility = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = (annualized_return - self.risk_free_rate) / volatility
        
        return {
            'strategy': 'Buy and Hold',
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'portfolio_returns': portfolio_returns,
            'weights': dict(zip(market_data.keys(), weights))
        }
    
    def _backtest_rebalance_monthly(self, market_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """Backtest monthly rebalancing strategy"""
        # This is a simplified version - in practice, you'd implement proper rebalancing
        return self._backtest_buy_and_hold(market_data)
    
    def _backtest_momentum(self, market_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """Backtest momentum strategy"""
        # This is a simplified version - in practice, you'd implement proper momentum signals
        return self._backtest_buy_and_hold(market_data)
    
    def generate_portfolio_report(self, analysis_results: Dict[str, any]) -> str:
        """Generate a comprehensive portfolio report"""
        try:
            report = []
            report.append("=" * 60)
            report.append("PORTFOLIO ANALYSIS REPORT")
            report.append("=" * 60)
            report.append(f"Analysis Date: {analysis_results.get('timestamp', 'N/A')}")
            report.append(f"Analysis Period: {analysis_results.get('analysis_period', 'N/A')}")
            report.append("")
            
            # Portfolio Overview
            report.append("PORTFOLIO OVERVIEW")
            report.append("-" * 20)
            symbols = analysis_results.get('symbols', [])
            weights = analysis_results.get('weights', [])
            for symbol, weight in zip(symbols, weights):
                report.append(f"{symbol}: {weight:.2%}")
            report.append("")
            
            # Performance Metrics
            metrics = analysis_results.get('portfolio_metrics', {})
            if metrics:
                report.append("PERFORMANCE METRICS")
                report.append("-" * 20)
                report.append(f"Total Return: {metrics.get('total_return', 0):.2%}")
                report.append(f"Annualized Return: {metrics.get('annualized_return', 0):.2%}")
                report.append(f"Volatility: {metrics.get('volatility', 0):.2%}")
                report.append(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
                report.append(f"Max Drawdown: {metrics.get('max_drawdown', 0):.2%}")
                report.append(f"Win Rate: {metrics.get('win_rate', 0):.2%}")
                report.append("")
            
            # Risk Analysis
            risk = analysis_results.get('risk_analysis', {})
            if risk:
                report.append("RISK ANALYSIS")
                report.append("-" * 15)
                report.append(f"Portfolio Volatility: {risk.get('portfolio_volatility', 0):.2%}")
                report.append(f"Risk Level: {risk.get('risk_level', 'N/A')}")
                report.append(f"Diversification Ratio: {risk.get('diversification_ratio', 0):.2f}")
                report.append(f"Effective Number of Stocks: {risk.get('effective_number_of_stocks', 0):.1f}")
                report.append("")
            
            # Sector Analysis
            sector = analysis_results.get('sector_analysis', {})
            if sector:
                report.append("SECTOR ALLOCATION")
                report.append("-" * 18)
                allocation = sector.get('sector_allocation', {})
                for sector_name, weight in allocation.items():
                    report.append(f"{sector_name}: {weight:.2%}")
                report.append(f"Diversification Score: {sector.get('diversification_score', 0):.2f}")
                report.append("")
            
            # Optimization Suggestions
            optimization = analysis_results.get('optimization_suggestions', {})
            suggestions = optimization.get('optimization_suggestions', [])
            if suggestions:
                report.append("OPTIMIZATION SUGGESTIONS")
                report.append("-" * 25)
                for suggestion in suggestions:
                    report.append(f"• {suggestion.get('type', 'N/A')}")
                    if 'improvement' in suggestion:
                        report.append(f"  Expected Improvement: {suggestion['improvement']:.2f}")
                report.append("")
            
            report.append("=" * 60)
            
            return "\n".join(report)
            
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            return f"Error generating report: {str(e)}"

# Example usage
if __name__ == "__main__":
    # Initialize portfolio analyzer
    analyzer = AdvancedPortfolioAnalyzer()
    
    # Analyze a sample portfolio
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    weights = [0.3, 0.25, 0.2, 0.15, 0.1]
    
    # Perform analysis
    results = analyzer.analyze_portfolio(symbols, weights)
    
    # Generate report
    report = analyzer.generate_portfolio_report(results)
    print(report)
    
    # Backtest strategy
    backtest_results = analyzer.backtest_strategy(symbols, "buy_and_hold")
    print(f"\nBacktest Results: {backtest_results.get('total_return', 0):.2%} total return")
