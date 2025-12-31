import yfinance as yf
import pandas as pd
import numpy as np
import joblib

# LOAD ARTIFACTS
model = joblib.load('Model/financial_risk_model.pkl')
le_ticker = joblib.load('Model/ticker_encoder.pkl')
le_risk = joblib.load('Model/risk_label_encoder.pkl')

def get_portfolio_risk_analysis(assets_dict, year=2025):
    """
    assets_dict: {"TICKER": WEIGHT} e.g., {"AAPL": 0.6, "TSLA": 0.4}
    """
    all_returns = pd.DataFrame()
    individual_results = {}
    
    # --- Step A: Fetch & Process Each Asset ---
    for ticker, weight in assets_dict.items():
        df = yf.download(ticker, start=f"{year}-01-01", progress=False)
        rets = df['Close'].pct_change().dropna()
        all_returns[ticker] = rets
        
        # Individual KPI calculation for XAI
        vol = float(rets.std() * np.sqrt(252))
        individual_results[ticker] = {"weight": weight, "vol": vol}

    # --- Step B: Calculate PORTFOLIO (Combined) KPIs ---
    weights = np.array(list(assets_dict.values()))
    # Portfolio Daily Returns
    port_returns = all_returns.dot(weights)
    
    port_vol = float(port_returns.std() * np.sqrt(252))
    port_mean_ret = float(port_returns.mean())
    port_sharpe = (port_mean_ret * 252 - 0.02) / port_vol if port_vol > 0 else 0
    
    port_cum_rets = (1 + port_returns).cumprod()
    port_max_dd = float(((port_cum_rets - port_cum_rets.cummax()) / port_cum_rets.cummax()).min())

    # --- Step C: Portfolio Prediction ---
    # We use a 'Synthetic' ticker encoding (e.g., mean of tickers or a placeholder)
    # Most models use a neutral '0' or 'Market' index for portfolio-level encoding
    placeholder_ticker = 0 
    
    X_portfolio = pd.DataFrame([[
        placeholder_ticker, port_vol, port_sharpe, port_max_dd
    ]], columns=['ticker_encoded', 'volatility', 'sharpe_ratio', 'max_drawdown'])

    port_prediction_id = model.predict(X_portfolio)[0]
    port_risk_label = le_risk.inverse_transform([port_prediction_id])[0]
    port_probs = model.predict_proba(X_portfolio)[0]

    # --- Step D: XAI Per Asset & Combined ---
    return {
        "portfolio_overall": {
            "risk_label": port_risk_label.upper(),
            "confidence": f"{np.max(port_probs):.2%}",
            "metrics": {"vol": port_vol, "sharpe": port_sharpe, "max_dd": port_max_dd}
        },
        "contribution_analysis": {
            ticker: {
                "risk_contribution": f"{(data['vol'] * data['weight'] / port_vol):.2%}",
                "individual_vol": f"{data['vol']:.2%}"
            } for ticker, data in individual_results.items()
        },
        "xai_summary": f"The portfolio is {port_risk_label.upper()} primarily because " + 
                       (f"of high combined volatility ({port_vol:.2%})." if port_vol > 0.3 else "of stable asset correlations.")
    }


if __name__ == "__main__":
    # --- EXAMPLE USAGE ---
    my_portfolio = {"AAPL": 0.5, "NVDA": 0.3, "BTC-USD": 0.2}
    result = get_portfolio_risk_analysis(my_portfolio)
    print(result)