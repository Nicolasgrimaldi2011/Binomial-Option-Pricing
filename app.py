import streamlit as st
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from scipy.stats import norm

st.set_page_config(
 	page_title="Pricing a bet on the future",
 	page_icon="🎲",
 	layout="centered",
)

# Colors used across the app
BLUE = "#08519c"
ORANGE = "#e6550d"
GREY = "#555555"

VOL_MAX = 80    # maximum of the volatility slider, in %

st.title("How can you put a fair price on a bet about the future?")
st.markdown("""
Imagine someone sells you a **ticket**: *"In one year, you may buy one Apple share at today's price."*

- If Apple goes **up**, you use the ticket and buy cheaper than the market: you **win** the difference.
- If Apple goes **down**, you simply throw the ticket away: you **lose nothing** more than what you paid for it.

This ticket is called a **call option**. But **how much should you pay for it today**, when nobody knows where Apple will be in a year?

This page shows that you can find a **fair price without predicting the future**, using a surprisingly simple model: the **binomial tree**.
""")

# ---------- 1. Real data ----------
st.divider()
st.header("1. Our starting point: real Apple data")

st.markdown("""
To price the ticket, the model needs only **two numbers** about the stock:
- its **price today**, where everything starts;
- its **volatility**: how much the price usually moves in a year. A stock that moves a lot makes the ticket more valuable, because big gains become more likely.
""")

@st.cache_data(ttl=3600)
def load_prices():
    try:
        data = yf.download("AAPL", period="1y", auto_adjust=True)
        prices = data["Close"].squeeze()
        if len(prices) > 0:
            prices.to_csv("aapl_backup.csv")    # save a backup copy
            return prices
    except Exception:
        pass
    # Yahoo failed: use the backup file
    return pd.read_csv("aapl_backup.csv", index_col=0, parse_dates=True).squeeze("columns")
prices = load_prices()

fig = px.line(prices, title='Apple stock price over the last year')
fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Price ($)",
    showlegend=False,
    template="plotly_white",
)
fig.update_traces(
    line_color=BLUE,
    hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} $<extra></extra>",
)
st.plotly_chart(fig)

S0 = prices.iloc[-1]
returns = np.log(prices / prices.shift(1)).dropna()
sigma = returns.std() * np.sqrt(252)
col1, col2 = st.columns(2)
col1.metric("Apple price today", f"{S0:.2f} $")
col2.metric("Annual volatility", f"{sigma:.1%}")

st.markdown("""
**How we computed these numbers.** We downloaded one year of daily closing prices from Yahoo Finance, adjusted for dividends and stock splits.
For each day, we computed the **log return** ln(today's price / yesterday's price).
The standard deviation of these daily returns, multiplied by √252 (the number of trading days in a year), gives the **annual volatility**.
""")

# ---------- 2. The one-step bet ----------
st.divider()
st.header("2. The key idea: a one-step bet")

st.markdown(r"""
Let's start with a toy example. A stock costs **100 \$** today. In one year, it can only go **up to 120 \$** or **down to 90 \$**.
Our ticket lets us buy it at **100 \$**, so it pays **20 \$** if the stock goes up, and **0 \$** if it goes down. The bank pays **3%** interest.

**The trick: copy the ticket.** Buy **2/3 of a share** (66.67 \$) and borrow **58.23 \$** from the bank (we will repay 60 \$ in a year).
This portfolio costs **8.44 \$** today. In one year:

| | Stock goes up (120 \$) | Stock goes down (90 \$) |
|---|---|---|
| 2/3 of a share is worth | 80 \$ | 60 \$ |
| Repay the bank | −60 \$ | −60 \$ |
| **Portfolio** | **20 \$** | **0 \$** |
| **Ticket** | **20 \$** | **0 \$** |

The portfolio pays **exactly like the ticket** in every case, so both must cost the same today. Otherwise, someone could make money with no risk.
""")

def one_step_price(S0, u, d, K, r):
    S_up = S0 * u
    S_down = S0 * d

    # What the ticket pays in each case
    payoff_up = max(S_up - K, 0)
    payoff_down = max(S_down - K, 0)

    # Risk-neutral probability
    q = (np.exp(r) - d) / (u - d)

    # Average payoff, brought back to today
    price = np.exp(-r) * (q * payoff_up + (1 - q) * payoff_down)
    return price

price_one_step = one_step_price(100, 1.2, 0.9, 100, 0.03)
st.success(f"Fair price of the ticket: {price_one_step:.2f} $")

st.markdown("**The surprise:** we never used the probability that the stock goes up. Nobody needs to predict the future: the price is forced by the copy.")

st.subheader('The shortcut the model uses')
st.markdown(r'''
Imagine a "fair world" where the stock grows on average like the bank.
In that world, the probability of going up is q = (eʳ − d) / (u − d) = 0.435.
The ticket's average payoff is 0.435 × 20 = 8.70 \$ in one year, which is worth **8.44 \$** today: the same price.
This weighted average is what the binomial tree repeats at every node.
''')
# ---------- 3. The binomial tree ----------
st.divider()
st.header("3. The binomial tree: repeating the bet")

st.markdown("""
Real stocks don't jump to just two prices in a year. So we **cut the year into small steps**: at each step, the price goes up or down.
Each node of the tree is a small one-step bet, priced with the same shortcut, **from the end back to today**.

For Apple, the tree uses:
- **Starting price:** Apple's real price today
- **Size of the moves:** Apple's real volatility by default, which you can change with the slider. A riskier stock gives a wider tree
- **The ticket:** the right to buy Apple at today's price (rounded) in one year
- **Interest rate:** 3% per year
""")

# Inputs of the model
K = round(S0)     # strike: the ticket lets you buy at today's price (rounded)
r = 0.03          # interest rate: 3% per year
T = 1             # maturity: 1 year
col1, col2 = st.columns(2)
N = col1.slider("Number of steps", min_value=1, max_value=10, value=3)
vol_percent = col2.slider("Volatility (%)", min_value=5, max_value=VOL_MAX, value=int(round(sigma * 100)))
sigma_model = vol_percent / 100

def build_tree(S0, K, sigma, r, T, N):
    dt = T / N                              # length of one step
    u = np.exp(sigma * np.sqrt(dt))         # up factor
    d = 1 / u                               # down factor
    q = (np.exp(r * dt) - d) / (u - d)      # risk-neutral probability

    # 1. Stock prices, forward: stock[i][j] = price at step i after j ups
    stock = []
    for i in range(N + 1):
        row = []
        for j in range(i + 1):
            row.append(S0 * u**j * d**(i - j))
        stock.append(row)

    # 2. Option values, backward
    option = [None] * (N + 1)
    option[N] = [max(S - K, 0) for S in stock[N]]      # payoff at the end
    for i in range(N - 1, -1, -1):                      # from step N-1 down to 0
        row = []
        for j in range(i + 1):
            value = np.exp(-r * dt) * (q * option[i + 1][j + 1] + (1 - q) * option[i + 1][j])
            row.append(value)
        option[i] = row
    return stock, option

stock, option = build_tree(S0, K, sigma_model, r, T, N)
st.metric(f"Fair price of the ticket with {N} steps", f"{option[0][0]:.2f} $")


# ---------- 4. Drawing the tree ----------

# Flatten the tree: x = step, y = stock price
x = []
y = []
values = []
for i in range(N + 1):
    for j in range(i + 1):
        x.append(i)
        y.append(stock[i][j])
        values.append(option[i][j])

# Draw the tree
fig_tree = go.Figure()

# Layer 1: the lines (drawn first, so they stay behind the dots)
for i in range(N):                      # every step except the last one
    for j in range(i + 1):              # every node of that step
        # segment to the "down" child (i+1, j)
        fig_tree.add_trace(go.Scatter(
            x=[i, i + 1],
            y=[stock[i][j], stock[i + 1][j]],
            mode="lines",
            line=dict(color="lightgrey"),
            hoverinfo="skip",
            showlegend=False,
        ))
        # segment to the "up" child (i+1, j+1)
        fig_tree.add_trace(go.Scatter(
            x=[i, i + 1],
            y=[stock[i][j], stock[i + 1][j + 1]],
            mode="lines",
            line=dict(color="lightgrey"),
            hoverinfo="skip",
            showlegend=False,
        ))

# Layer 2: the dots
fig_tree.add_trace(go.Scatter(
    x=x,
    y=y,
    mode="markers",
    marker=dict(
        size=16,
        color=values,
        colorscale="Blues",
        showscale=True,
        colorbar=dict(title="Option value ($)"),
        line=dict(color="grey", width=1),
    ),
    customdata=values,
    hovertemplate="Stock price: %{y:.2f} $<br>Option value: %{customdata:.2f} $<extra></extra>",
    showlegend=False,
))

# Fixed y-axis: sized for the widest possible tree (at VOL_MAX), in log10 units
spread = (VOL_MAX / 100) * np.sqrt(T * N)
log_low = np.log10(S0 * np.exp(-spread))
log_high = np.log10(S0 * np.exp(spread))
pad = 0.08 * (log_high - log_low)
log_bottom = log_low - pad
log_top = log_high + pad

# Zone above the strike: where the ticket pays
fig_tree.add_hrect(
    y0=K,
    y1=10**log_top,
    fillcolor=ORANGE,
    opacity=0.07,
    line_width=0,
    layer="below",
)

# Thin strike line, behind the dots
fig_tree.add_hline(
    y=K,
    line_color=ORANGE,
    line_width=1,
    layer="below",
)

# Label in the empty top-left corner
fig_tree.add_annotation(
    x=0,
    y=log_top,
    xanchor="left",
    yanchor="top",
    text=f"Above the strike ({K} $), the ticket pays",
    showarrow=False,
    font=dict(color=ORANGE, size=13),
)

# Titles and background
fig_tree.update_layout(
    title="The binomial tree: possible stock prices and the option's value",
    xaxis_title="Step",
    xaxis_dtick=1,
    yaxis_title="Stock price ($, log scale)",
    yaxis_type="log",
    yaxis_range=[log_bottom, log_top],
    yaxis_tickvals=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    template="plotly_white",
)

st.plotly_chart(fig_tree)

st.markdown("""
**How to read the tree**
- Each dot is a possible Apple price. Time goes from left (today) to right (in one year).
- The **color** shows what the ticket is worth at that point: dark blue means valuable, pale means almost worthless.
- The orange line is the **strike**: at the end, the ticket only pays if Apple is above it.
- **Hover** over a dot to see the stock price and the ticket's value.
- The price axis is **logarithmic**: each up or down move covers the same distance, because the moves are percentages, not fixed amounts.

**Try it:** move the steps slider. With **1 step**, the tree is exactly our one-step bet.
With more steps, the tree gets finer and the price changes a little each time. Does it settle somewhere? The next section answers that.

Now move the **volatility** slider: a riskier stock spreads the tree wider, more nodes end up far above the strike, and the ticket becomes **more expensive**.
""")

# ---------- 5. Convergence to Black-Scholes ----------
st.divider()
st.header("4. More steps: closer to Black-Scholes")

st.markdown("""
What happens if we cut the year into **more and more steps**?
In 1973, Fischer Black and Myron Scholes found a formula that gives the option's price directly, as if the stock moved **continuously**, with infinitely small steps.
This **Black-Scholes formula** (which earned Scholes and Merton the Nobel Prize in Economics in 1997) is the target our tree should reach.
""")

def black_scholes(S0, K, sigma, r, T):
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return price

bs_price = black_scholes(S0, K, sigma_model, r, T)
st.metric("Black-Scholes price", f"{bs_price:.2f} $")

# Price with 1, 2, ..., 100 steps
steps_list = list(range(1, 101))
binomial_prices = []
for n in steps_list:
    _, option_n = build_tree(S0, K, sigma_model, r, T, n)
    binomial_prices.append(option_n[0][0])


fig_conv = go.Figure()

# The zig-zag: binomial price for each number of steps
fig_conv.add_trace(go.Scatter(
    x=steps_list,
    y=binomial_prices,
    mode="lines+markers",
    line=dict(color=BLUE, width=1.5),
    marker=dict(size=4),
    name="Binomial tree price",
))

# The target: Black-Scholes price
fig_conv.add_hline(
    y=bs_price,
    line_dash="dash",
    line_color=GREY,
    annotation_text=f"Black-Scholes = {bs_price:.2f} $",
)

fig_conv.update_layout(
    title="The more steps, the closer the tree gets to Black-Scholes",
    xaxis_title="Number of steps",
    yaxis_title="Option price ($)",
    template="plotly_white",
)

# The current tree (from the slider)
fig_conv.add_trace(go.Scatter(
    x=[N],
    y=[option[0][0]],
    mode="markers",
    marker=dict(size=14, color=ORANGE),  
    name=f"Your tree ({N} steps)",
))

st.plotly_chart(fig_conv)

st.markdown("""
**What you see:** with only a few steps, the tree's price jumps above and below the Black-Scholes line.
With more steps, the zig-zag **tightens** and the tree's price settles on the Black-Scholes price.

**Why the zig-zag?** The tree only "sees" a limited set of final prices.
Depending on whether a final price falls exactly on the strike or on either side of it, the tree slightly underestimates or overestimates the ticket.
With more steps, the final prices get closer together and the error disappears.

**Why it converges:** with many small up-and-down moves, the final prices of the tree follow a bell curve (the Central Limit Theorem), which is exactly what Black-Scholes assumes.
""")

# ---------- 6. Conclusion ----------
st.divider()
st.header("5. So, how can you put a fair price on a bet about the future?")

st.info("""
**You don't predict the future: you copy the bet.**
A ticket on Apple can be copied with Apple shares and money borrowed from the bank.
Since the copy pays exactly the same as the ticket, it must cost the same: that is the fair price.
""")

st.markdown("""
Three things stand out:
- **The real probability of going up never enters the price.** Two people who disagree about Apple's future still agree on the ticket's price.
- **What matters is volatility:** the more a stock moves, the more valuable the ticket.
- **A very simple model is enough:** repeating a one-step up-or-down bet, with more and more steps, gives the same price as the Black-Scholes formula.
""")

# ---------- 7. Limitations ----------
st.divider()
st.header("Limitations and assumptions")

st.markdown("""
- **Volatility comes from the past:** we estimate it from the last year of prices and assume it stays **constant**. In reality, it changes over time, especially during crises.
- **Only two moves per step:** real prices can also make sudden jumps (crashes, earnings surprises), which the tree ignores.
- **Fixed interest rate:** we assume 3% per year for the whole period.
- **A perfect market:** no transaction costs, no taxes, unlimited borrowing at the bank rate, and the possibility to buy fractions of shares.
- **A simple ticket:** a European call, which can only be used at the end (in one year). We ignore Apple's dividends.
- **The data:** prices come from Yahoo Finance through yfinance, an unofficial library. The app downloads them live, so the numbers change every day.
""")

# ---------- 8. Sources ----------
st.divider()
st.header("Sources")

st.markdown("""
- **Data:** Apple (AAPL) daily prices from [Yahoo Finance](https://finance.yahoo.com/quote/AAPL), downloaded with the [yfinance](https://github.com/ranaroussi/yfinance) Python library.
- **Binomial model:** Cox, J., Ross, S. & Rubinstein, M. (1979). *Option Pricing: A Simplified Approach.* Journal of Financial Economics.
- **Black-Scholes model:** Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy.
- **Tools:** Python, Streamlit, Plotly, NumPy, Pandas, SciPy.
""")