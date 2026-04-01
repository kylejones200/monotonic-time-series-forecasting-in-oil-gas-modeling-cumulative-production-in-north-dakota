# Monotonic Time Series Forecasting in Oil & Gas: Modeling Cumulative Production in North Dakota... In oil and gas, well production data follows a fundamental rule:
cumulative production never decreases. Once oil, gas, or water is...

::::::::::::::::::::::::::::### Monotonic Time Series Forecasting in Oil & Gas: Modeling Cumulative Production in North Dakota Wells 

In oil and gas, well production data follows a fundamental rule:
**cumulative production never decreases**. Once oil, gas, or water is
produced, it is never un-produced. This makes cumulative production a
**monotonic time series**, an ideal use case for constrained forecasting
methods.

With a dataset containing about **45,000 unique wells** from North
Dakota, the challenge isn't just forecasting individual wells but
building a **scalable model** that captures production behavior across
thousands of wells. This article walks through the process, from
understanding monotonic forecasting to implementing a model that
respects production constraints.

### Understanding Monotonic Forecasting in Oil & Gas
Cumulative production curves are inherently **non-decreasing**. A well
starts producing, ramps up, and then enters a decline phase. Production
might slow, but cumulative output **never drops** unless there's a data
reporting error.

Traditional forecasting models often **fail to enforce monotonicity**,
leading to unrealistic negative corrections. This happens when models
overfit to noise, or when simple polynomial regressions capture
short-term fluctuations instead of long-term trends. By explicitly
enforcing monotonicity, we build a more **physically consistent** model.

### Why Monotonicity Matters in Oil & Gas
1.  [**Reserves Estimation** --- Predicting **ultimate recovery (EUR)**
    depends on cumulative trends.]
2.  [**Production Forecasting** --- Operators need **realistic
    projections** without artificial dips.]
3.  [**Data Integrity** --- Enforcing monotonicity helps **identify data
    quality issues**.]
::::### The Hierarchical Nature of Well Production Data 

North Dakota's well data isn't just a flat dataset. It exists in a
**hierarchical structure**:

- **Field Level** → Large regions of grouped wells.
- **Operator Level** → Different companies managing wells.
- **Pad Level** → Wells drilled in the same location.
- **Well Level** → The individual time series of production.

Each well follows a unique trajectory, but wells in the same **field or
operated by the same company** often share trends. This hierarchy
suggests that a **global forecasting model** should capture both:

- **Macro-trends** (field-wide or operator-wide patterns).
- **Micro-trends** (well-specific production characteristics).

To model this effectively, we use a **hybrid approach** that leverages
both global trends and individual well histories.
::::### Building a Monotonic Forecasting Model 

We'll use **non-decreasing splines** and **constrained regression** to
ensure forecasts respect monotonicity. The key steps:

1.  [**Load the dataset** --- 45,000 wells, each with cumulative
    production over time.]
2.  [**Ensure data integrity** --- Remove wells with reporting
    errors.]
3.  [**Apply a smoothing function** --- Use a monotonic spline or
    constrained regression.]
4.  [**Train a scalable model** --- A hierarchical approach with a
    global backbone.]

Let's walk through the Python implementation.
::::### Step 1: Load and Prepare the Data 

We assume the dataset has:

- `Well_ID`: Unique identifier for each
  well.
- `Date`: The production date.
- `Cumulative_Oil`: Total oil produced
  (barrels).
- `Cumulative_Gas`: Total gas produced
  (MCF).
- `Cumulative_Water`: Total water
  produced (barrels).

#### Load the dataset



::::### Step 2: Identify and Fix Data Anomalies 

We check for **non-monotonic trends**, where cumulative production
decreases (indicating data errors).

#### Detect drops in cumulative production


::::### Step 3: Apply a Monotonic Smoothing Model 

A **monotonic spline** ensures that the forecast curve remains
increasing while capturing production trends.

#### Fit a Monotonic Spline





::::### Step 4: Scale Up to All Wells 

A single well forecast is useful, but we need **a scalable approach**
for 45,000 wells. We can use **monotonic deep learning models** like
constrained **LSTMs** or **Bayesian Hierarchical Models**.

One approach:

- **Train a deep learning model** (e.g., LSTM) to capture field-wide
  trends.
- **Apply monotonic constraints** to ensure non-decreasing
  outputs.
- **Fine-tune per well** using transfer learning.

#### Hierarchical Time Series Model (Future Work)


::::### Key Takeaways 

1.  [**Cumulative production is a perfect example of a monotonic time
    series.**]
2.  [**Monotonic constraints improve forecast accuracy by preventing
    unrealistic dips.**]
3.  [**Splines and constrained models provide interpretable,
    physics-informed forecasts.**]
4.  [**Hierarchical modeling allows us to scale from individual wells to
    field-wide predictions.**]

With 45,000 wells, **monotonic deep learning models** combined with
domain constraints offer a powerful way to model oil production.

\
::::::::::::::::::::::::::::::::::::[View original.](https://medium.com/p/8f59007b2ea9)
