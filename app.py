import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & ADVANCED UI/UX (CSS)
# -----------------------------------------------------------------------------
st.set_page_config(layout="wide", page_title="EcoPred: Economic Value Research", page_icon="📊")

# Custom CSS for Sidebar, Headers, and Tables
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0E1117;
    }
    
    /* SIDEBAR STYLING - Gradient & Spacing */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #1F2937 100%);
        border-right: 1px solid #374151;
    }
    
    /* HEADERS */
    h1 { color: #F3F4F6; font-family: 'Helvetica Neue', sans-serif; font-weight: 700; }
    h2 { color: #60A5FA; border-bottom: 2px solid #374151; padding-bottom: 10px; }
    h3 { color: #E5E7EB; margin-top: 20px; }
    
    /* CUSTOM CARDS for Context */
    .info-card {
        background-color: #1F2937;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    /* METRIC VALUE COLORS */
    div[data-testid="stMetricValue"] {
        color: #34D399; /* Emerald Green */
    }
    
    /* TABLE STYLING */
    thead tr th:first-child { display:none }
    tbody th { display:none }
    
    /* RESPONSIVE IMAGES */
    img {
        border-radius: 10px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA ENGINE (Logic)
# -----------------------------------------------------------------------------
@st.cache_data
def get_data(source_type, uploaded_file, n_samples=1000, noise=0.1):
    """
    Generates synthetic retail data or loads user CSV.
    """
    if source_type == "Upload CSV" and uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            # Remove duplicate columns to prevent shape errors
            df = df.loc[:, ~df.columns.duplicated()]
            required_cols = ['Price', 'Marketing', 'Competitor_Price']
            
            # Smart Target Detection
            target_col = None
            if 'Target' in df.columns: target_col = 'Target'
            elif 'Observed_Demand' in df.columns: target_col = 'Observed_Demand'
            
            if not all(col in df.columns for col in required_cols) or target_col is None:
                st.error(f"CSV Error: File must contain {required_cols} and a Target column.")
                return None
            
            df['Observed_Demand'] = df[target_col]
            return df
        except Exception as e:
            st.error(f"Error reading file: {e}")
            return None
            
    else: # SIMULATION MODE
        np.random.seed(42)
        days = pd.date_range(start='2024-01-01', periods=n_samples)
        
        # Indian Market Context (Values in Rupees)
        price = np.random.uniform(500, 5000, n_samples) 
        marketing = np.random.uniform(10000, 100000, n_samples)
        comp_price = price * np.random.uniform(0.9, 1.1, n_samples)
        
        # True demand logic
        true_demand = (200000 / price) + (marketing / 500) - (comp_price * 0.2) + np.random.normal(0, 15, n_samples)
        true_demand = np.maximum(true_demand, 0)
        
        # Observed demand (what the model sees)
        observed_demand = true_demand + np.random.normal(0, 100 * noise, n_samples)
        
        return pd.DataFrame({
            'Date': days,
            'Price': price,
            'Marketing': marketing,
            'Competitor_Price': comp_price,
            'True_Demand': true_demand, 
            'Observed_Demand': observed_demand,
            'Target': observed_demand 
        })

def calculate_roi_metrics(y_true, y_pred, price, margin, holding_cost_pct, adoption_rate=1.0):
    """
    Calculates Financial KPIs using INR.
    Uses .ravel() to fix shape mismatch bugs.
    """
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()
    price = np.array(price).ravel()
    
    diff = y_pred - y_true
    overstock_cost = np.sum(np.maximum(0, diff) * price * holding_cost_pct)
    opportunity_cost = np.sum(np.maximum(0, -diff) * price * margin)
    total_error_cost = overstock_cost + opportunity_cost
    potential_profit = np.sum(y_true * price * margin)
    
    realized_net_profit = (potential_profit - total_error_cost) * adoption_rate
    
    return realized_net_profit, overstock_cost, opportunity_cost

def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 EcoPred Analytics")
    st.markdown("M.Tech Research Project")
    st.markdown("---")
    
    # Navigation
    page = st.radio("Navigate Module:", 
        ["Project Overview", "1. Value Function (Adoption)", "2. Viability Threshold", "3. Lifecycle Impact"])
    
    st.markdown("---")
    st.markdown("### ⚙️ Data Configuration")
    data_source = st.selectbox("Select Data Mode:", ["Simulation (Synthetic)", "Upload CSV"])
    
    uploaded_file = None
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload .csv", type=['csv'])
        
    st.markdown("---")
    st.info("Need sample data?")
    sample_df = get_data("Simulation", None, n_samples=500)
    st.download_button("Download Sample CSV", data=convert_df_to_csv(sample_df), file_name='sample_data.csv', mime='text/csv')

# -----------------------------------------------------------------------------
# 4. MAIN PAGE LOGIC
# -----------------------------------------------------------------------------

# --- PAGE: OVERVIEW ---
if page == "Project Overview":
    st.title("Evaluating the Economic Value of Predictions")
    st.markdown("**Research Topic:** Applied Intelligence & Economic Informatics")
    
    # 1. Visual Representation Section
    st.markdown("### 1. Conceptual Visuals")
    st.write("These visuals represent the core transformation this project addresses: moving from raw chaos to structured economic value.")
    
    col_vis1, col_vis2 = st.columns(2)
    with col_vis1:
        st.markdown("**Left Image: The Problem.** Represents the gap between Data Science (graphs) and Finance (money). Often, good graphs don't equal good profit.")
        st.image("https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=800&h=500", use_container_width=True)
    with col_vis2:
        st.markdown("**Right Image: The Solution.** Represents the 'Bridge'. Our framework connects prediction errors directly to Profit & Loss statements.")
        st.image("https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=800&h=500", use_container_width=True)

    st.markdown("---")

    # 2. Literature Review Tables
    st.markdown("### 2. Literature Review")
    
    st.markdown("#### Table A: Core Reference Papers")
    st.write("We have selected these key papers as the foundation for our research.")
    
    papers_data = {
        "Paper Title": [
            "Predictive Analytics for Business Strategy (2025)",
            "Machine Learning in SME Business Models (2023)",
            "Economic Value of Business Cycle Forecasts (2018)",
            "Assessment of Economic Impact of Errors (2024)",
            "Data Lifecycle: The 8 Stages (2024)"
        ],
        "Author/Source": ["Arun Adwani", "Costa-Climent et al.", "J. Döpke", "Science Direct", "KNIME"],
        "Key Contribution": [
            "Links ML to strategy.", "Explains Business Models.", "Compares Forecast vs Value.", "Quantifies Error Costs.", "Defines Data Stages."
        ]
    }
    st.table(pd.DataFrame(papers_data))
    
    st.markdown("#### Table B: Gap Analysis & Our Solution")
    st.write("This table defines exactly what was missing in the papers above and how this project fixes it.")
    
    gap_data = {
        "Research Gap (The Problem)": [
            "Papers discuss 'Value' abstractly but don't link Accuracy % to INR mathematically.",
            "Papers focus on ROI but ignore the 'Cost of Compute' & Implementation complexity.",
            "Lifecycle papers exist, but don't measure the financial loss caused by dirty data."
        ],
        "Our Project Solution (Novelty)": [
            "**Objective 1:** Created a TEV (Total Economic Value) formula including Human Adoption rates.",
            "**Objective 2:** Developed a 'Viability Threshold' calculator to compare Simple vs Complex models.",
            "**Objective 3:** An experiment comparing Clean vs Dirty data to put a price tag on Data Engineering."
        ]
    }
    st.table(pd.DataFrame(gap_data))

    st.markdown("---")

    # 3. Methodology & Tech Stack
    st.markdown("### 3. Methodology & Tech Stack")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **🛠 Tech Stack:**
        * **Python:** Core logic and calculation engine.
        * **Streamlit:** For creating the interactive Research Dashboard.
        * **Scikit-Learn:** To train the Machine Learning models.
        * **Plotly:** For interactive financial visualization.
        """)
    with c2:
        st.markdown("""
        **🤖 Models Used & Why:**
        * **Linear Regression:** Chosen as the *Baseline*. It represents "Cheap, Simple, Explainable" AI.
        * **Random Forest:** Chosen as the *Challenger*. It represents "Complex, Expensive, Black-box" AI.
        * *Why?* Comparing these two allows us to prove the "Viability Threshold" (Objective 2).
        """)

    # 4. Data Strategy
    st.markdown("### 4. Data Strategy (Two-Source Approach)")
    st.markdown("""
    <div class='info-card'>
    <b>Why do we use both Simulation and CSV Upload?</b><br>
    1. <b>Simulation (Synthetic Data):</b> Required for <i>Objective 3 (Data Lifecycle)</i>. To scientifically prove that "Dirty Data" loses money, we must artificially inject controlled "noise" into the data. We cannot do this reliably with a static CSV.<br>
    2. <b>CSV Upload (Real Data):</b> Required to demonstrate <i>Generalizability</i>. It proves that our "Economic Value Formula" works on any external dataset, not just our simulation.
    </div>
    """, unsafe_allow_html=True)

# --- PAGE: 1. VALUE FUNCTION ---
elif page == "1. Value Function (Adoption)":
    st.header("Objective 1: The Economic Value Function")
    st.markdown("How much is a prediction actually worth?")
    
    st.markdown("""
    <div class='info-card'>
    <b>Research Context:</b> We extend the work of <i>Adwani (2025)</i>. While they discuss strategic value, we introduce the variable <b>$\alpha$ (Adoption Rate)</b>. Even a 99% accurate model has <b>Zero Economic Value</b> if the human adoption rate is 0%.
    </div>
    """, unsafe_allow_html=True)
    
    # Inputs
    c1, c2, c3, c4 = st.columns(4)
    with c1: margin = st.slider("Profit Margin (%)", 0.1, 0.6, 0.3)
    with c2: holding = st.slider("Holding Cost (%)", 0.05, 0.5, 0.1)
    with c3: samples = st.slider("Data Volume", 100, 2000, 1000)
    with c4: adoption = st.slider("Human Adoption Rate (%)", 0, 100, 80) / 100
    
    # Logic
    df = get_data(data_source, uploaded_file, n_samples=samples)
    if df is not None:
        X = df[['Price', 'Marketing', 'Competitor_Price']]
        y = df['Observed_Demand']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Calculate TEV
        net, over, opp = calculate_roi_metrics(y_test.values, preds, df.iloc[y_test.index]['Price'].values, margin, holding, adoption)
        
        st.markdown("### 🇮🇳 Realized Economic Output")
        m1, m2, m3 = st.columns(3)
        m1.metric("Realized Net Profit", f"₹{net:,.0f}")
        m2.metric("Lost Opportunity Cost", f"₹{opp:,.0f}", delta_color="inverse")
        m3.metric("Inventory Waste Cost", f"₹{over:,.0f}", delta_color="inverse")
        
        fig = px.scatter(x=y_test, y=preds, title="Model Accuracy vs Perfect Prediction (Diagonal)", 
                         labels={'x':'Actual', 'y':'Predicted'}, template="plotly_dark")
        fig.add_shape(type="line", line=dict(dash='dash', color='white'), x0=y.min(), y0=y.max(), x1=y.min(), y1=y.max())
        st.plotly_chart(fig, use_container_width=True)

# --- PAGE: 2. VIABILITY THRESHOLD ---
elif page == "2. Viability Threshold":
    st.header("Objective 2: Cost of Error vs. Implementation")
    
    st.markdown("""
    <div class='info-card'>
    <b>Research Context:</b> We address the gap in <i>Pecan AI (2024)</i>. They focus on ROI but ignore the <b>Break-even Point</b>. Here, we mathematically determine if the 'Complex AI' creates enough <i>extra</i> profit to cover its <i>extra</i> cost.
    </div>
    """, unsafe_allow_html=True)
    
    col_input, col_res = st.columns([1, 2])
    with col_input:
        st.markdown("#### 💰 Cost Inputs")
        cost_simple = st.number_input("Simple Model Cost (₹)", value=10000, step=1000)
        cost_complex = st.number_input("Complex AI Cost (₹)", value=150000, step=5000)
        st.caption("Includes Compute + MLOps salaries.")
        
    with col_res:
        if st.button("Run Viability Analysis", type="primary"):
            df = get_data(data_source, uploaded_file)
            if df is not None:
                X = df[['Price', 'Marketing', 'Competitor_Price']]
                y = df['Observed_Demand']
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                prices = df.iloc[y_test.index]['Price'].values
                
                # Models
                simple = LinearRegression().fit(X_train, y_train)
                complex_m = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
                
                # ROI Calc
                roi_simp, _, _ = calculate_roi_metrics(y_test.values, simple.predict(X_test), prices, 0.3, 0.1)
                roi_comp, _, _ = calculate_roi_metrics(y_test.values, complex_m.predict(X_test), prices, 0.3, 0.1)
                
                final_simp = roi_simp - cost_simple
                final_comp = roi_comp - cost_complex
                
                st.subheader("Result")
                c1, c2 = st.columns(2)
                c1.metric("Simple Model Net ROI", f"₹{final_simp:,.0f}")
                c2.metric("Complex AI Net ROI", f"₹{final_comp:,.0f}")
                
                diff = final_comp - final_simp
                if diff > 0:
                    st.success(f"✅ **Recommendation: Upgrade.** The AI generates ₹{diff:,.0f} more profit than the simple model, covering its costs.")
                else:
                    st.error(f"❌ **Recommendation: Don't Upgrade.** The AI creates value, but not enough to cover its high cost. You lose ₹{abs(diff):,.0f}.")

# --- PAGE: 3. LIFECYCLE IMPACT ---
elif page == "3. Lifecycle Impact":
    st.header("Objective 3: The Price of Dirty Data")
    
    st.markdown("""
    <div class='info-card'>
    <b>Research Context:</b> Extending <i>KNIME (2024)</i>. We link 'Data Cleaning' (Stage 3) directly to 'Financial Loss'. This experiment puts a Rupee value on Data Quality.
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2 = st.columns(2)
    with c1:
        st.info("🟢 **Clean Data (Mature):** Outliers removed, missing values imputed.")
    with c2:
        st.error("🔴 **Dirty Data (Immature):** Sensor errors, raw ingestion.")
        noise_level = st.slider("Corruption Level (Noise)", 0.5, 3.0, 2.0)
        
    if st.button("Calculate Financial Loss", type="primary"):
        # Gold Standard (Reality)
        df_gold = get_data("Simulation", None, n_samples=500, noise=0.0)
        X_gold = df_gold[['Price', 'Marketing', 'Competitor_Price']]
        y_gold = df_gold['True_Demand']
        prices = df_gold['Price'].values
        
        # Train Clean vs Dirty
        df_clean = get_data("Simulation", None, n_samples=1000, noise=0.1)
        df_dirty = get_data("Simulation", None, n_samples=1000, noise=noise_level)
        
        mod_c = RandomForestRegressor(n_estimators=50, random_state=42).fit(df_clean[['Price', 'Marketing', 'Competitor_Price']], df_clean['Observed_Demand'])
        mod_d = RandomForestRegressor(n_estimators=50, random_state=42).fit(df_dirty[['Price', 'Marketing', 'Competitor_Price']], df_dirty['Observed_Demand'])
        
        # Calculate Value
        val_c, _, _ = calculate_roi_metrics(y_gold.values, mod_c.predict(X_gold), prices, 0.3, 0.1)
        val_d, _, _ = calculate_roi_metrics(y_gold.values, mod_d.predict(X_gold), prices, 0.3, 0.1)
        
        loss = val_c - val_d
        st.metric("💸 Economic Value Destroyed by Bad Data", f"₹{loss:,.0f}")
        
        # Visual
        chart_df = pd.DataFrame({"Reality": y_gold.values[:50], "Clean Pred": mod_c.predict(X_gold)[:50], "Dirty Pred": mod_d.predict(X_gold)[:50]})
        st.line_chart(chart_df)