import sys
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure churn_project is in python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import churn_utils and map it to prevent unpickling errors on Streamlit Cloud
try:
    import churn_utils
    sys.modules['churn_project.churn_utils'] = churn_utils
    sys.modules['churn_utils'] = churn_utils
except ImportError:
    pass

from churn_utils import clean_and_normalize_columns, ChurnFeatureEngineer, DROP_COLS, TARGET_COL


# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Risk Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling (clean, light, modern)
st.markdown("""
<style>
    /* Main layout improvements */
    .reportview-container {
        background: #f8f9fa;
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Metrics panel styling */
    .metric-card {
        background-color: white;
        border-radius: 8px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e9ecef;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1a2530;
        margin-bottom: 0.25rem;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Risk Band badges */
    .risk-badge {
        font-size: 1.25rem;
        font-weight: 700;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        display: inline-block;
        margin-top: 0.5rem;
        color: white;
        text-align: center;
    }
    .risk-low { background-color: #2ec4b6; }
    .risk-moderate { background-color: #ff9f1c; }
    .risk-elevated { background-color: #e71d36; }
    .risk-high { background-color: #7209b7; }
    
    /* Verdict boxes */
    .verdict-box {
        border-radius: 8px;
        padding: 1.25rem;
        margin-top: 1rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-left: 5px solid;
    }
    .verdict-flagged {
        background-color: #fff0f2;
        color: #c01e38;
        border-color: #e71d36;
    }
    .verdict-safe {
        background-color: #eefdfa;
        color: #0d887a;
        border-color: #2ec4b6;
    }
    
    /* Sidebar header */
    .sidebar-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        color: #1a2530;
        border-bottom: 2px solid #e9ecef;
        padding-bottom: 0.5rem;
    }
    
    /* Segment titles */
    .section-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1a2530;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #dee2e6;
        padding-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Load prebuilt, versioned model assets only. Never train in a browser request.
@st.cache_resource
def load_assets():
    model_path = os.path.join(BASE_DIR, 'outputs/models/best_model.pkl')
    thresh_path = os.path.join(BASE_DIR, 'outputs/models/threshold.json')
    insights_path = os.path.join(BASE_DIR, 'outputs/metrics/insights.json')
    try:
        pipeline = joblib.load(model_path)
        with open(thresh_path, 'r') as f:
            threshold = float(json.load(f)['threshold'])
        with open(insights_path, 'r') as f:
            insights = json.load(f)
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid decision threshold')
        return pipeline, threshold, insights
    except (OSError, ValueError, KeyError, ImportError, AttributeError) as err:
        st.error('The prebuilt model assets could not be loaded. The owner should install the pinned requirements and run `python train_pipeline.py` before restarting this demo.')
        st.caption(f'Asset error: {type(err).__name__}. No model training was started from this browser session.')
        st.stop()

# Load full portfolio data for visual distribution
@st.cache_data
def load_portfolio_data(_pipeline, threshold):
    data_path = os.path.join(BASE_DIR, 'data/European_Bank.csv')
    if not os.path.exists(data_path):
        return None
        
    df_raw = pd.read_csv(data_path)
    df = clean_and_normalize_columns(df_raw)
    
    # Exclude Exited/drops to form pipeline input
    X = df.drop(columns=[TARGET_COL] + DROP_COLS, errors='ignore')
    probs = _pipeline.predict_proba(X)[:, 1]
    
    df_out = df.copy()
    df_out['Predicted_Risk'] = probs
    df_out['Flagged'] = (probs >= threshold).astype(int)
    return df_out

# Render the product introduction immediately, before loading the model.
st.title("Customer Churn Risk Lab")
st.markdown("Explore predicted churn risk, portfolio patterns, feature importance, and scenario comparisons using a trained classification model.")
st.caption("Educational portfolio demonstration using a historical sample dataset. Scores are uncalibrated model estimates, not causal effects or live banking decisions.")
with st.spinner("Loading the pre-trained model and evaluation assets…"):
    pipeline, threshold, insights = load_assets()

portfolio_df = load_portfolio_data(pipeline, threshold)

# Sidebar layout
st.sidebar.markdown("<div class='sidebar-header'>🏦 Risk Scoring Engine</div>", unsafe_allow_html=True)
st.sidebar.markdown(f"**Best Model**: `{insights['best_model']}`")
st.sidebar.markdown(f"**Tuned Churn Threshold**: `{threshold:.4f}`")

# Sidebar summary stats
st.sidebar.markdown("---")
st.sidebar.markdown("### Portfolio At-A-Glance")
st.sidebar.write(f"- Total Customers: **{insights['n_customers']:,}**")
st.sidebar.write(f"- Historic Churn Rate: **{insights['churn_rate']:.2%}**")

with st.expander("Model methodology and validation", expanded=False):
    st.write(insights.get('validation_protocol', 'Historical artifact: validation method was not recorded.'))
    if 'cv_roc_auc' in insights:
        st.metric("Training CV ROC-AUC", f"{insights['cv_roc_auc']:.3f}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Held-out ROC-AUC", f"{insights['metrics']['roc_auc']:.3f}")
        c2.metric("Held-out F1", f"{insights['metrics']['f1_tuned']:.3f}")
        c3.metric("Held-out recall", f"{insights['metrics']['recall_tuned']:.3f}")
    st.write("The threshold is selected on the training data; held-out test results are reserved for the selected model.")
    st.caption("Changing a profile alters the model estimate; it does not establish the effect of a real intervention.")

# Tabs configuration
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Customer Risk Calculator",
    "📊 Portfolio Risk Distribution",
    "🔑 Model Explanations",
    "🔮 What-If Scenario Simulator"
])

# ----------------- TAB 1: CUSTOMER RISK CALCULATOR -----------------
with tab1:
    st.markdown("<div class='section-title'>🔍 Customer Churn Risk Calculator</div>", unsafe_allow_html=True)
    st.markdown("Specify a customer's demographic and financial profile to score their likelihood of leaving the bank.")
    
    # Input layouts (2 columns)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographics & Tenure")
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"], index=0)
        gender = st.selectbox("Gender", ["Female", "Male"], index=0)
        age = st.slider("Age (Years)", min_value=18, max_value=100, value=38)
        tenure = st.slider("Tenure with Bank (Years)", min_value=0, max_value=10, value=5)
        
    with col2:
        st.subheader("Financial Profile & Activity")
        credit_score = st.slider("Credit Score", min_value=350, max_value=850, value=650)
        balance = st.number_input("Account Balance (€)", min_value=0.0, max_value=300000.0, value=50000.0, step=1000.0)
        estimated_salary = st.number_input("Estimated Annual Salary (€)", min_value=0.0, max_value=300000.0, value=100000.0, step=1000.0)
        num_of_products = st.slider("Number of Bank Products Used", min_value=1, max_value=4, value=1)
        has_credit_card = st.selectbox("Has Credit Card?", ["Yes", "No"], index=0)
        is_active_member = st.selectbox("Is Active Member?", ["Yes", "No"], index=0)
        
    # Convert inputs to standard format
    has_crcard_val = 1 if has_credit_card == "Yes" else 0
    is_active_val = 1 if is_active_member == "Yes" else 0
    
    # Create input DataFrame (raw features matching those fed to the pipeline)
    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Geography': [geography],
        'Gender': [gender],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_crcard_val],
        'IsActiveMember': [is_active_val],
        'EstimatedSalary': [estimated_salary]
    })
    
    # Predict button
    if st.button("Score Customer Risk Profile", type="primary"):
        # Run prediction
        risk_probability = pipeline.predict_proba(input_data)[:, 1][0]
        
        # Display results in columns
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.markdown("### Risk Analysis Summary")
            st.write("Estimated risk score (not calibrated):")
            st.markdown(f"<div style='font-size: 3rem; font-weight: 800; color: #1a2530;'>{risk_probability:.1%}</div>", unsafe_allow_html=True)
            
            # Risk band determination relative to tuned threshold
            # Threshold represents the "Elevated" trigger
            if risk_probability < 0.5 * threshold:
                risk_band = "Low"
                badge_class = "risk-low"
            elif risk_probability < threshold:
                risk_band = "Moderate"
                badge_class = "risk-moderate"
            elif risk_probability < threshold + (1 - threshold) / 2:
                risk_band = "Elevated"
                badge_class = "risk-elevated"
            else:
                risk_band = "High"
                badge_class = "risk-high"
                
            st.markdown(f"Risk Rating: <span class='risk-badge {badge_class}'>{risk_band} Risk</span>", unsafe_allow_html=True)
            
            # Verdict Alert
            if risk_probability >= threshold:
                st.markdown(f"""
                <div class='verdict-box verdict-flagged'>
                    ⚠️ ABOVE MODEL THRESHOLD<br>
                    <span style='font-size: 0.9rem; font-weight: normal;'>
                        This customer's risk score ({risk_probability:.1%}) exceeds the tuned retention trigger threshold ({threshold:.1%}).
                    </span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='verdict-box verdict-safe'>
                    ✅ BELOW MODEL THRESHOLD<br>
                    <span style='font-size: 0.9rem; font-weight: normal;'>
                        This customer's risk score ({risk_probability:.1%}) is below the tuned retention trigger threshold ({threshold:.1%}).
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
        with res_col2:
            st.markdown("### Explore the prediction")
            st.write("For this fictional profile, use the model explanations and scenario simulator to investigate how inputs relate to the estimated score.")
            if risk_probability >= threshold:
                st.info("The score exceeds the illustrative classification threshold.")
            else:
                st.info("The score is below the illustrative classification threshold.")
            st.caption("No action is recommended for real customers. Scores are not calibrated, and feature changes are not causal effects.")

# ----------------- TAB 2: PORTFOLIO RISK DISTRIBUTION -----------------
with tab2:
    st.markdown("<div class='section-title'>📊 Portfolio Risk Distribution</div>", unsafe_allow_html=True)
    st.markdown("Aggregate overview of risk scoring distributions across the entire customer portfolio.")
    
    if portfolio_df is not None:
        # Portfolio Metrics Row
        tot_custs = len(portfolio_df)
        avg_risk = portfolio_df['Predicted_Risk'].mean()
        tot_flagged = portfolio_df['Flagged'].sum()
        flagged_rate = portfolio_df['Flagged'].mean()
        
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        
        with kpi_col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{tot_custs:,}</div>
                <div class='metric-label'>Total Scored Portfolio</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{avg_risk:.2%}</div>
                <div class='metric-label'>Average Churn Risk</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{tot_flagged:,}</div>
                <div class='metric-label'>Retention Flagged Customers</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col4:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{flagged_rate:.2%}</div>
                <div class='metric-label'>Portfolio Flagged Rate</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Distribution plot and analysis
        dist_col1, dist_col2 = st.columns([3, 2])
        
        with dist_col1:
            st.subheader("Predicted Churn Probability Distribution")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.histplot(portfolio_df['Predicted_Risk'], bins=50, kde=True, ax=ax, color='dodgerblue')
            ax.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Retention Threshold ({threshold:.3f})')
            ax.set_title("Density of Predicted Customer Churn Probabilities", fontsize=12)
            ax.set_xlabel("Predicted Churn Probability")
            ax.set_ylabel("Customer Count")
            ax.legend()
            st.pyplot(fig)
            plt.close()
            
        with dist_col2:
            st.subheader("Key Portfolio Risk Insights")
            st.write(f"""
            1. **Retention Flags**: Applying our tuned decision threshold of **{threshold:.3f}** classifies **{tot_flagged:,}** customers as high-risk. This is **{flagged_rate:.1%}** of the historical sample.
            2. **Threshold:** Chosen on training out-of-fold predictions to balance precision and recall. The chart includes training and test rows; it is descriptive, not an independent evaluation.
            3. **Primary Segment Drivers**:
               - Active members show significantly reduced churn rates.
               - German customers are highly concentrated in the high-risk region.
               - Rows with 3 or 4 products have higher observed churn; the smallest groups should be interpreted cautiously.
            """)
            
        # Segment breakdowns
        st.markdown("<div class='section-title'>Segmented Churn Rate Visualizations</div>", unsafe_allow_html=True)
        seg_col1, seg_col2, seg_col3, seg_col4 = st.columns(4)
        
        # Churn by Geography
        with seg_col1:
            st.subheader("Geography Churn")
            fig, ax = plt.subplots(figsize=(4, 3))
            geog_rates = portfolio_df.groupby('Geography')['Exited'].mean()
            sns.barplot(x=geog_rates.index, y=geog_rates.values, ax=ax, palette='Blues_r')
            ax.set_ylabel("Churn Rate")
            ax.set_ylim(0, 0.45)
            for i, v in enumerate(geog_rates.values):
                ax.text(i, v + 0.01, f"{v:.1%}", ha='center', fontweight='bold')
            st.pyplot(fig)
            plt.close()
            
        # Churn by Gender
        with seg_col2:
            st.subheader("Gender Churn")
            fig, ax = plt.subplots(figsize=(4, 3))
            gender_rates = portfolio_df.groupby('Gender')['Exited'].mean()
            sns.barplot(x=gender_rates.index, y=gender_rates.values, ax=ax, palette='Purples_r')
            ax.set_ylabel("Churn Rate")
            ax.set_ylim(0, 0.45)
            for i, v in enumerate(gender_rates.values):
                ax.text(i, v + 0.01, f"{v:.1%}", ha='center', fontweight='bold')
            st.pyplot(fig)
            plt.close()
            
        # Churn by NumOfProducts
        with seg_col3:
            st.subheader("Products Churn")
            fig, ax = plt.subplots(figsize=(4, 3))
            prod_rates = portfolio_df.groupby('NumOfProducts')['Exited'].mean()
            sns.barplot(x=prod_rates.index, y=prod_rates.values, ax=ax, palette='Reds_r')
            ax.set_ylabel("Churn Rate")
            ax.set_ylim(0, 1.0)
            for i, v in enumerate(prod_rates.values):
                ax.text(i, v + 0.02, f"{v:.1%}", ha='center', fontweight='bold')
            st.pyplot(fig)
            plt.close()
            
        # Churn by Active Status
        with seg_col4:
            st.subheader("Activity Churn")
            fig, ax = plt.subplots(figsize=(4, 3))
            act_rates = portfolio_df.groupby('IsActiveMember')['Exited'].mean()
            sns.barplot(x=['Inactive', 'Active'], y=act_rates.values, ax=ax, palette='Greens_r')
            ax.set_ylabel("Churn Rate")
            ax.set_ylim(0, 0.45)
            for i, v in enumerate(act_rates.values):
                ax.text(i, v + 0.01, f"{v:.1%}", ha='center', fontweight='bold')
            st.pyplot(fig)
            plt.close()
    else:
        st.warning("Could not load full portfolio CSV data.")

# ----------------- TAB 3: FEATURE IMPORTANCE & SHAP -----------------
with tab3:
    st.markdown("<div class='section-title'>🔑 Feature Importance Dashboard</div>", unsafe_allow_html=True)
    st.markdown("Explore model feature importance and partial dependence. These are predictive associations, not causal explanations.")
    
    col_imp1, col_imp2 = st.columns(2)
    
    with col_imp1:
        st.subheader("Global Gini Feature Importance")
        imp_img_path = os.path.join(BASE_DIR, 'outputs/figures/feature_importance.png')
        if os.path.exists(imp_img_path):
            st.image(imp_img_path, use_container_width=True)
        else:
            st.info("Feature importance figure not found. Run training pipeline.")
            
    with col_imp2:
        st.subheader("Partial dependence")
        pdp_path = os.path.join(BASE_DIR, 'outputs/figures/pdp_top_features.png')
        if os.path.exists(pdp_path):
            st.image(pdp_path, use_container_width=True)
        else:
            st.info("Partial dependence plot unavailable for this model.")
    if insights.get('shap_generated'):
        shap_path = os.path.join(BASE_DIR, 'outputs/figures/shap_summary.png')
        if os.path.exists(shap_path):
            with st.expander("Optional SHAP summary"):
                st.image(shap_path, use_container_width=True)
            
    st.markdown("### Observed dataset patterns")
    st.write("The dataset has different historical churn rates across age, product count, geography and activity. Feature importance describes the trained model, not the effect of changing a feature. Small groups and demographic variables require particular caution.")
    top_features = pd.DataFrame(insights.get("top_features", []))
    if not top_features.empty:
        st.dataframe(top_features, hide_index=True, use_container_width=True)

# ----------------- TAB 4: WHAT-IF SCENARIO SIMULATOR -----------------
with tab4:
    st.markdown("<div class='section-title'>🔮 What-if Scenario Simulator</div>", unsafe_allow_html=True)
    st.markdown("Investigate how toggling customer engagement levers (Activity Status, Product Portfolio) changes their predicted churn risk.")
    
    # Establish a default customer as base
    st.subheader("1. Base Customer Profile")
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    
    with sim_col1:
        sim_geo = st.selectbox("Geography (Base)", ["France", "Germany", "Spain"], index=1, key="sim_geo") # Germany is higher risk
        sim_gender = st.selectbox("Gender (Base)", ["Female", "Male"], index=0, key="sim_gender") # Female shows slightly higher risk
        sim_age = st.slider("Age (Base)", 18, 100, 48, key="sim_age") # Elevated age
        
    with sim_col2:
        sim_credit = st.slider("Credit Score (Base)", 350, 850, 610, key="sim_credit")
        sim_balance = st.number_input("Balance (Base, €)", 0.0, 300000.0, 110000.0, step=1000.0, key="sim_bal")
        sim_salary = st.number_input("Salary (Base, €)", 0.0, 300000.0, 95000.0, step=1000.0, key="sim_sal")
        
    with sim_col3:
        sim_tenure = st.slider("Tenure (Base)", 0, 10, 3, key="sim_tenure")
        sim_card = st.selectbox("Has Credit Card? (Base)", ["Yes", "No"], index=0, key="sim_card")
        
    sim_card_val = 1 if sim_card == "Yes" else 0
    
    st.subheader("2. Compare Engagement Levers")
    st.write("Adjust the sliders below to see how customer risk changes dynamically when their membership status or product counts are modified.")
    
    lever_col1, lever_col2 = st.columns(2)
    
    with lever_col1:
        st.markdown("#### **Base Customer State**")
        base_active = st.selectbox("Is Active Member? (Base)", ["No", "Yes"], index=0, key="b_active")
        base_products = st.slider("Number of Products (Base)", 1, 4, 3, key="b_prods")
        
    with lever_col2:
        st.markdown("#### **Scenario / Intervention State**")
        scen_active = st.selectbox("Is Active Member? (Scenario)", ["No", "Yes"], index=1, key="s_active")
        scen_products = st.slider("Number of Products (Scenario)", 1, 4, 2, key="s_prods")
        
    b_active_val = 1 if base_active == "Yes" else 0
    s_active_val = 1 if scen_active == "Yes" else 0
    
    # Run predictions
    base_customer = pd.DataFrame({
        'CreditScore': [sim_credit],
        'Geography': [sim_geo],
        'Gender': [sim_gender],
        'Age': [sim_age],
        'Tenure': [sim_tenure],
        'Balance': [sim_balance],
        'NumOfProducts': [base_products],
        'HasCrCard': [sim_card_val],
        'IsActiveMember': [b_active_val],
        'EstimatedSalary': [sim_salary]
    })
    
    scenario_customer = pd.DataFrame({
        'CreditScore': [sim_credit],
        'Geography': [sim_geo],
        'Gender': [sim_gender],
        'Age': [sim_age],
        'Tenure': [sim_tenure],
        'Balance': [sim_balance],
        'NumOfProducts': [scen_products],
        'HasCrCard': [sim_card_val],
        'IsActiveMember': [s_active_val],
        'EstimatedSalary': [sim_salary]
    })
    
    base_risk = pipeline.predict_proba(base_customer)[:, 1][0]
    scen_risk = pipeline.predict_proba(scenario_customer)[:, 1][0]
    risk_delta = scen_risk - base_risk
    
    # Output columns
    out_col1, out_col2, out_col3 = st.columns(3)
    
    with out_col1:
        st.metric(
            label="Base Risk Score",
            value=f"{base_risk:.1%}",
            delta="ABOVE THRESHOLD" if base_risk >= threshold else "BELOW THRESHOLD",
            delta_color="inverse"
        )
    with out_col2:
        st.metric(
            label="Scenario Risk Score",
            value=f"{scen_risk:.1%}",
            delta="ABOVE THRESHOLD" if scen_risk >= threshold else "BELOW THRESHOLD",
            delta_color="inverse"
        )
    with out_col3:
        delta_label = "Risk Reduction" if risk_delta < 0 else "Risk Increase"
        st.metric(
            label="Risk Score Delta",
            value=f"{risk_delta:+.1%}",
            delta=delta_label,
            delta_color="normal" if risk_delta > 0 else "inverse"
        )
        
    # Explain intervention impact
    if risk_delta < 0:
        st.success(f"**Lower model score:** The scenario estimate is **{-risk_delta * 100:.1f} percentage points** lower.")
    elif risk_delta > 0:
        st.error(f"**Higher model score:** The scenario estimate is **{risk_delta * 100:.1f} percentage points** higher.")
    else:
        st.info("Both profiles yield the same estimated score. Try different values.")
        
    # Risk-Surface Table
    st.subheader("3. Complete Risk-Surface Heatmap (Activity × Products)")
    st.write("This table shows the predicted churn risk for all combinations of membership activity and product count, keeping other base parameters constant.")
    
    surface_rows = []
    for act_state in [0, 1]:
        row_probs = []
        for prod_count in [1, 2, 3, 4]:
            temp_customer = pd.DataFrame({
                'CreditScore': [sim_credit],
                'Geography': [sim_geo],
                'Gender': [sim_gender],
                'Age': [sim_age],
                'Tenure': [sim_tenure],
                'Balance': [sim_balance],
                'NumOfProducts': [prod_count],
                'HasCrCard': [sim_card_val],
                'IsActiveMember': [act_state],
                'EstimatedSalary': [sim_salary]
            })
            prob = pipeline.predict_proba(temp_customer)[:, 1][0]
            row_probs.append(prob)
        surface_rows.append(row_probs)
        
    surface_df = pd.DataFrame(
        surface_rows,
        index=["Inactive Member", "Active Member"],
        columns=["1 Product", "2 Products", "3 Products", "4 Products"]
    )
    
    # Styled table
    st.dataframe(
        surface_df.style.format("{:.2%}").background_gradient(
            cmap="RdYlGn_r", axis=None, vmin=0.0, vmax=1.0
        ),
        use_container_width=True
    )
    st.caption("The color scale ranges from green (lower score) to red (higher score). Compare the estimated risks for the selected example; these relationships are not guaranteed or causal.")
