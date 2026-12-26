# -*- coding: utf-8 -*-
"""
================================================================================
  DIGITAL MARKETING CAMPAIGN ANALYSIS & REVENUE INTELLIGENCE
  Executive Ad Operations, Financial Unit Economics & Machine Learning Forecasting
  Author: Samaa Shaikh
================================================================================
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & METADATA
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Campaign Performance",
    page_icon="\U0001F4CA",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 3. DATA ENGINE & PREPROCESSING
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data(show_spinner=False)
def load_and_preprocess_data():
    """
    Load online advertising performance dataset and perform robust data cleaning.
    """
    candidates = [
        os.path.join(BASE_DIR, "online_advertising_performance_data.csv"),
        "online_advertising_performance_data.csv"
    ]
    file_path = None
    for p in candidates:
        if os.path.exists(p):
            file_path = p
            break
            
    if file_path is None:
        return None
        
    df = pd.read_csv(file_path)
    
    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Drop empty artifact columns produced by Excel/CSV exports
    drop_cols = [c for c in df.columns if 'unnamed' in c]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        
    # Handle missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna('Unknown')
        else:
            df[col] = df[col].fillna(0)
            
    df.replace([np.inf, -np.inf], 0, inplace=True)
    
    # Normalized month mapping
    month_map = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4,
        'may': 5, 'june': 6, 'july': 7, 'august': 8,
        'september': 9, 'october': 10, 'november': 11, 'december': 12
    }
    df['month_clean'] = df['month'].astype(str).str.strip().str.lower()
    df['month_num'] = df['month_clean'].map(month_map).fillna(4).astype(int)
    
    # Reference date resolution (using 2025 calendar reference for continuous time-series)
    df['date'] = pd.to_datetime(dict(year=2025, month=df['month_num'], day=df['day']), errors='coerce')
    df['weekday'] = df['date'].dt.day_name()
    
    # Row-level calculations for data auditing (safe division)
    df['ctr'] = np.where(df['displays'] > 0, (df['clicks'] / df['displays']) * 100, 0.0)
    df['cpc'] = np.where(df['clicks'] > 0, df['cost'] / df['clicks'], 0.0)
    df['cpm'] = np.where(df['displays'] > 0, (df['cost'] / df['displays']) * 1000, 0.0)
    df['cvr'] = np.where(df['clicks'] > 0, (df['post_click_conversions'] / df['clicks']) * 100, 0.0)
    df['cpa'] = np.where(df['post_click_conversions'] > 0, df['cost'] / df['post_click_conversions'], 0.0)
    df['roas'] = np.where(df['cost'] > 0, df['revenue'] / df['cost'], 0.0)
    df['net_profit'] = df['revenue'] - df['cost']
    df['profit_margin'] = np.where(df['revenue'] > 0, (df['net_profit'] / df['revenue']) * 100, 0.0)
    
    return df


# Load resources
raw_df = load_and_preprocess_data()

if raw_df is None:
    st.error("The campaign data file was not found beside app.py.")
    st.stop()

# Load the trained model when its saved estimator dependencies are available.
@st.cache_resource(show_spinner=False)
def load_forecast_model():
    model_path = os.path.join(BASE_DIR, "best_advertising_model.pkl")
    if not os.path.exists(model_path):
        return None
    try:
        import joblib
        return joblib.load(model_path)
    except Exception:
        return None

model = load_forecast_model()

st.markdown("""
<style>
:root { --ink:#14243a; --muted:#66768a; --line:#e5ebf2; --blue:#2563eb; --teal:#0d9488; }
html, body, [class*="css"] { font-family:Inter,'Segoe UI',sans-serif; }
.stApp { background:linear-gradient(145deg,#f4f7fb 0%,#f8fafc 48%,#f2f7fb 100%); color:var(--ink); }
.block-container { max-width:1480px; padding-top:1.35rem; padding-bottom:2.5rem; }
[data-testid="stSidebar"] { background:#101d31; }
[data-testid="stSidebar"] * { color:#e8eef7; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#1b2a40; border-color:#34445b; }
[data-testid="stSidebar"] hr { border-color:#34445b; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:18px 20px; box-shadow:0 7px 24px rgba(20,36,58,.045); }
[data-testid="stMetricLabel"] { color:#64748b; font-size:.82rem; font-weight:600; }
[data-testid="stMetricValue"] { color:var(--ink); font-family:Inter,'Segoe UI',sans-serif; font-size:1.75rem; }
[data-testid="stTabs"] [role="tablist"] { gap:8px; border-bottom:1px solid #dbe4ee; }
[data-testid="stTabs"] button[role="tab"] { border-radius:10px 10px 0 0; padding:12px 18px; font-weight:600; }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--blue); border-bottom:3px solid var(--blue); }
.hero { background:linear-gradient(115deg,#111e33 0%,#183252 55%,#155e75 100%); border-radius:20px; padding:27px 32px; margin:0 0 20px; color:white; box-shadow:0 14px 35px rgba(15,35,62,.14); position:relative; overflow:hidden; }
.hero:after { content:''; position:absolute; width:360px; height:360px; border:1px solid rgba(255,255,255,.11); border-radius:50%; right:-100px; top:-225px; box-shadow:0 0 0 32px rgba(255,255,255,.025),0 0 0 68px rgba(255,255,255,.02); }
.hero h1 { margin:0; color:#fff; font:700 1.8rem Inter,'Segoe UI',sans-serif; letter-spacing:-.04em; }
.hero p { color:#bfccdc; margin:.45rem 0 0; font-size:.96rem; }
.eyebrow { color:#7dd3fc; font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:8px; }
.section-head { font:600 1.15rem Inter,'Segoe UI',sans-serif; color:var(--ink); margin:1.15rem 0 .2rem; }
.section-note { color:var(--muted); font-size:.86rem; margin:0 0 .8rem; }
.insight { background:#fff; border:1px solid var(--line); border-left:4px solid var(--teal); border-radius:12px; padding:14px 17px; color:#334155; }
.insight strong { color:var(--ink); }
.pill { display:inline-block; background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.18); color:#e6f4ff; border-radius:999px; padding:5px 10px; font-size:.75rem; margin:13px 7px 0 0; }
div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:8px; box-shadow:0 6px 24px rgba(20,36,58,.035); }
@media (max-width:750px) { .hero { padding:22px; } .hero h1 { font-size:1.45rem; } }
</style>
""", unsafe_allow_html=True)

months = sorted(raw_df['month'].dropna().unique().tolist(), key=lambda m: int(raw_df.loc[raw_df['month'] == m, 'month_num'].iloc[0]))
campaigns = sorted(raw_df['campaign_number'].dropna().unique().tolist())
engagements = sorted(raw_df['user_engagement'].dropna().unique().tolist())

with st.sidebar:
    st.markdown("### CAMPAIGN INTELLIGENCE")
    st.caption("Analysis workspace")
    st.markdown("---")
    st.markdown("#### Report filters")
    selected_month = st.selectbox("Reporting period", ["All months"] + months)
    selected_campaign = st.selectbox("Campaign", ["All campaigns"] + campaigns)
    selected_engagement = st.selectbox("Audience segment", ["All segments"] + engagements)
    st.markdown("---")
    st.caption(f"{len(raw_df):,} campaign records available")
    st.caption("Data source: campaign performance history")

filters = pd.Series(True, index=raw_df.index)
if selected_month != "All months":
    filters &= raw_df['month'] == selected_month
if selected_campaign != "All campaigns":
    filters &= raw_df['campaign_number'] == selected_campaign
if selected_engagement != "All segments":
    filters &= raw_df['user_engagement'] == selected_engagement
df = raw_df.loc[filters].copy()

if df.empty:
    st.info("No records match these filters. Choose a broader period or segment.")
    st.stop()

revenue = float(df['revenue'].sum())
spend = float(df['cost'].sum())
profit = revenue - spend
roas = revenue / spend if spend else 0.0
conversions = float(df['post_click_conversions'].sum())
cpa = spend / conversions if conversions else 0.0
margin = profit / revenue * 100 if revenue else 0.0
displays_total = float(df['displays'].sum())
clicks_total = float(df['clicks'].sum())
ctr = clicks_total / displays_total * 100 if displays_total else 0.0
cvr = conversions / clicks_total * 100 if clicks_total else 0.0
campaign_snapshot = df.groupby('campaign_number').agg(revenue=('revenue', 'sum'), spend=('cost', 'sum'))
campaign_snapshot['roas'] = np.where(campaign_snapshot['spend'] > 0, campaign_snapshot['revenue'] / campaign_snapshot['spend'], 0.0)
best_campaign = campaign_snapshot['roas'].idxmax()
lowest_campaign = campaign_snapshot['roas'].idxmin()
active_period = selected_month if selected_month != "All months" else f"{len(months)} months"
active_campaign = selected_campaign if selected_campaign != "All campaigns" else f"{len(campaigns)} campaigns"

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">MARKETING PERFORMANCE SUITE</div>
  <h1>Campaign intelligence, made actionable.</h1>
  <p>See where revenue comes from, compare channel efficiency, and plan your next budget with more confidence.</p>
  <span class="pill">{active_period}</span><span class="pill">{active_campaign}</span><span class="pill">{len(df):,} records analyzed</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-head">Executive snapshot</div>', unsafe_allow_html=True)
st.markdown('<div class="section-note">A concise read on revenue, media cost, and return for your current selection.</div>', unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Attributed revenue", f"${revenue:,.0f}")
k2.metric("Advertising spend", f"${spend:,.0f}")
k3.metric("Profit after ad spend", f"${profit:,.0f}", help="Revenue minus advertising spend; the margin is shown below.")
k4.metric("Return on ad spend", f"${roas:.2f}", help="Revenue generated for each $1 of advertising spend.")

with st.expander("How to explain these numbers", expanded=False):
    explain_a, explain_b, explain_c = st.columns(3)
    explain_a.markdown("**Revenue**\n\nAttributed sales value in the selected records.\n\n**ROAS**\n\nRevenue divided by ad spend. $1.00 is media break-even; ROAS is not net profit.")
    explain_b.markdown("**Profit after ad spend**\n\nRevenue minus advertising cost. Other operating costs are not included.\n\n**Margin**\n\nProfit after ad spend divided by revenue.")
    explain_c.markdown("**CTR**\n\nClicks divided by ad displays.\n\n**CVR / CPA**\n\nConversions divided by clicks / ad spend divided by conversions.")

if roas >= 1:
    st.markdown(f'<div class="insight"><strong>Portfolio signal:</strong> Your selection generated ${roas:.2f} in revenue per $1 of ad spend. This is above the $1.00 revenue break-even point for media spend alone.</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="insight" style="border-left-color:#d97706"><strong>Portfolio signal:</strong> Revenue was ${roas:.2f} per $1 spent, below the $1.00 media break-even point. Review the campaign and placement results before increasing budget.</div>', unsafe_allow_html=True)

if best_campaign == lowest_campaign:
    takeaway = f"{best_campaign} is the selected campaign, with an observed return of ${campaign_snapshot.loc[best_campaign, 'roas']:.2f} per $1."
else:
    takeaway = f"{best_campaign} has the strongest observed return at ${campaign_snapshot.loc[best_campaign, 'roas']:.2f} per $1; {lowest_campaign} is lowest at ${campaign_snapshot.loc[lowest_campaign, 'roas']:.2f}. Compare spend and volume before moving budget; smaller segments can look unusually strong."
st.markdown(f'<div class="insight" style="margin-top:10px;border-left-color:#2563eb"><strong>Campaign takeaway:</strong> {takeaway}</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
overview_tab, channel_tab, campaign_tab, planner_tab = st.tabs([
    "Performance overview", "Channel & audience", "Campaign comparison", "Budget planner"
])


plot_layout = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, sans-serif", color="#334155"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=12, r=12, t=24, b=12), hoverlabel=dict(bgcolor="#12223a", font_color="white"))

with overview_tab:
    left, right = st.columns([1.65, 1])
    with left:
        st.markdown('<div class="section-head">Revenue & spend trend</div><div class="section-note">Daily movement across the selected reporting period. The source data does not include a calendar year.</div>', unsafe_allow_html=True)
        daily = df.groupby('date', as_index=False).agg(Revenue=('revenue', 'sum'), Spend=('cost', 'sum')).sort_values('date')
        daily['Period'] = daily['date'].dt.strftime('%b %d')
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily['Period'], y=daily['Revenue'], name="Revenue", mode="lines", line=dict(color="#2563eb", width=3), fill="tozeroy", fillcolor="rgba(37,99,235,.08)"))
        fig.add_trace(go.Scatter(x=daily['Period'], y=daily['Spend'], name="Ad spend", mode="lines", line=dict(color="#f59e0b", width=2.5, dash="dot")))
        fig.update_layout(**plot_layout, height=345, legend=dict(orientation="h", y=1.12), xaxis_title=None, yaxis_title="Amount ($)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown('<div class="section-head">Return profile</div><div class="section-note">Revenue and spend relationship.</div>', unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=roas, number={"prefix":"$", "suffix":" / $1"}, title={"text":"Revenue per dollar spent"}, gauge={"axis":{"range":[0,max(2.0, roas*1.25)]}, "bar":{"color":"#2563eb"}, "steps":[{"range":[0,1],"color":"#fee2e2"},{"range":[1,max(2.0,roas*1.25)],"color":"#dcfce7"}], "threshold":{"line":{"color":"#e11d48","width":3},"thickness":.8,"value":1}}))
        gauge.update_layout(**plot_layout, height=345)
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="section-head">At-a-glance efficiency</div>', unsafe_allow_html=True)
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Conversions", f"{conversions:,.0f}")
    e2.metric("Click-through rate", f"{ctr:.2f}%", help="Clicks divided by ad displays.")
    e3.metric("Conversion rate", f"{cvr:.2f}%", help="Conversions divided by clicks.")
    e4.metric("Cost per conversion", f"${cpa:,.2f}", help="Advertising spend divided by conversions.")
    e5.metric("Profit margin", f"{margin:.1f}%", help="Profit after advertising spend divided by revenue.")
    st.markdown('<div class="section-head">Conversion journey</div><div class="section-note">How many people moved from seeing an ad to clicking and converting.</div>', unsafe_allow_html=True)
    funnel = go.Figure(go.Funnel(
        y=["Ad displays", "Clicks", "Conversions"],
        x=[displays_total, clicks_total, conversions],
        textinfo="value+percent initial",
        marker={"color": ["#bfdbfe", "#60a5fa", "#2563eb"]}
    ))
    funnel.update_layout(**plot_layout, height=285, xaxis_title="Count", showlegend=False)
    st.plotly_chart(funnel, width="stretch", config={"displayModeBar": False})
    st.caption("Profit shown here subtracts advertising spend only; it does not include product, staffing, or other business costs.")

with channel_tab:
    st.markdown('<div class="section-head">Understand what is driving performance</div><div class="section-note">Compare audience segments, creative formats, and publisher placements using outcomes that matter.</div>', unsafe_allow_html=True)
    segment = df.groupby('user_engagement', as_index=False).agg(Revenue=('revenue','sum'), Spend=('cost','sum'), Clicks=('clicks','sum'), Conversions=('post_click_conversions','sum'))
    segment['ROAS'] = np.where(segment['Spend'] > 0, segment['Revenue'] / segment['Spend'], 0.0)
    segment['CVR'] = np.where(segment['Clicks'] > 0, segment['Conversions'] / segment['Clicks'] * 100, 0.0)
    banner = df.groupby('banner', as_index=False).agg(Revenue=('revenue','sum'), Spend=('cost','sum'))
    banner['ROAS'] = np.where(banner['Spend'] > 0, banner['Revenue'] / banner['Spend'], 0.0)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Audience performance**")
        fig = px.bar(segment.sort_values('ROAS'), x='ROAS', y='user_engagement', orientation='h', color='ROAS', color_continuous_scale=['#cbd5e1','#38bdf8','#2563eb'], hover_data={'Revenue':':$,.2f','Spend':':$,.2f','CVR':':.2f'})
        fig.add_vline(x=1, line_dash="dash", line_color="#e11d48", annotation_text="Break-even")
        fig.update_layout(**plot_layout, height=320, coloraxis_showscale=False, xaxis_title="Revenue per $1 spent", yaxis_title=None)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        st.markdown("**Creative formats by revenue**")
        fig = px.bar(banner.sort_values('Revenue', ascending=False).head(8), x='banner', y='Revenue', color='ROAS', color_continuous_scale='Tealgrn', hover_data={'Spend':':$,.2f','ROAS':':.2f'})
        fig.update_layout(**plot_layout, height=320, coloraxis_colorbar_title="ROAS", xaxis_title="Creative format", yaxis_title="Revenue ($)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    placements = df.groupby('placement', as_index=False).agg(Revenue=('revenue','sum'), Spend=('cost','sum'), Conversions=('post_click_conversions','sum'))
    placements['ROAS'] = np.where(placements['Spend'] > 0, placements['Revenue'] / placements['Spend'], 0.0)
    placements['Profit'] = placements['Revenue'] - placements['Spend']
    placements = placements.sort_values('Revenue', ascending=False).head(10)
    st.markdown("**Leading publisher placements**")
    st.dataframe(placements[['placement','Revenue','Spend','Profit','ROAS','Conversions']].rename(columns={'placement':'Placement'}).style.format({'Revenue':'${:,.2f}','Spend':'${:,.2f}','Profit':'${:,.2f}','ROAS':'${:.2f}','Conversions':'{:,.0f}'}), hide_index=True, width="stretch")

with campaign_tab:
    st.markdown('<div class="section-head">Campaign scorecard</div><div class="section-note">Sort the portfolio by revenue, profit, or return to spot leaders and campaigns that need attention.</div>', unsafe_allow_html=True)
    metric_choice = st.radio("Rank campaigns by", ["ROAS", "Revenue", "Profit"], horizontal=True, label_visibility="collapsed")
    summary = df.groupby('campaign_number', as_index=False).agg(Revenue=('revenue','sum'), Spend=('cost','sum'), Conversions=('post_click_conversions','sum'))
    summary['Profit'] = summary['Revenue'] - summary['Spend']
    summary['ROAS'] = np.where(summary['Spend'] > 0, summary['Revenue'] / summary['Spend'], 0.0)
    summary['Cost per conversion'] = np.where(summary['Conversions'] > 0, summary['Spend'] / summary['Conversions'], 0.0)
    summary = summary.sort_values(metric_choice, ascending=False)
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig = px.bar(summary, x='campaign_number', y=metric_choice, color=metric_choice, color_continuous_scale='Blues', text_auto='.2f', hover_data=['Revenue','Spend','Profit','Conversions'])
        if metric_choice == 'ROAS':
            fig.add_hline(y=1, line_dash='dash', line_color='#e11d48', annotation_text='Media break-even')
        fig.update_layout(**plot_layout, height=350, coloraxis_showscale=False, xaxis_title='Campaign', yaxis_title=metric_choice)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        leader = summary.iloc[0]
        st.markdown(f'<div class="insight"><strong>Top campaign by {metric_choice.lower()}:</strong> {leader["campaign_number"]}<br><br>Revenue <b>${leader["Revenue"]:,.2f}</b><br>Spend <b>${leader["Spend"]:,.2f}</b><br>Profit after ad spend <b>${leader["Profit"]:,.2f}</b><br>ROAS <b>${leader["ROAS"]:.2f}</b></div>', unsafe_allow_html=True)
    display = summary.rename(columns={'campaign_number':'Campaign','Revenue':'Revenue','Spend':'Ad spend','Profit':'Profit','ROAS':'ROAS'})
    st.dataframe(display[['Campaign','Revenue','Ad spend','Profit','ROAS','Conversions','Cost per conversion']].style.format({'Revenue':'${:,.2f}','Ad spend':'${:,.2f}','Profit':'${:,.2f}','ROAS':'${:.2f}','Conversions':'{:,.0f}','Cost per conversion':'${:,.2f}'}), hide_index=True, width="stretch")
    st.download_button("Download campaign scorecard", display.to_csv(index=False).encode('utf-8'), "campaign_scorecard.csv", "text/csv")

with planner_tab:
    st.markdown('<div class="section-head">Plan a campaign scenario</div><div class="section-note">Build a quick forecast from a campaign setup and a proposed daily spend.</div>', unsafe_allow_html=True)
    st.info("Forecasts are directional planning estimates based on historical patterns. They are not guaranteed outcomes.")
    a, b, c = st.columns(3)
    plan_campaign = a.selectbox("Campaign", campaigns, key="plan_campaign")
    plan_month = b.selectbox("Launch month", months, key="plan_month")
    plan_budget = c.number_input("Planned daily spend ($)", min_value=1.0, value=30.0, step=5.0, key="plan_budget")
    with st.expander("Refine campaign setup", expanded=False):
        d, e, f, g = st.columns(4)
        plan_day = d.number_input("Day of month", min_value=1, max_value=31, value=15, step=1, key="plan_day")
        plan_engagement = e.selectbox("Audience segment", engagements, key="plan_engagement")
        plan_banner = f.selectbox("Creative format", sorted(raw_df['banner'].dropna().unique().tolist()), key="plan_banner")
        plan_placement = g.selectbox("Publisher placement", sorted(raw_df['placement'].dropna().unique().tolist()), key="plan_placement")
    baseline = raw_df[(raw_df['campaign_number'] == plan_campaign) & (raw_df['user_engagement'] == plan_engagement) & (raw_df['banner'] == plan_banner) & (raw_df['placement'] == plan_placement)]
    baseline_scope = "selected campaign, audience, creative, and placement"
    if baseline.empty:
        baseline = raw_df[(raw_df['campaign_number'] == plan_campaign) & (raw_df['user_engagement'] == plan_engagement)]
        baseline_scope = "selected campaign and audience (no exact creative/placement match)"
    if baseline.empty:
        baseline = raw_df[raw_df['campaign_number'] == plan_campaign]
        baseline_scope = "selected campaign (no exact audience match)"
    positive_spend_history = baseline[baseline['cost'] > 0]
    if not positive_spend_history.empty:
        baseline = positive_spend_history
    typical = baseline.median(numeric_only=True)
    reference_spend = max(float(typical.get('cost', 0)), 0.01)
    scale = plan_budget / reference_spend
    if scale > 3 or scale < 0.33:
        st.warning("This budget is far from the typical spend in the matching history. Treat the estimate as an extrapolation and use extra caution.")
    displays = max(1, int(max(float(typical.get('displays', 1)), 1) * scale))
    clicks = max(0, int(max(float(typical.get('clicks', 0)), 0) * scale))
    conversions_plan = max(0, int(max(float(typical.get('post_click_conversions', 0)), 0) * scale))
    payload = pd.DataFrame([{
        'month': plan_month, 'day': plan_day, 'campaign_number': plan_campaign,
        'user_engagement': plan_engagement, 'banner': plan_banner, 'placement': plan_placement,
        'displays': displays, 'cost': plan_budget, 'clicks': clicks,
        'post_click_conversions': conversions_plan,
        'ctr': clicks / displays if displays else 0.0,
        'cpc': plan_budget / clicks if clicks else 0.0
    }])
    forecast_source = "trained revenue model"
    if model is not None:
        try:
            predicted_revenue = max(0.0, float(model.predict(payload)[0]))
        except Exception:
            model = None
    if model is None:
        historic = baseline['revenue'].sum() / baseline['cost'].sum() if baseline['cost'].sum() > 0 else 0.0
        predicted_revenue = plan_budget * historic
        forecast_source = "historical return benchmark"
    predicted_profit = predicted_revenue - plan_budget
    predicted_roas = predicted_revenue / plan_budget if plan_budget else 0.0
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Estimated revenue", f"${predicted_revenue:,.2f}")
    f2.metric("Profit after ad spend", f"${predicted_profit:,.2f}")
    f3.metric("Estimated ROAS", f"${predicted_roas:.2f}")
    f4.metric("Reference daily spend", f"${reference_spend:,.2f}")
    st.caption(f"Estimate method: {forecast_source}. Traffic inputs use typical historical values from the {baseline_scope}; they are scaled with the proposed spend.")
    st.markdown("**Scenario summary**")
    st.dataframe(pd.DataFrame([{'Campaign':plan_campaign,'Month':plan_month,'Day':plan_day,'Audience':plan_engagement,'Creative':plan_banner,'Placement':plan_placement,'Daily spend':plan_budget,'Estimated revenue':predicted_revenue,'Estimated profit':predicted_profit,'ROAS':predicted_roas}]).style.format({'Daily spend':'${:,.2f}','Estimated revenue':'${:,.2f}','Estimated profit':'${:,.2f}','ROAS':'${:.2f}'}), hide_index=True, width="stretch")

    with st.expander("Forecast method and model validation", expanded=False):
        st.markdown("The planner starts from the median historical displays, clicks, and conversions in the closest available segment. It scales those traffic inputs to the proposed spend, then predicts revenue with the saved regression pipeline. If the pipeline cannot load, it applies the segment's historical revenue-to-spend ratio and labels that fallback above.")
        benchmark_path = os.path.join(BASE_DIR, "outputs", "model_comparison.csv")
        if os.path.exists(benchmark_path):
            try:
                benchmark = pd.read_csv(benchmark_path)
                st.markdown("**Saved model benchmark**")
                st.dataframe(benchmark.rename(columns={'MAE':'Mean absolute error ($)','RMSE':'Root mean squared error ($)','R2':'Test R-squared','CV_R2':'Cross-validation R-squared'}).style.format({'Mean absolute error ($)':'${:.2f}','Root mean squared error ($)':'${:.2f}','Test R-squared':'{:.3f}','Cross-validation R-squared':'{:.3f}'}), hide_index=True, width="stretch")
                st.caption("R-squared describes how closely model predictions matched held-out historical revenue. It does not prove that changing a budget will cause the forecasted result.")
            except Exception:
                st.caption("The saved benchmark file could not be read.")

st.divider()
footer_left, footer_right = st.columns([3,1])
footer_left.caption("Campaign Performance Intelligence | Historical analytics and planning estimates")
footer_right.caption(f"{len(df):,} records in current view")
