import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import json

st.set_page_config(
    page_title="Teen Mental Health Dashboard",
    page_icon="🧠",
    layout="wide",
)

@st.cache_data
def load_data(path="Teen_Mental_Health_Dataset.csv"):
    df = pd.read_csv(path)
    return df

@st.cache_data
def preprocess(df):
    data = df.copy()
    data['gender'] = data['gender'].map({'male': 0, 'female': 1}).fillna(0).astype(int)
    interaction_map = {'low': 0, 'medium': 1, 'high': 2}
    data['social_interaction_level'] = data['social_interaction_level'].map(interaction_map).fillna(1).astype(int)
    features = [
        'age', 'daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
        'academic_performance', 'physical_activity', 'stress_level',
        'anxiety_level', 'addiction_level', 'gender', 'social_interaction_level'
    ]
    X = data[features]
    y = data['depression_label']
    return data, X, y, features

@st.cache_data
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    return model, X_test, y_test, y_pred, y_prob, auc

@st.cache_data
def feature_importance(_model, features):
    importance = pd.DataFrame({
        'feature': features,
        'importance': _model.feature_importances_
    }).sort_values('importance', ascending=False)
    return importance

@st.cache_data
def create_whatif_profile():
    return {
        'age': 17,
        'daily_social_media_hours': 9.0,
        'sleep_hours': 6.0,
        'screen_time_before_sleep': 3.0,
        'academic_performance': 2.5,
        'physical_activity': 1.0,
        'stress_level': 9,
        'anxiety_level': 9,
        'addiction_level': 8,
        'gender': 1,
        'social_interaction_level': 0,
    }

def display_notebook_code(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    st.header("Notebook Code")
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            code = ''.join(cell['source'])
            st.subheader(f"Code Cell {i+1}")
            st.code(code, language='python')
        elif cell['cell_type'] == 'markdown':
            md = ''.join(cell['source'])
            st.markdown(md)

# Page header
st.title("Teen Mental Health Analysis")
st.markdown(
    "Explore teen depression risk factors, model performance, and interactive what-if simulations "
    "for behavioral change using the dataset and Random Forest modeling."
)

# Load and preprocess
with st.spinner("Loading dataset..."):
    df = load_data()
    data, X, y, features = preprocess(df)

col1, col2 = st.columns([1.5, 1])
with col1:
    st.subheader("Dataset overview")
    st.write(data.head(10))
    st.markdown(f"- Rows: **{data.shape[0]}**  \\n                - Features: **{data.shape[1]}**  \\n                - Depression prevalence: **{data['depression_label'].mean()*100:.1f}%**")

with col2:
    st.subheader("Label distribution")
    st.bar_chart(data['depression_label'].value_counts())

st.write("---")

# Sidebar filters
st.sidebar.header("Visual selection")
show_corr = st.sidebar.checkbox("Show correlation heatmap", value=True)
show_group = st.sidebar.checkbox("Show depression group comparison", value=True)
show_effect = st.sidebar.checkbox("Show feature importance", value=True)

if show_group:
    st.subheader("Feature distributions for depressed vs non-depressed teens")
    cols = [
        'daily_social_media_hours', 'sleep_hours', 'screen_time_before_sleep',
        'stress_level', 'anxiety_level', 'addiction_level'
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        sns.histplot(data=data, x=col, hue='depression_label', kde=False,
                     palette=['#16a34a', '#dc2626'], alpha=0.6, ax=ax)
        ax.set_title(col.replace('_', ' ').title())
    st.pyplot(fig)

if show_corr:
    st.subheader("Correlation between numeric features")
    corr = data[features].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)

with st.spinner("Training classification model..."):
    model, X_test, y_test, y_pred, y_prob, auc = train_model(X, y)

st.write("---")
st.subheader("Model performance")
st.markdown(f"- Random Forest AUC: **{auc:.3f}**")

report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose().round(2)
st.dataframe(report_df)

if show_effect:
    importance_df = feature_importance(model, features)
    st.subheader("Feature importance")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis', ax=ax)
    ax.set_title("Random Forest feature importance")
    st.pyplot(fig)

st.write("---")

st.subheader("What-if intervention simulator")
base_profile = create_whatif_profile()
st.markdown("Adjust a high-risk teen profile and see how the depression probability changes.")

profile = {
    'age': st.slider('Age', 12, 20, int(base_profile['age'])),
    'daily_social_media_hours': st.slider('Daily social media hours', 0.0, 12.0, float(base_profile['daily_social_media_hours']), step=0.5),
    'sleep_hours': st.slider('Sleep hours per night', 3.0, 10.0, float(base_profile['sleep_hours']), step=0.5),
    'screen_time_before_sleep': st.slider('Screen time before sleep (hours)', 0.0, 5.0, float(base_profile['screen_time_before_sleep']), step=0.25),
    'academic_performance': st.slider('Academic performance (GPA-like)', 1.0, 4.5, float(base_profile['academic_performance']), step=0.1),
    'physical_activity': st.slider('Physical activity (hours/day)', 0.0, 6.0, float(base_profile['physical_activity']), step=0.5),
    'stress_level': st.slider('Stress level', 1, 10, int(base_profile['stress_level'])),
    'anxiety_level': st.slider('Anxiety level', 1, 10, int(base_profile['anxiety_level'])),
    'addiction_level': st.slider('Addiction level', 1, 10, int(base_profile['addiction_level'])),
    'gender': st.selectbox('Gender', options=['male', 'female'], index=1 if base_profile['gender'] == 1 else 0),
    'social_interaction_level': st.selectbox('Social interaction', options=['low', 'medium', 'high'], index=base_profile['social_interaction_level']),
}

gender_map = {'male': 0, 'female': 1}
interaction_map = {'low': 0, 'medium': 1, 'high': 2}
profile_encoded = pd.DataFrame([
    {
        'age': profile['age'],
        'daily_social_media_hours': profile['daily_social_media_hours'],
        'sleep_hours': profile['sleep_hours'],
        'screen_time_before_sleep': profile['screen_time_before_sleep'],
        'academic_performance': profile['academic_performance'],
        'physical_activity': profile['physical_activity'],
        'stress_level': profile['stress_level'],
        'anxiety_level': profile['anxiety_level'],
        'addiction_level': profile['addiction_level'],
        'gender': gender_map[profile['gender']],
        'social_interaction_level': interaction_map[profile['social_interaction_level']],
    }
])

pred_prob = model.predict_proba(profile_encoded)[0, 1]
st.metric(label="Predicted depression probability", value=f"{pred_prob*100:.1f}%")

st.markdown("**Practical insight:** Lowering stress, anxiety, and social media time while increasing sleep and physical activity can reduce predicted risk.")

st.write("---")
st.caption("Built with Streamlit using the Teen Mental Health dataset.")

# Display the notebook code
display_notebook_code("Teen_Mental_Health_Analysis_v2_executed.ipynb")
