
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="NIIT Student Performance EDA Dashboard",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("student_performance_analysis.csv")

df = load_data()

# Sidebar filters
st.sidebar.title("Dashboard Controls")
st.sidebar.markdown("Filters applied across all analyses")

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    options=df["gender"].unique(),
    default=df["gender"].unique()
)

performance_filter = st.sidebar.multiselect(
    "Select Performance Level",
    options=df["performance_level"].unique(),
    default=df["performance_level"].unique()
)

filtered_df = df[
    (df["gender"].isin(gender_filter)) &
    (df["performance_level"].isin(performance_filter))
]

# Title & context
st.title("📊 Student Performance Analysis – EDA Dashboard")
st.markdown(
"NIIT EDA Capstone Dashboard"
    "This dashboard is built directly from the insights and analyses performed in the "
    "**NIIT_Student_Performance_Full_EDA.ipynb** notebook."
    "**Story Flow:** Problem → Analysis → Insights → Recommendations"
)

st.divider()

# KPI Section
k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg Score", round(filtered_df["average_score"].mean(), 2))
k2.metric("Avg Attendance %", round(filtered_df["attendance_percentage"].mean(), 2))
k3.metric("Avg Study Hours", round(filtered_df["study_hours_per_day"].mean(), 2))
k4.metric("Total Students", filtered_df.shape[0])

st.divider()

# Univariate Analysis
st.subheader("🔹 Univariate Analysis")

c1, c2 = st.columns(2)

with c1:
    st.markdown("**Age Distribution**")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df["age"], bins=10, kde=True, ax=ax)
    ax.set_xlabel("Age")
    st.pyplot(fig)

with c2:
    st.markdown("**Average Score Distribution**")
    fig, ax = plt.subplots()
    sns.boxplot(x=filtered_df["average_score"], ax=ax)
    ax.set_xlabel("Average Score")
    st.pyplot(fig)

st.divider()

# Bivariate Analysis
st.subheader("🔹 Bivariate Analysis")

c3, c4 = st.columns(2)

with c3:
    st.markdown("**Study Hours vs Average Score**")
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=filtered_df,
        x="study_hours_per_day",
        y="average_score",
        ax=ax
    )
    st.pyplot(fig)

with c4:
    st.markdown("**Average Score by Gender**")
    fig, ax = plt.subplots()
    sns.boxplot(
        data=filtered_df,
        x="gender",
        y="average_score",
        ax=ax
    )
    st.pyplot(fig)

st.divider()

# Multivariate Analysis
st.subheader("🔹 Multivariate Analysis")

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    filtered_df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)
st.pyplot(fig)

st.divider()

# GroupBy Insights
st.subheader("🔹 Grouped Insights")

g1, g2 = st.columns(2)

with g1:
    st.markdown("**Average Score by Gender**")
    st.dataframe(
        filtered_df.groupby("gender")["average_score"].mean().reset_index()
    )

with g2:
    st.markdown("**Attendance by Performance Level**")
    st.dataframe(
        filtered_df.groupby("performance_level")["attendance_percentage"].mean().reset_index()
    )

st.divider()

# Final Insights
st.subheader("📌 Key Insights & Recommendations")
st.markdown(
"- Study hours and attendance strongly influence academic performance."
"- Students with access to learning resources perform consistently better."
"- Performance trends highlight the need for structured academic support."
"**Recommendations:**"
"- Encourage daily study routines"
"- Improve attendance monitoring"
"- Enhance access to digital learning tools"
)

st.caption("NIIT EDA Capstone Project | Student Performance Analysis Dashboard")
