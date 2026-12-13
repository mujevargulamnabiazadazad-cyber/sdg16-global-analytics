
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

st.set_page_config(
    page_title="SDG 16 Global Analytics",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 GLOBAL PEACE & JUSTICE ANALYTICS")
st.caption(
    "SDG 16 | Global Crime, Justice and Governance Dashboard"
)

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("SDG16_Cleaned_Dataset.csv")
    return data

try:
    df = load_data()
except Exception as e:
    st.error(
        "Dataset not found. Upload "
        "SDG16_Cleaned_Dataset.csv alongside app.py."
    )
    st.stop()

features = [
    "Rule_of_Law",
    "Control_of_Corruption",
    "Government_Effectiveness",
    "Voice_and_Accountability"
]

required = [
    "Country",
    "Country_Code",
    "Year",
    "Homicide_Rate"
] + features

missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

for col in required[2:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Sidebar filters
st.sidebar.header("Dashboard Filters")

years = sorted(df["Year"].dropna().unique())

selected_years = st.sidebar.slider(
    "Select year range",
    min_value=int(min(years)),
    max_value=int(max(years)),
    value=(int(min(years)), int(max(years)))
)

countries = sorted(df["Country"].dropna().unique())

selected_countries = st.sidebar.multiselect(
    "Select countries",
    countries,
    default=[]
)

filtered = df[
    df["Year"].between(*selected_years)
].copy()

if selected_countries:
    filtered = filtered[
        filtered["Country"].isin(selected_countries)
    ]

# Latest country observations
latest = (
    filtered.dropna(subset=["Homicide_Rate"])
    .sort_values("Year")
    .groupby("Country_Code")
    .tail(1)
)

# Overview
st.header("1. Global Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Countries", latest["Country_Code"].nunique())

c2.metric(
    "Average Homicide Rate",
    f"{latest['Homicide_Rate'].mean():.2f}"
)

c3.metric(
    "Average Rule of Law",
    f"{latest['Rule_of_Law'].mean():.2f}"
)

c4.metric("Total Records", len(filtered))

st.caption(
    "Homicide rate is measured per 100,000 people. "
    "Averages describe available observations."
)

# Crime analysis
st.header("2. Global Crime Analysis")

crime_data = filtered.dropna(subset=["Homicide_Rate"])

if not crime_data.empty:

    fig = px.histogram(
        crime_data,
        x="Homicide_Rate",
        nbins=35,
        title="Homicide Rate Distribution",
        color_discrete_sequence=["#2878B5"]
    )
    st.plotly_chart(fig, use_container_width=True)

    top = latest.nlargest(10, "Homicide_Rate")

    fig = px.bar(
        top.sort_values("Homicide_Rate"),
        x="Homicide_Rate",
        y="Country",
        orientation="h",
        title="10 Highest Latest Available Homicide Rates"
    )
    st.plotly_chart(fig, use_container_width=True)

# Geospatial analysis
st.header("3. Interactive Global Map")

if not latest.empty:

    fig = px.choropleth(
        latest,
        locations="Country_Code",
        color="Homicide_Rate",
        hover_name="Country",
        hover_data=["Year"],
        color_continuous_scale="Reds",
        title="Global Homicide Rate Map",
        labels={"Homicide_Rate": "Rate per 100,000"}
    )

    st.plotly_chart(fig, use_container_width=True)

# Governance analysis
st.header("4. Governance and Justice Analysis")

governance = filtered[features + ["Homicide_Rate"]]

correlation = governance.corr()

fig = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    title="Governance and Homicide Correlation"
)

st.plotly_chart(fig, use_container_width=True)

fig = px.scatter(
    latest.dropna(
        subset=["Rule_of_Law", "Homicide_Rate"]
    ),
    x="Rule_of_Law",
    y="Homicide_Rate",
    hover_name="Country",
    color="Government_Effectiveness",
    title="Rule of Law vs Homicide Rate"
)

st.plotly_chart(fig, use_container_width=True)

# Historical trends
st.header("5. Historical Trend Analysis")

trend = (
    filtered.groupby("Year")["Homicide_Rate"]
    .median()
    .reset_index()
)

fig = px.line(
    trend,
    x="Year",
    y="Homicide_Rate",
    markers=True,
    title="Year-wise Median Homicide Rate"
)

st.plotly_chart(fig, use_container_width=True)

# Machine learning
st.header("6. Machine Learning Analysis")

ml_data = filtered.dropna(
    subset=["Homicide_Rate"]
).copy()

if len(ml_data) >= 30:

    threshold = ml_data["Homicide_Rate"].quantile(0.75)

    ml_data["High_Homicide"] = (
        ml_data["Homicide_Rate"] >= threshold
    ).astype(int)

    X = ml_data[features]
    y = ml_data["High_Homicide"]
    groups = ml_data["Country_Code"]

    if y.nunique() == 2 and groups.nunique() >= 5:

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups)
        )

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if y_train.nunique() == 2 and y_test.nunique() == 2:

            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("rf", RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42
                ))
            ])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            a, b, c = st.columns(3)

            a.metric(
                "Accuracy",
                f"{accuracy_score(y_test, predictions):.3f}"
            )

            b.metric(
                "F1 Score",
                f"{f1_score(y_test, predictions):.3f}"
            )

            c.metric(
                "ROC-AUC",
                f"{roc_auc_score(y_test, probabilities):.3f}"
            )

            importance = pd.DataFrame({
                "Feature": features,
                "Importance": model.named_steps[
                    "rf"
                ].feature_importances_
            })

            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest Feature Importance"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Insufficient class diversity in the test split.")
    else:
        st.warning("Insufficient country or class diversity.")
else:
    st.warning("Not enough observations for machine learning.")

# Clustering
st.header("7. Global Country Clustering")

cluster_data = (
    latest.dropna(subset=features + ["Homicide_Rate"])
    .copy()
)

if len(cluster_data) >= 3:

    cluster_features = features + ["Homicide_Rate"]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        cluster_data[cluster_features]
    )

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_data["Cluster"] = kmeans.fit_predict(
        X_scaled
    )

    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(X_scaled)

    cluster_data["PCA_1"] = pca_result[:, 0]
    cluster_data["PCA_2"] = pca_result[:, 1]

    fig = px.scatter(
        cluster_data,
        x="PCA_1",
        y="PCA_2",
        color="Cluster",
        hover_name="Country",
        title="Country Clusters Using PCA"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Profile")

    st.dataframe(
        cluster_data.groupby("Cluster")[
            cluster_features
        ].mean().round(2),
        use_container_width=True
    )

# Data table
st.header("8. Country Data Explorer")

st.dataframe(
    filtered.sort_values("Year", ascending=False),
    use_container_width=True
)

st.download_button(
    "Download Filtered Dataset",
    filtered.to_csv(index=False),
    file_name="SDG16_Filtered_Data.csv",
    mime="text/csv"
)

st.success("SDG 16 Global Analytics Dashboard Loaded Successfully!")

st.caption(
    "Research and educational dashboard. "
    "Associations do not establish causation. "
    "Country reporting and data availability vary."
)
