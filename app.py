import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

st.title("Clustering Algorithm Comparison Dashboard")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df)

    data = df.select_dtypes(include=['float64','int64'])

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Dataset Visualization",
        "K-Means",
        "DBSCAN",
        "Hierarchical",
        "PCA",
        "Algorithm Comparison"
    ])

# ---------------------------------------------------

    with tab1:
        st.subheader("Scatter Plot")

        x = st.selectbox("X Axis", data.columns)
        y = st.selectbox("Y Axis", data.columns)

        fig, ax = plt.subplots()
        sns.scatterplot(x=data[x], y=data[y])
        st.pyplot(fig)

# ---------------------------------------------------

    with tab2:
        st.subheader("K-Means Clustering")

        k = st.slider("Number of clusters",2,10,3)

        model = KMeans(n_clusters=k, random_state=42)
        labels = model.fit_predict(scaled_data)

        score = silhouette_score(scaled_data, labels)

        st.write("Silhouette Score:", score)

        fig, ax = plt.subplots()
        ax.scatter(data.iloc[:,0], data.iloc[:,1], c=labels)
        st.pyplot(fig)

        st.subheader("Elbow Method")

        inertia = []
        k_range = range(1,11)

        for i in k_range:
            km = KMeans(n_clusters=i)
            km.fit(scaled_data)
            inertia.append(km.inertia_)

        fig, ax = plt.subplots()
        ax.plot(k_range, inertia, marker='o')
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Inertia")
        st.pyplot(fig)

# ---------------------------------------------------

    with tab3:
        st.subheader("DBSCAN")

        eps = st.slider("Epsilon",0.1,5.0,0.5)
        min_samples = st.slider("Min Samples",2,10,5)

        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(scaled_data)

        if len(set(labels)) > 1:
            score = silhouette_score(scaled_data, labels)
            st.write("Silhouette Score:", score)

        fig, ax = plt.subplots()
        ax.scatter(data.iloc[:,0], data.iloc[:,1], c=labels)
        st.pyplot(fig)

# ---------------------------------------------------

    with tab4:
        st.subheader("Hierarchical Clustering")

        clusters = st.slider("Clusters",2,10,3)

        model = AgglomerativeClustering(n_clusters=clusters)
        labels = model.fit_predict(scaled_data)

        score = silhouette_score(scaled_data, labels)

        st.write("Silhouette Score:", score)

        fig, ax = plt.subplots()
        ax.scatter(data.iloc[:,0], data.iloc[:,1], c=labels)
        st.pyplot(fig)

        st.subheader("Dendrogram")

        linked = linkage(scaled_data, method='ward')

        fig, ax = plt.subplots(figsize=(8,4))
        dendrogram(linked)
        st.pyplot(fig)

# ---------------------------------------------------

    with tab5:
        st.subheader("PCA Visualization")

        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(scaled_data)

        fig, ax = plt.subplots()
        ax.scatter(pca_data[:,0], pca_data[:,1])
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")

        st.pyplot(fig)

# ---------------------------------------------------

    with tab6:
        st.subheader("Algorithm Comparison")

        scores = {}

        km = KMeans(n_clusters=3)
        km_labels = km.fit_predict(scaled_data)
        scores["KMeans"] = silhouette_score(scaled_data, km_labels)

        db = DBSCAN(eps=0.5, min_samples=5)
        db_labels = db.fit_predict(scaled_data)

        if len(set(db_labels)) > 1:
            scores["DBSCAN"] = silhouette_score(scaled_data, db_labels)
        else:
            scores["DBSCAN"] = 0

        hc = AgglomerativeClustering(n_clusters=3)
        hc_labels = hc.fit_predict(scaled_data)
        scores["Hierarchical"] = silhouette_score(scaled_data, hc_labels)

        fig, ax = plt.subplots()
        ax.bar(scores.keys(), scores.values())
        ax.set_ylabel("Silhouette Score")

        st.pyplot(fig)