import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="DS Assignment 04 Dashboard", layout="wide")

# ------------------- HEADER -------------------
st.title("📊 Data Science Assignment 04 Dashboard")
st.write("Interactive visualizations generated from your notebook.")

st.markdown("""---""")

# ------------------- LOAD DATA -------------------
st.header("📥 Load Dataset")

uploaded_file = st.file_uploader("Upload your marks_dataset.xlsx file", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.success("Dataset loaded successfully!")
    
    st.subheader("🔎 Preview of Data")
    st.dataframe(df.head())

    st.markdown("""---""")

    # ------------------- SUMMARY STATISTICS -------------------
    st.header("📈 Summary Statistics")
    st.write("This section provides descriptive analysis of the dataset.")

    st.write(df.describe())

    st.markdown("""---""")

    # ------------------- VISUALIZATION 1 -------------------
    st.header("🎯 Marks Distribution")

    st.write("A histogram showing how marks are distributed across students.")

    fig, ax = plt.subplots()
    ax.hist(df[df.columns[1]], bins=10)
    ax.set_xlabel("Marks")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Marks")

    st.pyplot(fig)

    st.markdown("""---""")

    # ------------------- VISUALIZATION 2 -------------------
    # Convert x-axis (student names or IDs) to string to avoid TypeError
    x_values = df[df.columns[0]].astype(str)
    y_values = df[df.columns[1]]

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.bar(x_values, y_values)

    ax2.set_xticklabels(x_values, rotation=45)
    ax2.set_xlabel("Students")
    ax2.set_ylabel("Marks")
    ax2.set_title("Marks of All Students")

    st.pyplot(fig2)


    st.markdown("""---""")

    # ------------------- ANALYSIS NOTES -------------------
    st.header("📝 Insights & Observations")

    st.write("""
    - The histogram shows how marks are spread across the class.  
    - The bar chart gives a quick comparison of individual student performance.  
    - Summary statistics help identify min/max, average marks, and variability.  
    """)

else:
    st.info("Please upload `marks_dataset.xlsx` to begin.")
