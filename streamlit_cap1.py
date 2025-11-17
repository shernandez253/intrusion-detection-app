import streamlit as st
import pandas as pd

st.write("Population of Canada")
url = "https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset/data"
st.write("Source table can be found")
link_ds = st.link_button("here", url)
st.selectbox("See full data table", options=df)
