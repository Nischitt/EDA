import streamlit as st

st.set_page_config(
    page_title="Scholarship Eligibility Predictor",
    page_icon="🎓",
    layout="wide"
)

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

st.sidebar.title("📌 Navigation")

if st.session_state.logged_in:
    st.sidebar.success("Logged in")
else:
    st.sidebar.warning("Not logged in")
