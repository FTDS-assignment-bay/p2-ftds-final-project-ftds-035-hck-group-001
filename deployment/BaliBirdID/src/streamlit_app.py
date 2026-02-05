# digunakan untuk menyatukan eda dan predict

import streamlit as st

# Import modules - make sure they're in the same directory
import eda
import inference

# Page config must be first Streamlit command
st.set_page_config(
    page_title="Bali Bird Identifier",
    page_icon="🦜",
    layout="centered"
)

with st.sidebar:
    st.title('Navigation')
    selection = st.radio('Go to page', ['Background', 'Prediction'])

if selection == 'Background':
    eda.run()
elif selection == 'Prediction':
    inference.run()