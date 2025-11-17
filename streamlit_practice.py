import streamlit as st
import pandas as pd
import main
import matplotlib.pyplot as plt
from src.visualizations import display_bar_plot

st.title('Sparta Intrusion')

# sidebar
with st.sidebar:
    st.write("Text in the sidebar")

# columns
col1, col2, col3 = st.columns(3)
col1.write("Text in column 1")

slider = col2.slider("Choose a number in column 2", min_value=0, max_value=10)

col3.write(slider)

df = main.intrusion_df

# Tabs
tab1, tab2 = st.tabs(["Line plot", "Bar plot"])

with tab1:
    tab1.write("A line plot")
    st.line_chart(df, x="year", y=["col1", "col2", "col3"])

with tab2:
    tab1.write("bar plot")
    st.line_chart(df, x="year", y=["col1", "col2", "col3"])

# Expander (collapsible element)
with st.expander("Click to expand"):
    st.write("I am text you only see when you expand")

# Container
with st.container():
    st.write("This is inside the container")
    

st.write("This is outside the container")
# st.dataframe(df)

# line plot
# st.line_chart(df, x="year", y=["col1", "col2"])
# Bar chart

#matplot lib
# st.pyplot()

#  buttons
# primary_btn = st.button(label="primary", type="primary")
# secondary_btn = st.button(label="secondary", type="secondary")

# if primary_btn:
#     st.write("I am the primary button")

# if secondary_btn:
#     st.write("I am the secondary button")

# # check box
# st.divider()
# checkbox = st.checkbox("Do you have data?")
# if checkbox:
#     st.write("Please enter dataset")
# else:
#     st.write("No data")
# #  Radio buttons
# st.divider()

# radio = st.radio("Choose a column", options=df.columns[:], index=0, horizontal=False)

# #  Selectbox
# st.divider()
# select =  st.selectbox("Choose a column", options=df.columns[:], index=0)
# st.write(select)

# # multiselect
# st.divider()
# multiselect = st.multiselect("Choose columns: ", options=df.columns[:], default=["network_packet_size"], max_selections=4)
# st.write(multiselect)

# # slider
# st.divider()
# slider = st.slider("Select a range: ", min_value=0.0, max_value=10.0, value=2.0, step=0.05)
# st.write(slider)

# # text input
# st.divider()
# text_input = st.text_input("Whats your name?", placeholder="Ezekial")
# st.write(f"Fuck you {text_input}")

# #  number input
# st.divider()
# num_input = st.number_input("Pick a number", min_value=0, max_value=7, value=0, step=1)
# st.write(f"You picked {num_input}")

# # text areas
# st.divider()
# txt_area= st.text_area("Tell me your secrete: ", height=200, placeholder="write your message here")

with st.form("form_key"):
    st.write("What would you like to order?")
    appetizer = st.selectbox("Appetizier", options=["choice1", "choice2", "choice3"])
    maincourse = st.selectbox("Main course", options=["choice1", "choice2", "choice3"])
    dessert = st.selectbox("Dessert",options=["choice1", "choice2", "choice3"])

    wine = st.checkbox("Are you bringing your own wine?")

    visit_date = st.date_input("When are you coming?")
    visit_time = st.time_input("At what time are you coming?")

    allergies = st.text_area("Any allergies? ", height=200, placeholder="Leave us a note for allergies")

    st.form_submit_button()

st.write(f"""
        \n\t\t\tYour order summary: 
        \nAppetizer: {appetizer}
        \nMain Course: {maincourse} 
        \nDessert: {dessert}
        \nWine?: {"yes" if wine else "no"}
        \nDate: {visit_date}
        \nTime: {visit_time}
        \nAllergies: {allergies}
         """)
# st.metric(
#     label='Metric label', 
#     value=900, 
#     delta=-20, 
#     delta_color="inverse"
# )



# st.header('main')
# st.subheader('subheader')
# st.markdown('This is markdown **text**')
# st.markdown('# Header 1 \n## Header 2')
# st.caption("Caption")
# st.code("""import pandas as pd
#         and others""")
# st.text("Some text")
# st.latex('x = 2^2')

# st.divider()
# st.write('Some text here with write can display images')