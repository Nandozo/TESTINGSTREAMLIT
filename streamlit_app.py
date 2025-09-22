import streamlit as st
import pandas as pd

# Test if basic imports work
try:
    import numpy as np
    numpy_available = True
except ImportError:
    numpy_available = False

try:
    from sklearn.ensemble import RandomForestClassifier
    sklearn_available = True
except ImportError:
    sklearn_available = False

try:
    import plotly.express as px
    plotly_available = True
except ImportError:
    plotly_available = False

st.title("🏀 NBA Team Selection - System Test")

st.header("Library Status Check")
st.write(f"✅ Streamlit: Working")
st.write(f"✅ Pandas: Working") 
st.write(f"{'✅' if numpy_available else '❌'} NumPy: {'Available' if numpy_available else 'Not Available'}")
st.write(f"{'✅' if sklearn_available else '❌'} Scikit-learn: {'Available' if sklearn_available else 'Not Available'}")
st.write(f"{'✅' if plotly_available else '❌'} Plotly: {'Available' if plotly_available else 'Not Available'}")

st.header("File Upload Test")
uploaded_file = st.file_uploader("Test CSV Upload", type=['csv'])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File upload working!")
    st.dataframe(df.head())

st.header("Sample Data Test")
if st.button("Generate Test Data"):
    # Create sample data without NumPy if needed
    if numpy_available:
        import numpy as np
        data = {
            'Player': [f'Player_{i}' for i in range(10)],
            'Points': np.random.randint(10, 30, 10),
            'Age': np.random.randint(20, 35, 10)
        }
    else:
        import random
        data = {
            'Player': [f'Player_{i}' for i in range(10)],
            'Points': [random.randint(10, 30) for _ in range(10)],
            'Age': [random.randint(20, 35) for _ in range(10)]
        }
    
    df = pd.DataFrame(data)
    st.dataframe(df)
    
    if plotly_available:
        fig = px.bar(df, x='Player', y='Points', title='Sample Chart')
        st.plotly_chart(fig)

if sklearn_available and numpy_available:
    st.success("🎯 All libraries working! Ready for full NBA app.")
    if st.button("I'm ready for the full app!"):
        st.balloons()
        st.write("Replace this test file with the full NBA team selection app!")
else:
    st.warning("Some libraries missing. Using minimal requirements should work.")

st.markdown("""
### Next Steps:
1. If this test works, we can deploy the full app
2. If libraries are missing, we'll use simpler alternatives
3. Your NBA dataset will work with any version!
""")