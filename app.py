import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Mumbai House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# -----------------------------------
# Background and styling
# -----------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;700&display=swap');

.stApp {
    background: linear-gradient(180deg, #0f1b2d 0%, #1b2f4b 100%);
}
header[data-testid="stHeader"] { background: transparent; }

.stApp h1, .stApp h3, .stApp p, .stApp label,
[data-testid="stMetricValue"] { color: #ffffff; }

h1, h3 { font-family: 'Bricolage Grotesque', sans-serif !important; }

.stButton button {
    width: 100%;
    background: #2563eb;
    border: none;
}
.stButton button p { color: #ffffff; font-weight: 700; }
.stButton button:hover { background: #1d4ed8; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Load model and preprocessor
# -----------------------------------

@st.cache_resource
def load_files():
    model = joblib.load("models/house_price_model.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    return model, preprocessor


def get_locations(preprocessor):
    """Read the 'Area' values that the encoder learned during training."""
    for _, transformer, columns in getattr(preprocessor, "transformers_", []):
        columns = [columns] if isinstance(columns, (str, int)) else list(columns)
        columns = [
            c if isinstance(c, str) else preprocessor.feature_names_in_[c]
            for c in columns
        ]

        if "Area" not in columns:
            continue

        steps = [s for _, s in getattr(transformer, "steps", [])] or [transformer]

        for step in steps:
            if hasattr(step, "categories_"):
                values = step.categories_[columns.index("Area")]
                return sorted(str(v) for v in values if pd.notna(v))

    return []


def format_price(value):
    """Show the price in lakh or crore."""
    if value >= 1e7:
        return f"₹ {value / 1e7:.2f} Cr"
    return f"₹ {value / 1e5:.1f} Lakh"


model, preprocessor = load_files()
locations = get_locations(preprocessor)

if not locations:
    st.error("Could not read the location list from the preprocessor.")
    st.stop()

# -----------------------------------
# Inputs
# -----------------------------------

st.title("🏠 Mumbai House Price Prediction")
st.write("Choose your property details to get an estimated price.")

area = st.selectbox(
    "Location",
    options=locations,
    index=None,
    placeholder="Select a location"
)

total_area = st.number_input(
    "Total Area (sq. ft.)",
    min_value=100,
    max_value=4000,
    value=1000,
    step=50
)

bhk = st.number_input("Number of Bedrooms (BHK)", 1, 10, 2, step=1)
baths = st.number_input("Number of Bathrooms", 1, 10, 2, step=1)
balcony = st.number_input("Number of Balconies", 0, 5, 1, step=1)

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("Predict house price"):

    if area is None:
        st.warning("Please select a location.")

    else:
        input_data = pd.DataFrame({
            "Area": [area],
            "Total_Area": [int(total_area)],
            "BHK": [float(bhk)],
            "Baths": [int(baths)],
            "Balcony": [int(balcony)]
        })

        try:
            with st.spinner("Calculating..."):
                processed = preprocessor.transform(input_data)
                price = float(model.predict(processed)[0])

            st.subheader(f"{bhk} BHK in {area}")

            left, right = st.columns(2)
            left.metric("Estimated price", format_price(price))
            right.metric("Price per sq. ft.", f"₹ {price / total_area:,.0f}")


        except Exception as e:
            st.error(f"Prediction Error: {e}")