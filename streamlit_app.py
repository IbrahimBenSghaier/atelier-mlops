"""Atelier 4 bis : interface web Streamlit pour l'API FastAPI."""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
TIMEOUT = 10

st.set_page_config(page_title="Prédiction du churn", page_icon="🏦", layout="centered")


# ------------------------------------------------------------------
# ETAT DE L'API (barre latérale)
# ------------------------------------------------------------------


def api_is_up() -> bool:
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


with st.sidebar:
    st.header("État de l'API")
    if api_is_up():
        st.success("🟢 API joignable")
    else:
        st.error("🔴 API injoignable")
    st.caption(f"Adresse : {API_URL}")


# ------------------------------------------------------------------
# FORMULAIRE
# ------------------------------------------------------------------

st.title("Prédiction du départ d'un client")
st.write(
    "Renseignez les caractéristiques du client puis cliquez sur **Prédire** "
    "pour savoir s'il risque de quitter la banque."
)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Score de crédit", min_value=300, max_value=900, value=619
        )
        gender = st.selectbox("Genre", ["Female", "Male"])
        age = st.slider("Âge", min_value=18, max_value=100, value=42)
        tenure = st.slider("Ancienneté (années)", min_value=0, max_value=10, value=2)
        balance = st.number_input(
            "Solde du compte", min_value=0.0, max_value=300000.0, value=0.0
        )

    with col2:
        num_of_products = st.selectbox("Nombre de produits", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Possède une carte de crédit", ["Oui", "Non"])
        is_active_member = st.selectbox("Membre actif", ["Oui", "Non"])
        estimated_salary = st.number_input(
            "Salaire estimé", min_value=0.0, max_value=250000.0, value=101348.88
        )

    submitted = st.form_submit_button("Prédire")


# ------------------------------------------------------------------
# APPEL DE L'API
# ------------------------------------------------------------------

if submitted:
    payload = {
        "CreditScore": int(credit_score),
        "Gender": 1 if gender == "Male" else 0,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_of_products),
        "HasCrCard": 1 if has_cr_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active_member == "Oui" else 0,
        "EstimatedSalary": float(estimated_salary),
    }

    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(
                f"{API_URL}/predict", json=payload, timeout=TIMEOUT
            )
    except requests.exceptions.ConnectionError:
        st.error(
            "Impossible de joindre l'API. Vérifiez qu'elle est démarrée "
            f"sur {API_URL}."
        )
    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")
    else:
        if response.status_code == 200:
            prediction = response.json()["prediction"]
            if prediction == 1:
                st.metric("Résultat", "Départ probable")
                st.warning("⚠️ Ce client risque de quitter la banque.")
            else:
                st.metric("Résultat", "Client fidèle")
                st.success("✅ Ce client devrait rester.")
        elif response.status_code == 422:
            st.error("Données refusées par l'API (422) : vérifiez les champs saisis.")
        elif response.status_code == 500:
            st.error("Erreur interne de l'API (500) pendant la prédiction.")
        else:
            st.error(f"Erreur inattendue de l'API (code {response.status_code}).")
