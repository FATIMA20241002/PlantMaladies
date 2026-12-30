"""
Interface Streamlit : diagnostic d'une photo de feuille.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Fatima Zahraa El Khayati (Chef de projet / UI)

L'interface appelle l'API avec requests et ne charge jamais le modèle.
Lancement :  streamlit run ui/app.py      (l'API doit tourner : uvicorn api.main:app)
Adresse de l'API : variable d'environnement API_URL (défaut http://localhost:8000).
"""

from __future__ import annotations

import os
from collections import defaultdict

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 30
MAX_MB = float(os.getenv("MAX_UPLOAD_MB", "5"))

st.set_page_config(page_title="Diagnostic des maladies des plantes", page_icon="🌿", layout="wide")


# ---------------------------------------------------------------- appels à l'API
@st.cache_data(ttl=60, show_spinner=False)
def get_json(path: str):
    """GET sur l'API -> (données, erreur)."""
    try:
        r = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
        return r.json(), (None if r.ok else r.json().get("detail", f"Erreur {r.status_code}"))
    except requests.RequestException:
        return None, f"API injoignable à l'adresse {API_URL}"
    except ValueError:
        return None, "Réponse invalide de l'API"


def diagnose(name: str, data: bytes, mime: str):
    try:
        r = requests.post(f"{API_URL}/plants/diagnose", files={"file": (name, data, mime)}, timeout=TIMEOUT)
    except requests.RequestException:
        return None, f"API injoignable à l'adresse {API_URL}. Vérifiez qu'elle est lancée."
    try:
        body = r.json()
    except ValueError:
        return None, f"Réponse invalide de l'API (code {r.status_code})."
    return (body, None) if r.ok else (None, body.get("detail", f"Erreur {r.status_code}"))


# ---------------------------------------------------------------- barre latérale
health, health_err = get_json("/health")
classes, _ = get_json("/plants/classes")

with st.sidebar:
    st.header("🌿 À propos")
    if health_err or not health or not health.get("model_loaded"):
        st.error(health_err or "Le modèle n'est pas chargé.")
    else:
        st.success(f"API connectée · modèle **{health['model_version']}**")
        st.caption(f"{health['num_classes']} classes · seuil d'incertitude {health['uncertainty_threshold']:.2f}")

    st.subheader("Plantes et maladies reconnues")
    if classes:
        by_plant = defaultdict(list)
        for c in classes["classes"]:
            by_plant[c["plante"]].append(c)
        for plante, items in sorted(by_plant.items()):
            with st.expander(f"{plante} ({len(items)})"):
                for c in sorted(items, key=lambda c: (c["healthy"], c["label"])):
                    st.markdown(f"- {'✅' if c['healthy'] else '🦠'} {c['label'].split(' - ', 1)[-1]}")
    else:
        st.caption("Liste indisponible (API injoignable).")

    st.divider()
    st.warning(
        "**Outil d'aide à la décision.** Il ne remplace pas l'avis d'un technicien agricole : "
        "consultez un expert avant tout traitement chimique."
    )
    st.caption("Données : PlantVillage (CC BY-SA 4.0). Projet 09 - Groupe 2.")


# ---------------------------------------------------------------- page principale
st.title("Diagnostic des maladies des plantes")
st.write("Envoyez la photo d'**une feuille** de tomate, pomme de terre, maïs ou pommier : "
         "l'application indique la maladie probable et son niveau de confiance.")

if "history" not in st.session_state:
    st.session_state.history = []

col_in, col_out = st.columns([1, 1.25], gap="large")

with col_in:
    tab_file, tab_cam = st.tabs(["📁 Importer une photo", "📷 Prendre une photo"])
    with tab_file:
        uploaded = st.file_uploader("Photo JPEG ou PNG", type=["jpg", "jpeg", "png"],
                                    help=f"{MAX_MB:g} Mo maximum")
    with tab_cam:
        captured = st.camera_input("Cadrez une seule feuille, bien éclairée")

    image = captured or uploaded
    if image is not None:
        st.image(image, caption="Aperçu", width="stretch")
        too_big = image.size > MAX_MB * 1024 * 1024
        if too_big:
            st.error(f"Fichier trop lourd ({image.size / 1e6:.1f} Mo) : {MAX_MB:g} Mo maximum.")
        go = st.button("🔍 Diagnostiquer", type="primary", width="stretch", disabled=too_big)
    else:
        st.info("Conseil : une seule feuille, sur un fond simple, sans reflet.")
        go = False

with col_out:
    if go and image is not None:
        with st.spinner("Analyse de la feuille..."):
            result, err = diagnose(image.name or "photo.jpg", image.getvalue(), image.type or "image/jpeg")
        if err:
            st.error(err)
        else:
            st.session_state.last = result
            st.session_state.history.insert(0, {
                "Photo": image.name or "caméra",
                "Diagnostic": result["label"],
                "Confiance": f"{result['confidence']:.0%}",
                "Incertain": "oui" if result["uncertain"] else "non",
            })

    result = st.session_state.get("last")
    if result:
        if result["uncertain"]:
            st.warning(f"⚠️ {result['message']}")
        elif result["healthy"]:
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"🦠 {result['message']}")

        st.subheader(("Hypothèse : " if result["uncertain"] else "") + result["label"])
        st.progress(result["confidence"], text=f"Confiance : {result['confidence']:.0%}")

        st.markdown("**Les 3 classes les plus probables**")
        for c in result["top3"]:
            st.progress(c["confidence"], text=f"{c['label']} : {c['confidence']:.1%}")

        info, info_err = get_json(f"/plants/info/{requests.utils.quote(result['prediction'], safe='')}")
        if info and not info_err:
            with st.expander("📄 Fiche : symptômes, causes, traitements", expanded=not result["healthy"]):
                if info.get("nom_scientifique"):
                    st.caption(f"Nom scientifique : *{info['nom_scientifique']}*")
                st.markdown(f"**Symptômes.** {info['symptomes']}")
                st.markdown(f"**Causes.** {info['causes']}")
                st.markdown(f"**Traitements.** {info['traitements']}")
                if info.get("prevention"):
                    st.markdown(f"**Prévention.** {info['prevention']}")
                st.markdown(f"Source : [{info['source']}]({info['source']})")
        st.caption(f"Modèle {result['model_version']} · analyse en {result['inference_ms']} ms")
    elif not go:
        st.markdown("#### Résultat")
        st.caption("Le diagnostic s'affichera ici.")

if st.session_state.history:
    st.divider()
    st.markdown("**Historique de la session**")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, width="stretch")
