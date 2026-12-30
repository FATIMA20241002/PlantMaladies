# Documentation

- `cahier_des_charges.pdf`
- `uml/` : diagrammes en PlantUML (`.puml`) et leurs images (`.png`)
  - `cas_utilisation` : acteurs et cas d'usage UC1 à UC5
  - `classes` : classes des modules `api` et `core`
  - `sequence_diagnose` : déroulement de `POST /plants/diagnose`, erreurs comprises
- `rapport.pdf` (semaine 3)

Régénérer les images : `java -jar plantuml.jar -tpng -charset UTF-8 docs/uml/*.puml`
(ou l'extension PlantUML de VS Code).

Responsable : Fatima Zahraa El Khayati.
