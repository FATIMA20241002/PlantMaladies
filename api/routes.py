"""
Endpoints REST :
  POST /plants/diagnose      -> classe, confiance, top 3, uncertain
  GET  /plants/classes       -> liste des classes reconnues
  GET  /plants/info/{class}  -> fiche maladie (404 si classe inconnue)
  GET  /health               -> état de l'API et version du modèle (503 si modèle non chargé)

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
À implémenter : semaine 1 (modèle factice), semaine 2 (erreurs 400/413/422)
"""
