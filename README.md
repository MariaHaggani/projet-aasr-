# Système de Détection d'Intrusions Réseau (IDS) par Machine Learning — CIC-IDS2017

> **Projet de TP — Sujet 1** : Sécurité des Réseaux & Machine Learning  
> **Binôme :** HAGGANI Maria & KHOUKHA Hechmi  
> **Encadrante :** Mme CHERIFI Feriel  

---

## 1. Objectif du projet

Un pare-feu traditionnel filtre le trafic selon des règles statiques (adresses IP et ports), ce qui ne suffit pas pour détecter des attaques qui passent par des ports autorisés comme le HTTP (`80`) ou le HTTPS (`443`).  
L'objectif de ce projet est de concevoir, évaluer et déployer un **IDS (Intrusion Detection System) intelligent** capable d'analyser les caractéristiques statistiques des flux réseau (durée, volumes aller/retour, taille des paquets, fenêtres TCP, débit) pour classer automatiquement chaque flux entre **trafic normal (`BENIGN`)** et **6 familles d'attaques** (`DoS`, `DDoS`, `PortScan`, `BruteForce`, `WebAttack`, `Bot`).

Le travail suit strictement les **7 étapes méthodologiques obligatoires**, s'appuie uniquement sur les **4 algorithmes vus en cours** (**KNN**, **SVM**, **Arbre de décision** et **Random Forest**), garantit **zéro fuite de données (Data Leakage)** et s'accompagne d'une **application Web Flask interactive** prête à tester.

---

## 2. Architecture du dossier `PROJETAASRFINAL/`

```text
PROJETAASRFINAL/
├── .gitignore                           # Exclut MachineLearningCVE/ (>800 Mo) et caches Python/Jupyter
├── README.md                            # Documentation complète du dépôt Git (ce fichier)
├── requirements.txt                     # Dépendances Python du projet
├── lancer_app.bat                       # Lanceur Windows en un double-clic pour l'interface Flask
├── app/
│   ├── __init__.py
│   ├── app_ids.py                       # Serveur Web Flask (API + comparaison des 4 modèles)
│   └── templates/
│       └── index.html                   # Interface Web à 3 onglets (flux unique, CSV, métriques)
├── data/
│   ├── README.md                        # Instructions pour le dataset CIC-IDS2017 complet
│   └── demo_70_flux.csv                 # Échantillon de test de 70 flux réels (10 par famille)
├── docs/
│   ├── Rapport_IDS_CICIDS2017_Final.pdf # Rapport final complet en PDF (15 pages, sommaire, captures et 12 figures)
│   └── Rapport_IDS_CICIDS2017_Final.docx# Version Word modifiable du rapport final
├── models/
│   └── modele_ids.joblib                # Bundle des modèles entraînés, Top 20 variables et médianes
├── notebooks/
│   └── IDS_CICIDS2017_Sujet1.ipynb      # Notebook unique complet et déjà exécuté (47 cellules, 7 étapes)
└── MachineLearningCVE/                  # Les 8 CSV bruts CIC-IDS2017 (en local, ignorés par .gitignore)
```

---

## 3. Explication approfondie des 7 étapes réalisées

### Étape 1 — Exploration des données et visualisations
* **Chargement :** Le dataset CIC-IDS2017 est réparti sur **8 fichiers CSV** (du lundi au vendredi). Nous chargeons **1 ligne sur 5 (20 %)** de chaque fichier (`skiprows`), ce qui donne **566 145 flux** et **79 colonnes** (`54` entiers, `24` flottants, `1` colonne `Label`) en ~19 secondes sans saturer la mémoire.
* **Nettoyage des noms :** Suppression des espaces parasites dans les noms de colonnes (ex. `' Destination Port'` $\rightarrow$ `'Destination Port'`) et les labels.
* **Contrôle qualité initial :**
  * Valeurs manquantes (`NaN`) : **276**
  * Valeurs infinies (`Inf`, causées par une division par une durée nulle dans CICFlowMeter) : **866**
  * Lignes dupliquées : **35 125**
* **Regroupement des classes :** Les 15 étiquettes d'origine sont regroupées en **7 grandes familles** cohérentes :
  * `BENIGN` (454 617 flux, soit ~80 % du dataset)
  * `DoS` (*DoS Hulk, GoldenEye, slowloris, Slowhttptest* : 50 577 flux)
  * `PortScan` (31 794 flux)
  * `DDoS` (25 606 flux)
  * `BruteForce` (*FTP-Patator, SSH-Patator* : 2 701 flux)
  * `WebAttack` (*Brute Force, XSS, SQL Injection* : 442 flux)
  * `Bot` (402 flux)
  * *(Les classes `Infiltration` (5 flux) et `Heartbleed` (1 flux) sont trop rares pour une validation croisée à 5 plis.)*
* **Visualisations :** Graphique en camembert (`Trafic normal vs Attaques`) et diagramme en barres en échelle logarithmique montrant le fort déséquilibre entre classes.

---

### Étape 2 — Prétraitement et gestion du déséquilibre
* **Nettoyage complet (dans l'ordre strict) :**
  1. Remplacement des valeurs infinies (`inf`, `-inf`) par `NaN` puis suppression des lignes incomplètes (`-571` lignes).
  2. Suppression des valeurs physiquement impossibles (`Flow Duration < 0`, débits ou tailles minimales négatives : `-18` lignes).
  3. Suppression de **8 colonnes constantes** (toujours égales à `0`, ex. `Bwd PSH Flags`, `Fwd Avg Bytes/Bulk`).
  4. **Suppression des 34 952 doublons avant le découpage train/test**, afin qu'aucun flux identique ne se retrouve à la fois dans l'entraînement et le test.
  5. Retrait de `Heartbleed` et `Infiltration`. Taille finale propre : **530 598 flux** et **70 variables explicatives**.
* **Échantillonnage & séparation :** Pour garder un temps d'exécution raisonnable sur les 4 modèles (notamment le SVM RBF) tout en conservant **100 % des attaques minoritaires** (`Bot`, `WebAttack`, `BruteForce`), les classes massives sont plafonnées (`8 000 BENIGN`, `1 500` chacun pour `DoS`, `DDoS`, `PortScan`), puis découpées en **80 % entraînement (`12 243` flux)** et **20 % test (`3 061` flux)** via `train_test_split(..., stratify=y)`.
* **Normalisation (`QuantileTransformer`) :** Les échelles varient énormément (`Flow Duration` jusqu'à `1,2 × 10⁸`, `Flow Bytes/s` jusqu'à `2,07 × 10⁹` contre `0/1` pour les drapeaux TCP). `QuantileTransformer` ramène chaque variable sur une échelle uniforme `[0, 1]` et neutralise l'effet des valeurs extrêmes, tout en étant **ajusté uniquement sur les données d'entraînement**.
* **Étude du déséquilibre des classes :** Dans `X_train`, `BENIGN` (6 400 flux) est ~20 fois plus fréquent que `Bot` (318) ou `WebAttack` (350). Comparaison en validation croisée 5 plis sur `X_train` :
  * Sans correction : F1-macro = `0,9854 ± 0,0056`
  * `class_weight="balanced"` : F1-macro = `0,9831 ± 0,0036`
  * `SMOTE` (sur les plis d'entraînement uniquement) : F1-macro = `0,9863 ± 0,0033`
  * **Choix retenu :** `class_weight="balanced"` pour **SVM, Arbre de décision et Random Forest** (donne plus de poids aux classes rares sans créer de fausses données), et léger **SMOTE** (cible minimale 600 flux par classe, uniquement sur l'entraînement) pour **KNN** qui ne possède pas de paramètre `class_weight`.

---

### Étape 3 — Sélection de variables (Feature Selection)
* Pour éviter toute fuite de données, toute l'analyse est réalisée **uniquement sur `X_train`**.
* **Analyse de corrélation :** Détection de **27 variables fortement corrélées** ($|r| > 0,95$, par exemple entre tailles totales et sous-flux).
* **Comparaison `SelectKBest` vs `Random Forest` :** `SelectKBest` (ANOVA) retient souvent plusieurs variables linéairement redondantes ; le classement par importance d'un **Random Forest (`SelectFromModel`, top 20)** sélectionne des variables plus complémentaires :
  * Port et empreinte TCP : `Destination Port`, `Init_Win_bytes_backward`, `Init_Win_bytes_forward`, `min_seg_size_forward`, `Fwd Header Length.1`, `Bwd Header Length`.
  * Tailles de paquets aller/retour et débit : `Avg Fwd/Bwd Segment Size`, `Bwd/Fwd Packet Length (Mean, Max, Min, Std)`, `Subflow Fwd Bytes`, `Total Length of Fwd/Bwd Packets`, `Max Packet Length`, `Packet Length Mean`, `Average Packet Size`, `Flow Bytes/s`.
* Réduire de `70` à `20` variables diminue le bruit et accélère fortement l'entraînement et l'inférence.

---

### Étape 4 — Les 4 algorithmes et la validation croisée sans fuite
Nous comparons uniquement les 4 algorithmes du cours :
1. **KNN (`KNeighborsClassifier`, `k=5`) :** Classe un flux selon la majorité de ses 5 voisins les plus proches. Simple mais sensible aux échelles et au temps de recherche.
2. **SVM (`SVC`, noyau `RBF`, `C=3`) :** Cherche une frontière à marge maximale dans un espace transformé. Coûteux en calcul et sensible au chevauchement entre classes.
3. **Arbre de décision (`DecisionTreeClassifier`, `max_depth=15`) :** Enchaîne des règles conditionnelles rapides (`Si ... Alors ...`). Extrêmement rapide en inférence (`< 1 µs`), mais plus sensible aux variations que Random Forest.
4. **Random Forest (`RandomForestClassifier`, 100 arbres) :** Combine 100 arbres par vote majoritaire pour réduire la variance et éviter le surapprentissage.

**Protocole `StratifiedKFold` à 5 plis (sur `X_train` uniquement) :**  
Dans chaque pli, `VarianceThreshold`, la sélection des 20 variables par Random Forest, `QuantileTransformer` et `SMOTE` (pour KNN) sont recalculés **uniquement sur les 4 plis d'entraînement**, puis testés sur le 5e pli :
* **Random Forest :** F1-macro = **`0,9878 ± 0,0037`** (Accuracy = `0,9925`)
* **Arbre de décision :** F1-macro = `0,9842 ± 0,0049` (Accuracy = `0,9905`)
* **KNN :** F1-macro = `0,9748 ± 0,0089` (Accuracy = `0,9850`)
* **SVM (RBF) :** F1-macro = `0,9304 ± 0,0063` (Accuracy = `0,9617`)

---

### Étape 5 — Évaluation orientée sécurité (sur `X_test`, 3 061 flux inédits)
En cybersécurité, l'Accuracy seule est insuffisante car 80 % du trafic est normal. Nous mesurons les **7 métriques de sécurité** :

| Algorithme | Accuracy | Precision | Recall | F1-macro | PR-AUC | FPR (`BENIGN` -> Attaque) | Temps d'inférence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0,9954** | **0,9949** | 0,9913 | **0,9931** | **0,9949** | **0,25 %** | 17,21 µs/flux |
| **Arbre de décision** | 0,9938 | 0,9844 | **0,9964** | 0,9902 | 0,9794 | 0,88 % | **0,39 µs/flux** |
| **KNN (`k=5`)** | 0,9882 | 0,9780 | 0,9842 | 0,9810 | 0,9894 | 1,25 % | 58,35 µs/flux |
| **SVM (`RBF`)** | 0,9605 | 0,8939 | 0,9850 | 0,9280 | 0,9053 | 7,06 % | 299,98 µs/flux |

* **Conclusion de l'évaluation :** **Random Forest** offre le meilleur équilibre (meilleur F1, meilleur PR-AUC et seulement **0,25 %** de fausses alertes). L'Arbre est le plus rapide mais produit 3,5× plus de faux positifs. Le SVM génère trop de fausses alertes (`7,06 %`).

---

### Étape 6 — Analyse critique et limites
1. **Faux positifs (`4` sur `1 600` flux normaux, FPR = `0,25 %`) :** 2 flux normaux confondus avec `PortScan` et 2 avec `WebAttack`. *Solutions :* ajuster le seuil de probabilité, ajouter une liste blanche pour les serveurs connus (sauvegardes/supervision) et corréler plusieurs alertes avant d'alerter le SOC.
2. **Faux négatifs (`10` attaques ratées sur `1 461`, taux d'oubli = `0,68 %`) :** 3 `PortScan`, 3 `DoS`, 2 `WebAttack`, 1 `DDoS` et 1 `Bot` classés `BENIGN`. C'est l'erreur la plus critique. *Solutions :* coupler l'IDS ML avec un moteur de signatures (`Suricata`/`Snort`).
3. **Data Leakage (fuite de données) :** Évité grâce à la déduplication avant split et au recalcul complet du prétraitement et de SMOTE à l'intérieur des plis d'entraînement.
4. **Biais du dataset & tests de généralisation :**
   * **Sans `Destination Port` :** Le F1-macro passe de `0,9931` à `0,9877`. Le modèle ne dépend pas uniquement des ports mais exploite réellement la taille des paquets, les fenêtres TCP et les débits.
   * **Attaque `SSH-Patator` cachée à l'entraînement :** Les **138 flux `SSH-Patator` du test sont tous classés `BENIGN`** (même si `FTP-Patator` était présent). Cela démontre qu'un classifieur supervisé détecte très bien les attaques déjà apprises, mais reste limité face aux attaques inconnues (*zero-day*).
   * **Biais de CIC-IDS2017 :** Jeu de données simulé en laboratoire en 2017, peu représentatif du trafic moderne chiffré (`TLS 1.3`, `HTTP/3 QUIC`). Un réentraînement régulier sur captures locales est indispensable.

---

### Étape 7 — Déploiement dans un réseau réel
* **Placement :** Derrière le pare-feu périmétrique, sur le **switch cœur de réseau** en **mode passif (hors coupure)** pour ne jamais ralentir ou bloquer le réseau en cas de panne.
* **Capture & extraction :** Le switch copie le trafic via un **port miroir (SPAN)** ou un **TAP optique** vers l'extracteur **`CICFlowMeter` (ou `Zeek`)**, qui reconstruit les flux et calcule les 20 variables.
* **Prédiction & alertes :** Une **API Python (Flask/FastAPI)** applique `QuantileTransformer` + **Random Forest** (`~17 µs/flux`) et envoie les alertes JSON/Syslog vers un **SIEM (`Wazuh`, `Splunk`, `ELK`)** pour notification de l'équipe **SOC**.
* **Limites terrain :** Chiffrement `TLS 1.3 / QUIC`, perte de paquets possible à `10 Gbps+`, dérive des données (*concept drift*) et besoin de coupler avec des règles `Suricata` et de la détection d'anomalies non supervisée pour les *zero-day*.

---

## 4. Application Web Flask & Guide de lancement

### Comment exécuter le projet
* **Installer les dépendances :**
  ```bash
  pip install -r requirements.txt
  ```
* **Lancer le notebook sous Anaconda / Jupyter :**
  ```bash
  jupyter notebook notebooks/IDS_CICIDS2017_Sujet1.ipynb
  ```
* **Lancer l'interface Web de test :**  
  Double-cliquez sur **`lancer_app.bat`** ou exécutez :
  ```bash
  python app/app_ids.py
  ```
  Le serveur démarre et ouvre automatiquement `http://127.0.0.1:5000`.

### Publier sur un dépôt Git
Le fichier `.gitignore` exclut automatiquement le dossier volumineux `MachineLearningCVE/` (> 800 Mo) ainsi que les caches locaux :
```bash
git init
git add .
git commit -m "Projet IDS CIC-IDS2017 - Sujet 1 (Notebook, App Flask et Rapport Final)"
```

### Les 3 onglets de l'interface
1. **Onglet 1 — Tester un flux (formulaire simple) :** Contient les 20 variables regroupées par thème et **7 boutons de préréglages** issus de vrais flux de test (`BENIGN`, `Bot`, `BruteForce`, `DDoS`, `DoS`, `PortScan`, `WebAttack`). Un clic sur *« Analyser ce flux »* affiche le verdict et compare en direct les 4 algorithmes.
2. **Onglet 2 — Tester un fichier CSV :** Permet d'importer un des gros CSV de `MachineLearningCVE/` (analyse des 5 000 premières lignes) ou le fichier de démonstration **`data/demo_70_flux.csv`** (`70` flux : 10 par famille, classés à `100 %` par Random Forest).
3. **Onglet 3 — Comparaison des 4 algorithmes :** Affiche le tableau complet des performances sécurité mesurées sur `X_test`.

---

## 5. Résumé final — Ce qu'il faut retenir en 1 minute

* **Problème résolu :** Détecter automatiquement `6` types d'attaques réseau (`DoS`, `DDoS`, `PortScan`, `BruteForce`, `WebAttack`, `Bot`) par rapport au trafic normal (`BENIGN`) sur `CIC-IDS2017`.
* **Données & propreté :** Sur `566 145` flux (20 % des 8 CSV), on a nettoyé `NaN`, `Inf`, valeurs négatives, `8` colonnes constantes et **`34 952` doublons avant le split**, pour finir avec `530 598` flux propres.
* **Zéro fuite de données :** La sélection des **20 variables**, la normalisation **`QuantileTransformer`** et le rééquilibrage **`SMOTE`** (pour KNN) sont appris **uniquement sur l'entraînement** et recalculés à chaque pli de `StratifiedKFold(5)`.
* **Meilleur modèle :** **Random Forest** (`Accuracy = 0,9954`, `F1-macro = 0,9931`, `PR-AUC = 0,9949`, `FPR = 0,25 %`, `17,21 µs/flux`), devant l'Arbre de décision (`0,9902`), KNN (`0,9810`) et SVM RBF (`0,9280`).
* **Limites clés montrées par nos expériences :** Le modèle ne dépend pas que des ports (`F1 = 0,9877` sans `Destination Port`), mais rate les attaques totalement inconnues (`138/138 SSH-Patator` non vus classés `BENIGN`). En entreprise, il faut donc le déployer **en écoute passive (`SPAN`)** relié à un **SIEM**, couplé à des signatures (`Suricata`) et réentraîné régulièrement.
* **Livrables prêts :** Notebook exécuté (`notebooks/IDS_CICIDS2017_Sujet1.ipynb`), Application Web (`app/app_ids.py` + `lancer_app.bat`), Modèle (`models/modele_ids.joblib`), Rapport final PDF (`docs/Rapport_IDS_CICIDS2017_Final.pdf`) et sa source Word (`docs/Rapport_IDS_CICIDS2017_Final.docx`).

---

## 6. Sources et bibliothèques

* **Dataset CIC-IDS2017 :** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018.
* **Bibliothèques Python :** `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`, `Flask`.
