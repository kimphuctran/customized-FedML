# customized-FedML — FATRAF 2.0

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Le paquet Python `fatraf` détecte les anomalies dans les séries temporelles à un ou plusieurs canaux. Son architecture Transformer–Fourier reprend [ATRAF 2.0](https://github.com/telagment/ATRAF) avec un protocole FedAvg synchrone. Les anciennes procédures LockEdge, VAE-LSTM, RUL et FedML sont hors du périmètre validé.

**Étude originale sur ATRAF et FATRAF**

Huong Thu Truong, Bac Phuong Ta, Quang Anh Le, Dan Minh Nguyen, Cong Thanh Le, Hoang Xuan Nguyen, Ha Thu Do, Hung Tai Nguyen, Kim Phuc Tran. [Light-weight federated learning-based anomaly detection for time-series data in industrial control systems](https://doi.org/10.1016/j.compind.2022.103692). *Computers in Industry*, 140 (2022), 103692.

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

Scores sur les données réservées et seuils locaux issus de la simulation rapide. L’exactitude varie nettement d’un client à l’autre. Ce test vérifie le fonctionnement général, sans optimisation des paramètres.

[Résumé](docs/quick-run-summary.json) · [Scores](docs/images/fatraf-quick-run.png)

## Reproduire les résultats

Installez Python 3.10 ou plus récent et une version compatible de PyTorch sur CPU ou CUDA. Travaillez depuis la racine du dépôt.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fatraf --help
```

La simulation rapide utilise trois clients ECG à deux canaux. Elle exécute deux tours d’autoencodage, puis deux tours de reconstruction.

```bash
DATA=FedML-Server/VAE-LSTM-related/datasets/NAB-known-anomaly
python -m fatraf simulate --channels 2 --config configs/quick.json \
  --client ecg1="$DATA/ecg_1.npz" \
  --client ecg2="$DATA/ecg_2.npz" \
  --client ecg4="$DATA/ecg_4.npz" --output runs/ecg
```

Régénérer la figure

```bash
python -m pip install matplotlib
python docs/plot_quick_run.py runs/ecg
```

Sans `--config`, la fenêtre vaut 200, la longueur latente 100, avec cinq tours par étape et une époque locale par tour. Les paramètres JSON sont définis dans [FederationConfig](fatraf/federation.py) et [Config](fatraf/detector.py).

## Entraînement sur plusieurs sites

Le coordinateur initialise la session, puis transmet le même point de contrôle aux sites par un canal confidentiel et authentifié fourni séparément.

```bash
python -m fatraf init --channels 2 --clients siteA siteB \
  --config configs/quick.json --output runs/global0.pt
```

Sur chaque site, conservez le même jeu d’entraînement pendant toute la session. Pour le second site, remplacez les identifiants et fichiers par `siteB`, `local_B.npz` et `updateB.pt`.

```bash
python -m fatraf client-update --checkpoint global0.pt \
  --client siteA --data local_A.npz --output updateA.pt
```

Le coordinateur agrège les mises à jour selon le nombre de fenêtres d’apprentissage. Tous les clients inscrits participent à chaque tour. Les mises à jour manquantes, dupliquées, périmées ou issues d’une autre session sont rejetées.

```bash
python -m fatraf aggregate --checkpoint runs/global0.pt \
  --updates updateA.pt updateB.pt --output runs/global1.pt
```

Répétez la mise à jour et l’agrégation avec les nouveaux fichiers jusqu’à `next_stage = complete`. En cas de reprise, conservez le même point de départ pour le tour. Évaluez ensuite chaque site avec le dernier modèle. `global4.pt` correspond à la configuration rapide. Gardez `detector.pt` sur place, car il contient la normalisation et le seuil du site.

```bash
python -m fatraf evaluate --checkpoint global4.pt --client siteA \
  --data local_A.npz --output runs/siteA
python -m fatraf score --detector runs/siteA/detector.pt \
  --data new_test.npz --output runs/siteA_replay
```

## Données et évaluation

Le NPZ contient des tableaux finis `training` et `test` de forme (temps, canaux), ou des vecteurs pour un seul canal. L’apprentissage seul exige `training` et le calcul des scores seul exige `test`. Pour évaluer, ajoutez soit `test_labels` (0/1), soit `idx_anomaly_test` (indices à partir de zéro). Le découpage chronologique précède les fenêtres. La normalisation utilise le début de l’apprentissage. La calibration garde au moins deux fenêtres complètes, sans étiquettes. Le seuil local vient d’un quantile ou de KQp normalisé.

La première étape fédère l’autoencodeur. La seconde fige l’encodeur et le décodeur puis entraîne le reconstructeur sur les jetons latents centraux masqués. Chaque score correspond à la fin de la fenêtre. Le rapport sépare les anomalies de fenêtre et celles du dernier instant, sans ajustement a posteriori.

## Limites

FedAvg échange des fichiers de confiance. Il ne fournit ni service réseau sécurisé, ni agrégation sécurisée, ni confidentialité différentielle, ni protection byzantine. Les mises à jour peuvent révéler des données. Le serveur ne vérifie pas l’identité réelle des clients ni leurs effectifs déclarés. N’exposez pas ces commandes à des dépôts de fichiers publics. Les anciens paramètres et points de contrôle sont incompatibles.

[Vérification](docs/fatraf-verification.md) · [Archives](docs/legacy.md)

[Protocole détaillé en anglais](README.md)
