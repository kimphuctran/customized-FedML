# customized-FedML — FATRAF 2.0

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Het Python-pakket `fatraf` detecteert anomalieën in tijdreeksen met een of meer kanalen. De Transformer–Fourier-architectuur is gebaseerd op [ATRAF 2.0](https://github.com/telagment/ATRAF) met synchrone FedAvg. De oudere LockEdge-, VAE-LSTM-, RUL- en FedML-procedures vallen buiten de gevalideerde versie.

**Oorspronkelijk onderzoek naar ATRAF en FATRAF**

Huong Thu Truong, Bac Phuong Ta, Quang Anh Le, Dan Minh Nguyen, Cong Thanh Le, Hoang Xuan Nguyen, Ha Thu Do, Hung Tai Nguyen, Kim Phuc Tran. [Light-weight federated learning-based anomaly detection for time-series data in industrial control systems](https://doi.org/10.1016/j.compind.2022.103692). *Computers in Industry*, 140 (2022), 103692.

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

Scores per client op apart gehouden gegevens en lokale drempels uit de snelle simulatie. De nauwkeurigheid verschilt sterk per client. Deze snelle controle test de werking zonder de instellingen te optimaliseren.

[Samenvatting](docs/quick-run-summary.json) · [Scores](docs/images/fatraf-quick-run.png)

## Resultaten reproduceren

Gebruik Python 3.10 of hoger met een geschikte PyTorch-versie voor CPU of CUDA. Voer de opdrachten uit vanuit de hoofdmap.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fatraf --help
```

De snelle simulatie gebruikt drie ECG-clients met elk twee kanalen. Er zijn twee ronden voor de auto-encoder en twee voor de reconstructie.

```bash
DATA=FedML-Server/VAE-LSTM-related/datasets/NAB-known-anomaly
python -m fatraf simulate --channels 2 --config configs/quick.json \
  --client ecg1="$DATA/ecg_1.npz" \
  --client ecg2="$DATA/ecg_2.npz" \
  --client ecg4="$DATA/ecg_4.npz" --output runs/ecg
```

De grafiek opnieuw maken

```bash
python -m pip install matplotlib
python docs/plot_quick_run.py runs/ecg
```

Zonder `--config` gebruikt het programma vensters van 200, een latente lengte van 100, vijf ronden per fase en één lokaal tijdperk per ronde. De JSON-velden staan in [FederationConfig](fatraf/federation.py) en [Config](fatraf/detector.py).

## Training op meerdere locaties

De coördinator start de sessie en stuurt hetzelfde controlepunt naar alle locaties via een afzonderlijk beveiligd en geauthenticeerd kanaal.

```bash
python -m fatraf init --channels 2 --clients siteA siteB \
  --config configs/quick.json --output runs/global0.pt
```

Houd per locatie de trainingsgegevens tijdens de hele sessie gelijk. Gebruik op de tweede locatie `siteB`, `local_B.npz` en `updateB.pt`.

```bash
python -m fatraf client-update --checkpoint global0.pt \
  --client siteA --data local_A.npz --output updateA.pt
```

De coördinator weegt de updates naar het aantal trainingsvensters. Alle ingeschreven clients doen aan elke ronde mee. Ontbrekende, dubbele, verouderde of sessievreemde updates worden geweigerd.

```bash
python -m fatraf aggregate --checkpoint runs/global0.pt \
  --updates updateA.pt updateB.pt --output runs/global1.pt
```

Herhaal de updates en aggregatie met nieuwe bestandsnamen tot `next_stage = complete`. Gebruik bij een nieuwe poging hetzelfde beginpunt voor die ronde. Evalueer daarna per locatie met het uiteindelijke model. Voor de snelle configuratie is dat `global4.pt`. Bewaar `detector.pt` lokaal omdat het de lokale normalisatie en drempel bevat.

```bash
python -m fatraf evaluate --checkpoint global4.pt --client siteA \
  --data local_A.npz --output runs/siteA
python -m fatraf score --detector runs/siteA/detector.pt \
  --data new_test.npz --output runs/siteA_replay
```

## Gegevens en evaluatie

Het NPZ-bestand bevat eindige arrays `training` en `test` met vorm (tijd, kanalen), of vectoren voor één kanaal. Voor alleen training volstaat `training`, voor alleen scores `test`. Voor een evaluatie voegt u óf `test_labels` (0/1) óf `idx_anomaly_test` (index vanaf nul) toe. De tijdsindeling gaat vooraf aan de vensters. De normalisatie gebruikt het eerste trainingsdeel. Voor kalibratie blijven minstens twee volledige vensters zonder labels apart. De lokale drempel volgt uit een kwantiel of genormaliseerde KQp.

De eerste fase traint de auto-encoder gezamenlijk. De tweede bevriest encoder en decoder en traint de reconstructie van gemaskeerde centrale latente tokens. Elke score hoort bij het eindpunt van het venster. Het verslag onderscheidt anomalieën in het hele venster van anomalieën op het eindpunt, zonder correctie achteraf.

## Beperkingen

FedAvg wisselt vertrouwde bestanden uit. De software biedt geen beveiligde netwerkdienst, beveiligde aggregatie, differentiële privacy of bescherming tegen Byzantijnse fouten. Updates kunnen gegevens onthullen. De server kan de identiteit en opgegeven steekproefgrootte niet zelf controleren. Maak hiervan geen openbare uploaddienst. Oudere argumenten en controlepunten zijn incompatibel.

[Verificatie](docs/fatraf-verification.md) · [Archief](docs/legacy.md)

[Volledig protocol in het Engels](README.md)
