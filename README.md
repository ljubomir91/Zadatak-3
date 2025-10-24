# Automatska Klasifikacija Proizvoda po Kategorijama

Ovaj repozitorijum sadrži kompletan projekat za mašinsko učenje koji automatski predviđa kategoriju proizvoda na osnovu njegovog naziva (Product Title). Model je treniran na datasetu `products.csv` koristeći Multinomial Naive Bayes algoritam implementiran ručno sa NumPy i Pandas.

## Struktura Projekta
- `products.csv`: Skup podataka za treniranje (originalni fajl iz zadatka).
- `train_model.py`: Skript za treniranje i čuvanje modela u `model.pkl`.
- `predict_category.py`: Skript za interaktivno testiranje modela (unos naziva proizvoda, ispis predviđene kategorije).
- `analysis.ipynb`: Jupyter notebook sa analizom podataka, pripremom, treniranjem, evaluacijom i vizualizacijama.
- `model.pkl`: Sačuvani model (generiše se pokretanjem `train_model.py`).

## Potrebne Biblioteke
- Python 3.12+
- pandas
- numpy
- pickle
- collections (standardna biblioteka)

Nema potrebe za instalacijom dodatnih paketa van osnovnih.

## Kako Pokrenuti
1. Trenirajte model: `python train_model.py` (ovo kreira `model.pkl` i ispisuje tačnost na test skupu).
2. Testirajte model interaktivno: `python predict_category.py` (unesite naziv proizvoda, napišite 'exit' za kraj).
3. Otvorite notebook: Koristite Jupyter da otvorite `analysis.ipynb` za detaljnu analizu i evaluaciju.

## Evaluacija Modela
- Tačnost (Accuracy): ~94% na test skupu (80/20 split).
- U notebooku su uključene metrike: precision, recall, F1-score po kategorijama, i matrica zabune.

## Test Primeri
- Unos: "iphone 7 32gb gold,4,3,Apple iPhone 7 32GB	" -> Očekivano: "mobile phones"
- Unos: "olympus e m10 mark iii geh use silber" -> Očekivano: "digital cameras"
- Unos: "kenwood k20mss15 solo" -> Očekivano: "microwaves"
- Unos: "bosch wap28390gb 8kg 1400 spin" -> Očekivano: "Washing Machines"
- Unos: "bosch serie 4 kgv39vl31g" -> Očekivano: "Fridge Freezers"
- Unos: "smeg sbs8004po" -> Očekivano: "Fridge Freezers"

Model je robustan za slične nazive proizvoda.