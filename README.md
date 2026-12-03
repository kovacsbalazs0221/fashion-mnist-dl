# Ruházati termékek képosztályozása mély tanulással

Mély tanulás projektfeladat (Kovács Balázs, 2026). Ruhadarabokról készült 28×28-as szürkeárnyalatos képek besorolása 10 kategóriába (Fashion-MNIST). A projekt egy baseline modellt, két MLP-t és két CNN-t hasonlít össze, majd hibaelemzéssel és saliency mapekkel vizsgálja a legjobb modell döntéseit.

## 1. Probléma
| | |
|---|---|
| **Probléma** | Melyik termékkategóriába tartozik a képen látható ruhadarab? |
| **Bemenet** | 28×28 pixeles szürkeárnyalatos kép |
| **Kimenet** | 10 osztály valószínűsége (softmax) |
| **Gyakorlati jelentőség** | webáruházak automatikus kategorizálása, keresés, ajánlórendszerek |
| **Típus** | többosztályos képklasszifikáció |
| **Mérőszámok** | accuracy, macro precision / recall / F1, tévesztési mátrix, ROC-AUC (one-vs-rest) |

Osztályok: Póló/felső, Nadrág, Pulóver, Ruha, Kabát, Szandál, Ing, Sportcipő, Táska, Bokacsizma.

## 2. Adatkészlet
- **Forrás:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), Zalando Research, MIT licenc
- **Mennyiség:** 60 000 train és 10 000 test kép, osztályonként 6000, illetve 1000 (kiegyensúlyozott)
- **Címkézés:** a Zalando termékkategóriái, nem saját címkézés
- **Korlátozás:** a licenc szabad felhasználást enged, a képeken nincs személyes adat

Letöltés: a négy `.gz` fájlt a fenti repó `data/fashion` mappájából kell bemásolni ide: `data/raw/`.

## 3. Adattisztítás és előfeldolgozás (`src/data.py`)
| Ellenőrzés | Eredmény |
|---|---|
| Alak, értéktartomány, hiányzó érték | rendben (0–255) |
| Pontos duplikátum a train halmazon belül (MD5) | 0 |
| Train–test átfedés (adatszivárgás) | 0 |
| Szinte üres képek | 0 |

- Normalizálás: osztás 255-tel. Ez fix művelet, nem az adatból tanul, ezért nem okoz szivárgást.
- Data augmentation (csak tanításkor, csak a javított CNN-nél): vízszintes tükrözés, ±8% eltolás és zoom.
- Az eredmény a `results/data_report.json` fájlban van.

## 4. Felosztás
- **Train:** 54 000 kép (a train halmaz 90%-a)
- **Validation:** 6 000 kép (10%, rétegzett, seed 42), ez alapján történik a modellválasztás, az early stopping és az LR-csökkentés
- **Test:** a hivatalos 10 000 kép, **csak a végső kiértékeléshez**

Indoklás: az osztályok kiegyensúlyozottak, nincs idősor és nincsenek személyekhez kötött minták, ezért a rétegzett véletlen felosztás megfelelő.

## 5. Modellek (`src/models.py`)
| Modell | Felépítés | Paraméter |
|---|---|---|
| Baseline_LogReg | logisztikus regresszió a nyers pixeleken | 7 850 |
| MLP_Adam / MLP_SGD | Flatten → 256 → 128 → 10, ReLU, dropout 0,2 | 235 146 |
| EgyszeruCNN | 2× (Conv 3×3 + MaxPool) → Dense 128, regularizáció nélkül | 421 642 |
| JavitottCNN | 2× (2× Conv + BatchNorm + MaxPool + Dropout 0,25) → Dense 256 + BN + Dropout 0,5, augmentáció | 871 978 |

## 6. Tanítás (`src/train.py`)
Loss: sparse categorical cross-entropy · Optimizer: Adam (lr = 0,001), összehasonlításként SGD (lr = 0,01) · Batch: 128 · Epoch: max. 15–20 · Early stopping: val_loss, patience 4, a legjobb súlyok visszaállítva · ReduceLROnPlateau (×0,5, patience 2) a javított CNN-nél · He-normal inicializálás · Seed: 42.

## 7. Eredmények
| Modell | Val acc | Test acc | Macro F1 | ROC-AUC | Paraméter | Tanítás (CPU) |
|---|---|---|---|---|---|---|
| Baseline (LogReg) | 0.867 | 0.842 | 0.841 | 0.984 | 7 850 | 13 s |
| MLP + SGD | 0.870 | 0.852 | 0.852 | 0.986 | 235 146 | 34 s |
| MLP + Adam | 0.903 | 0.890 | 0.890 | 0.991 | 235 146 | 36 s |
| Egyszerű CNN | 0.925 | 0.917 | 0.917 | 0.994 | 421 642 | 121 s |
| **Javított CNN** | 0.939 | 0.932 | 0.932 | 0.996 | 871 978 | 1523 s |

A legjobb modellt a **validation** pontosság alapján választottam ki (JavitottCNN). A test halmazt csak ezután használtam.

**Értelmezés**
- **Optimizer:** ugyanaz az MLP Adammel 3,8 százalékponttal jobb, mint SGD-vel, azonos epochszám mellett. Az SGD (momentum nélkül, lr = 0,01) lassan konvergál, a 20. epochban is csökken a val loss (alultanulás).
- **Architektúra:** a CNN 2,7 ponttal jobb az MLP-nél, mert kihasználja a kép térbeli szerkezetét.
- **Overfitting:** az egyszerű CNN train pontossága ~98%, a validációé ~92%, és a val loss a 9. epoch után nő (nagy variance). Az early stopping a 13. epochban leállította.
- **Regularizáció:** a BatchNorm, a dropout és az augmentáció megszüntette a túltanulást, és további +1,5 pontot hozott. A train pontosság itt a validáció alatt van, mert tanításkor dropout és augmentáció is fut. A val loss 20 epoch után is csökkent, tehát több epochtól a modell még javulhatna.
- A teljes osztályonkénti riport: `results/classification_report_best.txt`.

![Modellek összehasonlítása](results/figures/05_modell_osszehasonlitas.png)
![Learning curve-ok](results/figures/04_learning_curves.png)

## 8. Hibaelemzés
- 679 hiba a 10 000 test képből. A tévesztések szinte mind a felsőruházati osztályok (Póló/felső, Ing, Pulóver, Kabát) között vannak. A leggyakoribb: Póló/felső → Ing (105), Ing → Póló/felső (68), Pulóver → Ing (56).
- Leggyengébb osztály: **Ing** (F1 = 0,79). A legjobbak: Táska (0,99), Nadrág (0,99), Szandál (0,99).
- A **legmagabiztosabb hibák** között több valószínűleg hibás címke van: például „Nadrág” vagy „Póló” címkéjű képek, amelyek láthatóan ruhák. A többi hiba kétértelmű eset, például magas szárú cipő a sportcipő és a bokacsizma határán.
- **Magabiztosság:** ha a modell legalább 90%-ban biztos (ez a test képek 79%-a), a pontosság 98,9%. A bizonytalan képeket valós rendszerben érdemes emberhez irányítani.
- Részletek: `results/error_analysis.json`.

![Tévesztési mátrix](results/figures/06_confusion_matrix.png)
![Legmagabiztosabb hibák](results/figures/09_legmagabiztosabb_hibak.png)

## 9. Interpretálhatóság
SmoothGrad saliency map: a predikált osztály softmax előtti pontszámának gradiense a bemeneti pixelek szerint, 30 zajos másolat átlagaként (`results/figures/11_saliency.png`).

## 10. Korlátok, torzítás, etika
- Kis felbontású, központosított, egységes hátterű képek: valódi termékfotókon a teljesítmény rosszabb lenne.
- Nincs színinformáció. A felsőruházati osztályok még ember számára is kétértelműek, és egyes címkék hibásak.
- A magabiztosság nem kalibrált: hibás predikciók is lehetnek ~100%-osak. Valós rendszerben a bizonytalan eseteket ember ellenőrizze.
- Az adat a Zalando (nyugati divat) kínálatát tükrözi, ez torzítást okozhat.
- Személyes adat nincs a képeken.

## Futtatás (reprodukálás)
```bash
pip install -r requirements.txt
# a 4 Fashion-MNIST .gz fájl a data/raw/ mappába
cd src
python train.py      # minden modell tanítása (CPU-n kb. 25 perc)
python evaluate.py   # test kiértékelés, ábrák, hibaelemzés
```
A kimenetek: `results/*.json`, `results/figures/*.png`, `models/`.

## Projektstruktúra
```
src/data.py       adatbetöltés, minőségvizsgálat, tisztítás, felosztás
src/models.py     a vizsgált hálók
src/train.py      tanítás, modellválasztás validation alapján
src/evaluate.py   test kiértékelés, ábrák, hibaelemzés, saliency
results/          metrikák (JSON), tanítási napló, ábrák
models/           a betanított modellek
```

## MI-eszközök használata
A kód, a dokumentáció és az előadás vázlata Claude (Anthropic) generatív MI-asszisztens segítségével készült. A témaválasztást, a modellek és kísérletek összeállítását, valamint az eredmények értelmezését átnéztem és megértettem.
