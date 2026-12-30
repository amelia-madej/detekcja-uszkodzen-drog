# Detekcja uszkodzeń polskich dróg

Porównanie detektorów **YOLO11**, **Faster R-CNN** i **SSD** w wykrywaniu uszkodzeń nawierzchni na zdjęciach z kamery samochodowej. Projekt z przedmiotu *Sieci neuronowe i uczenie głębokie*.

**Autorki:** Amelia Madej, Justyna Sarkowicz, Weronika Duda

## Dane

[CoCGRCDD](https://data.mendeley.com/datasets/snyyfknw56/1) (P. Tomiło, Politechnika Lubelska, 2024, CC BY 4.0): 2110 klatek z polskich dróg, w tym 325 bez uszkodzeń.

| Klasa | Znaczenie |
|---|---|
| C01 | pęknięcia podłużne |
| C02 | pęknięcia poprzeczne |
| C03 | pęknięcia siatkowe |
| C04 | dziury |

Zbiór (1,48 GB) i wagi modeli nie są częścią repozytorium.

## Zawartość

| Plik | Opis |
|---|---|
| `01_drogi_dane_i_YOLO.ipynb` | analiza danych, podział według scen, trening YOLO11, eksperymenty z rozdzielczością i podziałem losowym |
| `02_drogi_FasterRCNN_i_SSD.ipynb` | trening Faster R-CNN i SSD na tym samym podziale |
| `requirements.txt` | biblioteki potrzebne poza Colabem |

## Przygotowanie danych

1. Wejdź na [stronę zbioru](https://data.mendeley.com/datasets/snyyfknw56/1), kliknij plik **CoGRCDD.zip**, a potem **Download file**. Nie używaj „Download All”.
2. Nie rozpakowuj pliku. Notatnik zrobi to sam.

Oba notatniki korzystają z folderu `projekt_drogi`:

```
projekt_drogi/
├── CoGRCDD.zip       <- trzeba dodać samodzielnie
├── podzial_sceny/    <- tworzy notatnik 01, wymaga go notatnik 02
└── runs/             <- wyniki i wagi modeli
```

## Uruchomienie w Google Colab (zalecane)

1. Na Dysku Google utwórz folder `projekt_drogi` i wgraj do niego `CoGRCDD.zip`.
2. Na [colab.research.google.com](https://colab.research.google.com) wybierz **Plik → Prześlij notatnik** i wskaż plik `.ipynb`.
3. Włącz GPU: **Środowisko wykonawcze → Zmień typ środowiska wykonawczego → T4 GPU**.
4. Uruchamiaj komórki po kolei i zezwól na dostęp do Dysku.

Najpierw uruchom notatnik 01 przynajmniej do punktu 6 (zapis podziału), potem 02.

## Uruchomienie na własnym komputerze

Potrzebny jest Python 3.11 lub nowszy i ok. 10 GB wolnego miejsca. Do treningu zalecana jest karta NVIDIA z co najmniej 6 GB pamięci. Bez niej kod zadziała na procesorze, ale trening będzie bardzo wolny.

```bash
git clone https://github.com/amelia-madej/detekcja-uszkodzen-drog.git
cd detekcja-uszkodzen-drog

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux i macOS

pip install -r requirements.txt
jupyter lab
```

- **Karta NVIDIA:** przed `pip install -r requirements.txt` zainstaluj PyTorch poleceniem ze strony [pytorch.org](https://pytorch.org/get-started/locally/), wybierając wersję CUDA.
- Utwórz w folderze repozytorium katalog `projekt_drogi` i skopiuj do niego `CoGRCDD.zip`.
- Uruchom `jupyter lab` z folderu repozytorium. Dane robocze trafią do katalogu `praca`.
- **Windows:** ścieżka do folderu nie może zawierać polskich znaków, bo OpenCV nie wczyta wtedy zdjęć.
- **Za mało pamięci GPU:** zmniejsz `batch`: w notatniku 01 w funkcjach `train` i `evaluate`, w notatniku 02 w `CFG`.

## Wykrywanie na własnym zdjęciu

Działa też bez karty graficznej. Potrzebny jest plik `best.pt` z wytrenowanego modelu.

```python
from ultralytics import YOLO

model = YOLO('projekt_drogi/runs/yolo11s_960_sceny/weights/best.pt')
model.predict('zdjecie.jpg', imgsz=960, conf=0.25, save=True)
```

## Wznawianie treningu

Postęp zapisuje się w `projekt_drogi/runs`. Po przerwaniu uruchom ponownie komórki z danymi i ustawieniami, a potem komórkę z treningiem: ruszy od ostatniego zapisu. Ukończone treningi YOLO są pomijane.

## Wyniki

Wyniki na zbiorze walidacyjnym. Zbiór testowy posłuży do końcowego porównania modeli.

| Model | Podział | mAP@50 | mAP@50-95 |
|---|---|---|---|
| YOLO11s, 640 px | sceny | 0,306 | 0,127 |
| YOLO11s, 960 px | sceny | **0,329** | **0,142** |
| YOLO11s, 640 px | losowy* | 0,457 | 0,205 |
| Faster R-CNN | sceny | w trakcie | w trakcie |
| SSD300 | sceny | w trakcie | w trakcie |

\* Tylko do pokazania skutków przecieku danych. Sąsiednie klatki nagrania są prawie identyczne, więc losowy podział zawyża wyniki. Modele porównujemy na podziale według scen.

## Źródła

- P. Tomiło, *CoCG Road Condition – Detection Dataset (CoCGRCDD)*, Mendeley Data, 2024, [doi:10.17632/snyyfknw56.1](https://doi.org/10.17632/snyyfknw56.1)
- P. Tomiło, [*LANA-YOLO: Road defect detection algorithm optimized for embedded solutions*](https://ph.pollub.pl/index.php/acs/article/view/6692), Applied Computer Science, 2025
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [torchvision](https://github.com/pytorch/vision)
