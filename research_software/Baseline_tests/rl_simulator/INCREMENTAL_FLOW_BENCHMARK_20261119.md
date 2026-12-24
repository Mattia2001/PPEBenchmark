# Tracker LK incrementale — verifica preliminare, 19 novembre 2026

Il Motorola edge 60 pro collegato via ADB dichiara `ro.soc.model=MT6897`;
la documentazione Motorola identifica la famiglia come **MediaTek Dimensity
8350**, non Snapdragon. È stato aggiunto un benchmark **solo in androidTest**
con l'AAR ufficiale `org.opencv:opencv:4.12.0`; il runtime OpenCV non è una
dipendenza dell'app utente. L'APK diagnostico è stato installato e il singolo
test strumentale è passato.

## Verifiche software

- La build Python OpenCV headless 5.1.0.95 permette
  `buildOpticalFlowPyramid`, ma **rifiuta** il suo risultato (tuple) come
  argomento di `calcOpticalFlowPyrLK`. Il riuso delle piramidi, consentito
  dall'interfaccia C++, non è stato assunto funzionante nel pilot Python.
- `incremental_box_flow.py` usa un ring buffer di immagini grigie ridotte,
  rileva i punti una volta all'arrivo del box remoto, esegue il recupero
  causale dei frame già acquisiti e poi un solo passaggio per nuovo frame.
  I punti di tutti i box sono raggruppati in una chiamata LK avanti e una
  indietro per passaggio. I box tardivi con sorgente scaduta o più vecchia
  dell'ultima risposta sono rifiutati. I 31 test del simulatore passano.
- Capacità default 48 frame (~1.6 s nominali a 30 FPS), non 15 frame fissi.
  Sul profilo Wi-Fi usato nel replay, il remoto ha P50 153 ms, P95 242 ms,
  P99 322 ms e massimo osservato 1,077 ms. Un buffer da 15 frame (~500 ms)
  non coprirebbe tutti gli outlier; sul 5G+VPN servirà un profilo separato.

## Benchmark WSL, non Android

Dodici sequenze **train** reali da 10 frame, 9 transizioni di camera, in
grigio a 540×960. OpenCV limitato a un thread. File riproducibili:
`benchmark_sparse_flow_stages.py`, `benchmark_incremental_flow.py` e CSV
`runs/hybrid30_seed10_20261119_085701/{sparse_flow_stage_benchmark,incremental_flow_benchmark}.csv`.

| Operazione | Mediana | P95 tra le 12 sequenze |
| --- | ---: | ---: |
| Decodifica PNG dal disco, per frame | 165 ms | 276 ms |
| Resize grigio, per frame | 0.22 ms | 0.24 ms |
| Preparazione piramide, per frame (solo misura) | 1.32 ms | 2.04 ms |
| Pilot LK per-box, 9 transizioni già in RAM | 89.5 ms | 120.7 ms |
| Nuovo LK batched, catch-up di 4 transizioni all'arrivo | 37.0 ms | 56.4 ms |
| Nuovo LK batched, un tick successivo | 3.05 ms | 4.14 ms |

La P95 per-tick calcolata dentro ciascuna sequenza è in mediana 3.68 ms
(P95 delle dodici P95: 6.25 ms). Le box finali del tracker incrementale
coincidono con quelle del pilot per-box nei campioni verificati (IoU media
1.0). Questo separa la decodifica dal calcolo: **l'I/O non era l'unico costo**.
Le cifre 1–2 ms/frame e <0.5 ms/tick proposte da Gemini non sono confermate
neppure sul laptop; non vanno usate come profilo del Motorola.

## Micro-benchmark Motorola, isolato

Sorgente: `PPEMobilePlatform/app/src/androidTest/java/it/polito/ppemobile/
LkIncrementalMicrobenchmarkTest.kt`. Risultato copiato via ADB in
`runs/hybrid30_seed10_20261119_085701/motorola_lk_microbenchmark.json`.
OpenCV Android 4.12.0, immagini sintetiche testurizzate già in RAM, 540×960
grigio, quattro box e 80 punti iniziali, LK avanti–indietro. Il test non
avvia CameraX, NPU, rete, UI né la policy; non misura l'end-to-end.

| Stadio | Campioni | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: |
| Resize 1080×1920 RGBA → 540×960 e grigio | 100 | 0.85 ms | 0.97 ms | 1.66 ms |
| LK avanti–indietro, un passaggio | 100 | 4.02 ms | 5.15 ms | 5.97 ms |
| Catch-up LK di nove passaggi | 50 | 35.38 ms | 41.67 ms | 51.12 ms |

Il valore <0.5 ms/tick e il range generale 1–2 ms proposti da Gemini non
sono confermati sul Motorola. Il singolo tick isolato rimane sotto i 33 ms
di un frame a 30 FPS, ma il catch-up non deve bloccare thread camera/UI e
può causare contesa o latenze aggiuntive. La selezione dei punti, la gestione
del ring, la conversione reale CameraX/YUV, la rete e l'inferenza simultanea
non sono comprese in questa misura. Le immagini sintetiche non convalidano
la qualità del tracking sui video industriali.

## Gate prima di nuovo training

1. Validare su immagini reali e con scheduling CameraX il costo per tick,
   catch-up e memoria del ring; le cifre sopra sono solo un limite iniziale
   in un micro-benchmark isolato. Verificare inoltre il mantenimento della
   qualità del pilot incrementale sulle finestre train e validation.
2. Addebitare al simulatore l'effettivo ritardo del tracker (e il rischio di
   sorgente scaduta); la qualità visibile del pilot precedente è ottimistica
   perché il tracking era trattato come istantaneo.
3. Solo dopo valutare un nuovo training. La validation mostra REMOTE+flow
   superiore a LOCAL nell'outbound, ma non nel return finale al prezzo 0.07;
   non giustifica l'affermazione che vinca a media/lunga distanza in ogni
   scenario. Il test sigillato resta chiuso.
