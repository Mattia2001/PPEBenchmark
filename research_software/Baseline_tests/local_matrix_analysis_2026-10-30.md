# Matrice locale — analisi preliminare (30 ottobre 2026)

## Perimetro e controlli

Sono stati esaminati i 30 test di `L — local matrix (before remote)`: tre modelli,
quattro impostazioni di precisione (FP32, FP16 GPU, W8A32 e W8A8) e gli
acceleratori ammessi. Ogni acquisizione dura 600 s con countdown di 10 s,
1080p, JPEG80 e limite di 30 FPS; le classi selezionate sono `helmet`,
`safety_vest` e `gloves`. Gli hash degli ZIP grezzi coincidono con quelli nei
rispettivi `report.json`. Nel complesso: 216.120 frame `SUCCESS`, nessun
`ERROR` o `TIMEOUT` e 29 audit `PASS`.

L'audit di `YOLO26n_960_w8a8_GPU` è `FAIL` per un singolo confine temporale:
su `frame_001031` il risultato sorgente risulta pubblicato 692 ns dopo la
decisione. La run resta utile come misura descrittiva delle prestazioni, ma
non va promossa a dataset causale per l'agente senza esclusione o correzione
documentata del frame. I log indicano `placementVerified=false` per GPU e
NPU: nei risultati seguenti si parla dunque di acceleratore *configurato*,
non di delega integrale dimostrata dalla singola run.

## Latenza locale FP32

Mediane E2E in ms; tra parentesi il p95. Fonte: `latencySuccessfulMs` nei
`report.json` delle rispettive cartelle.

| Modello | CPU | GPU | NPU | FPS di successo NPU |
|---|---:|---:|---:|---:|
| YOLO11n 640 | 369,8 (396,5) | 66,1 (77,5) | 41,0 (49,6) | 20,92 |
| YOLO26n 640 | 322,4 (341,0) | 65,2 (77,2) | 39,9 (48,1) | 21,29 |
| YOLO26n 960 | 750,3 (785,9) | 122,8 (140,8) | 87,2 (96,2) | 10,49 |

Sulle tre coppie FP32, NPU configurata riduce la mediana E2E di 8,1–9,0
volte rispetto alla CPU e di 1,4–1,6 volte rispetto alla GPU. Il modello
960 FP32 raggiunge ancora p95 <100 ms su NPU, ma con circa metà dei frame
riusciti al secondo rispetto al 640.

## Quantizzazione: beneficio e costo

Sulla CPU W8A8 riduce la mediana YOLO26n 640 da 322,4 a 120,4 ms; YOLO11n
640 da 369,8 a 117,9 ms; YOLO26n 960 da 750,3 a 342,1 ms. W8A32 è
intermedio (197,6; 201,9; 455,7 ms). Su GPU FP16 runtime riduce la mediana
FP32 a 56,9 ms per entrambi i modelli 640 e a 93,1 ms per il 960. Su NPU
W8A8 riduce le mediane FP32 da 41,0 a 36,7 ms (YOLO11n 640), da 39,9 a
36,3 ms (YOLO26n 640), e da 87,2 a 69,1 ms (YOLO26n 960): guadagno E2E
più modesto, perché acquisizione/preprocessing rimangono importanti.

La voce W8A32 nell'interfaccia non identifica lo stesso file su tutti gli
acceleratori: CPU usa l'artefatto compatibile con il percorso CPU, mentre
GPU/NPU usano la variante per-tensor. Il confronto fra acceleratori va quindi
descritto come confronto di *configurazioni distribuite*, non come benchmark
di un identico artefatto.

La confidence W8A8 mostra pochi valori discreti: nelle detection dei guanti
su NPU si contano 5–6 valori distinti per modello, contro centinaia o
migliaia nelle versioni FP32. È un'osservazione ripetibile, ma questi log da
soli non identificano con certezza il layer o la causa numerica. Non
equiparare confidence e accuratezza.

## Indizi sulla tenuta dei guanti a distanza

Per ridurre l'effetto delle differenze di FPS, è stato calcolato il tasso di
frame con almeno un guanto associato alla persona di area massima, condizionato
all'area del box persona rispetto al frame. La fascia 1–2% cade soprattutto
nella parte finale dell'allontanamento (mediana temporale circa 7–8 min),
la fascia 2–4% circa a metà run. Valori NPU FP32:

| Modello | Area persona 1–2% | Area persona 2–4% |
|---|---:|---:|
| YOLO11n 640 | 0% (5290 frame) | 16% (2891) |
| YOLO26n 640 | 1% (4950) | 48% (3073) |
| YOLO26n 960 | 33% (2663) | 91% (1684) |

È il trend descrittivo più marcato a favore di YOLO26n 960. Non è una
misura di recall: i test non sono eseguiti sugli stessi frame annotati,
luce/posa/tragitto possono differire e una detection può essere falsa.
Sulla stessa fascia 1–2%, W8A8 NPU dà 0% (YOLO26n 640) e 41%
(YOLO26n 960); il secondo dato non autorizza a sostenere che W8A8 sia più
accurato di FP32 senza verifica su immagini identiche e ground truth.

## Energia e termica

Le stime energetiche di `report.json` sono integrali dell'intero telefono
non depurate dal consumo a riposo. Il notebook integra corrente e tensione
della batteria campionate nel sidecar a circa 1 Hz con la regola trapezoidale;
la potenza media è energia divisa per durata effettiva. Non si tratta della
potenza isolata di CPU, GPU o NPU. Tutte le run durano circa 10 minuti.

### Quadro completo: latenza e consumo per esperimento

| Esperimento | E2E mediana (ms) | E2E p95 (ms) | Successi/s | Energia (mWh/10 min) | Potenza media (W) |
|---|---:|---:|---:|---:|---:|
| YOLO11n_640_fp16_GPU | 56,9 | 67,8 | 15,55 | 899,5 | 5,40 |
| YOLO11n_640_fp32_CPU | 369,8 | 396,5 | 2,63 | 863,7 | 5,18 |
| YOLO11n_640_fp32_GPU | 66,1 | 77,5 | 13,42 | 960,6 | 5,76 |
| YOLO11n_640_fp32_NPU | 41,0 | 49,6 | 20,92 | 770,7 | 4,62 |
| YOLO11n_640_w8a32_CPU | 201,9 | 218,9 | 4,74 | 777,7 | 4,67 |
| YOLO11n_640_w8a32_GPU | 56,9 | 67,6 | 15,54 | 775,1 | 4,65 |
| YOLO11n_640_w8a32_NPU | 39,5 | 47,7 | 21,47 | 722,0 | 4,33 |
| YOLO11n_640_w8a8_CPU | 117,9 | 129,9 | 7,89 | 732,6 | 4,40 |
| YOLO11n_640_w8a8_GPU | 50,5 | 60,3 | 18,39 | 930,0 | 5,58 |
| YOLO11n_640_w8a8_NPU | 36,7 | 44,2 | 22,89 | 763,3 | 4,58 |
| YOLO26n_640_fp16_GPU | 56,9 | 68,3 | 15,57 | 703,7 | 4,22 |
| YOLO26n_640_fp32_CPU | 322,4 | 341,0 | 3,01 | 643,9 | 3,86 |
| YOLO26n_640_fp32_GPU | 65,2 | 77,2 | 13,53 | 782,9 | 4,70 |
| YOLO26n_640_fp32_NPU | 39,9 | 48,1 | 21,29 | 641,6 | 3,85 |
| YOLO26n_640_w8a32_CPU | 197,6 | 215,5 | 4,83 | 771,7 | 4,63 |
| YOLO26n_640_w8a32_GPU | 57,1 | 68,7 | 15,51 | 773,2 | 4,64 |
| YOLO26n_640_w8a32_NPU | 40,7 | 49,3 | 20,91 | 734,7 | 4,41 |
| YOLO26n_640_w8a8_CPU | 120,4 | 132,4 | 7,74 | 851,4 | 5,11 |
| YOLO26n_640_w8a8_GPU | 57,9 | 71,0 | 15,24 | 907,5 | 5,44 |
| YOLO26n_640_w8a8_NPU | 36,3 | 43,8 | 23,08 | 791,6 | 4,75 |
| YOLO26n_960_fp16_GPU | 93,1 | 111,3 | 9,67 | 804,0 | 4,82 |
| YOLO26n_960_fp32_CPU | 750,3 | 785,9 | 1,31 | 690,5 | 4,14 |
| YOLO26n_960_fp32_GPU | 122,8 | 140,8 | 7,49 | 846,8 | 5,08 |
| YOLO26n_960_fp32_NPU | 87,2 | 96,2 | 10,49 | 619,5 | 3,72 |
| YOLO26n_960_w8a32_CPU | 455,7 | 483,6 | 2,15 | 779,3 | 4,68 |
| YOLO26n_960_w8a32_GPU | 93,8 | 111,7 | 9,61 | 842,6 | 5,06 |
| YOLO26n_960_w8a32_NPU | 86,6 | 95,8 | 10,56 | 729,8 | 4,38 |
| YOLO26n_960_w8a8_CPU | 342,1 | 363,2 | 2,85 | 826,8 | 4,96 |
| YOLO26n_960_w8a8_GPU | 104,1 | 119,5 | 8,81 | 971,7 | 5,83 |
| YOLO26n_960_w8a8_NPU | 69,1 | 79,1 | 13,08 | 778,6 | 4,67 |

La graduatoria dei consumi non è stabile
tra precisioni: ad esempio YOLO26n 640 NPU W8A8 stima 792 mWh contro
642 mWh FP32, pur avendo latenza inferiore e FPS maggiore. Stato di carica
iniziale, ordine delle run, temperatura, luce e numero di frame elaborati
sono confondenti; evitare una conclusione causale sull'efficienza dei soli
acceleratori. Tutti i campioni hanno `thermalStatus=0` e `batteryPlugged=0`.
La thermal headroom aumenta, ma non è stato osservato throttling dichiarato
da Android nelle run di 10 min.

## Lettura per la tesi e passi successivi

1. Il risultato forte è la riduzione di latenza E2E dell'NPU configurata,
   con il compromesso del 960: maggiore tenuta apparente dei guanti lontani
   ma circa metà throughput del 640.
2. La quantizzazione W8A8 offre un grosso beneficio sulla CPU, minore sulla
   NPU; i livelli discreti di confidence e le metriche di accuratezza su test
   congelato vanno riportati accanto alla latenza.
3. I log di campo senza annotazioni forniscono proxy di qualità e non recall
   o mAP. La scelta di una politica di offloading richiederà sequenze
   identiche annotate, valutate localmente e da remoto.
4. Per il training RL causale, escludere o correggere esplicitamente il
   singolo frame di audit non conforme; per un'affermazione di placement
   integrale, usare la diagnostica dedicata, non questo flag nei JSONL.

Fonti: i 30 archivi grezzi e i 30 archivi di analisi nelle sottocartelle di
`Baseline_tests/L — local matrix (before remote)`, in particolare
`report.json`, `frames_table.csv`, `person_class_table.csv` e
`detections_table.csv` all'interno degli ZIP di analisi.
