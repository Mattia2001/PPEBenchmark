# Mobile field experiments

Questa directory contiene gli artefatti grezzi degli esperimenti sul campo e il
notebook riproducibile per la loro analisi:

- `metadata.json`: dispositivo e configurazione dell'acquisizione;
- `summary.json`: riepilogo prodotto dall'app;
- `frames.jsonl`: una riga JSON per ogni frame elaborato;
- `*.mp4`: registrazione usata per interpretare distanza, posa e contesto;
- `mobile_experiments_analysis.ipynb`: normalizzazione, statistiche e grafici.

## Esecuzione

Il notebook può essere aperto localmente oppure in Colab con runtime CPU. In
Colab monta automaticamente Google Drive e cerca la directory
`/content/drive/MyDrive/PPEBenchmark/experiments`; non è necessario caricare i
JSON manualmente nel filesystem temporaneo del runtime. Localmente la directory
viene cercata automaticamente risalendo dalla working directory. È anche
possibile impostare `EXPERIMENTS_DIR_OVERRIDE` nella prima cella di
configurazione.

All'interno della root possono convivere risultati di training, ZIP e cartelle
sperimentali: vengono elaborate esclusivamente le sottocartelle che contengono
direttamente `frames.jsonl`, `metadata.json` e `summary.json`.

Gli artefatti derivati vengono scritti in `analysis_output/` e non modificano i
file originali. Il notebook genera CSV sempre e Parquet quando `pyarrow` è
disponibile.

## Annotazione della distanza

Ad ogni esecuzione viene rigenerato il modello vuoto
`analysis_output/distance_intervals_template.csv`: questo file non deve essere
usato come archivio delle annotazioni. Compilarne una copia in Google Sheets,
esportarla come CSV con il nome esatto `distance_intervals.csv` e caricarla nella
stessa directory `analysis_output/`. Il notebook legge esclusivamente
`distance_intervals.csv`; i documenti Google Sheets con icona verde non sono
file CSV e non vengono letti dal mount di Drive. Per ogni esperimento sono
predisposte, nell'ordine effettivo dell'esperimento, le distanze 15+, 11, 9, 7,
5, 3 e 1 metro: l'operatore parte lontano e si avvicina progressivamente alla
telecamera. Nel CSV `15` rappresenta quindi l'intervallo iniziale `15+ m` e la
colonna `phase` assume il valore `approaching`. La colonna
`distance_is_lower_bound` marca questa prima fascia come censurata: contribuisce
alle statistiche per distanza, ma non alla regressione metrica come se fosse
esattamente a 15 metri. Guardando il video, compilare
`start_video_s` e `end_video_s` con l'intervallo in cui l'operatore si trova
circa a quella distanza. `video_offset_s` corregge un eventuale scarto tra
l'inizio del video e l'inizio dell'acquisizione dell'app:

`video_time_s = elapsed_from_acquisition_s + video_offset_s`.

Le distanze ricavate in questo modo sono ground truth approssimata e sono sempre
marcate come `video_interval`. Il notebook calibra poi, separatamente per ogni
esperimento, due modelli geometrici leggeri basati sull'altezza normalizzata
della bounding box della persona:

- relazione inversa: `distance = a / bbox_height + b`;
- relazione di potenza: `log(distance) = b0 + b1 * log(bbox_height)`.

Il modello viene scelto con validazione leave-one-distance-out. Le sue uscite
sono marcate come stime e non vengono confuse con gli intervalli annotati.

La sezione 6 del notebook genera inoltre gli artefatti visuali dedicati alla
distanza:

- `distance_sample_coverage.png`: numerosità dei frame per distanza;
- `distance_detection_and_confidence.png`: detection rate, confidenza
  zero-aware e confidenza condizionata alla rilevazione;
- `distance_detection_rate_heatmaps.png`: confronto compatto tra classi;
- `distance_scale_and_calibration.png`: scala apparente della persona e qualità
  della stima geometrica;
- due HTML Plotly interattivi per detection rate e diagnostic confidence;
- `distance_calibration_frame_level.csv`: errore della stima sui frame ancorati
  a distanze esatte, escludendo la fascia censurata `15+`.

La confidenza condizionata deve essere sempre letta insieme al detection frame
rate: da sola ignora i frame in cui il dispositivo non ha prodotto alcuna
rilevazione per quella classe.

## Uso futuro sul telefono

Per l'algoritmo di offloading non è necessario stimare sempre i metri. Le feature
più robuste e quasi gratuite sono già prodotte dal detector:

- altezza e area normalizzata della persona;
- larghezza, altezza e area in pixel del singolo PPE;
- confidenza per classe e numero di candidati;
- continuità temporale della detection.

Una distanza metrica può essere ottenuta, a camera fissa, con calibrazione del
piano di terra o con la relazione inversa sopra. Una rete monoculare di depth
aggiuntiva non fa parte del percorso real-time: aumenterebbe latenza e consumo e
introdurrebbe un'altra sorgente di errore.
