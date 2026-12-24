# Audit del vantaggio remoto nel replay 30 FPS — 19 novembre 2026

Script: `audit_hybrid30_quality.py`; dettagli frame per frame:
`runs/hybrid30_seed10_20261119_085701/quality_decomposition.csv`.
Sono confrontate le traiettorie indipendenti always-local e always-remote,
appaiate per frame annotato e seed di latenza (101–103). I frame intermedi
senza GT non sono valutati. Non è un nuovo fit né un test sui video sigillati.

Per ciascun tick annotato vale esattamente:

`vantaggio visibile netto = vantaggio sullo stesso frame − 0.07
                         + perdita temporale locale − perdita temporale remota`

Qui il vantaggio sullo stesso frame è `Q_remoto − Q_locale` **prima** del
prezzo. Le perdite temporali confrontano la qualità della detection del frame
corrente con quella del box realmente visibile, eventualmente prodotto da un
frame precedente. Comprendono scheduling, campionamento e ritardo: non sono
una misura isolata del solo movimento dell'operatore.

| Finestra | Vantaggio stesso frame | Vantaggio visibile | Vantaggio visibile netto | Perdita temporale remota | Età mediana box L/R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train B outbound 1200–1800 | +0.061 | +0.050 | −0.020 | 0.031 | 67/268 ms |
| Train B return 750–1350 | +0.110 | +0.041 | −0.029 | 0.069 | 67/268 ms |
| Train A noVest 600–1050 | +0.057 | +0.013 | −0.057 | 0.069 | 67/301 ms |
| Validation outbound 900–1200 | +0.161 | −0.014 | −0.084 | 0.145 | 67/301 ms |
| Validation return 0–210 | +0.028 | −0.065 | −0.135 | 0.134 | 100/268 ms |
| Validation return 990–1500 | +0.049 | −0.072 | −0.142 | 0.127 | 67/301 ms |

La media `+0.049` riportata nel precedente audit del train return era **già
netta**: `Q_remoto − Q_locale − 0.07` sul frame sorgente. La sua media può
variare qui perché questo confronto usa i successivi frame di valutazione
nelle finestre dense e tre seed di latenza. Non bisogna sottrarre il prezzo
una seconda volta. Il `+0.049` della **validation return 990–1500** in questa
tabella è invece vantaggio *lordo* sullo stesso frame: sono quantità diverse.

Il caso più istruttivo è il train return 750–1350: il vantaggio lordo sullo
stesso frame è +0.110; la perdita temporale remota media è 0.069, contro
quella locale ~0. Il margine che resta a display è +0.041, inferiore al
prezzo 0.070. Nelle tre finestre di validation, invece, il vantaggio medio
visibile è **già negativo prima del prezzo**. Abbassare solo `PRICE` a
0.015–0.035 non può rendere vantaggioso l'always-remote medio su quelle
finestre, benché singoli intervalli possano comunque essere favorevoli.

## Guanti: detection presente oppure assente?

Conteggio TP dei guanti appaiato sulle tre simulazioni di latenza (quindi
ogni frame annotato è contato tre volte):

| Finestra | TP remoto stesso frame → visibile | TP locale stesso frame → visibile | Tick remoti con guanti GT mancati e almeno un box guanto presente / nessun box |
| --- | ---: | ---: | ---: |
| Train B return 750–1350 | 24 → 7 | 3 → 3 | 6 / 50 |
| Validation outbound 900–1200 | 30 → 22 | 0 → 5 | 15 / 3 |
| Validation return 990–1500 | 75 → 42 | 51 → 50 | 34 / 0 |

In particolare, nel validation return finale il remoto trova molti più
guanti sul *medesimo* frame (75 contro 51 TP), ma ne mantiene meno a display
(42 contro 50). Nei 34 tick in cui manca almeno un guanto nonostante un box
guanto remoto visibile, è plausibile un problema di localizzazione/associazione
a IoU 0.5; non si può attribuire automaticamente ciascun caso allo spostamento
fisico senza ispezione geometrica dei box. Nei tratti più lontani prevalgono
invece anche vere assenze di detection.

## Scelta operativa

Preferire un **pilot offline di compensazione temporale**, non ancora
l'integrazione Android: su un sottoinsieme train/validation, provare a
trasferire il moto osservato da un tracker leggero ai box remoti, senza usare
GT o frame futuri nella trasformazione. Verificare guanti, macro-F1, falsi
positivi, età e sensibilità a IoU; solo se il vantaggio visibile migliora in
validation considerare un nuovo training e la calibrazione del prezzo. Un
semplice vettore di traslazione della persona può non seguire le mani e
richiederebbe una fonte di moto recente anche durante modalità REMOTE. Il
valore economico/energetico del prezzo non è ricavabile dalle sole F1: va
giustificato o trattato come iperparametro dichiarato, scelto sul train e
validation, mai sul test sigillato.
