# Pilot offline: box remoti + optical flow sparso

Data: 19 novembre 2026. Codice: `sparse_box_flow.py`,
`evaluate_sparse_flow_hybrid30.py`, `test_sparse_box_flow.py`. Runtime WSL
`ppe-rl`, OpenCV headless 5.1.0.95. Tutti i 28 test del simulatore passano.
Output nella run `runs/hybrid30_seed10_20261119_085701/`:
`sparse_flow_{train,validation}_{ticks,summary}.csv`. Nessun video test
sigillato è stato letto; nessun modello o checkpoint è stato modificato.

## Protocollo congelato prima della validation

Si confrontano le traiettorie always-local e always-remote sugli stessi tick
annotati e seed di latenza 101–103. Il risultato remoto appartiene al frame
sorgente ammesso dal scheduler; il flow usa solo i frame camera dal sorgente
al frame corrente, non GT né immagini future. Il confronto include LOCAL
visibile, REMOTE grezzo, REMOTE + Lucas–Kanade per box e la variante con
fallback del guanto sul moto della persona. Le coordinate sono riportate alla
risoluzione originale. `PRICE=0.07` è sottratto una sola volta per intervallo
remoto.

Parametri del pilot: immagini in grigio a metà risoluzione; corner nel box,
poi margine 15% solo se ne restano meno di tre; LK piramidale con controllo
avanti–indietro (errore ≤1.5 px a metà risoluzione); mediana degli spostamenti
dei punti coerenti, almeno tre inlier e quota inlier ≥60%. Il fallback sulla
persona è opzionale e riguarda solo i guanti con flow non affidabile. Le box
senza moto affidabile rimangono statiche. Nessuna stima di scala o Kalman è
stata introdotta.

## Risultato train

Macro-F1 visibile media; tra parentesi utilità dopo prezzo:

| Finestra | LOCAL | REMOTE grezzo | REMOTE + flow | Recall guanti: raw → flow |
| --- | ---: | ---: | ---: | ---: |
| B outbound 0–180 | .936 (.936) | .897 (.827) | .897 (.827) | .500 → .500 |
| B outbound 1200–1800 | .683 (.683) | .732 (.662) | .747 (.677) | .018 → .035 |
| B return 0–300 | .750 (.750) | .719 (.649) | .728 (.658) | .000 → .000 |
| B return 750–1350 | .680 (.680) | .721 (.651) | .732 (.662) | .061 → .070 |
| A noVest 600–1050 | .766 (.766) | .779 (.709) | .831 (.761) | .274 → .345 |

Il flow migliora tre finestre, ma la media netta always-remote resta sotto
always-local in tutte e cinque. La variante con fallback sulla persona ha
spostato solo due box guanto nel train e non ha migliorato la macro-F1.

## Risultato validation (parametri invariati)

| Finestra | LOCAL F1 (net) | REMOTE raw F1 (net) | REMOTE + flow F1 (net) | Recall guanti L / raw / flow | FP totali per tick L / raw / flow |
| --- | ---: | ---: | ---: | ---: | ---: |
| Outbound 900–1200 | .781 (.781) | .766 (.696) | **.894 (.824)** | .093 / .407 / **.667** | .11 / 1.11 / .37 |
| Return 0–210 | .708 (.708) | .644 (.574) | .722 (.652) | .000 / .000 / .111 | .17 / .61 / .22 |
| Return 990–1500 | **.897 (.897)** | .825 (.755) | .940 (.870) | .521 / .438 / **.750** | .19 / 1.10 / .33 |

Nel tratto outbound la qualità netta con flow supera LOCAL per tutti i seed
di latenza: +.049, +.030 e +.050 per tick (seed 101, 102, 103). Il recupero
dei guanti è marcato. Nel return finale il flow recupera la localizzazione
ma non basta a pagare `PRICE`: perde da LOCAL di .024, .035 e .021 per tick.
I falsi positivi calano fortemente rispetto al remoto grezzo ma rimangono
superiori a LOCAL nelle due finestre principali. Il fallback non ha effetto
misurabile nella validation.

## Interpretazione e vincoli prima di Android

Questo è un **pilot geometrico promettente**, non una dimostrazione di
vantaggio dell'offload nel suo complesso. Il confronto usa lo stesso frame
annotato corrente per aggiornare il flow e poi valutarlo: è causale rispetto
alle immagini disponibili, ma trascura il tempo necessario per calcolare il
tracking. L'implementazione offline decodifica PNG lossless e ricalcola due
varianti di flow per ogni coppia sorgente/destinazione; le mediane misurate
sono dell'ordine di 0.5–2 s per coppia e **non** rappresentano una latenza
Android sostenibile. Occorrono un tracker incrementale, riuso del flow e
benchmark sul Motorola prima di inserirlo nel simulatore come componente
real-time. I tre seed sono seed di latenza sulle stesse poche finestre, non
campioni indipendenti né training multi-seed.

La prossima verifica consigliata è ottimizzare il tracker e misurarne
accuratezza/costo su frame camera già decodificati, senza alterare il replay
con GT. Solo dopo si può aggiornare il simulatore con la sua latenza reale,
valutare una policy ibrida e riconsiderare il prezzo. Non aprire ancora il
test sigillato.
