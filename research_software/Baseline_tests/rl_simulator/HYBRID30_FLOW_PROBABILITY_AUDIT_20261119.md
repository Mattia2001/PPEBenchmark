# Audit di P(REMOTE) — checkpoint 30 FPS + LK

Data: 19 novembre 2026. Checkpoint congelato:
`runs/hybrid30_flow_seed10_20261119_121047/recurrent_ppo.zip` e
`vecnormalize.pkl`. Codice: `audit_hybrid_flow_policy.py`,
`summarize_hybrid_flow_policy.py`. Output:
`runs/hybrid30_flow_seed10_20261119_121047/probability_audit/`.
Nessun nuovo fit, nessun video test sigillato aperto.

## Metodo e causalità

`P(REMOTE)` proviene dalla distribuzione dell'actor LSTM, con le statistiche
di normalizzazione congelate del train. Le 22 osservazioni grezze e
normalizzate sono salvate per decisione. Si avanza lo stato LSTM e lo
scheduler sulla traiettoria deterministica della policy. Per risparmiare
la decodifica delle immagini, il replay LOCAL senza tracker viene usato
solo finché l'actor richiede LOCAL: in tal caso coincide con il ramo LK,
che non ha un box remoto da seguire. Nell'unico episodio train che supera
`P=0,5`, l'intera traiettoria è stata rifatta con il tracker completo.
Sono stati verificati **291 record on-policy** (198 train, 93 validation);
le 93 azioni validation coincidono con `validation_timeline.csv` senza
discrepanze.

Il “vantaggio remoto” associato a ogni riga è
`reward(always-remote+LK) − reward(always-local)` al successivo tick
annotato, ricavato dalle due traiettorie statiche già valutate, con
`PRICE=0,07`. È **retrospettivo**, dipende dalla GT che l'actor non vede,
e non è il vantaggio causale esatto della singola azione dalla traiettoria
ibrida corrente. Serve a orientare la diagnosi, non a tarare la policy su
validation. `P(REMOTE)` non è una probabilità calibrata che il vantaggio
sia positivo: è la probabilità dell'azione emessa dalla policy stocastica.

## Risultato per episodio (seed di latenza 101, rappresentativo)

| Split e finestra | P(REMOTE) mediana | Massimo | Guadagno statico positivo | Azioni REMOTE |
| --- | ---: | ---: | ---: | ---: |
| Train B outbound 0–180 | .056 | .077 | 0/5 | 0/5 |
| Train B outbound 1200–1800 | .391 | .455 | 7/19 | 0/19 |
| Train B return 0–300 | .420 | .462 | 0/9 | 0/9 |
| Train B return 750–1350 | .329 | .467 | 8/19 | 0/19 |
| Train A noVest 600–1050 | .461 | .527 | 8/14 | 1/14 |
| Validation A outbound 900–1200 | .431 | .467 | 8/9 | 0/9 |
| Validation A return 0–210 | .455 | .471 | 1/6 | 0/6 |
| Validation A return 990–1500 | .248 | .480 | 5/16 | 0/16 |

I seed di latenza 102/103 danno probabilità simili. L'unica richiesta
REMOTE train avviene a `morning_A_noVest:900` (`P≈.526–.527`) e ha un
vantaggio statico retrospettivo positivo (+.097). In validation il massimo
è ~.480: la policy deterministica non passa mai a REMOTE.

Nel validation outbound l'area della persona osservata scende da ~.045
a ~.032, ma `P(REMOTE)` va solo da .410 a un massimo .467 e chiude a .428.
Il vantaggio statico è positivo in 22/27 decisioni sui tre seed. Nel
return finale l'area cresce da ~.048 a ~.138 e `P(REMOTE)` cala da .363
a .108 (seed 101): **esiste un segnale di avvicinamento**, ma non è
simmetrico né abbastanza forte per l'offload nell'outbound. Le figure
`*_seed101.png` mostrano queste traiettorie, sempre distinguendo il
vantaggio GT retrospettivo dall'input della policy.

Sui 66 punti train per seed, P(REMOTE) ordina il segno del vantaggio
statico con AUC descrittiva ~.65–.70; sui 31 punti validation per seed
~.53–.73. Queste AUC piccole e instabili, e il fatto che molte finestre
abbiano 5–19 decisioni, non dimostrano generalizzazione. Nel return
iniziale di validation P mediana ~.455 benché il remoto sia favorevole in
solo 0–3/6 tick secondo il seed: abbassare ingenuamente la soglia sotto
0,5 potrebbe introdurre offload inutili proprio lì. Il trend globale
P-versus-area è forte ma confonde episodi e altri attributi; non attribuire
causalmente tutto alla sola area della persona.

## Interpretazione e prossimo gate

Non emerge un errore evidente nel salvataggio/caricamento del normalizzatore
o nel calcolo delle azioni: probabilità, soglia e CSV validation coincidono.
L'actor ha appreso una preferenza parziale per REMOTE in alcuni stati
distanti, ma quasi sempre resta sotto la soglia deterministica, coerentemente
con il vantaggio medio remoto debole o negativo sul train. Questo **non
prova** che il prezzo sia l'unica causa: contano anche reward sparse,
varianza dei risultati, differenze tra video e dinamica di credito PPO.

Prima di un altro fit, la verifica più informativa è un confronto
controllato **solo sul train** tra P(REMOTE), vantaggio statico e
osservazioni per classi di distanza/qualità guanti, eventualmente con un
replay causale di soglie candidate selezionate sul train. Solo dopo
applicare una scelta congelata alla validation. Non cambiare soglia,
`PRICE`, reward o seed guardando soltanto il picco positivo outbound;
non promuovere il checkpoint su Android o aprire il test sigillato.

## Valutazione della proposta di ottimizzazione successiva

La verifica di soglie/isteresi è utile **solo tramite replay causale**:
le azioni cambiano stato LSTM, overlay e ammissione dei frame. I CSV di
P(REMOTE) calcolati sulla traiettoria quasi tutta LOCAL non possono essere
usati come reward controfattuale esatta di nuove soglie. Con il tracker
attuale un sweep ampio non è stimabile in un minuto.

Un cache deterministico dei box LK per `(episodio, frame sorgente, frame
corrente)` è plausibile: va verificata la parità completa con il tracker
online su azioni e latenze differenti prima del riuso nel fit. **18 frame
non bastano già nel replay esistente**: l'età massima del box remoto
visibile ai tick annotati è ~703 ms (~21 frame a 30 FPS); il profilo Wi-Fi
include anche code di latenza più lunghe. La quantità di dati e il fattore
di accelerazione vanno misurati, non assunti pari a pochi MB e 50×.

Le 22 osservazioni includono già conteggio/confidenza/area/presenza dei
guanti, ma non la derivata esplicita di `person_area` né la confidenza
`person` per formare un rapporto. La LSTM può ricavare un trend, non la
visibilità reale delle mani in assenza di detection. Qualsiasi nuova
feature richiede un audit causale train-only e un nuovo fit, non una
conclusione dalla sola validation. Abbassare `PRICE` da .07 a .04
aumenterebbe il vantaggio medio **statico** always-remote sul train da
−.025 a circa +.005 per decisione: potrebbe favorire always-remote,
non necessariamente lo switching desiderato. Il prezzo va motivato e
scelto sui train, poi congelato per validation.
