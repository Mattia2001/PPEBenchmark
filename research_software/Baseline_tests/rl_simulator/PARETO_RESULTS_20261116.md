# Smoothing e primo sweep qualità–offload — 16 novembre 2026

## Esito dello smoothing

Replay diagnostico sui cinque checkpoint congelati della configurazione
**22 feature / dwell 0 ms**, senza nuovo training. L'isteresi nello scheduler
richiede `P(REMOTE) >= 0.5+h` per passare da LOCAL a REMOTE e
`P(REMOTE) < 0.5-h` per tornare a LOCAL. Sono state provate bande
`h = 0, 0.02, 0.05, 0.10` sui sette train e sui due validation.

La banda zero riproduce i replay precedenti in tutte le 30 combinazioni
validation seed/modello/video. Bande più ampie riducono il numero medio di
switch, ma non correggono le direzioni errate delle policy. A `h=0.05`, il
seed 40 conserva circa 19 switch per video e il seed 50 diventa always-local,
perdendo offload utile. Nel video outbound la reward media sui cinque seed
scende da 44.527 (`h=0`) a 44.248 (`h=0.05`). Il dettaglio è in
`runs/hysteresis_20261116_143100/analysis.md`.

**Decisione:** non adottare l'isteresi come correzione. Nessuno smoothing né
dwell è stato trasferito nell'app Android. Il codice resta come esperimento
diagnostico riproducibile.

## Protocollo Pareto

Prezzi fissati prima dello sweep in `PARETO_PROTOCOL_20261116.md`:
`0.005, 0.015, 0.03, 0.05, 0.07, 0.08`. Per ogni prezzo: stessi sette video
train, due validation, cinque seed di training (`10,20,30,40,50`), 32.768
step, RecurrentPPO 22 feature / dwell 0 ms e stessa normalizzazione.
Il punto 0.07 riusa il precedente multi-seed con protocollo identico.
Tre seed di latenza sono mediati **all'interno** di ogni seed di training;
non sono video indipendenti. I video test non sono stati aperti.

Asse verticale: **macro-F1 grezzo medio per decisione valutata** sulle
detection pubblicate, senza sottrarre il prezzo. Asse orizzontale: quota di
richieste remote sulle decisioni valutate. Non sono mAP, recall specifico dei
guanti, qualità di tutti i frame a 30 FPS, latenza o consumo energetico.

| PRICE | Macro-F1 medio ± SD seed | Offload medio ± SD seed | Switch medi / video |
| ---: | ---: | ---: | ---: |
| 0.005 | 0.8742 ± 0.0280 | 57.5% ± 34.6% | 3.07 |
| 0.015 | 0.8771 ± 0.0243 | 64.5% ± 22.6% | 4.13 |
| 0.030 | 0.8629 ± 0.0277 | 47.1% ± 27.9% | 6.80 |
| 0.050 | 0.8584 ± 0.0305 | 44.9% ± 37.3% | 8.40 |
| 0.070 | 0.8630 ± 0.0064 | 45.3% ± 8.8% | 7.60 |
| 0.080 | 0.8464 ± 0.0227 | 26.7% ± 26.4% | 8.27 |

Baseline statiche sugli stessi due validation: always-local `0.8226` a
`0%` offload; always-remote `0.8980` a `100%`. La regola di soglia su
`person_area`, calibrata **solo sui train**, dà `0.8975` a `86.7%` offload
con PRICE 0.03. Da PRICE 0.05 in su seleziona always-local sui validation.
I punti della regola sono in `runs/pareto_area_rule_20261116.csv` e la
selezione delle soglie in `runs/pareto_area_rule_20261116.selection.json`.

## Interpretazione e prossimo criterio

L'aumento di PRICE riduce *in media* l'offload, ma la relazione non è
monotona per ogni seed. La figura mostra anche i cinque punti individuali per
prezzo: la loro ampia dispersione impedisce di scegliere un prezzo dalla sola
media. Il punto PRICE 0.03 risulta formalmente dominato dal punto 0.07 sulle
medie empiriche, ma la differenza di macro-F1 è ~0.0001, trascurabile
rispetto alla dispersione: **non** è una conclusione statistica.

PRICE 0.07 resta il riferimento provvisorio, non un optimum convalidato: ha
la più piccola SD di qualità nello sweep e nessun seed always-local su
entrambi i validation, ma i seed 20 e 40 mostrano rispettivamente 17 e 49
switch complessivi sui due video (un seed di latenza), quindi il problema del
chattering rimane. Anche altri prezzi producono collassi o oscillazioni.
Lo smoothing testato qui non li risolve in modo robusto.

Prima di selezionare un controller per il telefono occorre definire un
criterio di accettazione per seed che includa qualità, offload e stabilità
delle transizioni sui due versi del movimento. Non aprire i test sigillati per
scegliere prezzo, seed o filtro; usarli solo dopo aver congelato tali scelte.

Artefatti: `runs/pareto_quality_offload_20261116.png`, CSV aggregato omonimo,
`runs/pareto_quality_offload_20261116_per_video.csv`, e `results.csv`/
`protocol.json` nelle sei cartelle multi-seed indicate dal CSV aggregato.
