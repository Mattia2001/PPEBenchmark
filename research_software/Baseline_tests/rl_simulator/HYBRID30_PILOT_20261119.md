# Primo fit nell'ambiente 30 FPS — 19 novembre 2026

Run: `runs/hybrid30_seed10_20261119_085701/`. Codice riproducibile:
`train_hybrid_30fps.py`. I 25 test del simulatore passano. Il fit CPU WSL
ha raggiunto 32.768 timesteps in 94 s e ha salvato `recurrent_ppo.zip`,
`vecnormalize.pkl`, `progress.csv`, `protocol.json` e
`validation_timeline.csv`. I video di test sigillati non sono stati aperti.

## Protocollo

- RecurrentPPO, `MlpLstmPolicy` LSTM32, reti pi/vf da 32 unità; seed train 10.
- Normalizzazione osservazioni e reward appresa solo sui train; validation
  con statistiche congelate e reward grezza.
- `PRICE=0.07` **per intervallo decisionale remoto**, non per richiesta.
- Camera al PTS originale (~30 FPS), decisione solo ai frame annotati (~1 Hz).
  Reward al successivo frame annotato: macro-F1@IoU0.5 dei box visibili
  meno il prezzo. Nessuna reward inventata per i frame intermedi.
- 5 finestre train continue: 2.135 frame camera, 76 annotati; sono estratte
  da tre video train e separate ai salti tra intervalli. Validation:
  3 finestre, da due video mai usati nel fit.
- Latenze campionate dai profili empirici NPU e Wi-Fi; 3 seed di latenza
  (101–103) per validation. Un solo seed di *training* non è robustezza multi-seed.

## Esito validation

Reward **totale per finestra**, media sui seed di latenza 101–103:

| Finestra | Always-local | Always-remote | RecurrentPPO | Intervalli remoti PPO |
| --- | ---: | ---: | ---: | ---: |
| Outbound 900–1200 | 7.028 | 6.267 | 7.028 | 0/9 |
| Return 0–210 | 4.250 | 3.441 | 4.250 | 0/6 |
| Return 990–1500 | 14.347 | 12.074 | 14.527 | 1/16 |

Sulle finestre controllate l'agente sceglie quasi sempre LOCAL. Nel tratto
finale del return esegue un solo breve intervallo REMOTE, con due cambi di
percorso e un piccolo vantaggio medio rispetto ad always-local (+0.180
reward/finestra). Negli altri due tratti coincide con always-local. Non è la
transizione ampia e ripetibile che si cercava; questo checkpoint **non va
promosso su Android** sulla base di tale validation.

Anche sui cinque episodi train, a seed di latenza 101, always-remote ha
reward totale inferiore ad always-local (differenze −0.558, −0.580, −1.130,
−0.413, −1.313). Il confronto retrospettivo sul *medesimo* frame sorgente
mostra tuttavia 13/21 frame favorevoli al remoto nel return 750–1350 con
vantaggio netto medio +0.049: il vantaggio di detection può essere annullato
quando si valuta il box remoto realmente visibile, più vecchio del frame
annotato corrente. Questo confronto non equivale a una dimostrazione causale
del motivo del collasso; servono audit su età, localizzazione e differenze di
scala delle box tra backend.

## Limiti e prossima verifica

Le validation coprono soltanto le finestre dense disponibili, non i video
interi. Il training usa solo 76 frame con GT distribuiti in cinque finestre;
il resto dei 2.135 frame fornisce dinamica e osservazioni, non target di
qualità. Prima di un nuovo fit o di cambiare `PRICE`, analizzare le righe di
`validation_timeline.csv` e le detection train per capire quando l'offload
migliora la qualità visibile, in particolare il recall dei guanti e l'age of
information. Poi valutare multi-seed e solo in seguito il test sigillato.
