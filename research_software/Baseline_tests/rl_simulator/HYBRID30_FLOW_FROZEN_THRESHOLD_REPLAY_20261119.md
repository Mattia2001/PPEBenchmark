# Replay causale con soglia congelata: 30 FPS + Lucas–Kanade

## Protocollo

- Checkpoint invariato: `hybrid30_flow_seed10_20261119_121047`, `PRICE=0.07` per intervallo decisionale.
- Decisioni sui frame annotati (~1 Hz), camera/replay ~30 FPS, ammissione a backend libero, reward = macro-F1 visibile al successivo frame annotato meno prezzo se REMOTE.
- Un controller legge la probabilità **di azione** `P(REMOTE)` del PPO ricorrente, poi sceglie REMOTE se `P >= soglia`; non interpreta questo numero come probabilità calibrata che il remoto sia migliore.
- La LSTM riceve al passo successivo l'osservazione prodotta dall'azione realmente eseguita. Le soglie non sono applicate a posteriori al CSV della traiettoria always-local.
- Soglie predefinite `.40, .43, .46, .48, .50`; selezione per massima reward media grezza per decisione su **cinque episodi train**, con tre seed di latenza (101–103). Nessun nuovo fit, nessun video test sigillato.
- `frozen_selection.json` è stato scritto dopo lo sweep train e **prima** dell'esecuzione della validation. Scelta: `.40`.

## Cache e verifiche

`memoized_box_flow.py` memorizza in RAM, per episodio e frame sorgente remoto, la traiettoria dei box LK. Non usa ground truth né cambia il modello di latenza del tracker addebitato al simulatore. A differenza dell'ipotesi iniziale, non limita la propagazione a 18 frame: dopo l'arrivo della risposta un box attivo può continuare a essere tracciato più a lungo.

Il test sintetico e **tutti gli otto episodi reali** (5 train, 3 validation) hanno passato il confronto step-by-step con il tracker originale: osservazioni, box visibili, reward e `info` uguali, entro tolleranza numerica `1e-7` per le osservazioni. L'intera suite ha passato 38 test. Il tempo di replay del primo episodio train, dopo il caricamento immagini, è stato 5,8 s per parità + 21 replay di controller/seed. Il costo di lettura PNG resta sostanziale; non è stata dimostrata un'accelerazione end-to-end di 50× o un fit PPO di due minuti. L'occupazione stimata dei risultati box memorizzati va da ~0,5 a ~2,1 MB per episodio train; le immagini grigie occupano molto di più e vengono rilasciate tra episodi.

## Risultati train

| Controller | Reward media/decisione | Quota REMOTE | Switch medi/episodio |
|---|---:|---:|---:|
| Always-local | 0,7279 | 0% | 0 |
| Always-remote + LK | 0,7029 | 100% | 0 |
| Soglia 0,50 (actor originale) | 0,7298 | 1,5% | 0,4 |
| Soglia 0,40 (scelta) | **0,7373** | 21,7% | **3,8** |

Il miglioramento train della soglia scelta rispetto ad always-local è `+0,0094` reward/decisione, ma non è uniforme: gran parte arriva da `morning_A_noVest_600_1050` (+0,706 reward/episodio), dove avvengono ~10,3 switch medi. `morning_B_allPPE_return_0_300` peggiora di ~0,210 reward/episodio. Questo è un segnale di fragilità, non una conferma robusta della policy.

## Validation (soglia già congelata)

Valori medi su tre semi di **latenza** per ciascun tratto; non sono tre video indipendenti.

| Tratto | Always-local | Always-remote + LK | Soglia 0,40 | REMOTE 0,40 | Switch 0,40 |
|---|---:|---:|---:|---:|---:|
| Outbound 900–1200 | 7,0278 | **7,5478** | 7,3917 | 3,33/9 | 5,33 |
| Return 0–210 | **4,2500** | 3,9411 | 4,1511 | 3/6 | 5 |
| Return 990–1500 | 14,3472 | 14,0217 | **14,5106** | 1/16 | 2 |

La soglia 0,50 resta sempre local su questi tre tratti, con reward uguale ad always-local. La soglia 0,40 guadagna rispettivamente `+0,3639`, `−0,0989`, `+0,1634` reward/episodio rispetto ad always-local: in totale `+0,4284` su 31 decisioni/seed (`+0,0138` per decisione), ma oscilla molto nei primi due tratti. La qualità media visibile nell'outbound sale da 0,7809 (local) a 0,8472 (soglia), sotto lo 0,9086 di always-remote. Questi tre tratti non provano la generalizzazione a video interi o ad altri scenari.

## Decisione

**Non promuovere 0,40 su Android.** Il test dimostra che la scala di `P(REMOTE)` non rende adatta la soglia argmax 0,50 in questo checkpoint; una soglia più bassa attiva parte del vantaggio remoto. Tuttavia il beneficio è piccolo, dipendente dal clip e accompagnato da switching frequente. Non si ritocca la soglia sulla validation. Il prossimo esperimento dovrebbe affrontare stabilità/attribuzione del vantaggio **sul solo train** (per esempio un'isteresi o uno scheduler che preservi la causality), con nuovo protocollo congelato prima di riaprire la validation. Il `PRICE` non è stato cambiato; eventuali esperimenti a prezzi diversi sono un'indagine distinta.

## Artefatti

`runs/hybrid30_flow_seed10_20261119_121047/frozen_threshold_replay/` contiene `train_timeline.csv`, `train_summary.csv`, `train_controller_summary.csv`, `frozen_selection.json`, `validation_timeline.csv`, `validation_summary.csv`. Lo script riproducibile è `replay_frozen_threshold_flow.py`; la cache è in `memoized_box_flow.py` e il test in `test_memoized_box_flow.py`.
