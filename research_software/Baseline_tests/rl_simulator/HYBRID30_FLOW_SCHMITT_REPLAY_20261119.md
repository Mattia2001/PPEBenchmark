# Trigger di Schmitt sul checkpoint 30 FPS + LK (2026-11-19)

## Esperimento congelato

Checkpoint `hybrid30_flow_seed10_20261119_121047`, normalizzatore e `PRICE=0.07` per intervallo invariati; nessun nuovo fit PPO, min-dwell o accesso ai test sigillati. Lo scheduler parte in LOCAL. La coppia di soglie determina la prossima azione a ogni decisione annotata (~1 Hz): da LOCAL passa a REMOTE se `P(REMOTE) >= τ_on`; da REMOTE ritorna a LOCAL se `P(REMOTE) <= τ_off`. Tra le due soglie mantiene la modalità precedente. `P(REMOTE)` è una probabilità d'azione del PPO, non una stima calibrata del vantaggio remoto.

Le nove coppie `(τ_on, τ_off)` della griglia `τ_on ∈ {0.42,0.44,0.46}`, `τ_off ∈ {0.36,0.39,0.41}` sono state rigiocate causalmente sui cinque episodi train e tre seed di latenza (101–103), con lo stesso simulatore event-time, LK e cache verificata del precedente replay. I 40 test automatici passano. La selezione è stata fissata **prima della validation**: reward media train non inferiore ad always-local, non più di 2 switch medi/episodio, quota REMOTE tra 5% e 60%; fra i candidati ammissibili vince la reward media train più alta. Il file `schmitt_replay/frozen_selection.json` è stato scritto prima di caricare le finestre dense di validation.

## Train

| Controller | Reward/decisione | Quota REMOTE | Switch/episodio |
|---|---:|---:|---:|
| Always-local | 0,7279 | 0% | 0 |
| Soglia singola 0,40 | 0,7373 | 21,7% | 3,80 |
| Schmitt (0,42; 0,39), non ammissibile | **0,7433** | 17,7% | 3,07 |
| **Schmitt (0,46; 0,39), scelto** | 0,7375 | 12,1% | **1,53** |

La coppia scelta supera di poco la soglia singola sul train (`+0,00024` reward/decisione) e dimezza abbondantemente gli switch; il guadagno è troppo piccolo per considerarla superiore in generale. `return_to_local_episodes=9/15` per il candidato scelto indica almeno un ritorno REMOTE→LOCAL in nove repliche episodio/seed; non garantisce però una permanenza remota utile.

## Validation con coppia congelata

La coppia è stata congelata prima di questo replay di validation. Tuttavia **gli stessi tratti di validation erano già stati esaminati negli esperimenti precedenti**: non si tratta di una conferma indipendente one-shot dell'intero percorso di sviluppo. Medie su tre seed di **latenza**, non su tre video indipendenti. I tre tratti provengono da due video.

| Tratto | Always-local | Soglia 0,40 | Schmitt 0,46/0,39 | Always-remote+LK | REMOTE / switch Schmitt |
|---|---:|---:|---:|---:|---:|
| Outbound 900–1200 | 7,0278 | 7,3917 | **7,1494** | 7,5478 | 1 / 2 |
| Return 0–210 | **4,2500** | 4,1511 | 4,2356 | 3,9411 | 1 / 2 |
| Return 990–1500 | 14,3472 | **14,5106** | **14,5106** | 14,0217 | 1 / 2 |

Somma sui tre tratti: Schmitt `+0,2706` reward rispetto ad always-local, ma `−0,1578` rispetto alla soglia singola 0,40. Riduce gli switch da circa 5–6 a 2 nei tratti brevi, pagando soprattutto nell'outbound (`−0,2423` rispetto a 0,40). La qualità media visibile outbound è 0,8022 con Schmitt, 0,8472 con soglia 0,40, 0,7809 con local e 0,9086 con always-remote.

Nel seed 101, le transizioni Schmitt sono:

| Tratto | LOCAL→REMOTE | P(REMOTE) | REMOTE→LOCAL un intervallo dopo | P(REMOTE) |
|---|---|---:|---|---:|
| Outbound | frame 1050 | 0,467 | frame 1080 | 0,213 |
| Return 0–210 | frame 90 | 0,471 | frame 120 | 0,333 |
| Return 990–1500 | frame 1110 | 0,480 | frame 1140 | 0,185 |

Le tre repliche di latenza mostrano lo stesso schema di **un solo intervallo REMOTE** per clip. Il calo di probabilità dopo lo switch non è una piccola oscillazione tra 0,39 e 0,46: è un cambiamento importante dell'osservazione/hidden state nella traiettoria a loop chiuso. L'isteresi semplice attenua il *chattering*, ma non crea il tratto remoto continuativo auspicato.

## Decisione e prossima indagine

**Non promuovere il controller Schmitt sul telefono.** È una misura utile di stabilizzazione, non ancora una soluzione al feedback della policy. Il min-dwell non è stato aggiunto: imporre due intervalli remoti potrebbe mascherare il collasso di `P(REMOTE)` e far perdere reward, e va studiato separatamente. Prima di un nuovo fit o di un altro sweep di soglie, è più informativo confrontare le 22 osservazioni e lo stato della LSTM immediatamente prima e dopo il primo switch su train: verificare quale feature o dinamica causa il crollo della probabilità. Da questa diagnosi decidere se serve riformulare le osservazioni/ambiente di training oppure accettare un controller esterno esplicito, testandolo prima sul solo train.

Artefatti: `runs/hybrid30_flow_seed10_20261119_121047/schmitt_replay/` contiene timeline e summary train/validation e il protocollo congelato. Codice: `replay_schmitt_flow.py`, funzione `schmitt_action` in `replay_frozen_threshold_flow.py`, test `test_schmitt_flow.py`.
