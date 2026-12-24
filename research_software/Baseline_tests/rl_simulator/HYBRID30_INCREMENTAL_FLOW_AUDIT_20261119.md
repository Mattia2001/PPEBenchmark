# Audit del simulatore 30 FPS con Lucas–Kanade incrementale

Data: 19 novembre 2026. Nessun riaddestramento e nessun video di test
sigillato utilizzato. Sorgenti: `hybrid_flow_env.py`,
`audit_hybrid_flow_env.py`, `test_hybrid_flow_env.py`.

## Contratto del simulatore

- Decisione e reward solo ai frame annotati (~1 Hz); camera e tracking ai
  frame intermedi (~30 FPS). Il tracker riceve immagini già acquisite, mai GT
  o frame futuri. Le osservazioni includono solo la box propagata già visibile.
- All'arrivo di una risposta remota, LK recupera i frame conservati nel ring
  (48 frame); poi avanza di un passo per tick camera. Se il frame sorgente è
  scaduto, la risposta non viene pubblicata. Il ramo originale senza tracker
  resta disponibile.
- Una risposta remota riuscita paga un ritardo aggiuntivo deterministico:
  `setup_ms + ceil(network_delay / frame_period_ms) * step_ms`. Scenario
  mediano Motorola: 0,85 + 4,02 ms/passo; sensibilità P95: 0,97 + 8,01.
  Il prezzo `PRICE=0,07` resta per intervallo REMOTE, non per richiesta.
  Il tempo effettivo Python/WSL è registrato per diagnostica ma non usato
  come tempo del Motorola.
- La qualità è macro-F1@IoU0,5 dei box **visibili** sul successivo frame con
  GT. Non viene attribuita reward ai frame senza annotazione. Il confronto
  riguarda solo always-local e always-remote; non è ancora una policy PPO.

## Verifiche

La suite completa passa: **37 test**, inclusi causalità, scadenza del buffer,
ritardo aggiuntivo, reset deterministico e contratto Gymnasium. Su tutte le
5 finestre train e 3 validation, il replay incrementale con costo tracker
azzerato riproduce **esattamente** macro-F1 e recall guanti del pilot offline
`sparse_flow_*` (differenza numerica zero). Questo è un controllo di parità
geometrica, non di prestazioni Android.

Gli output completi sono in
`runs/hybrid30_seed10_20261119_085701/incremental_flow_env_{train,validation}_*.csv`;
la sensibilità P95 è in `incremental_flow_env_validation_step8.01_setup0.97_*.csv`.
Tre seed (101–103) campionano il profilo di latenza sulla **stessa** finestra:
non sono tre video indipendenti.

## Train: reward netta media per tick annotato

| Finestra | LOCAL | REMOTE+LK, costo 0 | REMOTE+LK, costo mediano |
| --- | ---: | ---: | ---: |
| B outbound 0–180 | .936 | .827 | .841 |
| B outbound 1200–1800 | .683 | .677 | .687 |
| B return 0–300 | .750 | .658 | .668 |
| B return 750–1350 | .680 | .662 | .652 |
| A noVest 600–1050 | .766 | .761 | .766 |

## Validation: reward netta media per tick annotato

| Finestra | LOCAL | REMOTE+LK, costo mediano | REMOTE+LK, costo P95 |
| --- | ---: | ---: | ---: |
| A outbound 900–1200 | .781 | **.839** | **.814** |
| A return 0–210 | **.708** | .657 | .699 |
| A return 990–1500 | **.897** | .876 | .876 |

Sul tratto outbound il vantaggio netto remoto resta positivo anche nel
modello P95 per tutti i tre seed di latenza (+.019, +.011, +.069 per tick).
Nel return finale resta negativo per tutti e tre. Il return iniziale è
instabile tra seed nello scenario P95: la media .699 non va letta come
evidenza di un vantaggio stabile. Il maggiore ritardo può anche aumentare
una metrica puntuale perché cambia *quale* risposta viene ammessa/mostrata;
non è un miglioramento causato dal rallentamento in sé.

Nessuna risposta è scaduta dal ring nei replay eseguiti, ma gli outlier di
rete futuri e il 5G+VPN non sono coperti. Il costo di tracking è una
approssimazione da micro-benchmark e dal pilot live `person`, non un profilo
end-to-end con remoto, UI e guanti simultanei. Il calcolo per tick non
modifica ancora i PTS della camera e non modella contesa CPU/NPU/UI.

## Decisione metodologica

L'ambiente Gymnasium con LK è pronto per un **primo fit esplorativo** mantenendo
`PRICE=0,07` e split invariati; non è una convalida della policy né
un'autorizzazione a valutare i video di test. Nel fit confrontare PPO con
always-local, always-remote e checkpoint precedente, controllare tempi di
esecuzione e memoria del cache immagini, e selezionare solo sul validation.
