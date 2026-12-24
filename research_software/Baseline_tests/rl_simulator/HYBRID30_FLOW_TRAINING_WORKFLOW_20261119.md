# Dal replay 1 Hz al fit 30 FPS con Lucas–Kanade

Stato finale del pilot: benchmark risorse, fit esplorativo e validation
completati nella run `runs/hybrid30_flow_seed10_20261119_121047/`.
Nessun video di test sigillato è stato aperto. Questo checkpoint **non è
promosso per Android**: la policy deterministica sceglie sempre LOCAL
sulle tre finestre validation.

## Catena metodologica

1. **Primo simulatore ~1 Hz.** I frame annotati erano distanti circa un
   secondo. RecurrentPPO con 22 feature inizialmente preferiva quasi sempre
   REMOTE. L'audit di predicibilità e il controllo sintetico mostrarono che
   l'assenza di normalizzazione degli input ostacolava l'apprendimento del
   pattern. Con `VecNormalize` per osservazioni e reward, e statistiche
   congelate in validation, apparve il passaggio LOCAL→REMOTE nell'outbound
   e REMOTE→LOCAL nel return. Il candidato provvisorio fu `PRICE=0,07`,
   seed train 10. Questo **non** dimostrava validità a 30 FPS.
2. **Replay 30 FPS senza tracking.** L'agente decideva ancora a ~1 Hz, ma
   la camera avanzava ai PTS reali e il backend libero ammetteva frame
   intermedi. La reward valutava il box *visibile* sul prossimo frame
   annotato. Il primo fit 30 FPS (`HYBRID30_PILOT_20261119.md`) preferì
   quasi sempre LOCAL: il vantaggio same-frame remoto veniva ridotto dal
   disallineamento dei box ritardati rispetto alla scena corrente.
3. **Pilot ottico.** Il confronto LOCAL/REMOTE grezzo/REMOTE+LK sui frame
   annotati (`SPARSE_FLOW_PILOT_20261119.md`) mostrò un recupero di
   localizzazione e recall guanti soprattutto nell'outbound. Il tracker
   incrementale è stato verificato sul Motorola: 3,6 ms mediani per passo
   nel test live `person`, senza claim su accuratezza PPE end-to-end.
4. **Nuovo ambiente.** `hybrid_flow_env.py` propaga causalmente i box remoti
   durante i tick camera, tratta sorgenti scadute, aggiunge alla risposta
   remota un costo temporale stimato dal dispositivo e presenta alla policy
   solo box già visibili. `HYBRID30_INCREMENTAL_FLOW_AUDIT_20261119.md`
   documenta la parità geometrica con il pilot e la validation a costo
   mediano/P95. Le reward rimangono sparse ai frame annotati: nessun GT è
   inventato per i tick intermedi.

## Gate risorse prima del fit

Codice: `benchmark_flow_training.py`; risultato grezzo:
`runs/flow_resource_20261119_115951/resource_benchmark.json`.
WSL disponeva di circa 11 GiB RAM e 16 GiB swap; C: di circa 15 GiB liberi.
I PNG sono decodificati e dimezzati **in RAM**: nessuna cache immagini
persistente aggiunta all'SSD.

| Train | Frame camera | Primo caricamento | Cache cumulativa | RSS processo |
| --- | ---: | ---: | ---: | ---: |
| B outbound 0–180 | 181 | 32,36 s | 89,5 MiB | 381 MiB |
| B outbound 1200–1800 | 601 | 134,17 s | 386,6 MiB | 678 MiB |
| B return 0–300 | 301 | 62,92 s | 535,4 MiB | 821 MiB |
| B return 750–1350 | 601 | 139,93 s | 832,5 MiB | 1.118 MiB |
| A noVest 600–1050 | 451 | 113,36 s | 1.055,5 MiB | 1.341 MiB |

Tre replay REMOTE ripetuti **a cache calda**: 1,36/1,56/1,54 s sulla
finestra da 181 frame; 5,01/5,92/6,20 s su quella da 601 frame.
Il fit da 32.768 timesteps può quindi durare **ore**, non i 94 s del
precedente fit senza tracking. La memoria misurata lascia margine, ma
esecuzione e temperatura del laptop andranno monitorate. I numeri sono
misure WSL; non rappresentano latenza Android.

## Protocollo del fit esplorativo

Sorgente riproducibile: `train_hybrid_flow_30fps.py`. Stessi 5 episodi
train (2.135 tick camera, 76 annotati), 3 episodi validation, seed train 10,
`PRICE=0,07`, RecurrentPPO/LSTM32, `n_steps=128`, batch 128, 5 epochs,
learning rate `3e-4`, `ent_coef=0,01`, 32.768 timesteps. Normalizzazione
osservazioni/reward appresa solo sul train; statistiche congelate e reward
grezza in validation. LK: ring 48 frame, 540×960 grigio, ritardo mediano
modello `0,85 + 4,02 ms × numero_passi`. Checkpoint modello e normalizzatore
ogni 4.096 timesteps. Nessun tuning su validation durante il fit.

Confronti da riportare: always-local, always-remote, nuovo PPO e vecchio
checkpoint senza tracker sulle stesse finestre validation (quest'ultimo
richiede replay separato con gli stessi box visibili). Oltre alla reward,
riportare azioni nel tempo, numero di transizioni, quota REMOTE, età del box
visibile e recall guanti ove i frame annotati lo permettono. Un singolo seed
train e tre seed di latenza sulle medesime finestre non sono prova di
robustezza statistica.

## Risultato del nuovo fit

Il processo salva checkpoint intermedi `recurrent_ppo_latest.zip` e
`vecnormalize_latest.pkl` ogni 4.096 timestep. Al completamento del fit
salva `recurrent_ppo.zip` e `vecnormalize.pkl`; **solo dopo** esegue e salva
`validation_timeline.csv` e `validation_diagnostics.csv`. Se il processo
termina prima di questi ultimi file, l'esperimento non è concluso.

Aggiornamento intermedio fornito dall'utente prima di pranzo: processo WSL
PID 14815 ancora attivo dopo 49 minuti, RSS circa 1,45 GB; `progress.csv`
arrivato a **13.312/32.768 timesteps**, ultimo checkpoint a 12.288.
L'`explained_variance` del critic è salita fino a circa 0,945, mentre
`-entropy_loss` resta vicino a 0,693 (massima entropia di una scelta binaria)
e `approx_kl`/`clip_fraction` sono molto piccoli. Non dedurre da questi
soli valori una buona policy di routing: occorrono decisioni e reward
grezze sulla validation. Nessuna conclusione finale ancora.

Il fit ha raggiunto **32.768/32.768 timesteps** in 5.797 s (~96,6 minuti)
e ha salvato `recurrent_ppo.zip` e `vecnormalize.pkl` alle 13:48. La
validation è terminata alle 13:52 e ha prodotto `validation_timeline.csv`
e `validation_diagnostics.csv`; il processo è uscito. RSS osservata fino a
circa 1,61 GB. `explained_variance` finale ~0,990 e `-entropy_loss`
finale ~0,589 descrivono l'ottimizzazione interna, **non** la qualità del
routing.

Reward **totale per finestra**, media dei tre seed di latenza 101–103,
prezzo remoto incluso. Tutti i controller condividono la prima inferenza
LOCAL forzata. Le finestre non sono video indipendenti multipli.

| Validation | Always-local | Always-remote + LK | Nuovo PPO + LK | REMOTE PPO |
| --- | ---: | ---: | ---: | ---: |
| A outbound 900–1200 | 7,028 | **7,548** | 7,028 | 0/9 |
| A return 0–210 | **4,250** | 3,941 | 4,250 | 0/6 |
| A return 990–1500 | **14,347** | 14,022 | 14,347 | 0/16 |

Il PPO seleziona LOCAL in **tutti i 31 intervalli decisionali** di ogni
seed, senza switch, e replica esattamente always-local. Non intercetta il
vantaggio del remoto con LK nell'outbound: differenza media +0,520 reward
per finestra se tutta quella finestra è instradata REMOTE. Il pattern
LOCAL→REMOTE→LOCAL desiderato **non è stato appreso**. Il vecchio fit 30 FPS
senza LK era anch'esso quasi tutto locale, con un solo intervallo REMOTE
nel return finale; questo nuovo checkpoint non è un miglioramento di policy.

Il confronto delle traiettorie statiche train con LK e costo mediano mostra
reward netta media per decisione **0,728 always-local vs 0,703
always-remote** (198 confronti: 66 decisioni/finestra-ciclo × 3 seed di
latenza). Il remoto vince in singoli tratti, ma nella media train ha un
svantaggio di 0,025/decisione; la validation aggregata ha un lieve
svantaggio always-remote (~0,004/decisione), pur con un forte vantaggio
nel solo outbound. Questi numeri non dimostrano che always-local sia la
policy ottima condizionale: una policy selettiva potrebbe ancora fare
meglio. Spiegano però perché la soluzione banale sia un attrattore plausibile.

## Gate successivo, prima di un altro fit

Non aprire test sigillati e non integrare questo checkpoint su Android.
Prima diagnosticare sul **train** le probabilità `P(REMOTE)` e le 22
osservazioni causali contro il vantaggio remoto visibile con LK, per
separare: (i) segnale decisionale insufficiente, (ii) qualità remota non
abbastanza vantaggiosa ai tratti disponibili, (iii) possibile errore di
scala/normalizzazione o credit assignment. Confrontare poi la stessa
diagnostica su validation senza usarla per tarare retroattivamente prezzo
o iperparametri. Non aumentare semplicemente timesteps: il critic è già
ben adattato ai ritorni, mentre l'actor non ha imparato uno switching utile.

Audit eseguito senza nuovo fit: `HYBRID30_FLOW_PROBABILITY_AUDIT_20261119.md`.
Conferma le 93 azioni LOCAL in validation e mostra P(REMOTE) massima ~.480
in quei video; un solo intervallo train supera .5, rifatto con LK completo.
Esiste una risposta parziale alla distanza, ma non una policy selettiva
affidabile. Rimangono sigillati i test e sospesa la promozione Android.
