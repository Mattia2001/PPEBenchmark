# Fit multi-seed 21f / PRICE=0,040 — avvio 20 novembre 2026

Tre fit RecurrentPPO indipendenti sui **soli cinque episodi train densi**, seed `10, 20, 30`, eseguiti **in sequenza** da `run_multiseed_price004_21f.py` nella cartella `runs/hybrid30_flow_21f_price004_multiseed_20261120/`. Nessuna validation/test caricata durante il fit. Il primo worker è stato verificato attivo (PID iniziale `59480`) e ha scritto `OBS (21,) TRAIN_FRAMES 2135` nel log. All'avvio 42 test passavano e c'erano circa 14 GB liberi su C:.

Rispetto al fit 21f/PRICE=0,07 sono invariati dati, feature (rimosso solo `last_action_remote`), seed set nel singolo esperimento, architettura RecurrentPPO LSTM32, `n_steps=128`, `batch_size=128`, `n_epochs=5`, `learning_rate=3e-4`, `gamma=.99`, `ent_coef=.01`, 32.768 timestep, `VecNormalize(norm_obs=True,norm_reward=True)` fit da zero sul train e latenza LK simulata. Cambia **solo** `PRICE=0,040`; la cache LK accelera il calcolo senza alterare box o tempo simulato.

`orchestrator.log` registra `START` e `DONE` dei tre seed; `status.json` contiene seed corrente e PID. Ogni `seedN/` contiene `fit.log`, `progress.csv`, checkpoint `*_latest` ogni 4096 timestep e, solo al completamento, `recurrent_ppo.zip`, `vecnormalize.pkl`, `fit_result.json`. `ALL_COMPLETE` nel log principale e `"state": "complete"` nel JSON certificano la conclusione dell'intera griglia. Al primo errore l'orchestratore si arresta.

La reward tra `PRICE=0,04` e `PRICE=0,07` **non va confrontata direttamente** come se avesse lo stesso obiettivo. Dopo il fit, valuteremo qualità visibile, quota REMOTE, switch e reward ricalcolata a un prezzo comune, mantenendo i test sigillati chiusi. La validation già riutilizzata è solo diagnostica.
