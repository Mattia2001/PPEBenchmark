# Fit controllato 21 feature — avvio 20 novembre 2026

Il fit è stato avviato in WSL con `train_hybrid_flow_21f.py` e output in `runs/hybrid30_flow_21f_seed10_20261120/`. PID iniziale: `54976` (ora terminato). `fit.log` ha confermato `OBS (21,)` e `TRAIN_FRAMES 2135`. All'avvio i 42 test automatici passavano.

**Esito:** `FIT_COMPLETE`, 32.768/32.768 timestep in 856,6 s (~14 min 17 s). Sono presenti checkpoint e normalizzatore finali. Il confronto post-fit 21f/22f è documentato in `HYBRID30_FLOW_21F_VS_22F_20261120.md`.

Differenza rispetto al riferimento 22f `hybrid30_flow_seed10_20261119_121047`: è eliminata **solo** la coordinata grezza 3, `last_action_remote`, prima di `VecNormalize`. Restano invariati episodi train, `PRICE=0.07` per intervallo, seed 10, 32.768 timestep, RecurrentPPO `MlpLstmPolicy`, LSTM 32, reti pi/vf [32], `n_steps=128`, `batch_size=128`, `n_epochs=5`, `learning_rate=3e-4`, `gamma=.99`, `ent_coef=.01`, CPU, normalizzazione osservazioni e reward con statistiche nuove calcolate esclusivamente sul train. La cache LK memorizza traiettorie in RAM: i box e i tempi simulati sono gli stessi del tracker non memorizzato. Non è stata caricata la validation densa né alcun video test.

La run salva `recurrent_ppo_latest.zip` e `vecnormalize_latest.pkl` ogni 4096 timestep, oltre al log `progress.csv`. Al completamento devono comparire `recurrent_ppo.zip`, `vecnormalize.pkl`, `fit_result.json` e la riga `FIT_COMPLETE` in `fit.log`. L'assenza dei file finali durante il fit è normale; la presenza di un checkpoint `latest` **non** equivale al completamento.

Comandi WSL dalla home:

```bash
cd /mnt/c/Users/matti/Desktop/PoliTo/ICT4SS/Secondo_anno/Thesis/Adaptive_offloading_PPE_detection_5G/Baseline_tests/rl_simulator
ps -p 54976 -o pid,etime,%cpu,rss,stat,cmd
tail -n 12 runs/hybrid30_flow_21f_seed10_20261120/fit.log
tail -n 8 runs/hybrid30_flow_21f_seed10_20261120/progress.csv
ls -lh runs/hybrid30_flow_21f_seed10_20261120
```

Dopo il fit: confronto 21f/22f su reward visibile e probabilità `P(REMOTE)` prima/dopo gli switch, usando normalizzatore abbinato a ciascun checkpoint. Non promuovere il 21f sulla sola curva di training; la validation esistente è già stata consultata più volte e resta esplorativa. I test sigillati restano chiusi.
